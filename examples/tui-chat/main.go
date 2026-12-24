// Copyright 2026 Kevin Lopes
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SPDX-License-Identifier: Apache-2.0

// Package main is a minimal terminal-based chat application that demonstrates
// how to wire together the genkit-cowork pillars: tools, flows, memory, and
// the reply-channel abstraction. The message and heartbeat flows use Genkit's
// automatic tool loop, while genkit-cowork adds session persistence, memory
// indexing, turn records, and reply routing.
//
// It registers the TUI itself as a ChannelHandler for memory.UIMessage, so
// every agent reply is routed through the SendReply flow and printed to
// stdout by the TUI handler.
//
// Usage:
//
//	GEMINI_API_KEY=<your-key> go run ./examples/tui-chat
//	READ_ONLY=1 GEMINI_API_KEY=<your-key> go run ./examples/tui-chat
//	AGENT_DIR=./reviewer GEMINI_API_KEY=<your-key> go run ./examples/tui-chat
//
// Write the role in reviewer/instructions.md. Add a rule in reviewer/context/team.md
// and ask which rule applies. Context files share a 64 KiB limit.
// Add "tools: [find]" to reviewer/agent.yaml to restrict chat to file discovery.
// For packaged procedures, use "tools: [resolve-skill]" and ask chat to load
// a skill from reviewer/skills/<name>/SKILL.md with READ_ONLY unset.
// Add "heartbeat: {interval: 1m}" and write "Report overdue tasks or reply
// HEARTBEAT_OK." in reviewer/heartbeat.md to review the session every minute.
package main

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"os/signal"
	"strings"
	"time"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/core"
	"github.com/firebase/genkit/go/genkit"
	"github.com/firebase/genkit/go/plugins/googlegenai"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/memory"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/tools"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/workspace"
)

const (
	model     = "googleai/gemini-2.5-flash"
	sessionID = "tui-chat"
	tenantID  = "local"
	maxTurns  = 20
	workDir   = "."
	indexDir  = "./.genkit-memory/index"
	stateDir  = "./.genkit-memory/sessions"
)

// tuiChannelHandler implements flows.ChannelHandler for the terminal UI.
// Setup is a no-op; SendReply writes the agent response to stdout.
type tuiChannelHandler struct{}

func (h *tuiChannelHandler) Setup(_ context.Context, _ string) error { return nil }

func (h *tuiChannelHandler) SendReply(_ context.Context, input *flows.SendReplyInput) error {
	if input.Content == nil {
		return nil
	}
	var sb strings.Builder
	for _, part := range input.Content.Content {
		if part.IsText() {
			sb.WriteString(part.Text)
		}
	}
	text := strings.TrimSpace(sb.String())
	if text != "" {
		fmt.Printf("\n🤖 Agent: %s\n\n", text)
	}
	return nil
}

func (h *tuiChannelHandler) Acknowledge(_ context.Context, _ *flows.AcknowledgeInput) error {
	return nil
}

func chatDefinition(dir string, readOnly bool) (workspace.Definition, error) {
	var instructions string
	switch {
	case dir != "":
		return workspace.Load(dir, workspace.WithContextByteLimit(64<<10))
	case readOnly:
		instructions = "You are a helpful assistant running in a terminal. " +
			"You have access to find and read tools only. " +
			"Do not modify files or run commands. Be concise."
	default:
		instructions = "You are a helpful assistant running in a terminal. " +
			"You have access to bash, find, read, edit, write, and memory search tools. " +
			"Be concise."
	}
	return workspace.Definition{Instructions: instructions}, nil
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	readOnly := readOnlyMode()
	dir := os.Getenv("AGENT_DIR")
	def, err := chatDefinition(dir, readOnly)
	if err != nil {
		fmt.Fprintf(os.Stderr, "AGENT_DIR: %v\n", err)
		os.Exit(1)
	}

	// 1. Initialize Genkit with the Google AI plugin.
	g := genkit.Init(ctx,
		genkit.WithDefaultModel(model),
		genkit.WithPlugins(&googlegenai.GoogleAI{}),
	)

	// 2. Create a tenant-scoped session store with vector indexing.
	embedder := genkit.LookupEmbedder(g, "googleai/gemini-embedding-001")
	vecBackend, err := memory.NewLocalVecBackend(g, "tui-memory", memory.LocalVecConfig{
		Embedder: embedder,
		IndexDir: indexDir,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "init vector backend: %v\n", err)
		os.Exit(1)
	}
	fileBackend := memory.NewFileSessionOperator(stateDir, tenantID)
	vectorOperator := memory.NewVectorOperator(fileBackend, vecBackend, stateDir)
	store := memory.NewSession(
		memory.WithCustomSessionOperator(vectorOperator),
		memory.WithTenantID(tenantID),
	)

	// 3. Register the core tools.
	cwd, err := os.Getwd()
	if err != nil {
		cwd = workDir
	}
	tools.NewFindTool(g, cwd)
	tools.NewReadTool(g, cwd)
	agentTools := []string{"find", "read"}
	if !readOnly {
		tools.NewBashTool(g, cwd)
		tools.NewEditTool(g, cwd)
		tools.NewWriteTool(g, cwd)
		tools.NewSearchSessionMemoryTool(g, vectorOperator)
		tools.NewSearchTenantMemoryTool(g, vectorOperator)
		agentTools = []string{"bash", "find", "read", "edit", "write", "search-session-memory", "search-tenant-memory"}
		resolver, err := def.DefineSkillTool(g)
		if err != nil {
			fmt.Fprintf(os.Stderr, "AGENT_DIR: %v\n", err)
			os.Exit(1)
		}
		if resolver != nil {
			agentTools = append(agentTools, resolver.Name())
		}
	}

	// 4. Build the chat configuration. Heartbeat has its own prompt and turn limit.
	// MaxTurns is forwarded to Genkit's automatic tool loop as a safety bound.
	agentCfg := flows.AgentLoopConfig{
		Model:    model,
		Tools:    agentTools,
		MaxTurns: maxTurns,
	}
	if dir == "" {
		agentCfg.SystemPrompt = flows.BuildSystemPrompt(flows.SystemPromptOptions{CustomPrompt: def.Instructions})
	} else {
		agentCfg, err = def.ChatConfig(g, agentCfg, "googleai/gemini-2.5-pro")
		if err != nil {
			fmt.Fprintf(os.Stderr, "AGENT_DIR: %v\n", err)
			os.Exit(1)
		}
	}

	// 5. Set up the TUI channel handler and SendReply flow.
	tuiHandler := &tuiChannelHandler{}
	senders := map[memory.MessageOrigin]flows.ChannelHandler{
		memory.UIMessage: tuiHandler,
	}
	if err := flows.SetupSenders(ctx, tenantID, senders); err != nil {
		fmt.Fprintf(os.Stderr, "setup senders: %v\n", err)
		os.Exit(1)
	}
	replyFlow := flows.NewSendReplyFlow(g, senders)

	// 6. Wire up the HandleMessage flow.
	msgFlow := flows.NewHandleMessageFlow(g, store,
		flows.WithCustomAgentConfig(agentCfg),
	)

	// 7. Wire up the Heartbeat flow; it delivers alerts to the TUI channel.
	heartbeat, err := tuiHeartbeat(ctx, g, store, def, replyFlow)
	if err != nil {
		fmt.Fprintf(os.Stderr, "AGENT_DIR: %v\n", err)
		os.Exit(1)
	}
	if heartbeat != nil {
		heartbeat.Start(ctx)
		defer heartbeat.Stop()
	}

	// 8. Run the TUI read-eval-print loop.
	fmt.Println("=== genkit-cowork TUI Chat ===")
	fmt.Printf("Model: %s  |  Type your message and press Enter. Ctrl-C to quit.\n\n", agentCfg.Model)
	if readOnly {
		fmt.Println("READ_ONLY enabled: only find and read tools are permitted.")
		fmt.Println()
	}

	type inputEvent struct {
		line string
		err  error
	}
	inputCh := make(chan inputEvent)
	scanner := bufio.NewScanner(os.Stdin)
	go func() {
		defer close(inputCh)
		for scanner.Scan() {
			inputCh <- inputEvent{line: scanner.Text()}
		}
		if err := scanner.Err(); err != nil {
			inputCh <- inputEvent{err: err}
		}
	}()

	for {
		fmt.Print("You: ")
		var event inputEvent
		var ok bool
		select {
		case <-ctx.Done():
			fmt.Println()
			return
		case event, ok = <-inputCh:
			if !ok {
				return
			}
		}
		if event.err != nil {
			fmt.Fprintf(os.Stderr, "read input: %v\n", event.err)
			break
		}
		line := strings.TrimSpace(event.line)
		if line == "" {
			continue
		}

		output, err := msgFlow.Run(ctx, &flows.HandleMessageInput{
			SessionID: sessionID,
			TenantID:  tenantID,
			Origin:    memory.UIMessage,
			Content:   *ai.NewUserTextMessage(line),
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			continue
		}

		// Deliver the response through the SendReply flow so the TUI handler
		// handles formatting, and to demonstrate the full reply-channel path.
		_, _ = replyFlow.Run(ctx, &flows.SendReplyInput{
			SessionID: output.SessionID,
			Sender:    flows.Sender{TenantID: tenantID, DisplayName: "Agent"},
			Content:   output.Response,
			Channel:   memory.UIMessage,
			Target:    flows.HeartbeatTargetLast,
			Destination: flows.Destination{
				ChatID: sessionID,
			},
		})
	}
}

func tuiHeartbeat(ctx context.Context, g *genkit.Genkit, store *memory.Session, def workspace.Definition,
	replyFlow *core.Flow[*flows.SendReplyInput, *flows.SendReplyOutput, struct{}],
) (*flows.Heartbeat, error) {
	cfg, err := def.HeartbeatConfig(flows.HeartbeatConfig{
		Interval:  30 * time.Minute,
		SessionID: sessionID,
		TenantID:  tenantID,
		AgentConfig: &flows.AgentLoopConfig{
			Model:    model,
			MaxTurns: 5,
			Tools:    []string{},
			SystemPrompt: flows.BuildSystemPrompt(flows.SystemPromptOptions{
				CustomPrompt: "Review the conversation and report any outstanding tasks or issues. " +
					"If everything is fine, respond with HEARTBEAT_OK.",
			}),
		},
		Target:   flows.HeartbeatTargetLast,
		To:       memory.UIMessage,
		Delivery: flows.DefaultHeartbeatDelivery(),
	})
	if err != nil || cfg.Interval <= 0 {
		return nil, err
	}
	return flows.NewHeartbeat(g, store, cfg, flows.WithHeartbeatOnResult(func(output *flows.HeartbeatOutput) {
		if !output.ShouldDeliver || output.Response == nil {
			return
		}
		_, _ = replyFlow.Run(ctx, &flows.SendReplyInput{
			SessionID:   output.SessionID,
			Sender:      flows.Sender{TenantID: tenantID, DisplayName: "Agent (heartbeat)"},
			Content:     output.Response,
			Channel:     cfg.To,
			Target:      cfg.Target,
			Destination: flows.Destination{ChatID: cfg.SessionID},
		})
	})), nil
}

func readOnlyMode() bool {
	value := strings.ToLower(strings.TrimSpace(os.Getenv("READ_ONLY")))
	if value == "" {
		return false
	}
	switch value {
	case "0", "false", "no", "off":
		return false
	default:
		return true
	}
}
