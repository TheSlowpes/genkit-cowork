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

package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/memory"
)

type reviewInbox struct {
	tuiChannelHandler
	replies []*flows.SendReplyInput
}

func (r *reviewInbox) SendReply(_ context.Context, input *flows.SendReplyInput) error {
	r.replies = append(r.replies, input)
	return nil
}

func TestTUIReview(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	const review = "Check overdue tasks."
	for name, body := range map[string]string{
		"instructions.md": "Help with tasks.",
		"heartbeat.md":    review,
		"agent.yaml":      "tools: [read]\nheartbeat: {interval: 2m, enabled: false}",
	} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	def, err := chatDefinition(ctx, dir, true)
	if err != nil {
		t.Fatal(err)
	}
	g := genkit.Init(ctx)
	store := memory.NewSession(memory.WithTenantID(tenantID),
		memory.WithCustomSessionOperator(memory.NewFileSessionOperator(t.TempDir(), tenantID)))
	inbox := &reviewInbox{}
	reply := flows.NewSendReplyFlow(g, map[memory.MessageOrigin]flows.ChannelHandler{memory.UIMessage: inbox})
	if h, err := tuiHeartbeat(ctx, g, store, def, reply); err != nil || h != nil {
		t.Fatalf("disabled heartbeat created a runner: %v, %v", h, err)
	}
	def.Settings.Heartbeat.Enabled = new(true)
	type readInput struct {
		Path string `json:"path"`
	}
	genkit.DefineTool(g, "read", "Read", func(*ai.ToolContext, readInput) (string, error) {
		t.Error("heartbeat executed a chat tool")
		return "", nil
	})
	const alert = "Submit the overdue report."
	var reviewResponse *ai.Message
	var reviews int
	genkit.DefineModel(g, model, &ai.ModelOptions{
		Supports: &ai.ModelSupports{Multiturn: true, SystemRole: true, Tools: true},
	}, func(_ context.Context, req *ai.ModelRequest, _ ai.ModelStreamCallback) (*ai.ModelResponse, error) {
		if reviewResponse == nil {
			for _, msg := range req.Messages {
				if strings.Contains(msg.Text(), review) {
					t.Error("review prompt leaked into chat")
				}
			}
			if len(req.Tools) != 1 || req.Tools[0].Name != "read" {
				t.Errorf("chat tools = %v", req.Tools)
			}
			return &ai.ModelResponse{Message: ai.NewModelTextMessage("Ready."), FinishReason: ai.FinishReasonStop}, nil
		}
		reviews++
		if !strings.HasPrefix(req.Messages[0].Text(), review) || len(req.Tools) != 0 {
			t.Errorf("review prompt = %q, tools = %v", req.Messages[0].Text(), req.Tools)
		}
		return &ai.ModelResponse{Message: reviewResponse}, nil
	})
	cfg, err := def.ChatConfig(g, flows.AgentLoopConfig{Model: model, Tools: []string{"read"}})
	if err != nil {
		t.Fatal(err)
	}
	chat := flows.NewHandleMessageFlow(g, store, flows.WithCustomAgentConfig(cfg))
	send := func() {
		t.Helper()
		reviewResponse = nil
		_, err := chat.Run(ctx, &flows.HandleMessageInput{
			SessionID: sessionID, TenantID: tenantID, Origin: memory.UIMessage, Content: *ai.NewUserTextMessage("Hello"),
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	h, err := tuiHeartbeat(ctx, g, store, def, reply)
	if err != nil || h == nil {
		t.Fatalf("heartbeat setup: %v", err)
	}
	send()
	reviewResponse = ai.NewModelTextMessage("HEARTBEAT_OK")
	h.Run(ctx, time.Now())
	if reviews != 1 || len(inbox.replies) != 0 {
		t.Fatalf("ack: %d reviews, %d replies", reviews, len(inbox.replies))
	}
	reviewResponse = ai.NewModelTextMessage(alert)
	h.Run(ctx, time.Now())
	if len(inbox.replies) != 1 {
		t.Fatalf("got %d replies, want one alert", len(inbox.replies))
	}
	if got := inbox.replies[0]; got.Content.Text() != alert || got.Destination.ChatID != sessionID || got.Target != flows.HeartbeatTargetLast {
		t.Fatalf("unexpected alert: %+v", got)
	}
	send()
	part := ai.NewToolRequestPart(&ai.ToolRequest{Name: "read", Input: readInput{Path: "file"}, Ref: "1"})
	reviewResponse = &ai.Message{Role: ai.RoleModel, Content: []*ai.Part{part}}
	h.Run(ctx, time.Now())
	if reviews != 3 {
		t.Fatalf("got %d reviews, want 3", reviews)
	}
}

func TestSelectedRole(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	const role = "Review Go code."
	if err := os.WriteFile(filepath.Join(dir, "instructions.md"), []byte(role), 0600); err != nil {
		t.Fatal(err)
	}
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	def, err := chatDefinition(t.Context(), dir, true)
	if err != nil {
		t.Fatal(err)
	}
	g := genkit.Init(ctx)
	genkit.DefineModel(g, "test/reviewer", &ai.ModelOptions{
		Supports: &ai.ModelSupports{Multiturn: true, SystemRole: true},
	},
		func(_ context.Context, req *ai.ModelRequest, _ ai.ModelStreamCallback) (*ai.ModelResponse, error) {
			if len(req.Messages) == 0 || req.Messages[0].Role != ai.RoleSystem {
				t.Fatal("missing system message")
			}
			text := req.Messages[0].Text()
			if !strings.HasPrefix(text, role) || !strings.Contains(text, "Current working directory: "+filepath.ToSlash(cwd)) {
				t.Errorf("unexpected system prompt: %q", text)
			}
			return &ai.ModelResponse{Message: ai.NewModelTextMessage("Ready."), FinishReason: ai.FinishReasonStop}, nil
		})
	store := memory.NewSession(
		memory.WithTenantID(tenantID),
		memory.WithCustomSessionOperator(memory.NewFileSessionOperator(t.TempDir(), tenantID)),
	)
	cfg, err := def.ChatConfig(g, flows.AgentLoopConfig{Model: "test/reviewer"})
	if err != nil {
		t.Fatal(err)
	}
	flow := flows.NewHandleMessageFlow(g, store, flows.WithCustomAgentConfig(cfg))
	_, err = flow.Run(ctx, &flows.HandleMessageInput{
		SessionID: sessionID,
		TenantID:  tenantID,
		Origin:    memory.UIMessage,
		Content:   *ai.NewUserTextMessage("Hello"),
	})
	if err != nil {
		t.Fatal(err)
	}
	data, err := store.Get(ctx, sessionID)
	if err != nil {
		t.Fatal(err)
	}
	messages := data.State.Messages
	if len(messages) != 2 || messages[0].Content.Text() != "Hello" || messages[1].Content.Text() != "Ready." {
		t.Fatalf("want only the conversation in history, got %+v", messages)
	}
}

func TestChatPromptSelection(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	path := filepath.Join(dir, "instructions.md")
	checkError := func() {
		t.Helper()
		if _, err := chatDefinition(t.Context(), dir, false); err == nil || !strings.Contains(err.Error(), path) {
			t.Fatalf("want startup error naming %s, got %v", path, err)
		}
	}
	checkError()
	if err := os.Mkdir(path, 0700); err != nil {
		t.Fatal(err)
	}
	checkError()
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(" \n\t"), 0600); err != nil {
		t.Fatal(err)
	}
	checkError()
	if err := os.WriteFile(path, []byte("Ambient role"), 0600); err != nil {
		t.Fatal(err)
	}
	for readOnly, want := range map[bool]string{
		true:  "find and read tools only",
		false: "bash, find, read, edit, write, and memory search tools",
	} {
		def, err := chatDefinition(t.Context(), "", readOnly)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(def.Instructions, want) || strings.Contains(def.Instructions, "Ambient role") {
			t.Errorf("readOnly=%t: got %q", readOnly, def.Instructions)
		}
	}
}
