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

package workspace_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
	"github.com/google/go-cmp/cmp"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/memory"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/workspace"
)

type fileInput struct {
	Path string `json:"path"`
}

func settingsDir(t *testing.T, settings string) string {
	t.Helper()
	dir := t.TempDir()
	for name, body := range map[string]string{"instructions.md": "Review Go.", "agent.yaml": settings} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func TestLoadRejectsInvalidSettings(t *testing.T) {
	for body, want := range map[string]string{
		"cwd: /":                        "cwd",
		"tools: [":                      "yaml:",
		"tools: null":                   "tools",
		"tools: read":                   "tools",
		"tools: [read, read]":           "tools",
		"tools: []\ntools: [write]":     "tools",
		"tools: []\n---\nmodel: other":  "single",
		"model: true":                   "model",
		"model: ' '":                    "model",
		"maxTurns: 0":                   "maxTurns",
		"maxTurns: -1":                  "maxTurns",
		"maxTurns: 1.5":                 "maxTurns",
		"heartbeat: false":              "heartbeat",
		"heartbeat: {enabled: 'false'}": "heartbeat.enabled",
		"heartbeat: {enabled: null}":    "heartbeat.enabled",
		"heartbeat: {enabled: true, enabled: false}":   "heartbeat.enabled",
		"heartbeat: {tools: [read]}":                   "heartbeat.tools",
		"heartbeat: {interval: 0s}":                    "heartbeat.interval",
		"heartbeat: {interval: -1m}":                   "heartbeat.interval",
		"heartbeat: {interval: 30}":                    "heartbeat.interval",
		"heartbeat: {enabled: false, interval: often}": "heartbeat.interval",
		"heartbeat: {interval: 1m, interval: 2m}":      "heartbeat.interval",
	} {
		t.Run(body, func(t *testing.T) {
			_, err := workspace.Load(t.Context(), settingsDir(t, body))
			if err == nil || !strings.Contains(err.Error(), "agent.yaml") || !strings.Contains(err.Error(), want) {
				t.Fatalf("want agent.yaml error naming %q, got %v", want, err)
			}
		})
	}
}

func TestHeartbeatConfig(t *testing.T) {
	host := flows.HeartbeatConfig{
		Interval:    time.Hour,
		AgentConfig: &flows.AgentLoopConfig{Model: "test/review", MaxTurns: 5},
	}
	for body, want := range map[string]time.Duration{
		"tools: [read]":                             time.Hour,
		"heartbeat: {enabled: true}":                time.Hour,
		"heartbeat: {interval: 1m30s}":              90 * time.Second,
		"heartbeat: {enabled: false, interval: 1m}": 0,
	} {
		t.Run(body, func(t *testing.T) {
			def, err := workspace.Load(t.Context(), settingsDir(t, body))
			if err != nil {
				t.Fatal(err)
			}
			cfg, err := def.HeartbeatConfig(host)
			if err != nil {
				t.Fatal(err)
			}
			agent := cfg.AgentConfig
			if cfg.Interval != want || agent.Model != "test/review" || agent.MaxTurns != 5 ||
				agent.Tools == nil || len(agent.Tools) != 0 || host.AgentConfig.Tools != nil {
				t.Fatalf("unexpected heartbeat: interval %v, agent %+v", cfg.Interval, agent)
			}
		})
	}
}

func TestHeartbeatHostDisabled(t *testing.T) {
	dir := settingsDir(t, "heartbeat: {interval: 1m}")
	path := filepath.Join(dir, "heartbeat.md")
	if err := os.WriteFile(path, []byte("Review tasks."), 0600); err != nil {
		t.Fatal(err)
	}
	def, err := workspace.Load(t.Context(), dir)
	if err != nil {
		t.Fatal(err)
	}
	if cfg, err := def.HeartbeatConfig(flows.HeartbeatConfig{}); err != nil || cfg.Interval != 0 {
		t.Fatalf("want disabled, got %v, %v", cfg.Interval, err)
	}
	def.Settings.Heartbeat.Enabled = new(true)
	if _, err := def.HeartbeatConfig(flows.HeartbeatConfig{}); err == nil {
		t.Fatal("accepted forbidden heartbeat")
	}
}

func TestUnreadableHeartbeat(t *testing.T) {
	dir := settingsDir(t, "heartbeat: {enabled: false}")
	if err := os.Mkdir(filepath.Join(dir, "heartbeat.md"), 0700); err != nil {
		t.Fatal(err)
	}
	if _, err := workspace.Load(t.Context(), dir); err == nil || !strings.Contains(err.Error(), "heartbeat.md") {
		t.Fatalf("want heartbeat.md error, got %v", err)
	}
}

func TestChatConfigRejectsForbiddenOrUnavailableSettings(t *testing.T) {
	g := genkit.Init(t.Context())
	genkit.DefineModel(g, "test/default", &ai.ModelOptions{},
		func(context.Context, *ai.ModelRequest, ai.ModelStreamCallback) (*ai.ModelResponse, error) {
			t.Fatal("model called during setup")
			return nil, nil
		})
	genkit.DefineTool(g, "write", "Write", func(*ai.ToolContext, fileInput) (string, error) {
		t.Fatal("forbidden tool called")
		return "", nil
	})
	defaults := flows.AgentLoopConfig{Model: "test/default", Tools: []string{"read"}}
	for body, want := range map[string]string{
		"model: test/unknown": "test/unknown",
		"model: test/missing": "test/missing",
		"tools: [write]":      "write",
		"tools: [read]":       "read",
	} {
		t.Run(body, func(t *testing.T) {
			def, err := workspace.Load(t.Context(), settingsDir(t, body))
			if err != nil {
				t.Fatal(err)
			}
			_, err = def.ChatConfig(g, defaults, "test/missing")
			if err == nil || !strings.Contains(err.Error(), "agent.yaml") || !strings.Contains(err.Error(), want) {
				t.Fatalf("want agent.yaml error naming %q, got %v", want, err)
			}
		})
	}
}

func TestChatSettings(t *testing.T) {
	for _, tc := range []struct {
		name, settings, model string
		tools                 []string
		call                  string
	}{
		{"inherit", "{}", "test/default", []string{"find", "read"}, ""},
		{"disable", "tools: []", "test/default", nil, ""},
		{"subset", "model: test/other\ntools: [read]\nmaxTurns: 1", "test/other", []string{"read"}, "read"},
		{"unadvertised", "tools: [read]", "test/default", []string{"read"}, "find"},
		{"denied all", "tools: []", "test/default", nil, "find"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			g := genkit.Init(ctx)
			defaults := flows.AgentLoopConfig{Model: "test/default", MaxTurns: 4, Tools: []string{"find", "read"}}
			var calls int
			for _, name := range defaults.Tools {
				genkit.DefineTool(g, name, name, func(*ai.ToolContext, fileInput) (string, error) {
					if !slices.Contains(tc.tools, name) {
						t.Errorf("executed excluded tool %s", name)
					}
					calls++
					return "ok", nil
				})
			}
			var requests int
			for _, model := range []string{"test/default", "test/other"} {
				genkit.DefineModel(g, model, &ai.ModelOptions{
					Supports: &ai.ModelSupports{SystemRole: true, Tools: true, Multiturn: true},
				}, func(_ context.Context, req *ai.ModelRequest, _ ai.ModelStreamCallback) (*ai.ModelResponse, error) {
					requests++
					var names []string
					for _, tool := range req.Tools {
						names = append(names, tool.Name)
					}
					slices.Sort(names)
					if model != tc.model {
						t.Errorf("model = %s, want %s", model, tc.model)
					}
					if diff := cmp.Diff(tc.tools, names); diff != "" {
						t.Errorf("model tools (-want +got):\n%s", diff)
					}
					prompt, _, _ := strings.Cut(req.Messages[0].Text(), "\nCurrent date:")
					for _, name := range defaults.Tools {
						if strings.Contains(prompt, name) != slices.Contains(tc.tools, name) {
							t.Errorf("wrong guidance for %s: %s", name, prompt)
						}
					}
					if tc.call != "" {
						part := ai.NewToolRequestPart(&ai.ToolRequest{Name: tc.call, Input: fileInput{Path: "file"}, Ref: fmt.Sprint(requests)})
						return &ai.ModelResponse{Message: &ai.Message{Role: ai.RoleModel, Content: []*ai.Part{part}}}, nil
					}
					return &ai.ModelResponse{Message: ai.NewModelTextMessage("Ready."), FinishReason: ai.FinishReasonStop}, nil
				})
			}
			def, err := workspace.Load(ctx, settingsDir(t, tc.settings))
			if err != nil {
				t.Fatal(err)
			}
			cfg, err := def.ChatConfig(g, defaults, "test/other")
			if err != nil {
				t.Fatal(err)
			}
			store := memory.NewSession(memory.WithTenantID("local"),
				memory.WithCustomSessionOperator(memory.NewFileSessionOperator(t.TempDir(), "local")))
			flow := flows.NewHandleMessageFlow(g, store, flows.WithCustomAgentConfig(cfg),
				flows.WithHandleMessageGenerateOptions(ai.WithTools(genkit.LookupTool(g, "find"))))
			_, err = flow.Run(ctx, &flows.HandleMessageInput{
				SessionID: "test", TenantID: "local", Origin: memory.UIMessage, Content: *ai.NewUserTextMessage("Hello"),
			})
			switch tc.call {
			case "read":
				if calls != 1 || err == nil || !strings.Contains(err.Error(), "exceeded maximum tool call iterations (1)") {
					t.Fatalf("want one permitted call and turn limit, got %d calls, %v", calls, err)
				}
			case "find":
				if err != nil || requests != 1 || calls != 0 {
					t.Fatalf("want blocked tool request, got %d requests and %d calls", requests, calls)
				}
			default:
				if requests != 1 || err != nil || cfg.MaxTurns != defaults.MaxTurns {
					t.Fatalf("got %d requests, maxTurns %d, error %v", requests, cfg.MaxTurns, err)
				}
			}
		})
	}
}
