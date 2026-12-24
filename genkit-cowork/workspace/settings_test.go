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

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/memory"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/workspace"
)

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
		"cwd: /":                       "cwd",
		"tools: [":                     "yaml:",
		"tools: null":                  "tools",
		"tools: read":                  "tools",
		"tools: [read, read]":          "tools",
		"tools: []\ntools: [write]":    "tools",
		"tools: []\n---\nmodel: other": "single",
		"model: true":                  "model",
		"model: ' '":                   "model",
		"maxTurns: 0":                  "maxTurns",
		"maxTurns: -1":                 "maxTurns",
		"maxTurns: 1.5":                "maxTurns",
	} {
		t.Run(body, func(t *testing.T) {
			_, err := workspace.Load(settingsDir(t, body))
			if err == nil || !strings.Contains(err.Error(), "agent.yaml") || !strings.Contains(err.Error(), want) {
				t.Fatalf("want agent.yaml error naming %q, got %v", want, err)
			}
		})
	}
}

func TestChatConfigRejectsForbiddenOrUnavailableSettings(t *testing.T) {
	g := genkit.Init(t.Context())
	genkit.DefineModel(g, "test/default", &ai.ModelOptions{},
		func(context.Context, *ai.ModelRequest, ai.ModelStreamCallback) (*ai.ModelResponse, error) {
			t.Fatal("model called during setup")
			return nil, nil
		})
	genkit.DefineTool(g, "write", "Write", func(*ai.ToolContext, string) (string, error) {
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
			def, err := workspace.Load(settingsDir(t, body))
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
				genkit.DefineTool(g, name, name, func(*ai.ToolContext, string) (string, error) {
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
					if model != tc.model || !slices.Equal(names, tc.tools) {
						t.Errorf("got %s %v, want %s %v", model, names, tc.model, tc.tools)
					}
					prompt, _, _ := strings.Cut(req.Messages[0].Text(), "\nCurrent date:")
					for _, name := range defaults.Tools {
						if strings.Contains(prompt, name) != slices.Contains(tc.tools, name) {
							t.Errorf("wrong guidance for %s: %s", name, prompt)
						}
					}
					if tc.call != "" {
						part := ai.NewToolRequestPart(&ai.ToolRequest{Name: tc.call, Input: "file", Ref: fmt.Sprint(requests)})
						return &ai.ModelResponse{Message: &ai.Message{Role: ai.RoleModel, Content: []*ai.Part{part}}}, nil
					}
					return &ai.ModelResponse{Message: ai.NewModelTextMessage("Ready."), FinishReason: ai.FinishReasonStop}, nil
				})
			}
			def, err := workspace.Load(settingsDir(t, tc.settings))
			if err != nil {
				t.Fatal(err)
			}
			cfg, err := def.ChatConfig(g, defaults, "test/other")
			if err != nil {
				t.Fatal(err)
			}
			store := memory.NewSession(memory.WithTenantID("local"),
				memory.WithCustomSessionOperator(memory.NewFileSessionOperator(t.TempDir(), "local")))
			flow := flows.NewHandleMessageFlow(g, store, flows.WithCustomAgentConfig(cfg))
			_, err = flow.Run(ctx, &flows.HandleMessageInput{
				SessionID: "test", TenantID: "local", Origin: memory.UIMessage, Content: *ai.NewUserTextMessage("Hello"),
			})
			switch tc.call {
			case "read":
				if calls != 1 || err == nil || !strings.Contains(err.Error(), "exceeded maximum tool call iterations (1)") {
					t.Fatalf("want one permitted call and turn limit, got %d calls, %v", calls, err)
				}
			case "find":
				if requests == 0 || calls != 0 {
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
