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
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/memory"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/workspace"
)

func writeSkill(t *testing.T, root, name, description, body string) {
	t.Helper()
	dir := filepath.Join(root, "skills", name)
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	data := "---\nname: " + name + "\ndescription: " + description + "\n---\n" + body
	if err := os.WriteFile(filepath.Join(dir, "SKILL.md"), []byte(data), 0600); err != nil {
		t.Fatal(err)
	}
}

func TestPackagedSkills(t *testing.T) {
	t.Chdir(t.TempDir())
	writeSkill(t, ".", "ambient", "Outside", "Wrong procedure")
	for _, tc := range []struct {
		name, settings, request string
	}{
		{"allowed", "tools: [resolve-skill]", "review"},
		{"denied", "{}", "hidden"},
		{"missing", "{}", ""},
		{"disabled", "tools: []", ""},
		{"unavailable", "tools: [resolve-skill]", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			dir := settingsDir(t, tc.settings)
			if tc.name != "missing" {
				writeSkill(t, dir, "hidden", "Private", "Secret procedure")
				writeSkill(t, dir, "invalid", "", "Missing description")
				if tc.name != "unavailable" {
					writeSkill(t, dir, "review", "Check claims", "Old procedure")
				}
			}
			def, err := workspace.Load(dir)
			if err != nil {
				t.Fatal(err)
			}
			g := genkit.Init(ctx)
			defaults := flows.AgentLoopConfig{Model: "test/reviewer", MaxTurns: 3}
			tool, err := def.DefineSkillTool(g, "review", "invalid", "ambient")
			if err != nil {
				t.Fatal(err)
			}
			if tool != nil {
				defaults.Tools = []string{tool.Name()}
			}
			if tc.request == "" && genkit.LookupTool(g, "resolve-skill") != nil {
				t.Fatal("unexpected resolver registration")
			}
			const body = "Check the policy.\n---\nReport missing dates."
			calls := 0
			genkit.DefineModel(g, defaults.Model, &ai.ModelOptions{
				Supports: &ai.ModelSupports{SystemRole: true, Multiturn: true, Tools: true},
			}, func(_ context.Context, req *ai.ModelRequest, _ ai.ModelStreamCallback) (*ai.ModelResponse, error) {
				calls++
				if tc.request == "" {
					if len(req.Tools) != 0 || strings.Contains(req.Messages[0].Text(), "resolve-skill") {
						t.Fatal("unexpected resolver in request")
					}
				} else if calls == 1 {
					if len(req.Tools) != 1 || req.Tools[0].Name != "resolve-skill" ||
						!strings.HasSuffix(req.Tools[0].Description, "Available skills:\n- review: Check claims\n") {
						t.Fatalf("unexpected skills: %+v", req.Tools)
					}
					if strings.Contains(req.Messages[0].Text(), "Old procedure") {
						t.Fatal("skill body in prompt")
					}
					writeSkill(t, dir, "review", "Check claims", body)
					part := ai.NewToolRequestPart(&ai.ToolRequest{Name: "resolve-skill", Input: tc.request, Ref: "1"})
					return &ai.ModelResponse{Message: &ai.Message{Role: ai.RoleModel, Content: []*ai.Part{part}}}, nil
				} else {
					response := req.Messages[len(req.Messages)-1].Content[0].ToolResponse
					if response == nil {
						t.Fatal("missing skill response")
					}
					data, err := json.Marshal(response.Output)
					var result struct {
						Body string `json:"body"`
					}
					if err != nil || json.Unmarshal(data, &result) != nil || result.Body != body {
						t.Fatalf("unexpected skill output: %s, %v", data, err)
					}
				}
				return &ai.ModelResponse{Message: ai.NewModelTextMessage("Done"), FinishReason: ai.FinishReasonStop}, nil
			})
			cfg, err := def.ChatConfig(g, defaults)
			if tc.name == "unavailable" {
				if err == nil || !strings.Contains(err.Error(), `tools[0] "resolve-skill" is unavailable or forbidden`) || calls != 0 {
					t.Fatalf("want startup rejection, got %v, calls %d", err, calls)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			store := memory.NewSession(memory.WithTenantID("local"),
				memory.WithCustomSessionOperator(memory.NewFileSessionOperator(t.TempDir(), "local")))
			flow := flows.NewHandleMessageFlow(g, store, flows.WithCustomAgentConfig(cfg))
			_, err = flow.Run(ctx, &flows.HandleMessageInput{
				SessionID: "test", TenantID: "local", Origin: memory.UIMessage, Content: *ai.NewUserTextMessage("Review"),
			})
			if tc.name == "denied" {
				if err == nil || !strings.Contains(err.Error(), "no skill found") || calls != 1 {
					t.Fatalf("want denied lookup, got %v, calls %d", err, calls)
				}
			} else if err != nil || calls == 0 || (tc.request != "" && calls != 2) {
				t.Fatalf("chat: %v, calls %d", err, calls)
			}
		})
	}
}
