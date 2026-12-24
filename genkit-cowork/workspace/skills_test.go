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
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
	"github.com/google/go-cmp/cmp"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/memory"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/plugins/skills"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/utils"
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

type recordingFiles struct {
	utils.LocalFiles
	opened []string
}

func (f *recordingFiles) Open(ctx context.Context, path string) (io.ReadCloser, error) {
	f.opened = append(f.opened, filepath.Base(path))
	return f.LocalFiles.Open(ctx, path)
}

// checkSkillBody decodes the type-erased output returned by Genkit.
func checkSkillBody(t *testing.T, output any, want string) {
	t.Helper()
	data, err := json.Marshal(output)
	if err != nil {
		t.Fatal(err)
	}
	var result skills.SkillToolOutput
	if err := json.Unmarshal(data, &result); err != nil {
		t.Fatal(err)
	}
	if result.Body != want {
		t.Fatalf("unexpected skill body: got %d bytes, want %d", len(result.Body), len(want))
	}
}

func TestSkillReads(t *testing.T) {
	ctx := t.Context()
	dir := settingsDir(t, "{}")
	body := strings.Repeat("x", 70<<10)
	writeSkill(t, dir, "long", "Long line", body)
	files := &recordingFiles{}
	def, err := workspace.Load(ctx, dir, workspace.WithFileOperator(files))
	if err != nil {
		t.Fatal(err)
	}
	tool, err := def.DefineSkillTool(ctx, genkit.Init(ctx))
	if err != nil || tool == nil {
		t.Fatalf("resolver = %v, error = %v", tool, err)
	}
	result, err := tool.RunRawMultipart(ctx, "long")
	if err != nil {
		t.Fatal(err)
	}
	if result == nil {
		t.Fatal("missing resolver output")
	}
	checkSkillBody(t, result.Output, body)
	if diff := cmp.Diff([]string{"instructions.md", "agent.yaml", "SKILL.md", "SKILL.md"}, files.opened); diff != "" {
		t.Errorf("definition and skill reads (-want +got):\n%s", diff)
	}
}

func TestPackagedSkills(t *testing.T) {
	t.Chdir(t.TempDir())
	writeSkill(t, ".", "ambient", "Outside", "Wrong procedure")
	for _, tc := range []struct {
		name, settings, request string
		reviewBody              string
		wantError               string
	}{
		{"allowed", "tools: [resolve-skill]", "review", "Old procedure", ""},
		{"denied", "{}", "hidden", "Old procedure", "no skill found"},
		{"missing", "{}", "", "", ""},
		{"disabled", "tools: []", "", "Old procedure", ""},
		{"unavailable", "tools: [resolve-skill]", "", " \t", `tools[0] "resolve-skill" is unavailable or forbidden`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			dir := settingsDir(t, tc.settings)
			if tc.reviewBody != "" {
				writeSkill(t, dir, "hidden", "Private", "Secret procedure")
				writeSkill(t, dir, "invalid", "", "Missing description")
				writeSkill(t, dir, "review", "Check claims", tc.reviewBody)
			}
			def, err := workspace.Load(ctx, dir)
			if err != nil {
				t.Fatal(err)
			}
			g := genkit.Init(ctx)
			defaults := flows.AgentLoopConfig{Model: "test/reviewer", MaxTurns: 3}
			tool, err := def.DefineSkillTool(ctx, g, "review", "invalid", "ambient")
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
				if len(req.Messages) == 0 || req.Messages[0] == nil {
					t.Fatal("missing prompt")
				}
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
					last := req.Messages[len(req.Messages)-1]
					if last == nil || len(last.Content) == 0 || last.Content[0] == nil {
						t.Fatal("missing skill response part")
					}
					response := last.Content[0].ToolResponse
					if response == nil {
						t.Fatal("missing skill response")
					}
					checkSkillBody(t, response.Output, body)
				}
				return &ai.ModelResponse{Message: ai.NewModelTextMessage("Done"), FinishReason: ai.FinishReasonStop}, nil
			})
			cfg, err := def.ChatConfig(g, defaults)
			if tc.wantError != "" && tc.request == "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) || calls != 0 {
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
			if tc.wantError != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantError) || calls != 1 {
					t.Fatalf("want denied lookup, got %v, calls %d", err, calls)
				}
			} else if err != nil || calls == 0 || (tc.request != "" && calls != 2) {
				t.Fatalf("chat: %v, calls %d", err, calls)
			}
		})
	}
}
