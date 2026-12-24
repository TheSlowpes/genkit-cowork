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

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/memory"
)

func TestChatContext(t *testing.T) {
	ctx := t.Context()
	dir := t.TempDir()
	t.Chdir(t.TempDir())
	write := func(name, text string) {
		t.Helper()
		path := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0600); err != nil {
			t.Fatal(err)
		}
	}
	const role = "Review claims."
	write("instructions.md", role)
	write("agent.yaml", "tools: []")
	write("context/20-privacy.md", "Remove names.")
	write("context/10-policy.md", "Check policy numbers.")
	write("context/notes.txt", "Ignore this.")
	write("context/nested.md/more.md", "Ignore this.")
	def, err := chatDefinition(t.Context(), dir, true)
	if err != nil {
		t.Fatal(err)
	}
	g := genkit.Init(ctx)
	genkit.DefineModel(g, "test/claims", &ai.ModelOptions{
		Supports: &ai.ModelSupports{Multiturn: true, SystemRole: true},
	}, func(_ context.Context, req *ai.ModelRequest, _ ai.ModelStreamCallback) (*ai.ModelResponse, error) {
		if len(req.Messages) == 0 || req.Messages[0].Role != ai.RoleSystem {
			t.Fatal("missing system prompt")
		}
		text := req.Messages[0].Text()
		if len(req.Tools) != 0 || !strings.Contains(text, "No tools are available.") {
			t.Errorf("expected chat without tools, got %v and %q", req.Tools, text)
		}
		const first = "## 10-policy.md\n\nCheck policy numbers."
		const second = "## 20-privacy.md\n\nRemove names."
		if !strings.HasPrefix(text, role) || strings.Count(text, first) != 1 || strings.Count(text, second) != 1 ||
			strings.Index(text, first) > strings.Index(text, second) || strings.Contains(text, "Ignore this.") {
			t.Errorf("unexpected system prompt: %q", text)
		}
		return &ai.ModelResponse{Message: ai.NewModelTextMessage("Ready."), FinishReason: ai.FinishReasonStop}, nil
	})
	store := memory.NewSession(
		memory.WithTenantID(tenantID),
		memory.WithCustomSessionOperator(memory.NewFileSessionOperator(t.TempDir(), tenantID)),
	)
	cfg, err := def.ChatConfig(g, flows.AgentLoopConfig{Model: "test/claims", Tools: []string{"read"}})
	if err != nil {
		t.Fatal(err)
	}
	flow := flows.NewHandleMessageFlow(g, store, flows.WithCustomAgentConfig(cfg))
	for range 2 {
		_, err := flow.Run(ctx, &flows.HandleMessageInput{
			SessionID: sessionID,
			TenantID:  tenantID,
			Origin:    memory.UIMessage,
			Content:   *ai.NewUserTextMessage("Hello"),
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	data, err := store.Get(ctx, sessionID)
	if err != nil {
		t.Fatal(err)
	}
	messages := data.State.Messages
	if len(messages) != 4 {
		t.Fatalf("got %d messages, want 4", len(messages))
	}
	for i, want := range []string{"Hello", "Ready.", "Hello", "Ready."} {
		if got := messages[i].Content.Text(); got != want {
			t.Errorf("message %d = %q, want %q", i, got, want)
		}
	}
	write("context/large.md", strings.Repeat("x", 64<<10))
	if _, err := chatDefinition(t.Context(), dir, true); err == nil || !strings.Contains(err.Error(), "large.md") {
		t.Fatalf("want startup error naming large.md, got %v", err)
	}
}
