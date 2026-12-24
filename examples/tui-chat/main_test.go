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
	def, err := chatDefinition(dir, true)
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
		if _, err := chatDefinition(dir, false); err == nil || !strings.Contains(err.Error(), path) {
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
		def, err := chatDefinition("", readOnly)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(def.Instructions, want) || strings.Contains(def.Instructions, "Ambient role") {
			t.Errorf("readOnly=%t: got %q", readOnly, def.Instructions)
		}
	}
}
