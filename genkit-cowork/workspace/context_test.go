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
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/workspace"
)

func TestContextByteLimit(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "context"), 0700); err != nil {
		t.Fatal(err)
	}
	for name, text := range map[string]string{"instructions.md": "Review claims.", "context/a.md": "é", "context/b.md": "abc"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0600); err != nil {
			t.Fatal(err)
		}
	}
	def, err := workspace.Load(t.Context(), dir, workspace.WithContextByteLimit(5))
	if err != nil {
		t.Fatal(err)
	}
	if len(def.ContextFiles) != 2 || def.ContextFiles[1].Content != "abc" {
		t.Fatalf("exact fit: got %+v", def.ContextFiles)
	}
	for limit, want := range map[int64]string{-1: "nonnegative", 0: "a.md", 4: "b.md"} {
		if _, err := workspace.Load(t.Context(), dir, workspace.WithContextByteLimit(limit)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("limit %d: got %v, want error containing %q", limit, err, want)
		}
	}
}

func TestUnreadableContext(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "instructions.md"), []byte("Review claims."), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(dir, "context"), 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "context", "missing.md")
	if err := os.Symlink("absent", path); err != nil {
		t.Skip(err)
	}
	if _, err := workspace.Load(t.Context(), dir); err == nil || !strings.Contains(err.Error(), path) {
		t.Fatalf("want error naming %s, got %v", path, err)
	}
}
