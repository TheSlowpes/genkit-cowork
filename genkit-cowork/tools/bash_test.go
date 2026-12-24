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

package tools

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
)

func TestProcessBashOutput_NoOutput(t *testing.T) {
	out := processBashOutput("", 0, nil)
	if out.Content != "(no output)" {
		t.Fatalf("processBashOutput().Content = %q, want %q", out.Content, "(no output)")
	}
}

func TestProcessBashOutput_Truncates(t *testing.T) {
	long := ""
	for i := range 2200 {
		if i > 0 {
			long += "\n"
		}
		long += "line"
	}
	out := processBashOutput(long, 0, saveTempOutput)
	if out.FullOutputPath == "" {
		t.Fatal("processBashOutput().FullOutputPath is empty, want temp file path")
	}
	t.Cleanup(func() { _ = os.Remove(out.FullOutputPath) })
	if out.Content == long {
		t.Fatal("processBashOutput().Content was not truncated")
	}
}

func TestBashHostSpawnHook(t *testing.T) {
	t.Setenv("COWORK_TEST_HOST_ENV", "host")
	tool := NewBashTool(genkit.Init(t.Context()), t.TempDir(),
		WithBeforeSpawnHook(func(in BashSpawnContext) BashSpawnContext {
			if !strings.Contains(strings.Join(in.Env, "\n"), "COWORK_TEST_HOST_ENV=host") {
				t.Error("host Bash hook did not receive the host environment")
			}
			in.Cmd = "echo changed"
			return in
		}),
	)
	out := runBashTool(t, tool, "echo test")
	if out.ExitCode != 0 || strings.TrimSpace(out.Content) != "changed" {
		t.Fatalf("host Bash hook output = %+v, want changed", out)
	}
}

func TestBashHostRetainsFullOutput(t *testing.T) {
	workspace := t.TempDir()
	full := strings.Repeat("line\n", DefaultMaxLines+1)
	if err := os.WriteFile(filepath.Join(workspace, "output.txt"), []byte(full), 0o600); err != nil {
		t.Fatal(err)
	}
	cmd := "cat output.txt"
	shell, _ := shellCommand()
	if shell == "cmd" {
		cmd = "type output.txt"
	}
	tool := NewBashTool(genkit.Init(t.Context()), workspace)
	out := runBashTool(t, tool, cmd)
	if out.ExitCode != 0 || out.FullOutputPath == "" || !strings.Contains(out.Content, out.FullOutputPath) {
		t.Fatalf("host output: exit=%d, transcript=%q; want a successful run with transcript", out.ExitCode, out.FullOutputPath)
	}
	t.Cleanup(func() { _ = os.Remove(out.FullOutputPath) })
	data, err := os.ReadFile(out.FullOutputPath)
	if err != nil || string(data) != full {
		t.Fatalf("host transcript: %d bytes, err=%v; want %d bytes and no error", len(data), err, len(full))
	}
}

func runBashTool(t *testing.T, tool ai.Tool, command string) BashToolOutput {
	t.Helper()
	return runBashToolInput(t, t.Context(), tool, BashToolInput{Command: command})
}

func runBashToolInput(t *testing.T, ctx context.Context, tool ai.Tool, input BashToolInput) BashToolOutput {
	t.Helper()
	result, err := tool.RunRaw(ctx, input)
	if err != nil {
		t.Fatalf("run Bash %q: %v", input.Command, err)
	}
	raw, err := json.Marshal(result)
	if err != nil {
		t.Fatal(err)
	}
	var output BashToolOutput
	if err := json.Unmarshal(raw, &output); err != nil {
		t.Fatal(err)
	}
	return output
}
