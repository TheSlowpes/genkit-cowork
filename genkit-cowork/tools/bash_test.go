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
	out := processBashOutput(t.Context(), "", 0, nil)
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
	out := processBashOutput(t.Context(), long, 0, saveTempOutput)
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
	t.Setenv("ENV_AGENT_DIR", t.TempDir())
	workspace := t.TempDir()
	tool := NewBashTool(genkit.Init(t.Context()), workspace,
		WithCustomBashOperator(NewHostBashOperator()),
		WithCommandPrefix("echo prefix"),
		WithBeforeSpawnHook(func(in BashSpawnContext) BashSpawnContext {
			if !strings.Contains(strings.Join(in.Env, "\n"), "COWORK_TEST_HOST_ENV=host") {
				t.Error("host Bash hook did not receive the host environment")
			}
			pathFound := false
			for _, entry := range in.Env {
				key, val, _ := strings.Cut(entry, "=")
				if strings.EqualFold(key, "PATH") {
					pathFound = strings.HasPrefix(val, os.Getenv("ENV_AGENT_DIR")+string(os.PathListSeparator)+"bin")
				}
			}
			if !pathFound || in.Cwd != workspace {
				t.Error("host Bash hook did not receive the legacy PATH and host working directory")
			}
			if in.Cmd != "echo prefix\necho test" {
				t.Errorf("host Bash hook command = %q, want prefix before command", in.Cmd)
			}
			in.Env = append(in.Env, "COWORK_TEST_HOOK_ENV=changed")
			in.Cmd = `echo "$COWORK_TEST_HOST_ENV/$COWORK_TEST_HOOK_ENV"`
			if shell, _ := shellCommand(); shell == "cmd" {
				in.Cmd = `echo %COWORK_TEST_HOST_ENV%/%COWORK_TEST_HOOK_ENV%`
			}
			return in
		}),
	)
	out := runBashTool(t, tool, "echo test")
	if out.ExitCode != 0 || strings.TrimSpace(out.Content) != "host/changed" {
		t.Fatalf("host Bash hook output = %+v, want host/changed", out)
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
		if err := os.WriteFile(filepath.Join(workspace, "legacy.cmd"), []byte("@type output.txt\r\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		cmd = `.\legacy.cmd`
	}
	tool := NewBashTool(genkit.Init(t.Context()), workspace, WithCustomBashOperator(NewHostBashOperator()))
	out := runBashTool(t, tool, cmd)
	if out.ExitCode != 0 || out.FullOutputPath == "" || !strings.Contains(out.Content, out.FullOutputPath) {
		t.Fatalf("host output: exit=%d, transcript=%q; want a successful run with transcript", out.ExitCode, out.FullOutputPath)
	}
	t.Cleanup(func() { _ = os.Remove(out.FullOutputPath) })
	if !filepath.IsAbs(out.FullOutputPath) || filepath.Dir(out.FullOutputPath) == workspace {
		t.Fatalf("host transcript path = %q, want an absolute host temp path", out.FullOutputPath)
	}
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
