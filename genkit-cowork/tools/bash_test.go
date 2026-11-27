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
	"strings"
	"testing"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
)

func TestProcessBashOutput_NoOutput(t *testing.T) {
	out := processBashOutput("", 0, true)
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
	out := processBashOutput(long, 0, true)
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
		WithCustomBashOperator(echoBashOperator{}),
		WithBeforeSpawnHook(func(in BashSpawnContext) BashSpawnContext {
			if !strings.Contains(strings.Join(in.Env, "\n"), "COWORK_TEST_HOST_ENV=host") {
				t.Error("host Bash hook did not receive the host environment")
			}
			in.Cmd = "changed"
			return in
		}),
	)
	out := runBashTool(t, tool, "echo test")
	if out.ExitCode != 0 || strings.TrimSpace(out.Content) != "changed" {
		t.Fatalf("host Bash hook output = %+v, want changed", out)
	}
}

type echoBashOperator struct{}

func (echoBashOperator) Exec(_ context.Context, cmd, _ string, _ *int, _ ...ExecOption) (string, int, error) {
	return cmd, 0, nil
}

func runBashTool(t *testing.T, tool ai.Tool, command string) BashToolOutput {
	t.Helper()
	result, err := tool.RunRaw(t.Context(), BashToolInput{Command: command})
	if err != nil {
		t.Fatalf("run Bash %q: %v", command, err)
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
