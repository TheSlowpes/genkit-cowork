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

//go:build linux || darwin || windows

package tools

import (
	"context"
	"errors"
	"os"
	"path"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ewhauser/gbash"
	"github.com/ewhauser/gbash/commands"
	"github.com/firebase/genkit/go/genkit"
)

func TestConfinedBashRetainsCompleteTranscript(t *testing.T) {
	hostDir := t.TempDir()
	referenceDir := t.TempDir()
	writeTestFile(t, filepath.Join(referenceDir, "first.txt"), "first\n")
	workspace, err := NewWorkspace(hostDir, WithGuestPath("/project"),
		WithMount(WorkspaceMount{HostDir: referenceDir, GuestPath: "/reference"}),
	)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = workspace.Close() })
	g := genkit.Init(t.Context())
	toolset, err := FilesystemTools(g, workspace)
	if err != nil {
		t.Fatal(err)
	}
	bash, read := toolset[0], toolset[2]

	out := runBashTool(t, bash, `set -e; cd /reference; cat first.txt; printf '%s\n' {1..2200}; printf 'last\n' >&2; exit 7`)
	if out.ExitCode != 7 || out.OutputIncomplete || out.StopReason != "" ||
		path.Dir(out.FullOutputPath) != "/project" || !strings.Contains(out.Content, "Showing lines") ||
		!strings.Contains(out.Content, "2200\nlast\n") || strings.Contains(out.Content, "first\n") {
		t.Fatalf("Bash transcript: exit=%d, incomplete=%t, reason=%q, path=%q, preview tail=%q",
			out.ExitCode, out.OutputIncomplete, out.StopReason, out.FullOutputPath, out.Content[max(0, len(out.Content)-160):])
	}
	if entries, err := os.ReadDir(referenceDir); err != nil || len(entries) != 1 || entries[0].Name() != "first.txt" {
		t.Fatalf("reference directory = %v, %v; want only first.txt", entries, err)
	}
	for _, sample := range []struct {
		line int
		want string
	}{{1, "1: first"}, {2202, "2202: last"}} {
		got, err := read.RunRaw(t.Context(), ReadToolInput{Path: out.FullOutputPath, Offset: sample.line, Limit: 1})
		text, _ := got.(string)
		line, _, _ := strings.Cut(text, "\n")
		if err != nil || line != sample.want {
			t.Fatalf("read line %d = %v, %v; want %q", sample.line, got, err, sample.want)
		}
	}
}

func TestConfinedBashStopsAtCombinedOutputLimit(t *testing.T) {
	hostDir := t.TempDir()
	workspace, err := NewWorkspace(hostDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = workspace.Close() })
	operator, err := workspace.NewConfinedBashOperator()
	if err != nil {
		t.Fatal(err)
	}
	bash := NewBashTool(genkit.Init(t.Context()), "", WithCustomBashOperator(operator))
	const marker = "stderr marker\n"
	stdout := strings.Repeat("x", confinedBashOutputLimit-len(marker)-1) + "\n"
	if err := os.WriteFile(filepath.Join(hostDir, "fill.txt"), []byte(stdout), 0o600); err != nil {
		t.Fatal(err)
	}
	const atLimit = `cat fill.txt; printf 'stderr marker\n' >&2`

	out := runBashTool(t, bash, atLimit+`; printf 'overflow\n'; touch later.txt`)
	if !out.OutputIncomplete || out.StopReason != "output_limit" || out.ExitCode == 0 ||
		out.FullOutputPath != "" || !strings.Contains(out.Content, marker) || strings.Contains(out.Content, "overflow") ||
		len(out.Content) > DefaultMaxBytes+256 {
		t.Fatalf("Bash overflow: exit=%d, incomplete=%t, reason=%q, path=%q, length=%d, preview tail=%q",
			out.ExitCode, out.OutputIncomplete, out.StopReason, out.FullOutputPath, len(out.Content),
			out.Content[max(0, len(out.Content)-160):])
	}
	entries, err := os.ReadDir(hostDir)
	if err != nil || len(entries) != 1 || entries[0].Name() != "fill.txt" {
		t.Fatalf("workspace entries = %v, %v; want only fill.txt after interrupted execution", entries, err)
	}

	out = runBashTool(t, bash, atLimit)
	if out.ExitCode != 0 || out.OutputIncomplete || out.FullOutputPath == "" {
		t.Fatalf("Bash at byte limit: exit=%d, incomplete=%t, path=%q", out.ExitCode, out.OutputIncomplete, out.FullOutputPath)
	}
	got, err := os.ReadFile(filepath.Join(hostDir, path.Base(out.FullOutputPath)))
	if err != nil || string(got) != stdout+marker {
		t.Fatalf("transcript at byte limit: got %d bytes, %v; want %d bytes in write order", len(got), err, confinedBashOutputLimit)
	}
}

func TestConfinedBashStopsAtStepLimit(t *testing.T) {
	hostDir := t.TempDir()
	workspace, err := NewWorkspace(hostDir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = workspace.Close() })
	operator, err := workspace.NewConfinedBashOperator()
	if err != nil {
		t.Fatal(err)
	}
	bash := NewBashTool(genkit.Init(t.Context()), "", WithCustomBashOperator(operator))

	out := runBashTool(t, bash, `printf 'started\n'; for i in {1..6000}; do :; done; touch later.txt`)
	if !out.OutputIncomplete || out.StopReason != "step_limit" || out.ExitCode == 0 ||
		out.FullOutputPath != "" || !strings.HasPrefix(out.Content, "started\n") {
		t.Fatalf("Bash step limit = %+v", out)
	}
	if _, err := os.Stat(filepath.Join(hostDir, "later.txt")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("stat after step limit = %v, want no file", err)
	}
}

func TestConfinedBashRejectsSelect(t *testing.T) {
	workspace, err := NewWorkspace(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = workspace.Close() })
	operator, err := workspace.NewConfinedBashOperator()
	if err != nil {
		t.Fatal(err)
	}
	bash := NewBashTool(genkit.Init(t.Context()), "", WithCustomBashOperator(operator))

	out := runBashTool(t, bash, `select item in red blue; do printf '%s\n' "$item"; break; done <<< 1`)
	if !out.OutputIncomplete || out.StopReason != "unsupported_syntax" || !strings.HasPrefix(out.Content, "(no output)") {
		t.Fatalf("confined Bash select = %+v, want refusal before execution", out)
	}
}

func TestConfinedBashStopsRunningCommand(t *testing.T) {
	for _, reason := range []string{"canceled", "timeout"} {
		t.Run(reason, func(t *testing.T) {
			workspace, err := NewWorkspace(t.TempDir())
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = workspace.Close() })
			operator, err := workspace.NewConfinedBashOperator()
			if err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			wait := commands.DefineCommand("wait-for-context", func(ctx context.Context, _ *commands.Invocation) error {
				if reason == "canceled" {
					cancel()
				}
				<-ctx.Done()
				return ctx.Err()
			})
			confined := operator.(*confinedBashOperator)
			confined.shellOpts = append(confined.shellOpts, gbash.WithRegistry(commands.NewRegistry(wait)))
			bash := NewBashTool(genkit.Init(t.Context()), "", WithCustomBashOperator(operator))

			seconds := 1
			out := runBashToolInput(t, ctx, bash, BashToolInput{
				Command: `printf 'started\n'; wait-for-context; printf 'unexpected\n'`,
				Timeout: &seconds,
			})
			if !out.OutputIncomplete || out.StopReason != reason || out.ExitCode == 0 ||
				out.FullOutputPath != "" || !strings.HasPrefix(out.Content, "started\n") ||
				strings.Contains(out.Content, "unexpected") {
				t.Fatalf("Bash %s = %+v", reason, out)
			}
			if reason == "timeout" && ctx.Err() != nil {
				t.Fatal("execution reached caller deadline instead of the shorter tool timeout")
			}
		})
	}
}
