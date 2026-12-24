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
	"strconv"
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

func TestConfinedBashSkipsTranscriptWhenCanceled(t *testing.T) {
	dir := t.TempDir()
	workspace := openTestWorkspace(t, dir)
	operator, err := workspace.NewConfinedBashOperator()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	full := strings.Repeat("line\n", DefaultMaxLines+1)
	out := processBashOutput(ctx, full, 0, operator.(*confinedBashOperator).retainBashTranscript)
	if out.FullOutputPath != "" || out.OutputIncomplete || !strings.Contains(out.Content, "Showing lines") {
		t.Errorf("Bash result = %+v, want a truncated preview of completed output without a transcript", out)
	}
	if entries, err := os.ReadDir(dir); err != nil || len(entries) != 0 {
		t.Fatalf("workspace entries = %v, %v; want no transcript", entries, err)
	}
}

func TestConfinedBashCaptureLimitAppliesToEmittedOutput(t *testing.T) {
	dir := t.TempDir()
	bash, err := NewWorkspaceBashTool(genkit.Init(t.Context()), openTestWorkspace(t, dir))
	if err != nil {
		t.Fatal(err)
	}
	const size = confinedBashOutputLimit + 1
	writeTestFile(t, filepath.Join(dir, "text.txt"), strings.Repeat("x", size))
	for _, command := range []string{
		"cat text.txt | wc -c",
		`text=$(cat text.txt) && printf '%s\n' "${#text}"`,
	} {
		out := runBashTool(t, bash, command)
		if out.ExitCode != 0 || out.OutputIncomplete || strings.TrimSpace(out.Content) != strconv.Itoa(size) {
			t.Errorf("%s = %+v; want successful output %d", command, out, size)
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

func TestConfinedBashStopsAtSingleStreamOutputLimit(t *testing.T) {
	for _, tc := range []struct {
		name     string
		command  string
		overflow string
	}{
		{"stdout", `cat fill.txt`, `cat fill.txt`},
		{"stderr", `cat fill.txt >&2`, `cat fill.txt >&2`},
		{"subshell stdout", `(cat fill.txt)`, `(cat fill.txt; touch nested.txt)`},
		{"function stderr", `emit() { cat fill.txt >&2; }; emit`, `emit() { cat fill.txt >&2; touch nested.txt; }; emit`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hostDir := t.TempDir()
			bash, err := NewWorkspaceBashTool(genkit.Init(t.Context()), openTestWorkspace(t, hostDir))
			if err != nil {
				t.Fatal(err)
			}
			const marker = "last complete line\n"
			atLimit := strings.Repeat("x", confinedBashOutputLimit-len(marker)-1) + "\n" + marker
			writeTestFile(t, filepath.Join(hostDir, "fill.txt"), atLimit+"!")

			out := runBashTool(t, bash, tc.overflow+`; touch later.txt`)
			if !out.OutputIncomplete || out.StopReason != "output_limit" || out.ExitCode != 125 ||
				out.FullOutputPath != "" || !strings.Contains(out.Content, marker) ||
				len(out.Content) > DefaultMaxBytes+256 {
				t.Errorf("Bash overflow: exit=%d, incomplete=%t, reason=%q, path=%q, preview tail=%q",
					out.ExitCode, out.OutputIncomplete, out.StopReason, out.FullOutputPath,
					out.Content[max(0, len(out.Content)-160):])
			}
			if entries, err := os.ReadDir(hostDir); err != nil || len(entries) != 1 || entries[0].Name() != "fill.txt" {
				t.Errorf("workspace entries = %v, %v; want only fill.txt", entries, err)
			}

			writeTestFile(t, filepath.Join(hostDir, "fill.txt"), atLimit)
			out = runBashTool(t, bash, tc.command)
			if out.ExitCode != 0 || out.OutputIncomplete || out.StopReason != "" || out.FullOutputPath == "" {
				t.Fatalf("Bash at byte limit: exit=%d, incomplete=%t, reason=%q, path=%q",
					out.ExitCode, out.OutputIncomplete, out.StopReason, out.FullOutputPath)
			}
			got, err := os.ReadFile(filepath.Join(hostDir, path.Base(out.FullOutputPath)))
			if err != nil || string(got) != atLimit {
				t.Errorf("transcript at byte limit: got %d bytes, %v; want the %d-byte fixture", len(got), err, len(atLimit))
			}
		})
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

func TestConfinedBashSharesStepLimitAcrossScriptScopes(t *testing.T) {
	const loop = `for i in {1..1500}; do :; done`
	const body = `printf 'nested started\n'; ` + loop + `; touch nested.txt`
	for _, tc := range []struct {
		name    string
		command string
	}{
		{"subshell", `(` + body + `)`},
		{"function", `work() { ` + body + `; }; work`},
		{"eval", `eval "` + body + `"`},
		{"source", `source ./work.sh`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hostDir := t.TempDir()
			bash, err := NewWorkspaceBashTool(genkit.Init(t.Context()), openTestWorkspace(t, hostDir))
			if err != nil {
				t.Fatal(err)
			}
			writeTestFile(t, filepath.Join(hostDir, "work.sh"), body+"\n")

			// Each loop fits on its own; both together exceed the shared budget.
			out := runBashTool(t, bash, loop+"; "+tc.command+"; touch later.txt")
			if !out.OutputIncomplete || out.StopReason != "step_limit" || out.ExitCode != 126 ||
				out.FullOutputPath != "" || !strings.HasPrefix(out.Content, "nested started\n") {
				t.Errorf("Bash shared step limit = %+v", out)
			}
			if entries, err := os.ReadDir(hostDir); err != nil || len(entries) != 1 || entries[0].Name() != "work.sh" {
				t.Errorf("workspace entries = %v, %v; want only work.sh", entries, err)
			}
			out = runBashTool(t, bash, `printf 'fresh call\n'`)
			if out.OutputIncomplete || out.ExitCode != 0 || out.Content != "fresh call\n" {
				t.Errorf("Bash after step limit = %+v; want a fresh budget", out)
			}
		})
	}
}

func TestConfinedBashRejectsSelect(t *testing.T) {
	// Supply valid input so a missing check fails the test without entering an
	// input retry loop at EOF.
	const selectScript = `select item in red blue; do touch selected.txt; break; done <<< 1`
	for _, tc := range []struct {
		name    string
		command string
	}{
		{"direct", selectScript},
		{"subshell", `(` + selectScript + `)`},
		{"function", `choose() { ` + selectScript + `; }; choose`},
		{"eval", `eval "` + selectScript + `"`},
		{"source", `source ./choice.sh`},
		{"substitution", `choice=$(` + selectScript + `)`},
		{"trap", `trap '` + selectScript + `' EXIT; exit`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			hostDir := t.TempDir()
			bash, err := NewWorkspaceBashTool(genkit.Init(t.Context()), openTestWorkspace(t, hostDir))
			if err != nil {
				t.Fatal(err)
			}
			writeTestFile(t, filepath.Join(hostDir, "choice.sh"), selectScript+"\n")

			out := runBashTool(t, bash, tc.command+`; touch later.txt`)
			if !out.OutputIncomplete || out.StopReason != "unsupported_syntax" || out.ExitCode != 126 ||
				out.FullOutputPath != "" || strings.Contains(out.Content, "1) red") || strings.Contains(out.Content, "#? ") {
				t.Errorf("confined Bash select = %+v; want refusal before the menu or prompt", out)
			}
			if entries, err := os.ReadDir(hostDir); err != nil || len(entries) != 1 || entries[0].Name() != "choice.sh" {
				t.Errorf("workspace entries = %v, %v; want only choice.sh", entries, err)
			}
		})
	}
}

func TestConfinedBashDoesNotLaunchSeparateInterpreter(t *testing.T) {
	hostDir := t.TempDir()
	bash, err := NewWorkspaceBashTool(genkit.Init(t.Context()), openTestWorkspace(t, hostDir))
	if err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string]string{
		"with-shebang.sh": "#!/bin/bash\nprintf 'child ran\\n'\n",
		"plain.sh":        "printf 'child ran\\n'\n",
	} {
		if err := os.WriteFile(filepath.Join(hostDir, name), []byte(body), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	for _, script := range []string{
		`bash -c 'printf "child ran\n"'`,
		`bash -s < plain.sh`,
		`/bin/bash plain.sh`,
		`./with-shebang.sh`,
		`./plain.sh`,
	} {
		out := runBashTool(t, bash, script)
		if out.ExitCode == 0 || out.OutputIncomplete || strings.Contains(out.Content, "child ran") {
			t.Errorf("Bash %q = %+v; want command failure without launching a script", script, out)
		}
	}
	out := runBashTool(t, bash, `source ./plain.sh`)
	if out.ExitCode != 0 || out.Content != "child ran\n" {
		t.Errorf("Bash source = %+v; want the script to run in the current shell", out)
	}
}

func TestConfinedBashOmitsBufferedCommandWrappers(t *testing.T) {
	bash, err := NewWorkspaceBashTool(genkit.Init(t.Context()), openTestWorkspace(t, t.TempDir()))
	if err != nil {
		t.Fatal(err)
	}
	for _, script := range []string{`env`, `find .`} {
		if out := runBashTool(t, bash, script); out.ExitCode != 127 || out.OutputIncomplete {
			t.Errorf("Bash %q = %+v; want command not found", script, out)
		}
	}
	if out := runBashTool(t, bash, `PROJECT=example printenv PROJECT`); out.ExitCode != 0 || out.Content != "example\n" {
		t.Errorf("Bash printenv = %+v; want the requested environment value", out)
	}
}

func TestConfinedBashRunsSubshellInReadOnlyMount(t *testing.T) {
	reference := t.TempDir()
	if err := os.Mkdir(filepath.Join(reference, "notes"), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(reference, "notes", "sample.txt"), []byte("sample\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	workspace := openTestWorkspace(t, t.TempDir(),
		WithMount(WorkspaceMount{HostDir: reference, GuestPath: "/reference"}))
	bash, err := NewWorkspaceBashTool(genkit.Init(t.Context()), workspace)
	if err != nil {
		t.Fatal(err)
	}

	out := runBashTool(t, bash, `(cd /reference/notes && [[ -r sample.txt ]] && cat sample.txt) && pwd`)
	if out.ExitCode != 0 || out.Content != "sample\n/workspace\n" {
		t.Errorf("Bash in read-only mount = %+v; want sample.txt contents and the parent working directory", out)
	}
	out = runBashTool(t, bash, `(cd /reference/notes && mkdir -p missing)`)
	if out.ExitCode == 0 {
		t.Errorf("Bash in read-only mount = %+v; want mkdir to fail", out)
	}
	if _, err := os.Stat(filepath.Join(reference, "notes", "missing")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("stat in read-only mount = %v; want no new directory", err)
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
