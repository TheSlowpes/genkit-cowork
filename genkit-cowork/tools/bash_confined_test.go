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
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
	"time"

	gbfs "github.com/ewhauser/gbash/fs"
	"github.com/firebase/genkit/go/genkit"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
)

func TestConfinedBashWorkflows(t *testing.T) {
	const workspaceEnv = "COWORK_TEST_BASH_WORKSPACE"
	if workspace := os.Getenv(workspaceEnv); workspace != "" {
		testConfinedBashWorkflows(t, workspace)
		return
	}
	workspace := filepath.Join(t.TempDir(), "host workspace")
	if err := os.Mkdir(workspace, 0o700); err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS == "windows" {
		// The stand-alone registration owns its directory handle. Let the
		// child process release it before TempDir removes the workspace.
		executable, err := os.Executable()
		if err != nil {
			t.Fatal(err)
		}
		child := exec.CommandContext(t.Context(), executable, "-test.run=^TestConfinedBashWorkflows$")
		child.Env = append(os.Environ(), workspaceEnv+"="+workspace)
		if output, err := child.CombinedOutput(); err != nil {
			t.Fatalf("test default Bash in child process: %v\n%s", err, output)
		}
		return
	}
	testConfinedBashWorkflows(t, workspace)
}

func testConfinedBashWorkflows(t *testing.T, workspace string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(workspace, "input.txt"), []byte("first\nsecond\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("COWORK_TEST_HOST_ENV", "host")
	t.Setenv("GBASH_CONFORMANCE_BASH_VERSION_LINE", "host help override")

	g := genkit.Init(t.Context())
	NewBashTool(g, workspace,
		WithCommandPrefix("#!/bin/bash\nset -e\n"),
		WithBeforeSpawnHook(func(spawn BashSpawnContext) BashSpawnContext {
			if !strings.HasPrefix(spawn.Cmd, "#!/bin/bash\nset -e\n") || spawn.Cwd != workspace || len(spawn.Env) != 0 {
				t.Errorf("default Bash hook did not receive the prefixed command, configured cwd, and empty environment")
			}
			spawn.Env = []string{"PROJECT=example"}
			return spawn
		}),
	)
	tool := genkit.LookupTool(g, "bash")
	if tool == nil {
		t.Fatal("NewBashTool did not register the bash tool")
	}
	def := tool.Definition()
	assertBashSchema(t, def.InputSchema, []any{"command"}, map[string]string{"command": "string", "timeout": "integer"})
	assertBashSchema(t, def.OutputSchema, []any{"content", "exitCode"}, map[string]string{
		"content": "string", "exitCode": "integer", "fullOutputPath": "string",
		"outputIncomplete": "boolean", "stopReason": "string",
	})
	out := runBashTool(t, tool, `
shopt -s expand_aliases
alias print='printf "%s\n"'
print "$(pwd)"
sed -n '2p' /workspace/input.txt | head -c 3 > output.txt
mkdir -p subdir/nested
cd subdir
export SHELL_CALL_ONLY=first
example_function() { :; }
false
echo unexpected
`)
	if out.ExitCode != 1 || !strings.HasPrefix(out.Content, "/workspace\n") || strings.Contains(out.Content, "unexpected") {
		t.Fatalf("pipeline, alias and set -e output = %+v", out)
	}
	written, err := os.ReadFile(filepath.Join(workspace, "output.txt"))
	if err != nil || string(written) != "sec" {
		t.Fatalf("disk output = %q, %v; want sec", written, err)
	}

	out = runBashTool(t, tool, `
test "$PWD" = /workspace
test "$(printenv PROJECT)" = example
test -z "${SHELL_CALL_ONLY+x}"
test -z "${COWORK_TEST_HOST_ENV+x}"
if declare -F example_function || alias print 2>/dev/null; then exit 1; fi
for command in bash env find git curl wget; do
    if command -v "$command"; then exit 1; fi
done
cat output.txt
`)
	if out.ExitCode != 0 || out.Content != "sec" {
		t.Fatalf("fresh shell output = %+v, want persisted file and no state carried over", out)
	}
	out = runBashTool(t, tool, "help")
	if out.ExitCode == 0 || strings.Contains(out.Content, "host help override") {
		t.Fatalf("help output = %+v, want command unavailable and no host environment", out)
	}
	out = runBashTool(t, tool, `printf '%s\n' {1..2200}`)
	if out.ExitCode != 0 || out.OutputIncomplete || !strings.HasPrefix(out.FullOutputPath, "/workspace/.cowork-bash-") {
		t.Fatalf("default Bash exit=%d, incomplete=%t, transcript=%q; want a complete guest transcript",
			out.ExitCode, out.OutputIncomplete, out.FullOutputPath)
	}
	transcript, err := os.ReadFile(filepath.Join(workspace, filepath.Base(out.FullOutputPath)))
	if err != nil || !strings.HasPrefix(string(transcript), "1\n2\n") || !strings.HasSuffix(string(transcript), "2200\n") {
		t.Fatalf("read default Bash transcript: got %d bytes, err=%v", len(transcript), err)
	}
}

func assertBashSchema(t *testing.T, schema map[string]any, required []any, wantFields map[string]string) {
	t.Helper()
	if diff := cmp.Diff(required, schema["required"], cmpopts.SortSlices(func(a, b any) bool {
		return a.(string) < b.(string)
	})); diff != "" {
		t.Errorf("Bash schema required fields (-want +got):\n%s", diff)
	}
	properties, ok := schema["properties"].(map[string]any)
	if !ok {
		t.Fatalf("Bash schema properties = %v, want an object", schema["properties"])
	}
	gotFields := make(map[string]string, len(properties))
	for name, property := range properties {
		field, _ := property.(map[string]any)
		gotFields[name], _ = field["type"].(string)
	}
	if diff := cmp.Diff(wantFields, gotFields); diff != "" {
		t.Errorf("Bash schema property types (-want +got):\n%s", diff)
	}
}

func TestBashWorkspaceCanceledOperations(t *testing.T) {
	dir := t.TempDir()
	writeTestFile(t, filepath.Join(dir, "original"), "keep")
	root, err := os.OpenRoot(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = root.Close() })
	workspace := bashWorkspace{root: root}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	_, statErr := workspace.Stat(ctx, "original")
	_, lstatErr := workspace.Lstat(ctx, "original")
	_, readLinkErr := workspace.Readlink(ctx, "missing")
	for name, err := range map[string]error{
		"Stat": statErr, "Lstat": lstatErr, "Readlink": readLinkErr,
		"Symlink":          workspace.Symlink(ctx, "original", "symlink"),
		"Link":             workspace.Link(ctx, "original", "link"),
		"Remove":           workspace.Remove(ctx, "original", false),
		"Remove recursive": workspace.Remove(ctx, "original", true),
		"Rename":           workspace.Rename(ctx, "original", "renamed"),
	} {
		if !errors.Is(err, context.Canceled) {
			t.Errorf("%s with canceled context = %v, want context.Canceled", name, err)
		}
	}
	if entries, err := os.ReadDir(dir); err != nil || len(entries) != 1 || entries[0].Name() != "original" {
		t.Fatalf("workspace after canceled operations = %v, %v; want only original", entries, err)
	}
}

func TestConfinedBashWorkspaceChangesPersist(t *testing.T) {
	workspace := filepath.Join(t.TempDir(), "private host workspace")
	if err := os.Mkdir(workspace, 0o700); err != nil {
		t.Fatal(err)
	}
	operator := newTestConfinedBashOperator(t, workspace)
	tool := NewBashTool(genkit.Init(t.Context()), workspace, WithCustomBashOperator(operator))
	out := runBashTool(t, tool, `
set -e
mkdir notes
printf 'draft\n' > notes/start.txt
sed -i 's/draft/edited/' /workspace/notes/start.txt
mv notes/start.txt /workspace/notes/final.txt
touch notes/remove.txt
rm notes/remove.txt
`)
	if out.ExitCode != 0 {
		t.Fatalf("write, edit, rename and remove = %+v", out)
	}

	// Reopen the grant and register a fresh tool as an app would on restart.
	if err := operator.root.Close(); err != nil {
		t.Fatal(err)
	}
	reopened := openTestWorkspace(t, workspace)
	g := genkit.Init(t.Context())
	if _, err := FilesystemTools(g, reopened); err != nil {
		t.Fatal(err)
	}
	out = runBashTool(t, genkit.LookupTool(g, "bash"), `
set -e
cd notes
pwd
ls
cat final.txt
`)
	want := "/workspace/notes\nfinal.txt\nedited\n"
	if out.ExitCode != 0 || out.Content != want {
		t.Fatalf("reopened workspace = %+v, want %q", out, want)
	}
	assertFindResult(t, genkit.LookupTool(g, "find"), FindToolInput{
		Path: "/workspace/notes", Pattern: "*.txt",
	}, "/workspace/notes", []string{"final.txt"})
}

func newTestConfinedBashOperator(t *testing.T, workspace string) *confinedBashOperator {
	t.Helper()
	operator, err := NewConfinedBashOperator(workspace)
	if err != nil {
		t.Fatal(err)
	}
	confined := operator.(*confinedBashOperator)
	t.Cleanup(func() { _ = confined.root.Close() })
	return confined
}

func makeBashTestSymlink(t *testing.T, target, link string) {
	t.Helper()
	if err := os.Symlink(target, link); err != nil {
		const windowsPrivilegeNotHeld = syscall.Errno(1314)
		if runtime.GOOS == "windows" && errors.Is(err, windowsPrivilegeNotHeld) {
			t.Skip("runner cannot create Windows symbolic links; junction coverage still runs")
		}
		t.Fatal(err)
	}
}

func makeBashTestJunction(t *testing.T, target, link string) {
	t.Helper()
	// Creating a junction requires no symbolic-link privilege.
	cmd := exec.CommandContext(t.Context(), "cmd.exe", "/d", "/c", "mklink", "/j", link, target)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("create junction: %v: %s", err, out)
	}
}

func TestConfinedBashSpawnHook(t *testing.T) {
	t.Setenv("COWORK_TEST_HOST_ENV", "host")
	workspace := t.TempDir()
	subdir := filepath.Join(workspace, "subdir")
	if err := os.Mkdir(subdir, 0o700); err != nil {
		t.Fatal(err)
	}
	outside := t.TempDir()

	grant := openTestWorkspace(t, workspace, WithGuestPath("/project/data"))
	operator, err := grant.NewConfinedBashOperator()
	if err != nil {
		t.Fatal(err)
	}
	hookCwd := subdir
	tool := NewBashTool(genkit.Init(t.Context()), workspace,
		WithCustomBashOperator(operator),
		WithCommandPrefix("PREFIX=prefix"),
		WithBeforeSpawnHook(func(in BashSpawnContext) BashSpawnContext {
			if !strings.HasPrefix(in.Cmd, "PREFIX=prefix\n") || in.Cwd != workspace || len(in.Env) != 0 {
				t.Errorf("spawn hook got command %q, cwd %q and %d environment entries", in.Cmd, in.Cwd, len(in.Env))
			}
			in.Cwd = hookCwd
			in.Env = []string{"EXPLICIT=from=hook"}
			in.Cmd += `; printf '%s' "$PREFIX"`
			return in
		}),
	)
	out := runBashTool(t, tool, `printf '%s\n' "$PWD/$EXPLICIT"; test -z "${COWORK_TEST_HOST_ENV+x}"`)
	if out.ExitCode != 0 || out.Content != "/project/data/subdir/from=hook\nprefix" {
		t.Fatalf("spawn hook output = %+v, want guest cwd, explicit environment and prefix", out)
	}
	for _, deniedCwd := range []string{outside, filepath.Join(workspace, "missing")} {
		hookCwd = deniedCwd
		if _, err := tool.RunRaw(t.Context(), BashToolInput{Command: "touch created.txt"}); err == nil {
			t.Errorf("spawn hook working directory %q was accepted", deniedCwd)
		}
	}
	if _, err := os.Stat(filepath.Join(workspace, "missing")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("stat missing hook directory: %v, want not exist", err)
	}
	t.Run("symlink", func(t *testing.T) {
		if err := os.WriteFile(filepath.Join(outside, "reference.txt"), []byte("outside grant"), 0o600); err != nil {
			t.Fatal(err)
		}
		link := filepath.Join(workspace, "outside")
		makeBashTestSymlink(t, outside, link)
		hookCwd = subdir
		out := runBashTool(t, tool, `if cat /project/data/outside/reference.txt; then exit 1; fi`)
		if out.ExitCode != 0 || strings.Contains(out.Content, "outside grant") {
			t.Fatalf("read through an out-of-workspace link = %+v, want access denied", out)
		}
		hookCwd = link
		if _, err := tool.RunRaw(t.Context(), BashToolInput{Command: "touch created.txt"}); err == nil {
			t.Error("spawn hook accepted a link outside the workspace")
		}
	})
}

func TestWrappedConfinedBashHostDefaults(t *testing.T) {
	t.Setenv("COWORK_TEST_HOST_ENV", "synthetic-host-value")
	hostTemp := t.TempDir()
	t.Setenv("TMPDIR", hostTemp)
	workspace := t.TempDir()
	operator := newTestConfinedBashOperator(t, workspace)
	tool := NewBashTool(genkit.Init(t.Context()), workspace,
		WithCustomBashOperator(forwardingBashOperator{operator}),
		WithBeforeSpawnHook(func(in BashSpawnContext) BashSpawnContext {
			if len(in.Env) != 0 {
				t.Errorf("wrapped confined Bash hook received %d environment entries, want none", len(in.Env))
			}
			return in
		}),
	)
	out := runBashTool(t, tool, `printf '%s' "${COWORK_TEST_HOST_ENV-unset}"`)
	if out.ExitCode != 0 || out.Content != "unset" {
		t.Fatalf("wrapped confined Bash output = %+v, want unset", out)
	}
	out = runBashTool(t, tool, `printf '%s\n' {1..2200}`)
	if out.ExitCode != 0 || out.FullOutputPath != "" || !strings.Contains(out.Content, "Showing lines") {
		t.Fatalf("wrapped confined Bash output: exit=%d, path=%q, length=%d; want only a truncated preview", out.ExitCode, out.FullOutputPath, len(out.Content))
	}
	if entries, err := os.ReadDir(hostTemp); err != nil || len(entries) != 0 {
		t.Fatalf("host temp directory contains %v, err=%v; want no transcript", entries, err)
	}
}

type forwardingBashOperator struct{ BashOperator }

func TestConfinedBashKeepsOriginalWorkspace(t *testing.T) {
	parent := t.TempDir()
	original := filepath.Join(parent, "original")
	replacement := filepath.Join(parent, "replacement")
	workspace := filepath.Join(parent, "workspace")
	for _, dir := range []string{original, replacement} {
		if err := os.Mkdir(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "marker.txt"), []byte(filepath.Base(dir)), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	linkDirectory := makeBashTestSymlink
	if runtime.GOOS == "windows" {
		linkDirectory = makeBashTestJunction
	}
	linkDirectory(t, original, workspace)
	operator := newTestConfinedBashOperator(t, workspace)
	tool := NewBashTool(genkit.Init(t.Context()), workspace, WithCustomBashOperator(operator))
	if out := runBashTool(t, tool, "cat marker.txt"); out.ExitCode != 0 || out.Content != "original" {
		t.Fatalf("initial workspace output = %+v, want original", out)
	}
	moved := original
	if runtime.GOOS != "windows" {
		// Windows locks the granted directory against rename while open.
		moved = filepath.Join(parent, "moved")
		if err := os.Rename(original, moved); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Remove(workspace); err != nil {
		t.Fatal(err)
	}
	linkDirectory(t, replacement, workspace)
	out := runBashTool(t, tool, "set -e; cat marker.txt; printf 'saved' > saved.txt")
	if out.ExitCode != 0 || out.Content != "original" {
		t.Fatalf("workspace output after host path change = %+v, want original", out)
	}
	if data, err := os.ReadFile(filepath.Join(moved, "saved.txt")); err != nil || string(data) != "saved" {
		t.Fatalf("saved file in original workspace = %q, %v; want saved", data, err)
	}
	if _, err := os.Stat(filepath.Join(replacement, "saved.txt")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("saved file in replacement workspace: %v, want not exist", err)
	}
	if err := os.Remove(workspace); err != nil {
		t.Fatal(err)
	}
	if out := runBashTool(t, tool, "cat saved.txt"); out.ExitCode != 0 || out.Content != "saved" {
		t.Fatalf("workspace output after removing host symlink = %+v, want saved", out)
	}
}

func TestConfinedBashOutputAndCancellation(t *testing.T) {
	workspace := t.TempDir()
	operator := newTestConfinedBashOperator(t, workspace)
	tool := NewBashTool(genkit.Init(t.Context()), workspace, WithCustomBashOperator(operator))
	out := runBashTool(t, tool, `printf 'first\n'; printf 'second\n' >&2; printf 'third\n'`)
	if want := "first\nsecond\nthird\n"; out.ExitCode != 0 || out.Content != want {
		t.Errorf("confined Bash output = %+v, want %q", out, want)
	}

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := operator.Exec(ctx, "touch canceled.txt", workspace, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled command error = %v, want context.Canceled", err)
	}
}

func TestConfinedBashTouchAboveReadLimit(t *testing.T) {
	workspace := t.TempDir()
	target := filepath.Join(workspace, "large.txt")
	if err := os.WriteFile(target, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	const size = gbfs.DefaultHostMaxFileReadBytes + 1
	if err := os.Truncate(target, size); err != nil {
		t.Fatal(err)
	}
	operator := newTestConfinedBashOperator(t, workspace)
	tool := NewBashTool(genkit.Init(t.Context()), workspace, WithCustomBashOperator(operator))
	if out := runBashTool(t, tool, `touch -d "2001-02-03 04:05:06 UTC" large.txt`); out.ExitCode != 0 {
		t.Fatalf("touch large.txt = %+v, want success", out)
	}
	info, err := os.Stat(target)
	if err != nil {
		t.Fatal(err)
	}
	wantTime := time.Date(2001, 2, 3, 4, 5, 6, 0, time.UTC)
	if info.Size() != size || !info.ModTime().Equal(wantTime) {
		t.Fatalf("size = %d, mtime = %v; want %d and %v", info.Size(), info.ModTime(), size, wantTime)
	}
	if out := runBashTool(t, tool, "cat large.txt"); out.ExitCode == 0 || !strings.Contains(out.Content, "read limit") {
		t.Fatalf("cat large.txt = %+v, want read limit error", out)
	}
}

func TestConfinedBashDeniesRelativeSymlinkTraversal(t *testing.T) {
	workspace := t.TempDir()
	if err := os.WriteFile(filepath.Join(workspace, "file.txt"), []byte("workspace file"), 0o600); err != nil {
		t.Fatal(err)
	}
	makeBashTestSymlink(t, "file.txt", filepath.Join(workspace, "link.txt"))
	operator := newTestConfinedBashOperator(t, workspace)
	tool := NewBashTool(genkit.Init(t.Context()), workspace, WithCustomBashOperator(operator))
	if out := runBashTool(t, tool, "cat link.txt"); out.ExitCode == 0 || strings.Contains(out.Content, "workspace file") {
		t.Fatalf("cat link.txt = %+v, want symlink traversal denied", out)
	}
}

func TestConfinedBashCopyPreservesOrdinaryPermissions(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("Windows maps permissions to a read-only attribute")
	}
	workspace := t.TempDir()
	source := filepath.Join(workspace, "source.txt")
	if err := os.WriteFile(source, []byte("copy me"), 0o600); err != nil {
		t.Fatal(err)
	}
	const perms = 0o640
	const special = os.ModeSetuid | os.ModeSetgid | os.ModeSticky
	if err := os.Chmod(source, perms|special); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(source)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode()&special != special {
		t.Skip("fixture filesystem did not retain all special mode bits")
	}
	operator := newTestConfinedBashOperator(t, workspace)
	tool := NewBashTool(genkit.Init(t.Context()), workspace, WithCustomBashOperator(operator))
	if out := runBashTool(t, tool, "cp --preserve=mode source.txt copy.txt"); out.ExitCode != 0 {
		t.Fatalf("cp --preserve=mode = %+v, want success", out)
	}
	info, err = os.Stat(filepath.Join(workspace, "copy.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode() != perms {
		t.Fatalf("copy mode = %v, want %v", info.Mode(), os.FileMode(perms))
	}
}
