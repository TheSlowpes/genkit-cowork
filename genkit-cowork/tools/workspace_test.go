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
	"encoding/json"
	"image"
	"image/png"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
	"github.com/google/go-cmp/cmp"
)

func TestWorkspaceToolsFindAndReadBashOutput(t *testing.T) {
	for _, tc := range []struct {
		name      string
		guestPath string
		options   []WorkspaceOption
	}{
		{name: "preset with default mount", guestPath: "/workspace"},
		{name: "individual tools with custom mount", guestPath: "/project/data", options: []WorkspaceOption{WithGuestPath("/project/data")}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			workspace := openTestWorkspace(t, t.TempDir(), tc.options...)
			g := genkit.Init(t.Context())
			if len(tc.options) == 0 {
				set := ReadOnlyTools(g, workspace)
				if len(set) != 2 || set[0].Name() != "find" || set[1].Name() != "read" || genkit.LookupTool(g, "bash") != nil {
					t.Fatalf("ReadOnlyTools registered unexpected tools: %v", set)
				}
			} else {
				NewWorkspaceFindTool(g, workspace)
				NewWorkspaceReadTool(g, workspace)
			}
			_, err := NewWorkspaceBashTool(g, workspace)
			if err != nil && strings.HasPrefix(err.Error(), "confined bash is not supported on ") {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}

			written := runBashTool(t, genkit.LookupTool(g, "bash"), `
set -e
mkdir notes
printf 'first\nsecond\nthird' > notes/result.txt
printf '%s' "$PWD/notes/result.txt"
`)
			if want := path.Join(tc.guestPath, "notes/result.txt"); written.ExitCode != 0 || written.Content != want {
				t.Fatalf("Bash output = %+v, want %q and exit 0", written, want)
			}
			find := genkit.LookupTool(g, "find")
			read := genkit.LookupTool(g, "read")
			dir := path.Dir(written.Content)
			for _, searchPath := range []string{"notes", dir} {
				assertFindResult(t, find, FindToolInput{Path: searchPath}, dir, []string{"result.txt"})
			}
			for _, filePath := range []string{"notes/result.txt", written.Content} {
				out, err := read.RunRaw(t.Context(), ReadToolInput{Path: filePath, Offset: 2, Limit: 1})
				if err != nil || out != "2: second\n\n[1 more lines in file. Use offset=3 to continue.]" {
					t.Fatalf("read %q = %q, %v; want line 2 and continuation", filePath, out, err)
				}
			}
		})
	}
}

func TestFilesystemToolsShareWorkspace(t *testing.T) {
	const guestPath = "/project/data"
	g := genkit.Init(t.Context())
	workspace := openTestWorkspace(t, t.TempDir(), WithGuestPath(guestPath))
	set, err := FilesystemTools(g, workspace, WithCommandPrefix("set -e"))
	if err != nil && strings.HasPrefix(err.Error(), "confined bash is not supported on ") {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	wantNames := []string{"bash", "find", "read", "edit", "write"}
	if len(set) != len(wantNames) {
		t.Fatalf("FilesystemTools registered %d tools, want %d", len(set), len(wantNames))
	}
	for i, name := range wantNames {
		if set[i].Name() != name || genkit.LookupTool(g, name) == nil {
			t.Fatalf("FilesystemTools tool %d = %q, want registered %q", i, set[i].Name(), name)
		}
	}

	bash := genkit.LookupTool(g, "bash")
	created := runBashTool(t, bash, `printf 'draft\n' > from-bash.txt; printf '%s' "$PWD/from-bash.txt"`)
	if created.ExitCode != 0 || created.Content != guestPath+"/from-bash.txt" {
		t.Fatalf("bash = %+v, want guest path and exit 0", created)
	}
	assertFindResult(t, genkit.LookupTool(g, "find"), FindToolInput{Path: guestPath}, guestPath, []string{"from-bash.txt"})
	if out, err := genkit.LookupTool(g, "read").RunRaw(t.Context(), ReadToolInput{Path: created.Content}); err != nil || out != "1: draft\n2: " {
		t.Fatalf("read = %q, %v; want draft", out, err)
	}

	edit := genkit.LookupTool(g, "edit")
	if _, err := edit.RunRaw(t.Context(), EditToolInput{Path: created.Content, OldText: "draft", NewText: "final"}); err != nil {
		t.Fatal(err)
	}
	write := genkit.LookupTool(g, "write")
	if out, err := write.RunRaw(t.Context(), WriteToolInput{Path: "notes/from-write.txt", Content: "new\n"}); err != nil ||
		out != "Successfully wrote 4 bytes to "+guestPath+"/notes/from-write.txt" {
		t.Fatalf("write = %q, %v; want guest path and byte count", out, err)
	}
	got := runBashTool(t, bash, `cat from-bash.txt /project/data/notes/from-write.txt`)
	if got.ExitCode != 0 || strings.TrimSpace(got.Content) != "final\nnew" {
		t.Fatalf("bash = %+v, want edit and write contents", got)
	}

	other := genkit.Init(t.Context())
	if _, err := FilesystemTools(other, openTestWorkspace(t, t.TempDir(), WithGuestPath(guestPath))); err != nil {
		t.Fatal(err)
	}
	got = runBashTool(t, genkit.LookupTool(other, "bash"), `cat from-bash.txt`)
	if got.ExitCode == 0 {
		t.Fatal("bash read a file from another workspace")
	}
	if _, err := genkit.LookupTool(other, "read").RunRaw(t.Context(), ReadToolInput{Path: created.Content}); err == nil {
		t.Fatal("read opened a file from another workspace")
	}
}

func TestFilesystemToolsDoesNotRegisterWithoutWorkspace(t *testing.T) {
	g := genkit.Init(t.Context())
	if set, err := FilesystemTools(g, nil); err == nil || len(set) != 0 {
		t.Fatalf("FilesystemTools with no workspace = %v, %v; want no tools and an error", set, err)
	}
	for _, name := range []string{"bash", "find", "read", "edit", "write"} {
		if genkit.LookupTool(g, name) != nil {
			t.Errorf("%q was registered without a workspace", name)
		}
	}
}

func TestWorkspaceToolsRestrictPaths(t *testing.T) {
	parent := t.TempDir()
	hostDir := filepath.Join(parent, "grant")
	outside := filepath.Join(parent, "other")
	for _, dir := range []string{hostDir, outside} {
		if err := os.Mkdir(dir, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	outsideFile := filepath.Join(outside, "outside.txt")
	for _, name := range []string{outsideFile, filepath.Join(hostDir, "visible.txt"), filepath.Join(hostDir, "hidden.txt")} {
		if err := os.WriteFile(name, []byte("fixture"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(hostDir, ".gitignore"), []byte("hidden.txt\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	g := genkit.Init(t.Context())
	workspace := openTestWorkspace(t, hostDir, WithGuestPath("/grant"))
	ReadOnlyTools(g, workspace)
	edit := NewWorkspaceEditTool(g, workspace)
	write := NewWorkspaceWriteTool(g, workspace)
	find, read := genkit.LookupTool(g, "find"), genkit.LookupTool(g, "read")

	assertCannotChange := func(t *testing.T, name string) {
		t.Helper()
		if _, err := edit.RunRaw(t.Context(), EditToolInput{Path: name, OldText: "fixture", NewText: "changed"}); err == nil {
			t.Errorf("workspace edit accepted %q", name)
		}
		if _, err := write.RunRaw(t.Context(), WriteToolInput{Path: name, Content: "changed"}); err == nil {
			t.Errorf("workspace write accepted %q", name)
		}
	}
	for _, name := range []string{outside, "/workspace", "/grant-other", "../other", "/grant/../other", `C:\other`} {
		if _, err := find.RunRaw(t.Context(), FindToolInput{Path: name}); err == nil {
			t.Errorf("workspace find accepted %q", name)
		}
	}
	for _, name := range []string{outsideFile, "/workspace/outside.txt", "/grant-other/outside.txt", "../other/outside.txt", "/grant/../other/outside.txt", `C:\other\outside.txt`, "/grant"} {
		if _, err := read.RunRaw(t.Context(), ReadToolInput{Path: name}); err == nil {
			t.Errorf("workspace read accepted %q", name)
		}
		assertCannotChange(t, name)
	}
	assertFindResult(t, find, FindToolInput{Path: "/grant", Pattern: "*.txt"}, "/grant", []string{"visible.txt"})
	if out, err := read.RunRaw(t.Context(), ReadToolInput{Path: "/grant/visible.txt"}); err != nil || out != "1: fixture" {
		t.Fatalf("workspace read = %q, %v; want visible file contents", out, err)
	}

	standalone := genkit.Init(t.Context())
	assertFindResult(t, NewFindTool(standalone, hostDir), FindToolInput{Path: outside}, outside, []string{"outside.txt"})
	if out, err := NewReadTool(standalone, hostDir).RunRaw(t.Context(), ReadToolInput{Path: outsideFile}); err != nil || out != "1: fixture" {
		t.Fatalf("standalone read = %q, %v; want outside file contents", out, err)
	}

	t.Run("directory symlink outside the grant", func(t *testing.T) {
		if err := os.Symlink(outside, filepath.Join(hostDir, "link")); err != nil {
			if runtime.GOOS == "windows" {
				t.Skipf("cannot create Windows symlink: %v", err)
			}
			t.Fatal(err)
		}
		if _, err := find.RunRaw(t.Context(), FindToolInput{Path: "/grant/link"}); err == nil {
			t.Error("workspace find accepted an outside directory link")
		}
		if _, err := read.RunRaw(t.Context(), ReadToolInput{Path: "link/outside.txt"}); err == nil {
			t.Error("workspace read accepted an outside directory link")
		}
		assertCannotChange(t, "link/outside.txt")
		assertCannotChange(t, "link/new/note.txt")
		if _, err := os.Stat(filepath.Join(outside, "new")); !os.IsNotExist(err) {
			t.Errorf("outside directory after denied writes: %v, want not exist", err)
		}
		assertFindResult(t, find, FindToolInput{}, "/grant", []string{".gitignore", "visible.txt"})
	})
	if got, err := os.ReadFile(outsideFile); err != nil || string(got) != "fixture" {
		t.Fatalf("outside file = %q, %v; want original contents", got, err)
	}
}

func TestWorkspaceFindReadsLinkedGitignore(t *testing.T) {
	hostDir := t.TempDir()
	searchDir := filepath.Join(hostDir, "notes")
	rulesDir := filepath.Join(hostDir, "rules")
	for _, dir := range []string{searchDir, rulesDir} {
		if err := os.Mkdir(dir, 0o700); err != nil {
			t.Fatal(err)
		}
	}
	writeTestFile(t, filepath.Join(rulesDir, "ignore"), "hidden.txt\n")
	writeTestFile(t, filepath.Join(rulesDir, "outside-search.txt"), "fixture")
	writeTestFile(t, filepath.Join(searchDir, "hidden.txt"), "fixture")
	writeTestFile(t, filepath.Join(searchDir, "visible.txt"), "fixture")

	for _, link := range []struct{ target, name string }{
		{filepath.Join("..", "rules", "ignore"), ".gitignore"},
		{filepath.Join("..", "rules"), "linked-rules"},
	} {
		if err := os.Symlink(link.target, filepath.Join(searchDir, link.name)); err != nil {
			if runtime.GOOS == "windows" {
				t.Skipf("cannot create Windows symlink: %v", err)
			}
			t.Fatal(err)
		}
	}

	g := genkit.Init(t.Context())
	find := NewWorkspaceFindTool(g, openTestWorkspace(t, hostDir))
	assertFindResult(t, find, FindToolInput{Path: "notes"}, "/workspace/notes", []string{"visible.txt"})
}

func TestWorkspaceStaysBoundToOpenedDirectory(t *testing.T) {
	parent := t.TempDir()
	hostDir := filepath.Join(parent, "grant")
	if err := os.Mkdir(hostDir, 0o700); err != nil {
		t.Fatal(err)
	}
	file, err := os.Create(filepath.Join(hostDir, "image"))
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(file, image.NewRGBA(image.Rect(0, 0, 2, 2))); err != nil {
		_ = file.Close()
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	workspace := openTestWorkspace(t, hostDir)
	if err := os.Rename(hostDir, filepath.Join(parent, "moved")); err != nil {
		if runtime.GOOS == "windows" {
			t.Skipf("cannot rename open directory on Windows: %v", err)
		}
		t.Fatal(err)
	}
	if err := os.Mkdir(hostDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(hostDir, "replacement.txt"), []byte("different directory"), 0o600); err != nil {
		t.Fatal(err)
	}

	g := genkit.Init(t.Context())
	ReadOnlyTools(g, workspace)
	assertFindResult(t, genkit.LookupTool(g, "find"), FindToolInput{}, "/workspace", []string{"image"})
	read := genkit.LookupTool(g, "read")
	resp, err := read.RunRawMultipart(t.Context(), ReadToolInput{Path: "/workspace/image"})
	if err != nil {
		t.Fatal(err)
	}
	if len(resp.Content) != 1 || !resp.Content[0].IsMedia() || resp.Content[0].ContentType != "image/png" {
		t.Fatalf("read image response = %+v, want one PNG part", resp)
	}
	if _, err := read.RunRaw(t.Context(), ReadToolInput{Path: "replacement.txt"}); err == nil {
		t.Fatal("read opened a file from the replacement directory")
	}
}

func openTestWorkspace(t *testing.T, hostDir string, options ...WorkspaceOption) *Workspace {
	t.Helper()
	workspace, err := NewWorkspace(hostDir, options...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := workspace.Close(); err != nil {
			t.Errorf("close workspace: %v", err)
		}
	})
	return workspace
}

func assertFindResult(t *testing.T, tool ai.Tool, input FindToolInput, searchPath string, want []string) {
	t.Helper()
	raw, err := tool.RunRaw(t.Context(), input)
	if err != nil {
		t.Fatalf("find %q: %v", input.Path, err)
	}
	data, err := json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	var result FindToolOutput
	if err := json.Unmarshal(data, &result); err != nil {
		t.Fatal(err)
	}
	if result.SearchPath != searchPath || result.Count != len(want) {
		t.Fatalf("find path = %q and count = %d, want %q and %d", result.SearchPath, result.Count, searchPath, len(want))
	}
	if diff := cmp.Diff(want, result.Matches); diff != "" {
		t.Fatalf("find matches (-want +got):\n%s", diff)
	}
}
