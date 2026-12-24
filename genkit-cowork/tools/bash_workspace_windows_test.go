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
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/firebase/genkit/go/genkit"
)

func TestConfinedBashWindowsDeniesJunctions(t *testing.T) {
	workspace := t.TempDir()
	outside := t.TempDir()
	inside := filepath.Join(workspace, "inside")
	if err := os.Mkdir(inside, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, target := range []string{outside, inside} {
		if err := os.WriteFile(filepath.Join(target, "marker.txt"), []byte("untouched"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	for _, fixture := range []struct{ name, target string }{
		{"outside-link", outside},
		{"inside-link", inside},
	} {
		link := filepath.Join(workspace, fixture.name)
		makeBashTestJunction(t, fixture.target, link)
		t.Cleanup(func() {
			if err := os.Remove(link); err != nil {
				t.Error(err)
			}
		})
	}

	operator := newTestConfinedBashOperator(t, workspace)
	tool := NewBashTool(genkit.Init(t.Context()), workspace, WithCustomBashOperator(operator))
	for _, command := range []string{
		"cat /workspace/outside-link/marker.txt",
		"printf 'changed' > /workspace/outside-link/marker.txt",
		"cd /workspace/outside-link",
		"cat /workspace/inside-link/marker.txt",
		"ls -l /workspace/outside-link",
	} {
		out := runBashTool(t, tool, command)
		if out.ExitCode == 0 && !strings.HasPrefix(command, "ls ") {
			t.Errorf("%q succeeded through a junction: %+v", command, out)
		}
		if strings.Contains(out.Content, "untouched") ||
			strings.Contains(out.Content, filepath.VolumeName(workspace)) {
			t.Errorf("%q exposed host data: %+v", command, out)
		}
	}
	data, err := os.ReadFile(filepath.Join(outside, "marker.txt"))
	if err != nil || string(data) != "untouched" {
		t.Fatalf("outside marker = %q, %v; want untouched", data, err)
	}
}

func TestConfinedBashWindowsCopyPreservesReadOnly(t *testing.T) {
	workspace := t.TempDir()
	source := filepath.Join(workspace, "source.txt")
	if err := os.WriteFile(source, []byte("copy me"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(source, 0o444); err != nil {
		t.Fatal(err)
	}

	operator := newTestConfinedBashOperator(t, workspace)
	tool := NewBashTool(genkit.Init(t.Context()), workspace, WithCustomBashOperator(operator))
	if out := runBashTool(t, tool, "cp --preserve=mode source.txt copy.txt"); out.ExitCode != 0 {
		t.Fatalf("cp --preserve=mode = %+v, want success", out)
	}
	info, err := os.Stat(filepath.Join(workspace, "copy.txt"))
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0o444 {
		t.Fatalf("copy mode = %v, want read-only", info.Mode())
	}
}
