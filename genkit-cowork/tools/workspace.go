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
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
)

const defaultGuestPath = "/workspace"

// Workspace grants tools access to one host directory under a guest path.
// It holds the directory open so tools share the same grant even if the
// configured host path changes. Use NewWorkspace to open a grant.
type Workspace struct {
	root      *os.Root
	hostDir   string
	guestPath string
}

type workspaceOptions struct {
	guestPath string
}

// WorkspaceOption configures a shared workspace.
type WorkspaceOption func(*workspaceOptions)

// WithGuestPath changes the workspace mount from /workspace to an absolute,
// clean, slash-separated guest path other than /.
func WithGuestPath(guestPath string) WorkspaceOption {
	return func(opts *workspaceOptions) {
		opts.guestPath = guestPath
	}
}

// NewWorkspace opens an existing host directory for use by workspace tools.
// Close the workspace after all tools using it have stopped.
func NewWorkspace(hostDir string, opts ...WorkspaceOption) (*Workspace, error) {
	options := workspaceOptions{guestPath: defaultGuestPath}
	for _, opt := range opts {
		opt(&options)
	}
	guestPath := options.guestPath
	if !path.IsAbs(guestPath) || guestPath == "/" || path.Clean(guestPath) != guestPath ||
		strings.TrimSpace(guestPath) != guestPath || !validWorkspacePath(guestPath[1:]) {
		return nil, fmt.Errorf("invalid workspace guest path %q", guestPath)
	}
	if hostDir == "" {
		return nil, fmt.Errorf("workspace host directory is required")
	}
	hostDir, err := filepath.Abs(hostDir)
	if err != nil {
		return nil, fmt.Errorf("resolve workspace host directory: %w", err)
	}
	root, err := os.OpenRoot(hostDir)
	if err != nil {
		return nil, fmt.Errorf("open workspace host directory: %w", err)
	}
	return &Workspace{root: root, hostDir: hostDir, guestPath: guestPath}, nil
}

// Close releases the directory handle. Tools using the grant can no longer
// open files after it is closed.
func (w *Workspace) Close() error {
	return w.root.Close()
}

// ReadOnlyTools registers the workspace-backed find and read tools and
// returns them in that order.
func ReadOnlyTools(g *genkit.Genkit, workspace *Workspace) []ai.Tool {
	return []ai.Tool{NewWorkspaceFindTool(g, workspace), NewWorkspaceReadTool(g, workspace)}
}

func (w *Workspace) pathDescription() string {
	if w == nil || w.root == nil {
		return ""
	}
	return fmt.Sprintf(" Use paths relative to the workspace or absolute paths under %q.", w.guestPath)
}

// resolve accepts guest paths only and returns a slash-separated path within
// the grant. The rooted filesystem still checks symlinks during access.
func (w *Workspace) resolve(name string) (string, error) {
	if w == nil || w.root == nil {
		return "", fmt.Errorf("workspace is not configured")
	}
	if name == "" {
		return "", fs.ErrInvalid
	}
	if path.IsAbs(name) {
		switch {
		case name == w.guestPath:
			return ".", nil
		case strings.HasPrefix(name, w.guestPath+"/"):
			name = name[len(w.guestPath)+1:]
		default:
			return "", fmt.Errorf("path is outside the workspace: %w", fs.ErrPermission)
		}
	}
	for component := range strings.SplitSeq(name, "/") {
		if component == ".." {
			return "", fmt.Errorf("parent directory components are not allowed: %w", fs.ErrPermission)
		}
	}
	rel := path.Clean("./" + name)
	if !validWorkspacePath(rel) {
		return "", fs.ErrInvalid
	}
	return rel, nil
}

func validWorkspacePath(name string) bool {
	// Exclude Windows separators and volume/stream syntax on all platforms.
	return fs.ValidPath(name) && !strings.ContainsAny(name, "\\:\x00")
}

func readWorkspaceFile(ctx context.Context, root *os.Root, name string) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	info, err := root.Stat(name)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("not a regular file: %w", fs.ErrPermission)
	}
	// A Unix FIFO substituted after Stat must not block the open. Check the
	// descriptor again so we only read a regular file.
	file, err := root.OpenFile(name, workspaceReadFlags, 0)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	info, err = file.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("not a regular file: %w", fs.ErrPermission)
	}
	return io.ReadAll(file)
}
