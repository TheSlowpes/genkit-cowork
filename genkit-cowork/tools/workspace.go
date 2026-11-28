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
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
)

const defaultGuestPath = "/workspace"

// Workspace grants tools access to a writable host directory and optional
// additional mounts under guest paths. It holds each directory open so tools
// share the same grants even if the configured host paths change.
type Workspace struct {
	workspaceMount
	hostDir string
	mounts  []workspaceMount
}

type workspaceMount struct {
	root      *os.Root
	guestPath string
	readOnly  bool
}

type workspaceOptions struct {
	guestPath string
	mounts    []WorkspaceMount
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

// WorkspaceMount grants access to an additional existing host directory.
// GuestPath uses the same syntax as WithGuestPath. Set Writable to true to
// grant writes through this mount; the zero value grants only reads.
type WorkspaceMount struct {
	HostDir   string
	GuestPath string
	Writable  bool
}

// WithMount adds a directory grant at a guest path that neither contains nor
// is contained by any other guest mount. Call it once per additional grant.
func WithMount(mount WorkspaceMount) WorkspaceOption {
	return func(opts *workspaceOptions) {
		opts.mounts = append(opts.mounts, mount)
	}
}

// NewWorkspace opens the main host directory and any additional mounts for
// use by workspace tools. All configured directories must already exist.
// Close the workspace after all tools using it have stopped.
func NewWorkspace(hostDir string, opts ...WorkspaceOption) (*Workspace, error) {
	options := workspaceOptions{guestPath: defaultGuestPath}
	for _, opt := range opts {
		opt(&options)
	}
	if err := validateGuestPath(options.guestPath); err != nil {
		return nil, err
	}
	guestPaths := []string{options.guestPath}
	for _, mount := range options.mounts {
		if err := validateGuestPath(mount.GuestPath); err != nil {
			return nil, err
		}
		for _, existing := range guestPaths {
			if guestPathsOverlap(mount.GuestPath, existing) {
				return nil, fmt.Errorf("workspace guest paths %q and %q overlap", mount.GuestPath, existing)
			}
		}
		guestPaths = append(guestPaths, mount.GuestPath)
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
	w := &Workspace{
		workspaceMount: workspaceMount{root: root, guestPath: options.guestPath},
		hostDir:        hostDir,
	}
	for _, mount := range options.mounts {
		if mount.HostDir == "" {
			return nil, errors.Join(fmt.Errorf("host directory for mount %q is required", mount.GuestPath), w.Close())
		}
		root, err := os.OpenRoot(mount.HostDir)
		if err != nil {
			return nil, errors.Join(fmt.Errorf("open host directory for mount %q: %w", mount.GuestPath, err), w.Close())
		}
		w.mounts = append(w.mounts, workspaceMount{root: root, guestPath: mount.GuestPath, readOnly: !mount.Writable})
	}
	return w, nil
}

func validateGuestPath(guestPath string) error {
	if !path.IsAbs(guestPath) || guestPath == "/" || path.Clean(guestPath) != guestPath ||
		strings.TrimSpace(guestPath) != guestPath || !validWorkspacePath(guestPath[1:]) {
		return fmt.Errorf("invalid workspace guest path %q", guestPath)
	}
	return nil
}

// Close releases all directory handles. Tools using the workspace can no
// longer open files under any mount after it is closed.
func (w *Workspace) Close() error {
	err := w.root.Close()
	for _, mount := range w.mounts {
		err = errors.Join(err, mount.root.Close())
	}
	return err
}

// ReadOnlyTools registers the workspace-backed find and read tools and
// returns them in that order.
func ReadOnlyTools(g *genkit.Genkit, workspace *Workspace) []ai.Tool {
	return []ai.Tool{NewWorkspaceFindTool(g, workspace), NewWorkspaceReadTool(g, workspace)}
}

// FilesystemTools registers confined bash, find, read, edit, and write
// against one workspace and returns them in that order. If confined Bash
// cannot be initialized, no tools are registered.
func FilesystemTools(g *genkit.Genkit, workspace *Workspace, bashOpts ...BashToolOption) ([]ai.Tool, error) {
	bash, err := NewWorkspaceBashTool(g, workspace, bashOpts...)
	if err != nil {
		return nil, err
	}
	return []ai.Tool{
		bash,
		NewWorkspaceFindTool(g, workspace),
		NewWorkspaceReadTool(g, workspace),
		NewWorkspaceEditTool(g, workspace),
		NewWorkspaceWriteTool(g, workspace),
	}, nil
}

// NewWorkspaceBashTool registers confined Bash starting at the workspace's
// guest path. Options can configure the command prefix and spawn hook. The
// workspace's confined operator takes precedence over any custom operator.
func NewWorkspaceBashTool(g *genkit.Genkit, workspace *Workspace, opts ...BashToolOption) (ai.Tool, error) {
	operator, err := workspace.NewConfinedBashOperator()
	if err != nil {
		return nil, err
	}
	opts = slices.Concat(opts, []BashToolOption{WithCustomBashOperator(operator)})
	return NewBashTool(g, workspace.hostDir, opts...), nil
}

func (w *Workspace) pathDescription() string {
	if w == nil || w.root == nil {
		return ""
	}
	description := fmt.Sprintf(" Use paths relative to the workspace or absolute paths under %q.", w.guestPath)
	for _, mount := range w.mounts {
		access := "read-only"
		if !mount.readOnly {
			access = "read-write"
		}
		description += fmt.Sprintf(" Additional mount: %q (%s).", mount.guestPath, access)
	}
	return description
}

// resolve selects a grant and a slash-separated path relative to it. The
// rooted filesystem still checks symlinks during access.
func (w *Workspace) resolve(name string, write bool) (workspaceMount, string, error) {
	if w == nil || w.root == nil {
		return workspaceMount{}, "", fmt.Errorf("workspace is not configured")
	}
	if name == "" {
		return workspaceMount{}, "", fs.ErrInvalid
	}
	for component := range strings.SplitSeq(name, "/") {
		if component == ".." {
			return workspaceMount{}, "", fmt.Errorf("parent directory components are not allowed: %w", fs.ErrPermission)
		}
	}
	name = path.Clean(name)
	if name != "/" && !validWorkspacePath(strings.TrimPrefix(name, "/")) {
		return workspaceMount{}, "", fs.ErrInvalid
	}
	if !path.IsAbs(name) {
		return w.workspaceMount, name, nil
	}

	if rel, ok := guestMountRelative(w.guestPath, name); ok {
		return w.workspaceMount, rel, nil
	}
	for _, mount := range w.mounts {
		if rel, ok := guestMountRelative(mount.guestPath, name); ok {
			if write && mount.readOnly {
				return workspaceMount{}, "", fmt.Errorf("mount %q is read-only: %w", mount.guestPath, fs.ErrPermission)
			}
			return mount, rel, nil
		}
	}
	return workspaceMount{}, "", fmt.Errorf("path is outside the workspace mounts: %w", fs.ErrPermission)
}

func guestMountRelative(mount, name string) (string, bool) {
	if mount == name {
		return ".", true
	}
	return strings.CutPrefix(name, mount+"/")
}

func guestPathsOverlap(a, b string) bool {
	return a == b || strings.HasPrefix(a, b+"/") || strings.HasPrefix(b, a+"/")
}

func validWorkspacePath(name string) bool {
	// Exclude Windows separators and volume/stream syntax on all platforms.
	return fs.ValidPath(name) && !strings.ContainsAny(name, "\\:\x00")
}

// readWorkspaceDir opens only a directory and captures entry metadata through
// that handle. DirEntry.Info from os.File.ReadDir could stat by pathname later.
func readWorkspaceDir(ctx context.Context, root *os.Root, name string, sorted bool) ([]fs.DirEntry, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dir, err := root.OpenRoot(name)
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	file, err := dir.Open(".")
	if err != nil {
		return nil, err
	}
	defer file.Close()
	names, err := file.Readdirnames(-1)
	if err != nil {
		return nil, err
	}
	if sorted {
		slices.Sort(names)
	}
	entries := make([]fs.DirEntry, 0, len(names))
	for _, entry := range names {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		info, err := dir.Lstat(entry)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		entries = append(entries, fs.FileInfoToDirEntry(info))
	}
	return entries, nil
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
	file, err := root.OpenFile(name, os.O_RDONLY|workspaceNonblocking, 0)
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

// workspaceFileOperator adapts the shared edit and write logic to paths already
// resolved by Workspace.resolve.
type workspaceFileOperator struct {
	root   *os.Root
	create bool
}

func (o workspaceFileOperator) Access(ctx context.Context, name string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	_, err := o.root.Stat(name)
	return err
}

func (o workspaceFileOperator) ReadFile(ctx context.Context, name string) ([]byte, error) {
	return readWorkspaceFile(ctx, o.root, name)
}

func (o workspaceFileOperator) MkdirAll(ctx context.Context, name string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	return o.root.MkdirAll(name, os.ModePerm)
}

func (o workspaceFileOperator) WriteFile(ctx context.Context, name, content string) (err error) {
	if err := ctx.Err(); err != nil {
		return err
	}
	info, err := o.root.Stat(name)
	if err != nil && !(o.create && errors.Is(err, fs.ErrNotExist)) {
		return err
	}
	if err == nil && !info.Mode().IsRegular() {
		return fmt.Errorf("not a regular file: %w", fs.ErrPermission)
	}
	flags := os.O_WRONLY | workspaceNonblocking
	if o.create {
		flags |= os.O_CREATE
	}
	file, err := o.root.OpenFile(name, flags, 0o644)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, file.Close()) }()
	// Check the open descriptor before truncating. The path may have been
	// replaced since Stat, and a substituted FIFO must not block OpenFile.
	info, err = file.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return fmt.Errorf("not a regular file: %w", fs.ErrPermission)
	}
	if err := file.Truncate(0); err != nil {
		return err
	}
	_, err = io.WriteString(file, content)
	return err
}
