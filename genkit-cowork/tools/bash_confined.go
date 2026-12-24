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
	"bytes"
	"context"
	"fmt"
	"math"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ewhauser/gbash"
	"github.com/ewhauser/gbash/commands"
	gbfs "github.com/ewhauser/gbash/fs"
	"github.com/ewhauser/gbash/policy"
)

const confinedBashStreamLimit = 1 << 20

type confinedBashOperator struct {
	workspace string
	mount     string
	root      *os.Root
	shell     *gbash.Runtime
}

// NewConfinedBashOperator grants a Bash operator read and write access to a
// disk directory on Linux, macOS, or Windows. Use it with WithCustomBashOperator.
// Pass the workspace directory, or a subdirectory, to NewBashTool.
// The grant stays bound to the directory opened at construction. On Windows
// the open handle also prevents the directory itself from being renamed.
//
// Scripts see the grant at the default guest mount, /workspace. Each call
// starts a fresh shell with virtual environment defaults and any explicit
// overrides. The operator executes only shell builtins and selected Go
// commands, with no network client or host process execution. It runs in
// process in trusted applications.
func NewConfinedBashOperator(workspace string) (BashOperator, error) {
	grant, err := NewWorkspace(workspace)
	if err != nil {
		return nil, err
	}
	operator, err := grant.NewConfinedBashOperator()
	if err != nil {
		_ = grant.Close()
	}
	return operator, err
}

// NewConfinedBashOperator creates a read-write Bash operator that uses this
// workspace's directory and guest path. Register it with WithCustomBashOperator.
// Pass an empty cwd to NewBashTool to start at the workspace root, or pass an
// existing host directory within the grant. Keep the workspace open while
// the operator is in use. Mounts that overlap the interpreter's own paths
// (such as /tmp or /usr/bin) are rejected.
func (w *Workspace) NewConfinedBashOperator() (BashOperator, error) {
	if w == nil || w.root == nil {
		return nil, fmt.Errorf("workspace is not configured")
	}
	// Bootstrap paths for the interpreter itself must stay in memory.
	for _, reserved := range []string{"/bin", "/usr/bin", "/home/agent", "/tmp", "/dev"} {
		if w.guestPath == reserved || strings.HasPrefix(w.guestPath, reserved+"/") ||
			strings.HasPrefix(reserved, w.guestPath+"/") {
			return nil, fmt.Errorf("workspace guest path %q overlaps confined Bash path %q", w.guestPath, reserved)
		}
	}

	// Use an allowlist. The upstream default includes commands like help,
	// whose conformance mode consults a host environment variable.
	defaults := gbash.DefaultRegistry()
	registry := commands.NewRegistry()
	for _, name := range strings.Fields("bash cat cp env find grep head ls mkdir mv printenv pwd rm sed sort tail touch tr uniq wc") {
		cmd, ok := defaults.Lookup(name)
		if !ok {
			return nil, fmt.Errorf("confined bash command %q is unavailable", name)
		}
		if err := registry.Register(cmd); err != nil {
			return nil, fmt.Errorf("register confined bash command %q: %w", name, err)
		}
	}

	// Keep the interpreter's own files (for example, /bin and /tmp) in memory.
	// Keep gbash's default policy of denying symlink traversal.
	shell, err := gbash.New(
		gbash.WithRegistry(registry),
		gbash.WithLimitOverrides(policy.Limits{
			MaxStdoutBytes: confinedBashStreamLimit,
			MaxStderrBytes: confinedBashStreamLimit,
		}),
		gbash.WithFileSystem(gbash.MountableFileSystem(gbash.MountableFileSystemOptions{
			WorkingDir: w.guestPath,
			Mounts: []gbfs.MountConfig{{
				MountPoint: w.guestPath,
				Factory: gbfs.FactoryFunc(func(context.Context) (gbfs.FileSystem, error) {
					return bashWorkspace{root: w.root}, nil
				}),
			}},
		})),
	)
	if err != nil {
		return nil, fmt.Errorf("initialize confined bash: %w", err)
	}
	return &confinedBashOperator{workspace: w.hostDir, mount: w.guestPath, root: w.root, shell: shell}, nil
}

func (o *confinedBashOperator) bashToolDescription() string {
	return "The disk workspace is mounted at " + o.mount + ". "
}

// Exec runs a script within the workspace. cwd uses host path syntax, as it
// does in BashOperator. An empty cwd starts at the workspace root.
func (o *confinedBashOperator) Exec(ctx context.Context, cmd, cwd string, timeout *int, opts ...ExecOption) (string, int, error) {
	if err := ctx.Err(); err != nil {
		return "", -1, err
	}
	if cwd == "" {
		cwd = o.workspace
	}
	hostDir, err := filepath.Abs(cwd)
	if err != nil {
		return "", -1, fmt.Errorf("resolve confined bash working directory: %w", err)
	}
	rel, err := filepath.Rel(o.workspace, hostDir)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", -1, fmt.Errorf("bash working directory is outside the workspace")
	}
	guestDir := path.Join("/", filepath.ToSlash(rel))
	workDir := path.Join(o.mount, guestDir)

	var duration time.Duration
	if timeout != nil {
		if *timeout <= 0 {
			return "", -1, context.DeadlineExceeded
		}
		duration = time.Duration(min(int64(*timeout), math.MaxInt64/int64(time.Second))) * time.Second
	}
	options := execOptions{}
	for _, opt := range opts {
		opt(&options)
	}
	env := make(map[string]string, len(options.Env))
	for _, entry := range options.Env {
		key, value, ok := strings.Cut(entry, "=")
		if !ok || key == "" {
			return "", -1, fmt.Errorf("bash environment entries must be in NAME=value form")
		}
		env[key] = value
	}

	// gbash initializes the requested work directory if it is missing.
	// Check it first so a hook can only select an existing directory.
	workspace := bashWorkspace{root: o.root}
	resolved, err := workspace.Realpath(ctx, guestDir)
	if err != nil {
		return "", -1, fmt.Errorf("open bash working directory: %w", err)
	}
	if resolved != guestDir {
		return "", -1, fmt.Errorf("bash working directory uses a filesystem link: %s", workDir)
	}
	info, err := workspace.Stat(ctx, guestDir)
	if err != nil {
		return "", -1, fmt.Errorf("open bash working directory: %w", err)
	}
	if !info.IsDir() {
		return "", -1, fmt.Errorf("bash working directory is not a directory: %s", workDir)
	}
	session, err := o.shell.NewSession(ctx)
	if err != nil {
		return "", -1, fmt.Errorf("open confined bash session: %w", err)
	}
	var capture confinedBashCapture
	stdout := confinedBashStream{capture: &capture, remaining: confinedBashStreamLimit}
	stderr := confinedBashStream{capture: &capture, remaining: confinedBashStreamLimit}
	result, err := session.Exec(ctx, &gbash.ExecutionRequest{
		Script:  cmd,
		Env:     env,
		WorkDir: workDir,
		Timeout: duration,
		Stdout:  &stdout,
		Stderr:  &stderr,
	})
	if result == nil {
		return "", -1, err
	}
	// gbash adds control messages to its result after the stream writes finish.
	if result.ControlStderr != "" {
		fmt.Fprintln(&stderr, result.ControlStderr)
	}
	output := capture.String()
	if result.StdoutTruncated || result.StderrTruncated {
		output += "\n\n[Output incomplete: the interpreter capture limit was exceeded.]"
	}
	if result.TimedOut {
		return output, result.ExitCode, context.DeadlineExceeded
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return output, result.ExitCode, ctxErr
	}
	return output, result.ExitCode, err
}

// confinedBashCapture keeps both streams in write order while each writer
// enforces its own byte limit.
type confinedBashCapture struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (c *confinedBashCapture) String() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.buf.String()
}

type confinedBashStream struct {
	capture   *confinedBashCapture
	remaining int
}

func (s *confinedBashStream) Write(p []byte) (int, error) {
	s.capture.mu.Lock()
	defer s.capture.mu.Unlock()
	n := min(len(p), s.remaining)
	s.capture.buf.Write(p[:n])
	s.remaining -= n
	// Consume overflow without stopping the command. gbash reports clipping.
	return len(p), nil
}
