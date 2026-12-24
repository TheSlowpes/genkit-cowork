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
	"crypto/rand"
	"errors"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ewhauser/gbash"
	"github.com/ewhauser/gbash/commands"
	gbfs "github.com/ewhauser/gbash/fs"
	"github.com/ewhauser/gbash/shell/analysis"
	"github.com/ewhauser/gbash/shell/syntax"
)

const (
	confinedBashTimeout     = 30 * time.Second
	confinedBashStepLimit   = 5_000
	confinedBashOutputLimit = 1 << 20
	confinedBashCommands    = "cat cp grep head ls mkdir mv printenv pwd rm sed sort tail touch tr uniq wc"
)

var (
	bashTimeout     = &bashInterruption{"timeout", context.DeadlineExceeded, 124}
	bashCanceled    = &bashInterruption{"canceled", context.Canceled, 130}
	bashStepLimit   = &bashInterruption{"step_limit", errors.New("Bash interpreter step limit reached"), 126}
	bashOutputLimit = &bashInterruption{"output_limit", errors.New("Bash output byte limit reached"), 125}
	bashSelect      = &bashInterruption{"unsupported_syntax", errors.New("Bash select is unsupported"), 126}
)

type confinedBashOperator struct {
	workspace   string
	mount       string
	root        *os.Root
	shellOpts   []gbash.Option
	description string
}

// NewConfinedBashOperator grants a Bash operator read and write access to a
// disk directory on Linux, macOS, or Windows. Use it with WithCustomBashOperator.
// Pass the workspace directory, or a subdirectory, to NewBashTool.
// The grant stays bound to the directory opened at construction. On Windows
// the open handle also prevents the directory itself from being renamed.
//
// Scripts see the grant at the default guest mount, /workspace. Each call
// starts a fresh shell with virtual environment defaults and any explicit
// overrides. It supports Bash syntax, including subshells, and selected Go
// commands. The separate bash command, host processes, and network access are
// unavailable. The operator runs in process in trusted applications.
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

// NewConfinedBashOperator creates a Bash operator that uses this workspace's
// main directory and any additional mounts. Register it with WithCustomBashOperator.
// Pass an empty cwd to NewBashTool to start at the workspace root, or pass an
// existing host directory within the grant. Keep the workspace open while
// the operator is in use. Mounts that overlap the interpreter's own paths
// (such as /tmp or /usr/bin) are rejected.
func (w *Workspace) NewConfinedBashOperator() (BashOperator, error) {
	if w == nil || w.root == nil {
		return nil, fmt.Errorf("workspace is not configured")
	}
	mounts, err := w.bashMounts()
	if err != nil {
		return nil, err
	}

	// Exclude commands that buffer output from other commands before forwarding
	// it, and commands such as help that consult the host environment.
	defaults := gbash.DefaultRegistry()
	registry := commands.NewRegistry()
	for _, name := range strings.Fields(confinedBashCommands) {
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
	shellOpts := []gbash.Option{
		gbash.WithRegistry(registry),
		gbash.WithFileSystem(gbash.MountableFileSystem(gbash.MountableFileSystemOptions{
			WorkingDir: w.guestPath,
			Mounts:     mounts,
		})),
	}
	return &confinedBashOperator{
		workspace:   w.hostDir,
		mount:       w.guestPath,
		root:        w.root,
		shellOpts:   shellOpts,
		description: strings.TrimSpace(w.pathDescription()),
	}, nil
}

func (o *confinedBashOperator) bashToolDescription() string {
	return fmt.Sprintf("%s "+
		"Runs confined Bash syntax, builtins, and subshells without host binaries, host environment inheritance, or network access. "+
		"Available commands: %s. For example, use sed -n '2p' file | head -c 80. "+
		"Use source ./script.sh instead of nested bash, printenv instead of env, and the find tool if registered instead of shell find. "+
		"Execution stops after %d seconds, %d interpreter steps, or %s of combined captured stdout and stderr. "+
		"A positive timeout can shorten the time limit. "+
		"If a complete transcript was retained, use workspace read with fullOutputPath. ",
		o.description, confinedBashCommands, int(confinedBashTimeout/time.Second), confinedBashStepLimit, FormatSize(confinedBashOutputLimit))
}

// retainBashTranscript always writes at the main workspace root, regardless
// of the script's working directory. Exclusive creation prevents overwrites.
func (o *confinedBashOperator) retainBashTranscript(ctx context.Context, output string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	name := ".cowork-bash-" + rand.Text() + ".log"
	file, err := o.root.OpenFile(name, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return "", err
	}
	if err := writeBashTranscript(ctx, file, output); err != nil {
		_ = o.root.Remove(name)
		return "", err
	}
	return path.Join(o.mount, name), nil
}

func (w *Workspace) bashMounts() ([]gbfs.MountConfig, error) {
	mounts := make([]gbfs.MountConfig, 0, len(w.mounts)+1)
	for _, mount := range slices.Concat([]workspaceMount{w.workspaceMount}, w.mounts) {
		// Bootstrap paths for the interpreter itself must stay in memory.
		for _, reserved := range []string{"/bin", "/usr/bin", "/home/agent", "/tmp", "/dev"} {
			if guestPathsOverlap(mount.guestPath, reserved) {
				return nil, fmt.Errorf("workspace guest path %q overlaps confined Bash path %q", mount.guestPath, reserved)
			}
		}
		mounts = append(mounts, gbfs.MountConfig{
			MountPoint: mount.guestPath,
			Factory: gbfs.FactoryFunc(func(context.Context) (gbfs.FileSystem, error) {
				return bashWorkspace{root: mount.root, readOnly: mount.readOnly}, nil
			}),
		})
	}
	return mounts, nil
}

// Exec runs a script within the workspace. cwd uses host path syntax, as it
// does in BashOperator. An empty cwd starts at the workspace root.
func (o *confinedBashOperator) Exec(ctx context.Context, cmd, cwd string, timeout *int, opts ...ExecOption) (string, int, error) {
	if stop := confinedBashStop(ctx); stop != nil {
		return "", stop.exitCode, stop
	}
	duration := confinedBashTimeout
	if timeout != nil {
		if *timeout <= 0 {
			return "", bashTimeout.exitCode, bashTimeout
		}
		duration = time.Duration(min(*timeout, int(confinedBashTimeout/time.Second))) * time.Second
	}
	ctx, endTimeout := context.WithTimeoutCause(ctx, duration, bashTimeout)
	defer endTimeout()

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
	if err := o.checkWorkDir(ctx, guestDir, workDir); err != nil {
		if stop := confinedBashStop(ctx); stop != nil {
			return "", stop.exitCode, stop
		}
		return "", -1, err
	}
	ctx, stopExecution := context.WithCancelCause(ctx)
	defer stopExecution(nil)
	var steps atomic.Int64
	observer := analysis.ObserverFunc(func(state analysis.Context, event analysis.Event) {
		if _, ok := event.(analysis.StatementEnter); !ok {
			return
		}
		if steps.Add(1) > confinedBashStepLimit {
			stopExecution(bashStepLimit)
			return
		}
		// gbash's select input loop does not cooperate with cancellation.
		// Stop before dispatching the statement, including in sourced scripts.
		if loop, ok := state.Statement().Cmd.(*syntax.ForClause); ok && loop.Select {
			stopExecution(bashSelect)
		}
	})
	// gbash's in-process subshells inherit the observer. Give each tool call
	// its own counter and stop cause.
	shell, err := gbash.New(append([]gbash.Option{gbash.WithAnalysisObserver(observer)}, o.shellOpts...)...)
	if err != nil {
		return "", -1, fmt.Errorf("initialize confined bash: %w", err)
	}
	capture := confinedBashCapture{stop: stopExecution}
	result, err := shell.Run(ctx, &gbash.ExecutionRequest{
		Script:  cmd,
		Env:     env,
		WorkDir: workDir,
		Stdout:  &capture,
		Stderr:  &capture,
	})
	output := capture.String()
	if stop := confinedBashStop(ctx); stop != nil {
		return output, stop.exitCode, stop
	}
	if result == nil {
		return output, -1, err
	}
	return output, result.ExitCode, err
}

func (o *confinedBashOperator) checkWorkDir(ctx context.Context, guestDir, workDir string) error {
	workspace := bashWorkspace{root: o.root}
	resolved, err := workspace.Realpath(ctx, guestDir)
	if err != nil {
		return fmt.Errorf("open bash working directory: %w", err)
	}
	if resolved != guestDir {
		return fmt.Errorf("bash working directory uses a filesystem link: %s", workDir)
	}
	info, err := workspace.Stat(ctx, guestDir)
	if err != nil {
		return fmt.Errorf("open bash working directory: %w", err)
	}
	if !info.IsDir() {
		return fmt.Errorf("bash working directory is not a directory: %s", workDir)
	}
	return nil
}

// confinedBashStop preserves the first limit reached or the caller's cancellation.
func confinedBashStop(ctx context.Context) *bashInterruption {
	var stop *bashInterruption
	switch {
	case errors.As(context.Cause(ctx), &stop):
		return stop
	case ctx.Err() == context.DeadlineExceeded:
		return bashTimeout
	case ctx.Err() == context.Canceled:
		return bashCanceled
	default:
		return nil
	}
}

// confinedBashCapture keeps both streams in write order and stops execution on
// the first write that would exceed their shared limit.
type confinedBashCapture struct {
	mu   sync.Mutex
	buf  bytes.Buffer
	stop context.CancelCauseFunc
}

func (c *confinedBashCapture) String() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.buf.String()
}

func (c *confinedBashCapture) Write(p []byte) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	n := min(len(p), confinedBashOutputLimit-c.buf.Len())
	c.buf.Write(p[:n])
	if n < len(p) {
		c.stop(bashOutputLimit)
		return n, bashOutputLimit
	}
	return n, nil
}
