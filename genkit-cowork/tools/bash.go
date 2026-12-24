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
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"time"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/utils"
	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"
)

type execOptions struct {
	Env []string
}

// ExecOption configures command execution behaviour.
type ExecOption func(*execOptions)

type bashToolOptions struct {
	operator      BashOperator
	commandPrefix string
	beforeSpawn   BashSpawnHook
}

// BashToolOption configures a BashTool via functional options.
type BashToolOption func(*bashToolOptions)

// BashOperator abstracts command execution so implementations can be
// swapped for testing, sandboxing, or remote execution.
type BashOperator interface {
	Exec(ctx context.Context, cmd, cwd string, timeout *int, opts ...ExecOption) (string, int, error)
}

// BashSpawnContext carries the command, working directory, and environment
// that will be passed to the BashOperator.
type BashSpawnContext struct {
	Cmd string
	Cwd string
	Env []string
}

// BashSpawnHook allows callers to intercept and modify the spawn context
// before a command is executed.
type BashSpawnHook func(BashSpawnContext) BashSpawnContext

// WithCustomBashOperator injects a custom BashOperator implementation.
// Pass NewHostBashOperator() directly to get the legacy spawn-hook environment
// and automatic host transcripts. Wrapping it still runs the host shell, but
// NewBashTool treats the wrapper as a custom operator.
func WithCustomBashOperator(operator BashOperator) BashToolOption {
	return func(opts *bashToolOptions) {
		opts.operator = operator
	}
}

// WithCommandPrefix prepends a string to every command before execution.
// Useful for environment setup (e.g., "shopt -s expand_aliases").
func WithCommandPrefix(prefix string) BashToolOption {
	return func(opts *bashToolOptions) {
		opts.commandPrefix = prefix
	}
}

// WithBeforeSpawnHook registers a hook to modify the spawn context after
// applying the command prefix. Only the built-in host operator seeds the hook
// with the host shell environment. For a custom operator, supply any needed
// environment values explicitly in the hook.
func WithBeforeSpawnHook(hook BashSpawnHook) BashToolOption {
	return func(opts *bashToolOptions) {
		opts.beforeSpawn = hook
	}
}

// WithCustomEnv supplies NAME=value entries to a BashOperator. The host
// operator uses them as the process environment; the confined operator uses
// them as overrides to its virtual environment.
func WithCustomEnv(env []string) ExecOption {
	return func(opts *execOptions) {
		opts.Env = env
	}
}

// BashToolInput is the schema for the bash tool's input parameters.
type BashToolInput struct {
	Command string `json:"command" jsonschema_description:"Bash command to execute"`
	Timeout *int   `json:"timeout,omitempty" jsonschema_description:"Timeout in seconds (optional)"`
}

// BashToolOutput is the structured result of a bash tool invocation.
type BashToolOutput struct {
	Content  string `json:"content"`
	ExitCode int    `json:"exitCode"`
	// FullOutputPath points to a retained transcript. For confined Bash this is a guest path.
	FullOutputPath string `json:"fullOutputPath,omitempty"`
	// OutputIncomplete reports that the operator stopped the script before it finished.
	OutputIncomplete bool `json:"outputIncomplete,omitempty"`
	// StopReason explains why execution stopped, when OutputIncomplete is true.
	StopReason string `json:"stopReason,omitempty"`
}

// bashInterruption carries a stop reason through the existing BashOperator API.
// The registered tool returns it alongside the preview, since Genkit discards
// the result if the handler returns an error.
type bashInterruption struct {
	reason   string
	cause    error
	exitCode int
}

func (e *bashInterruption) Error() string { return e.cause.Error() }
func (e *bashInterruption) Unwrap() error { return e.cause }

// NewHostBashOperator returns the legacy operator that executes host Bash or,
// on Windows, CMD. Register it with WithCustomBashOperator to run host scripts
// and binaries with the application's permissions and environment.
func NewHostBashOperator() BashOperator {
	return &hostBashOperator{}
}

type hostBashOperator struct{}

func (o *hostBashOperator) Exec(ctx context.Context, cmd, cwd string, timeout *int, opts ...ExecOption) (string, int, error) {
	options := execOptions{}
	for _, opt := range opts {
		opt(&options)
	}

	var cmdCtx context.Context
	var cancel context.CancelFunc

	if timeout != nil {
		cmdCtx, cancel = context.WithTimeout(ctx, time.Duration(*timeout)*time.Second)
	} else {
		cmdCtx, cancel = context.WithCancel(ctx)
	}
	defer cancel()

	shell, shellArg := shellCommand()
	cmdExec := exec.CommandContext(cmdCtx, shell, shellArg, cmd)
	cmdExec.Dir = cwd

	if options.Env != nil {
		cmdExec.Env = options.Env
	}

	var buf bytes.Buffer
	cmdExec.Stdout = &buf
	cmdExec.Stderr = &buf

	err := cmdExec.Run()

	exitCode := 0
	if err != nil {
		if exitErr, ok := err.(*exec.ExitError); ok {
			exitCode = exitErr.ExitCode()
		} else if cmdCtx.Err() == context.DeadlineExceeded {
			return buf.String(), -1, fmt.Errorf("command timed out after %d seconds", *timeout)
		} else if cmdCtx.Err() == context.Canceled {
			return buf.String(), -1, fmt.Errorf("command canceled")
		} else {
			return "", -1, err
		}
	}

	return buf.String(), exitCode, nil
}

// shellCommand returns the shell binary and flag to use for command execution,
// selected based on the current OS.
func shellCommand() (string, string) {
	if runtime.GOOS == "windows" {
		return "cmd", "/C"
	}
	return "bash", "-c"
}

// NewBashTool registers bash with confined execution rooted at cwd.
// An empty cwd grants the application's current directory. The tool opens
// the grant at registration and reports setup errors on invocation.
// Use WithCustomBashOperator(NewHostBashOperator()) to run the host shell.
func NewBashTool(g *genkit.Genkit, cwd string, opts ...BashToolOption) ai.Tool {
	var options bashToolOptions
	for _, opt := range opts {
		opt(&options)
	}

	defaultConfined := options.operator == nil
	var setupErr error
	if defaultConfined {
		root := cwd
		if root == "" {
			root = "."
		}
		options.operator, setupErr = NewConfinedBashOperator(root)
	}
	_, builtInHost := options.operator.(*hostBashOperator)

	description := fmt.Sprintf(
		"Execute a bash command in the current working directory. Returns stdout and stderr. "+
			"Output is truncated to last %d lines or %s (whichever is hit first). ",
		DefaultMaxLines, FormatSize(DefaultMaxBytes),
	)
	if builtInHost {
		description += "If truncated, full output is saved to a temp file. "
	} else if operator, ok := options.operator.(interface{ bashToolDescription() string }); ok {
		description += operator.bashToolDescription()
	}
	description += "Optionally provide a timeout in seconds."

	var retainTranscript func(context.Context, string) (string, error)
	if builtInHost {
		retainTranscript = saveTempOutput
	} else if operator, ok := options.operator.(interface {
		retainBashTranscript(context.Context, string) (string, error)
	}); ok {
		retainTranscript = operator.retainBashTranscript
	}

	return genkit.DefineTool(
		g,
		"bash",
		description,
		func(ctx *ai.ToolContext, input BashToolInput) (BashToolOutput, error) {
			if setupErr != nil {
				return BashToolOutput{}, fmt.Errorf("initialize confined bash tool: %w", setupErr)
			}
			if builtInHost {
				if _, err := os.Stat(cwd); os.IsNotExist(err) {
					return BashToolOutput{}, fmt.Errorf("working directory does not exist: %s", cwd)
				}
			}

			cmd := input.Command
			if options.commandPrefix != "" {
				cmd = options.commandPrefix + "\n" + cmd
			}

			execCwd := cwd
			var execOpts []ExecOption

			if options.beforeSpawn != nil {
				spawnContext := BashSpawnContext{Cmd: cmd, Cwd: execCwd}
				if builtInHost {
					spawnContext.Env = utils.GetShellEnv()
				}
				spawnContext = options.beforeSpawn(spawnContext)
				cmd = spawnContext.Cmd
				execCwd = spawnContext.Cwd
				if len(spawnContext.Env) > 0 {
					execOpts = append(execOpts, WithCustomEnv(spawnContext.Env))
				}
			}

			if defaultConfined && execCwd == cwd {
				// Use the opened grant even if the process working directory changed.
				execCwd = ""
			}
			output, exitCode, execErr := options.operator.Exec(ctx, cmd, execCwd, input.Timeout, execOpts...)

			var stop *bashInterruption
			if errors.As(execErr, &stop) {
				result := processBashOutput(ctx, output, exitCode, nil)
				result.OutputIncomplete = true
				result.StopReason = stop.reason
				result.Content += fmt.Sprintf("\n\n[Output incomplete: %s.]", stop.cause)
				return result, nil
			}
			if execErr != nil {
				var retain func(context.Context, string) (string, error)
				if builtInHost {
					retain = retainTranscript
				}
				result := processBashOutput(ctx, output, exitCode, retain)
				return result, fmt.Errorf("command failed: %w", execErr)
			}
			return processBashOutput(ctx, output, exitCode, retainTranscript), nil
		},
	)
}

// processBashOutput applies tail truncation to command output. When
// retention is enabled, it adds the retained transcript's path to the notice.
func processBashOutput(ctx context.Context, output string, exitCode int, retainTranscript func(context.Context, string) (string, error)) BashToolOutput {
	if output == "" {
		content := "(no output)"
		if exitCode != 0 {
			content += fmt.Sprintf("\n\nCommand exited with code %d", exitCode)
		}
		return BashToolOutput{Content: content, ExitCode: exitCode}
	}

	truncation := TruncateTail(output, nil)
	outputText := truncation.Content
	var fullOutputPath string

	if truncation.Truncated {
		if retainTranscript != nil {
			transcriptPath, err := retainTranscript(ctx, output)
			if err == nil {
				fullOutputPath = transcriptPath
			}
		}

		// Build actionable truncation notice.
		startLine := truncation.TotalLines - truncation.OutputLines + 1
		endLine := truncation.TotalLines

		if truncation.LastLinePartial {
			lastLine := lastLineOf(output)
			lastLineSize := FormatSize(len(lastLine))
			outputText += fmt.Sprintf(
				"\n\n[Showing last %s of line %d (line is %s).",
				FormatSize(truncation.OutputBytes), endLine, lastLineSize,
			)
		} else if truncation.TruncatedBy == "lines" {
			outputText += fmt.Sprintf(
				"\n\n[Showing lines %d-%d of %d.",
				startLine, endLine, truncation.TotalLines,
			)
		} else {
			outputText += fmt.Sprintf(
				"\n\n[Showing lines %d-%d of %d (%s limit).",
				startLine, endLine, truncation.TotalLines, FormatSize(DefaultMaxBytes),
			)
		}

		if fullOutputPath != "" {
			outputText += fmt.Sprintf(" Full output: %s]", fullOutputPath)
		} else {
			outputText += "]"
		}
	}

	if exitCode != 0 {
		outputText += fmt.Sprintf("\n\nCommand exited with code %d", exitCode)
	}

	return BashToolOutput{
		Content:        outputText,
		ExitCode:       exitCode,
		FullOutputPath: fullOutputPath,
	}
}

// saveTempOutput writes content to a temporary file and returns its path.
// Uses os.CreateTemp which works across platforms (Linux, macOS, Windows).
func saveTempOutput(ctx context.Context, content string) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	id := make([]byte, 8)
	if _, err := rand.Read(id); err != nil {
		return "", err
	}
	name := fmt.Sprintf("cowork-bash-%s-*.log", hex.EncodeToString(id))

	f, err := os.CreateTemp("", name)
	if err != nil {
		return "", fmt.Errorf("failed to create temp file: %w", err)
	}
	if err := writeBashTranscript(ctx, f, content); err != nil {
		_ = os.Remove(f.Name())
		return "", fmt.Errorf("failed to write temp file: %w", err)
	}

	// Return a clean, absolute path.
	absPath, err := filepath.Abs(f.Name())
	if err != nil {
		return f.Name(), nil
	}
	return absPath, nil
}

// writeBashTranscript takes ownership of file so callers can remove a partial
// transcript after it is closed, including on Windows.
func writeBashTranscript(ctx context.Context, file *os.File, content string) (err error) {
	defer func() { err = errors.Join(err, file.Close(), ctx.Err()) }()
	for len(content) > 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		chunk := min(len(content), 32<<10)
		if _, err := file.WriteString(content[:chunk]); err != nil {
			return err
		}
		content = content[chunk:]
	}
	return nil
}

// lastLineOf returns the last line of a string without allocating a full
// split. Returns the whole string if there are no newlines.
func lastLineOf(s string) string {
	for i := len(s) - 1; i >= 0; i-- {
		if s[i] == '\n' {
			return s[i+1:]
		}
	}
	return s
}
