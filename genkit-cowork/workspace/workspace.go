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

// Package workspace loads trusted agent definitions with context and packaged
// skills. It applies host policy separately to chat and heartbeat reviews.
package workspace

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/plugins/skills"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/utils"
)

// Definition describes the agent's role independently of host permissions and storage.
type Definition struct {
	// Instructions contains the Markdown for flows.SystemPromptOptions.CustomPrompt.
	Instructions string
	// HeartbeatPrompt contains the optional review instructions from heartbeat.md.
	HeartbeatPrompt string
	Settings        Settings
	// ContextFiles holds direct Markdown documents in ascending filename order.
	ContextFiles []flows.ContextFile
	skillsDir    string
	files        utils.FileOperator
}

// LoadOption configures how the host loads a definition.
type LoadOption func(*loadOptions)

type loadOptions struct {
	contextLimit int64
	files        utils.FileOperator
}

// WithFileOperator selects the reader for definition files and packaged skills.
func WithFileOperator(files utils.FileOperator) LoadOption {
	return func(o *loadOptions) { o.files = files }
}

// Load reads instructions.md and optional agent.yaml, heartbeat.md and context/*.md from dir.
// Use "." to explicitly select the current directory.
func Load(ctx context.Context, dir string, opts ...LoadOption) (Definition, error) {
	options := loadOptions{contextLimit: DefaultContextByteLimit, files: utils.LocalFiles{}}
	for _, opt := range opts {
		opt(&options)
	}
	if dir == "" {
		return Definition{}, fmt.Errorf("specify an agent directory containing instructions.md")
	}
	if options.files == nil {
		return Definition{}, fmt.Errorf("missing file operator")
	}
	instructions, err := readPrompt(ctx, options.files, filepath.Join(dir, "instructions.md"))
	if err != nil {
		return Definition{}, fmt.Errorf("load agent instructions: %w", err)
	}
	files, err := loadContext(ctx, options.files, filepath.Join(dir, "context"), options.contextLimit)
	if err != nil {
		return Definition{}, err
	}
	settings, err := loadSettings(ctx, options.files, filepath.Join(dir, "agent.yaml"))
	if err != nil {
		return Definition{}, err
	}
	skillsDir, err := filepath.Abs(filepath.Join(dir, "skills"))
	if err != nil {
		return Definition{}, fmt.Errorf("resolve skills directory: %w", err)
	}
	def := Definition{
		Instructions: instructions, ContextFiles: files, Settings: settings,
		skillsDir: skillsDir, files: options.files,
	}
	path := filepath.Join(dir, "heartbeat.md")
	if _, err := options.files.Lstat(ctx, path); errors.Is(err, os.ErrNotExist) {
		return def, nil
	} else if err != nil {
		return Definition{}, fmt.Errorf("locate heartbeat instructions: %w", err)
	}
	def.HeartbeatPrompt, err = readPrompt(ctx, options.files, path)
	if err != nil {
		return Definition{}, fmt.Errorf("load heartbeat instructions: %w", err)
	}
	return def, nil
}

func readPrompt(ctx context.Context, files utils.FileOperator, path string) (string, error) {
	f, err := files.Open(ctx, path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	data, err := io.ReadAll(f)
	if err != nil {
		return "", fmt.Errorf("%s: %w", path, err)
	}
	text := string(data)
	if strings.TrimSpace(text) == "" {
		return "", fmt.Errorf("%s: instructions must not be blank", path)
	}
	return text, nil
}

// DefineSkillTool registers resolve-skill for the selected definition when
// agent.yaml permits it and at least one valid skill is available. An omitted
// allowlist permits all local skills. Call only if the host permits the tool,
// and add its name to ChatConfig defaults only when the returned tool is non-nil.
func (d Definition) DefineSkillTool(ctx context.Context, g *genkit.Genkit, allowed ...string) (ai.Tool, error) {
	if d.skillsDir == "" || (d.Settings.Tools != nil && !slices.Contains(d.Settings.Tools, skills.ResolverName)) {
		return nil, nil
	}
	s := skills.Skills{SkillsDir: d.skillsDir, AllowedSkills: allowed, Files: d.files}
	return s.DefineFromDir(ctx, g)
}
