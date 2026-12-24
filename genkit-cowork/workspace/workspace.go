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
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/firebase/genkit/go/ai"
	"github.com/firebase/genkit/go/genkit"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/plugins/skills"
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
}

// LoadOption configures how the host loads a definition.
type LoadOption func(*loadOptions)

type loadOptions struct {
	contextLimit int64
}

// Load reads instructions.md and optional agent.yaml, heartbeat.md and context/*.md from dir.
// Use "." to explicitly select the current directory.
func Load(dir string, opts ...LoadOption) (Definition, error) {
	options := loadOptions{contextLimit: DefaultContextByteLimit}
	for _, opt := range opts {
		opt(&options)
	}
	if dir == "" {
		return Definition{}, fmt.Errorf("specify an agent directory containing instructions.md")
	}
	path := filepath.Join(dir, "instructions.md")
	data, err := os.ReadFile(path)
	if err != nil {
		return Definition{}, fmt.Errorf("load agent instructions: %w", err)
	}
	instructions := string(data)
	if strings.TrimSpace(instructions) == "" {
		return Definition{}, fmt.Errorf("%s: agent instructions must not be blank", path)
	}
	files, err := loadContext(filepath.Join(dir, "context"), options.contextLimit)
	if err != nil {
		return Definition{}, err
	}
	settings, err := loadSettings(filepath.Join(dir, "agent.yaml"))
	if err != nil {
		return Definition{}, err
	}
	skillsDir, err := filepath.Abs(filepath.Join(dir, "skills"))
	if err != nil {
		return Definition{}, fmt.Errorf("resolve skills directory: %w", err)
	}
	def := Definition{Instructions: instructions, ContextFiles: files, Settings: settings, skillsDir: skillsDir}
	path = filepath.Join(dir, "heartbeat.md")
	if _, err := os.Lstat(path); os.IsNotExist(err) {
		return def, nil
	} else if err != nil {
		return Definition{}, fmt.Errorf("locate heartbeat instructions: %w", err)
	}
	data, err = os.ReadFile(path)
	if err != nil {
		return Definition{}, fmt.Errorf("load heartbeat instructions: %w", err)
	}
	def.HeartbeatPrompt = string(data)
	if strings.TrimSpace(def.HeartbeatPrompt) == "" {
		return Definition{}, fmt.Errorf("%s: heartbeat instructions must not be blank", path)
	}
	return def, nil
}

// DefineSkillTool registers resolve-skill for the selected definition when
// agent.yaml permits it and at least one valid skill is available. An omitted
// allowlist permits all local skills. Call only if the host permits the tool,
// and add its name to ChatConfig defaults only when the returned tool is non-nil.
func (d Definition) DefineSkillTool(g *genkit.Genkit, allowed ...string) (ai.Tool, error) {
	if d.skillsDir == "" || (d.Settings.Tools != nil && !slices.Contains(d.Settings.Tools, skills.ResolverName)) {
		return nil, nil
	}
	return skills.DefineFromDir(g, d.skillsDir, allowed...)
}
