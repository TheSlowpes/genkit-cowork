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

package workspace

import (
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"github.com/firebase/genkit/go/genkit"
	"gopkg.in/yaml.v3"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
)

// Settings holds agent.yaml overrides. Zero values inherit host defaults.
// An empty, non-nil Tools slice disables all tools.
type Settings struct {
	Model    string
	MaxTurns int
	Tools    []string
}

func loadSettings(path string) (Settings, error) {
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return Settings{}, nil
	}
	if err != nil {
		return Settings{}, err
	}
	defer f.Close()
	decoder := yaml.NewDecoder(f)
	var doc yaml.Node
	if err := decoder.Decode(&doc); errors.Is(err, io.EOF) {
		return Settings{}, nil
	} else if err != nil {
		return Settings{}, fmt.Errorf("%s: %w", path, err)
	}
	if err := decoder.Decode(new(yaml.Node)); !errors.Is(err, io.EOF) {
		return Settings{}, fmt.Errorf("%s: expected a single YAML document", path)
	}
	settings, err := decodeSettings(doc.Content[0])
	if err != nil {
		return Settings{}, fmt.Errorf("%s: %w", path, err)
	}
	return settings, nil
}

// Inspect tags before decoding: YAML otherwise accepts fractional integers
// and treats tools: null as an omitted list, restoring host permissions.
func decodeSettings(root *yaml.Node) (Settings, error) {
	var s Settings
	if root.Kind != yaml.MappingNode {
		return s, errors.New("expected a mapping of settings")
	}
	seen := make(map[string]bool)
	for i := 0; i < len(root.Content); i += 2 {
		key, value := root.Content[i].Value, root.Content[i+1]
		if seen[key] {
			return s, fmt.Errorf("duplicate setting %q", key)
		}
		seen[key] = true
		switch key {
		case "model":
			if !validName(value) {
				return s, errors.New("model must be a nonblank string")
			}
			s.Model = value.Value
		case "maxTurns":
			if value.ShortTag() != "!!int" || value.Decode(&s.MaxTurns) != nil || s.MaxTurns <= 0 {
				return s, errors.New("maxTurns must be a positive integer")
			}
		case "tools":
			if value.Kind != yaml.SequenceNode {
				return s, errors.New("tools must be a list of names")
			}
			s.Tools = make([]string, len(value.Content))
			for j, name := range value.Content {
				if !validName(name) || slices.Contains(s.Tools[:j], name.Value) {
					return s, fmt.Errorf("tools[%d] must be a unique nonblank name", j)
				}
				s.Tools[j] = name.Value
			}
		default:
			return s, fmt.Errorf("unknown setting %q", key)
		}
	}
	return s, nil
}

func validName(n *yaml.Node) bool {
	return n.Kind == yaml.ScalarNode && n.ShortTag() == "!!str" && strings.TrimSpace(n.Value) != ""
}

// ChatConfig builds the message flow configuration after host registration.
// The host permits its default model, any additional models and only the
// tools in defaults. The definition supplies the system prompt.
func (d Definition) ChatConfig(g *genkit.Genkit, defaults flows.AgentLoopConfig, additionalModels ...string) (flows.AgentLoopConfig, error) {
	cfg := defaults
	s := d.Settings
	if s.Model != "" {
		if s.Model != defaults.Model && !slices.Contains(additionalModels, s.Model) {
			return flows.AgentLoopConfig{}, fmt.Errorf("agent.yaml: model %q is not permitted", s.Model)
		}
		cfg.Model = s.Model
	}
	if genkit.LookupModel(g, cfg.Model) == nil {
		return flows.AgentLoopConfig{}, fmt.Errorf("agent.yaml: model %q is unavailable", cfg.Model)
	}
	if s.MaxTurns != 0 {
		cfg.MaxTurns = s.MaxTurns
	}
	if s.Tools != nil {
		cfg.Tools = s.Tools
	}
	// Freeze the host-approved selection, including an empty allowlist.
	cfg.Tools = append([]string{}, cfg.Tools...)
	for i, name := range cfg.Tools {
		if !slices.Contains(defaults.Tools, name) || genkit.LookupTool(g, name) == nil {
			return flows.AgentLoopConfig{}, fmt.Errorf("agent.yaml: tools[%d] %q is unavailable or forbidden", i, name)
		}
	}
	guidance := "No tools are available."
	if len(cfg.Tools) > 0 {
		guidance = "Use only these tools: " + strings.Join(cfg.Tools, ", ") + "."
	}
	cfg.SystemPrompt = flows.BuildSystemPrompt(flows.SystemPromptOptions{
		CustomPrompt: d.Instructions,
		AppendPrompt: guidance,
		ContextFiles: d.ContextFiles,
	})
	return cfg, nil
}
