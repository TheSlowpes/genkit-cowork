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

// Package workspace loads a trusted agent definition chosen by the host.
package workspace

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// Definition describes the agent's role independently of host permissions and storage.
type Definition struct {
	// Instructions contains the Markdown for flows.SystemPromptOptions.CustomPrompt.
	Instructions string
}

// Load reads instructions.md from dir. Use "." to explicitly select the current directory.
func Load(dir string) (Definition, error) {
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
	return Definition{Instructions: instructions}, nil
}
