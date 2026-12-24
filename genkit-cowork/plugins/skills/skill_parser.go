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

package skills

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"path/filepath"
	"strings"
	"unicode"

	"gopkg.in/yaml.v3"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/utils"
)

const skillFileName = "SKILL.md"

// parseSkillMetadata reads a SKILL.md file at the given directory path,
// extracts the YAML frontmatter block, and returns a populated SkillDefinition.
//
// It expects the file to start with a "---" delimiter line, followed by
// YAML content, and closed by a second "---" line. Discovery stops at the
// first non-space character of the body. SkillTool loads the body on demand.
//
// Returns an error if:
//   - The file cannot be opened
//   - No valid frontmatter block is found
//   - The YAML is malformed
//   - Required fields (name, description) are missing
func parseSkillMetadata(ctx context.Context, op utils.FileOperator, dir string) (*SkillDefinition, error) {
	path := filepath.Join(dir, skillFileName)

	file, err := op.Open(ctx, path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	defer file.Close()

	// Extract the raw YAML between the two "---" delimiters.
	reader := bufio.NewReader(file)
	raw, err := extractFrontMatter(reader)
	if err != nil {
		return nil, fmt.Errorf("extract frontmatter from %s: %w", path, err)
	}

	var meta SkillDefinition
	if err := yaml.Unmarshal([]byte(raw), &meta); err != nil {
		return nil, fmt.Errorf("parse YAML in %s: %w", path, err)
	}

	// Validate required fields
	if err := validateSkillMeta(&meta, path); err != nil {
		return nil, err
	}
	for {
		r, _, err := reader.ReadRune()
		if err == io.EOF {
			return nil, fmt.Errorf("skill body is empty in %s", path)
		}
		if err != nil {
			return nil, err
		}
		if !unicode.IsSpace(r) {
			break
		}
	}

	// store the directory so ResolveSkill can load the full content later
	meta.dir = dir

	// store the full contents of the skill folder
	files, err := op.ReadDir(ctx, dir)
	if err != nil {
		return nil, fmt.Errorf("read skill directory %s: %w", dir, err)
	}

	meta.Files = make(map[string]string, len(files))

	for _, file := range files {
		if file.IsDir() {
			subdirPath := filepath.Join(dir, file.Name())
			subFiles, err := op.ReadDir(ctx, subdirPath)
			if err != nil {
				continue
			}
			for _, subFile := range subFiles {
				meta.Files[filepath.Join(file.Name(), subFile.Name())] = filepath.Join(subdirPath, subFile.Name())
			}
		}
		meta.Files[file.Name()] = filepath.Join(dir, file.Name())
	}

	return &meta, nil
}

// extractFrontMatter leaves the reader positioned at the Markdown body.
func extractFrontMatter(reader *bufio.Reader) (string, error) {
	line, err := reader.ReadString('\n')
	if err != nil || strings.TrimSpace(line) != "---" {
		return "", fmt.Errorf("missing opening '---' delimiter")
	}

	var sb strings.Builder

	for {
		line, err := reader.ReadString('\n')
		if err != nil && err != io.EOF {
			return "", err
		}
		if strings.TrimSpace(line) == "---" {
			return sb.String(), nil
		}
		if err == io.EOF {
			return "", fmt.Errorf("frontmatter was never closed with '---' delimiter")
		}
		sb.WriteString(line)
	}
}

func validateSkillMeta(meta *SkillDefinition, path string) error {
	if strings.TrimSpace(meta.Name) == "" {
		return fmt.Errorf("skill at %s is missing required field: name", path)
	}
	if strings.TrimSpace(meta.Description) == "" {
		return fmt.Errorf("skill at %s is missing required field: description", path)
	}
	return nil
}

// loadSkillBody reads the Markdown after frontmatter when the resolver runs.
func loadSkillBody(ctx context.Context, op utils.FileOperator, dir string) (string, error) {
	path := filepath.Join(dir, skillFileName)

	file, err := op.Open(ctx, path)
	if err != nil {
		return "", fmt.Errorf("open %s: %w", path, err)
	}
	defer file.Close()

	reader := bufio.NewReader(file)
	if _, err := extractFrontMatter(reader); err != nil {
		return "", err
	}
	data, err := io.ReadAll(reader)
	if err != nil {
		return "", err
	}
	body := strings.TrimSpace(strings.ReplaceAll(string(data), "\r\n", "\n"))
	if body == "" {
		return "", fmt.Errorf("skill body is empty in %s", path)
	}

	return body, nil
}
