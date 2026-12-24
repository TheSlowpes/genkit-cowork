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
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"path/filepath"
	"strings"

	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
	"github.com/TheSlowpes/genkit-cowork/genkit-cowork/utils"
)

// DefaultContextByteLimit allows 64 KiB of context file contents per definition.
const DefaultContextByteLimit = 64 << 10

// WithContextByteLimit sets the combined byte limit for context file contents.
// Zero permits only empty files. A negative limit makes Load fail.
func WithContextByteLimit(limit int64) LoadOption {
	return func(o *loadOptions) { o.contextLimit = limit }
}

func loadContext(ctx context.Context, op utils.FileOperator, dir string, limit int64) ([]flows.ContextFile, error) {
	if limit < 0 {
		return nil, fmt.Errorf("context byte limit must be nonnegative, got %d", limit)
	}
	// ReadDir returns entries sorted by filename.
	entries, err := op.ReadDir(ctx, dir)
	if errors.Is(err, fs.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("load agent context: %w", err)
	}
	var files []flows.ContextFile
	remaining := limit
	for _, entry := range entries {
		name := entry.Name()
		if entry.IsDir() || !strings.EqualFold(filepath.Ext(name), ".md") {
			continue
		}
		path := filepath.Join(dir, name)
		if !entry.Type().IsRegular() {
			return nil, fmt.Errorf("%s: expected a regular Markdown file", path)
		}
		data, err := readContextFile(ctx, op, path, remaining)
		if err != nil {
			return nil, fmt.Errorf("load agent context %s: %w", path, err)
		}
		remaining -= int64(len(data))
		if remaining < 0 {
			return nil, fmt.Errorf("%s: combined context exceeds %d bytes", path, limit)
		}
		files = append(files, flows.ContextFile{Path: name, Content: string(data)})
	}
	return files, nil
}

func readContextFile(ctx context.Context, op utils.FileOperator, path string, remaining int64) ([]byte, error) {
	f, err := op.Open(ctx, path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	// Read one extra byte to distinguish an exact fit from overflow.
	return io.ReadAll(io.LimitReader(f, min(remaining, math.MaxInt64-1)+1))
}
