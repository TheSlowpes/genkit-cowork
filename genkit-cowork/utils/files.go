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

package utils

import (
	"context"
	"io"
	"io/fs"
	"os"
)

// FileOperator reads agent definitions and skills using native paths.
// ReadDir returns entries in filename order.
type FileOperator interface {
	Open(context.Context, string) (io.ReadCloser, error)
	ReadDir(context.Context, string) ([]fs.DirEntry, error)
	Stat(context.Context, string) (fs.FileInfo, error)
	Lstat(context.Context, string) (fs.FileInfo, error)
}

// LocalFiles checks cancellation before each local filesystem operation.
type LocalFiles struct{}

func (LocalFiles) Open(ctx context.Context, path string) (io.ReadCloser, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return os.Open(path)
}

func (LocalFiles) ReadDir(ctx context.Context, path string) ([]fs.DirEntry, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return os.ReadDir(path)
}

func (LocalFiles) Stat(ctx context.Context, path string) (fs.FileInfo, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return os.Stat(path)
}

func (LocalFiles) Lstat(ctx context.Context, path string) (fs.FileInfo, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return os.Lstat(path)
}
