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
	"context"
	"io/fs"
	"time"
)

const bashWorkspaceOpenFlags = 0

// Chmod updates the Windows read-only attribute through the rooted handle.
func (w bashWorkspace) Chmod(ctx context.Context, name string, mode fs.FileMode) error {
	if w.readOnly {
		return fs.ErrPermission
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	rel, err := bashWorkspacePath(name)
	if err != nil {
		return err
	}
	return w.root.Chmod(rel, mode.Perm())
}

func (w bashWorkspace) Chtimes(ctx context.Context, name string, atime, mtime time.Time) error {
	if w.readOnly {
		return fs.ErrPermission
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	rel, err := bashWorkspacePath(name)
	if err != nil {
		return err
	}
	return w.root.Chtimes(rel, atime, mtime)
}

// Lchtimes rejects link timestamp updates because os.Root has no Windows
// operation that updates a link's timestamps without following it.
func (w bashWorkspace) Lchtimes(context.Context, string, time.Time, time.Time) error {
	return fs.ErrPermission
}
