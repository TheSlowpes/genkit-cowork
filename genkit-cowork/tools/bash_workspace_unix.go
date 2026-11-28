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

//go:build linux || darwin

package tools

import (
	"context"
	"io/fs"
	"os"
	"path"
	"time"

	"golang.org/x/sys/unix"
)

const bashWorkspaceOpenFlags = unix.O_NONBLOCK

func (w bashWorkspace) Chmod(ctx context.Context, name string, mode fs.FileMode) error {
	if w.readOnly {
		return fs.ErrPermission
	}
	file, _, err := w.openFile(ctx, name, os.O_RDONLY, 0)
	if err != nil {
		return err
	}
	defer file.Close()
	// Copy ordinary permissions only, even when cp asks to preserve the mode.
	return bashWorkspaceFileError(file.Chmod(mode.Perm()))
}

func (w bashWorkspace) Chtimes(ctx context.Context, name string, atime, mtime time.Time) error {
	if w.readOnly {
		return fs.ErrPermission
	}
	// Require a readable descriptor so the type check and update apply to
	// the same file. Do not fall back to updating by path.
	file, _, err := w.openFile(ctx, name, os.O_RDONLY, 0)
	if err != nil {
		return err
	}
	defer file.Close()
	return unix.Futimes(int(file.Fd()), []unix.Timeval{
		unix.NsecToTimeval(atime.UnixNano()), unix.NsecToTimeval(mtime.UnixNano()),
	})
}

// Lchtimes updates timestamps relative to the rooted parent without following
// the final path component.
func (w bashWorkspace) Lchtimes(ctx context.Context, name string, atime, mtime time.Time) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if w.readOnly {
		return fs.ErrPermission
	}
	base := path.Base(name)
	if base == "/" || base == "." || base == ".." {
		return fs.ErrInvalid
	}
	parentName, err := bashWorkspacePath(path.Dir(name))
	if err != nil {
		return err
	}
	parent, err := w.root.OpenFile(parentName, unix.O_DIRECTORY|unix.O_NONBLOCK, 0)
	if err != nil {
		return err
	}
	defer parent.Close()
	return unix.UtimesNanoAt(int(parent.Fd()), base, []unix.Timespec{
		unix.NsecToTimespec(atime.UnixNano()), unix.NsecToTimespec(mtime.UnixNano()),
	}, unix.AT_SYMLINK_NOFOLLOW)
}
