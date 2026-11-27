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
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"strings"
	"time"

	gbfs "github.com/ewhauser/gbash/fs"
	"golang.org/x/sys/unix"
)

// bashWorkspace adapts gbash's mount-relative paths to the directory handle
// held by the operator. gbash's path-backed factory reopens the host directory
// by name. Here both new sessions and filesystem operations use the same root.
type bashWorkspace struct {
	root *os.Root
}

func (w bashWorkspace) Open(ctx context.Context, name string) (gbfs.File, error) {
	return w.OpenFile(ctx, name, os.O_RDONLY, 0)
}

func (w bashWorkspace) OpenFile(ctx context.Context, name string, flags int, mode fs.FileMode) (gbfs.File, error) {
	file, info, err := w.openFile(ctx, name, flags, mode)
	if err != nil {
		return nil, err
	}
	if flags&os.O_WRONLY == 0 && info.Mode().IsRegular() && info.Size() > gbfs.DefaultHostMaxFileReadBytes {
		_ = file.Close()
		return nil, fmt.Errorf("workspace file exceeds the %d-byte read limit", gbfs.DefaultHostMaxFileReadBytes)
	}
	return file, nil
}

// openFile checks the rooted descriptor for both content access and metadata
// updates. Only content access applies the read size limit.
func (w bashWorkspace) openFile(ctx context.Context, name string, flags int, mode fs.FileMode) (*os.File, fs.FileInfo, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	rel := bashWorkspacePath(name)
	// Reject special files before open; nonblocking open and fstat also
	// avoid waiting on a FIFO if an entry changes between the two calls.
	if info, err := w.root.Stat(rel); err == nil && !info.Mode().IsRegular() && !info.IsDir() {
		return nil, nil, fs.ErrPermission
	}
	file, err := w.root.OpenFile(rel, flags|unix.O_NONBLOCK, mode.Perm())
	if err != nil {
		return nil, nil, err
	}
	info, err := file.Stat()
	if err == nil && !info.Mode().IsRegular() && !info.IsDir() {
		err = fs.ErrPermission
	}
	if err != nil {
		_ = file.Close()
		return nil, nil, err
	}
	return file, info, nil
}

func (w bashWorkspace) Stat(_ context.Context, name string) (fs.FileInfo, error) {
	return w.root.Stat(bashWorkspacePath(name))
}

func (w bashWorkspace) Lstat(_ context.Context, name string) (fs.FileInfo, error) {
	return w.root.Lstat(bashWorkspacePath(name))
}

func (w bashWorkspace) ReadDir(ctx context.Context, name string) ([]fs.DirEntry, error) {
	dir, err := w.root.OpenRoot(bashWorkspacePath(name))
	if err != nil {
		return nil, err
	}
	defer dir.Close()
	file, err := dir.Open(".")
	if err != nil {
		return nil, err
	}
	defer file.Close()
	names, err := file.Readdirnames(-1)
	if err != nil {
		return nil, err
	}
	entries := make([]fs.DirEntry, 0, len(names))
	for _, name := range names {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// DirEntry.Info from os.File.ReadDir can stat by pathname later.
		// Capture metadata through the opened directory instead.
		info, err := dir.Lstat(name)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		entries = append(entries, fs.FileInfoToDirEntry(info))
	}
	return entries, nil
}

func (w bashWorkspace) Readlink(_ context.Context, name string) (string, error) {
	target, err := w.root.Readlink(bashWorkspacePath(name))
	if path.IsAbs(target) {
		return "", fs.ErrPermission
	}
	return target, err
}

func (w bashWorkspace) Realpath(ctx context.Context, name string) (string, error) {
	resolved := "/"
	pending := bashWorkspacePath(name)
	links := 0
	for pending != "" {
		part, rest, _ := strings.Cut(pending, "/")
		pending = rest
		switch part {
		case "", ".":
			continue
		case "..":
			if resolved == "/" {
				return "", fs.ErrPermission
			}
			resolved = path.Dir(resolved)
			continue
		}
		next := path.Join(resolved, part)
		info, err := w.Lstat(ctx, next)
		if err != nil {
			return "", err
		}
		if info.Mode()&fs.ModeSymlink == 0 {
			if pending != "" && !info.IsDir() {
				return "", unix.ENOTDIR
			}
			resolved = next
			continue
		}
		links++
		if links > 8 {
			return "", unix.ELOOP
		}
		target, err := w.Readlink(ctx, next)
		if err != nil {
			return "", err
		}
		pending = target + "/" + pending
	}
	return resolved, nil
}

func (w bashWorkspace) Symlink(_ context.Context, target, name string) error {
	if path.IsAbs(target) {
		return fs.ErrPermission
	}
	return w.root.Symlink(target, bashWorkspacePath(name))
}

func (w bashWorkspace) Link(_ context.Context, oldName, newName string) error {
	return w.root.Link(bashWorkspacePath(oldName), bashWorkspacePath(newName))
}

func (w bashWorkspace) Chown(context.Context, string, uint32, uint32, bool) error {
	return fs.ErrPermission
}

func (w bashWorkspace) Chmod(ctx context.Context, name string, mode fs.FileMode) error {
	file, _, err := w.openFile(ctx, name, os.O_RDONLY, 0)
	if err != nil {
		return err
	}
	defer file.Close()
	// Copy ordinary permissions only, even when cp asks to preserve the mode.
	return file.Chmod(mode.Perm())
}

func (w bashWorkspace) Chtimes(ctx context.Context, name string, atime, mtime time.Time) error {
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

func (w bashWorkspace) Lchtimes(_ context.Context, name string, atime, mtime time.Time) error {
	base := path.Base(name)
	if base == "/" || base == "." || base == ".." {
		return fs.ErrInvalid
	}
	parent, err := w.root.OpenFile(bashWorkspacePath(path.Dir(name)), unix.O_DIRECTORY|unix.O_NONBLOCK, 0)
	if err != nil {
		return err
	}
	defer parent.Close()
	return unix.UtimesNanoAt(int(parent.Fd()), base, []unix.Timespec{
		unix.NsecToTimespec(atime.UnixNano()), unix.NsecToTimespec(mtime.UnixNano()),
	}, unix.AT_SYMLINK_NOFOLLOW)
}

func (w bashWorkspace) MkdirAll(_ context.Context, name string, mode fs.FileMode) error {
	return w.root.MkdirAll(bashWorkspacePath(name), mode.Perm())
}

func (w bashWorkspace) Remove(_ context.Context, name string, recursive bool) error {
	if recursive {
		return w.root.RemoveAll(bashWorkspacePath(name))
	}
	return w.root.Remove(bashWorkspacePath(name))
}

func (w bashWorkspace) Rename(_ context.Context, oldName, newName string) error {
	return w.root.Rename(bashWorkspacePath(oldName), bashWorkspacePath(newName))
}

// The parent mount handles cwd. It calls the child with mount-relative paths.
func (w bashWorkspace) Getwd() string { return "/" }

func (w bashWorkspace) Chdir(name string) error {
	if bashWorkspacePath(name) != "." {
		return fs.ErrInvalid
	}
	return nil
}

func bashWorkspacePath(name string) string {
	name = strings.TrimPrefix(name, "/")
	if name == "" {
		return "."
	}
	return name
}
