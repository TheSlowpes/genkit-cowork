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

//go:build linux || darwin || windows

package tools

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
	"syscall"

	gbfs "github.com/ewhauser/gbash/fs"
)

// bashWorkspace adapts gbash's mount-relative paths to an open directory
// handle and enforces the mount's access. Each session uses the same root.
type bashWorkspace struct {
	root     *os.Root
	readOnly bool
}

func (w bashWorkspace) Open(ctx context.Context, name string) (gbfs.File, error) {
	return w.OpenFile(ctx, name, os.O_RDONLY, 0)
}

func (w bashWorkspace) OpenFile(ctx context.Context, name string, flags int, mode fs.FileMode) (gbfs.File, error) {
	if w.readOnly && flags&(os.O_WRONLY|os.O_RDWR|os.O_APPEND|os.O_CREATE|os.O_TRUNC) != 0 {
		return nil, fs.ErrPermission
	}
	file, info, err := w.openFile(ctx, name, flags, mode)
	if err != nil {
		return nil, err
	}
	if flags&os.O_WRONLY == 0 && info.Mode().IsRegular() && info.Size() > gbfs.DefaultHostMaxFileReadBytes {
		_ = file.Close()
		return nil, fmt.Errorf("workspace file exceeds the %d-byte read limit", gbfs.DefaultHostMaxFileReadBytes)
	}
	return bashWorkspaceFile{file: file}, nil
}

// openFile checks the rooted descriptor for both content access and metadata
// updates. Only content access applies the read size limit.
func (w bashWorkspace) openFile(ctx context.Context, name string, flags int, mode fs.FileMode) (*os.File, fs.FileInfo, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	rel, err := bashWorkspacePath(name)
	if err != nil {
		return nil, nil, err
	}
	// Reject special files before open; nonblocking open and fstat also
	// avoid waiting on a FIFO if an entry changes between the two calls.
	if info, err := w.root.Stat(rel); err == nil && !info.Mode().IsRegular() && !info.IsDir() {
		return nil, nil, fs.ErrPermission
	}
	file, err := w.root.OpenFile(rel, flags|bashWorkspaceOpenFlags, mode.Perm())
	if err != nil {
		return nil, nil, err
	}
	info, err := file.Stat()
	if err == nil && !info.Mode().IsRegular() && !info.IsDir() {
		err = fs.ErrPermission
	}
	if err != nil {
		_ = file.Close()
		return nil, nil, bashWorkspaceFileError(err)
	}
	return file, info, nil
}

func (w bashWorkspace) Stat(_ context.Context, name string) (fs.FileInfo, error) {
	rel, err := bashWorkspacePath(name)
	if err != nil {
		return nil, err
	}
	return bashGuestInfo(w.root.Stat(rel))
}

func (w bashWorkspace) Lstat(_ context.Context, name string) (fs.FileInfo, error) {
	rel, err := bashWorkspacePath(name)
	if err != nil {
		return nil, err
	}
	return bashGuestInfo(w.root.Lstat(rel))
}

// bashGuestInfo translates ownership for gbash's virtual permission checks.
// The host still checks every operation through os.Root with its original modes.
func bashGuestInfo(info fs.FileInfo, err error) (fs.FileInfo, error) {
	if err != nil {
		return nil, err
	}
	owner, ok := gbfs.OwnershipFromFileInfo(info)
	if !ok {
		return info, nil
	}
	return bashGuestFileInfo{
		FileInfo: info,
		owner: gbfs.FileOwnership{
			UID: bashGuestID(owner.UID, uint32(os.Geteuid()), gbfs.DefaultOwnerUID),
			GID: bashGuestID(owner.GID, uint32(os.Getegid()), gbfs.DefaultOwnerGID),
		},
	}, nil
}

// Swap IDs so an unrelated host account with the guest ID stays distinct.
func bashGuestID(id, host, guest uint32) uint32 {
	switch id {
	case host:
		return guest
	case guest:
		return host
	default:
		return id
	}
}

type bashGuestFileInfo struct {
	fs.FileInfo
	owner gbfs.FileOwnership
}

func (i bashGuestFileInfo) Ownership() (gbfs.FileOwnership, bool) {
	return i.owner, true
}

func (w bashWorkspace) ReadDir(ctx context.Context, name string) ([]fs.DirEntry, error) {
	rel, err := bashWorkspacePath(name)
	if err != nil {
		return nil, err
	}
	dir, err := w.root.OpenRoot(rel)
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
		return nil, bashWorkspaceFileError(err)
	}
	entries := make([]fs.DirEntry, 0, len(names))
	for _, name := range names {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// DirEntry.Info from os.File.ReadDir can stat by pathname later.
		// Capture metadata through the opened directory instead.
		info, err := bashGuestInfo(dir.Lstat(name))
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
	rel, err := bashWorkspacePath(name)
	if err != nil {
		return "", err
	}
	target, err := w.root.Readlink(rel)
	target = filepath.ToSlash(target)
	if path.IsAbs(target) {
		return "", fs.ErrPermission
	}
	if filepath.VolumeName(target) != "" {
		return "", fs.ErrPermission
	}
	return target, err
}

func (w bashWorkspace) Realpath(ctx context.Context, name string) (string, error) {
	resolved := "/"
	pending := strings.TrimPrefix(name, "/")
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
		// Windows reports junctions and other unrecognized reparse
		// points as irregular, including junctions within the grant.
		if info.Mode()&fs.ModeIrregular != 0 {
			return "", fs.ErrPermission
		}
		if info.Mode()&fs.ModeSymlink == 0 {
			if pending != "" && !info.IsDir() {
				return "", syscall.ENOTDIR
			}
			resolved = next
			continue
		}
		links++
		if links > 8 {
			return "", syscall.ELOOP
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
	if w.readOnly {
		return fs.ErrPermission
	}
	if path.IsAbs(filepath.ToSlash(target)) || filepath.VolumeName(target) != "" {
		return fs.ErrPermission
	}
	rel, err := bashWorkspacePath(name)
	if err != nil {
		return err
	}
	return w.root.Symlink(filepath.FromSlash(target), rel)
}

func (w bashWorkspace) Link(_ context.Context, oldName, newName string) error {
	if w.readOnly {
		return fs.ErrPermission
	}
	oldRel, err := bashWorkspacePath(oldName)
	if err != nil {
		return err
	}
	newRel, err := bashWorkspacePath(newName)
	if err != nil {
		return err
	}
	return w.root.Link(oldRel, newRel)
}

func (w bashWorkspace) Chown(context.Context, string, uint32, uint32, bool) error {
	return fs.ErrPermission
}

func (w bashWorkspace) MkdirAll(ctx context.Context, name string, mode fs.FileMode) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	rel, err := bashWorkspacePath(name)
	if err != nil {
		return err
	}
	if w.readOnly {
		// gbash ensures its working directory exists when starting a shell.
		// An existing directory needs no write.
		if info, err := w.root.Stat(rel); err == nil && info.IsDir() {
			return nil
		}
		return fs.ErrPermission
	}
	return w.root.MkdirAll(rel, mode.Perm())
}

func (w bashWorkspace) Remove(_ context.Context, name string, recursive bool) error {
	if w.readOnly {
		return fs.ErrPermission
	}
	rel, err := bashWorkspacePath(name)
	if err != nil {
		return err
	}
	if recursive {
		return w.root.RemoveAll(rel)
	}
	return w.root.Remove(rel)
}

func (w bashWorkspace) Rename(_ context.Context, oldName, newName string) error {
	if w.readOnly {
		return fs.ErrPermission
	}
	oldRel, err := bashWorkspacePath(oldName)
	if err != nil {
		return err
	}
	newRel, err := bashWorkspacePath(newName)
	if err != nil {
		return err
	}
	return w.root.Rename(oldRel, newRel)
}

// The parent mount handles cwd. It calls the child with mount-relative paths.
func (w bashWorkspace) Getwd() string { return "/" }

func (w bashWorkspace) Chdir(name string) error {
	rel, err := bashWorkspacePath(name)
	if err != nil || rel != "." {
		return fs.ErrInvalid
	}
	return nil
}

func bashWorkspacePath(name string) (string, error) {
	name = strings.TrimPrefix(name, "/")
	if name == "" {
		return ".", nil
	}
	// Backslashes and drive syntax must not let the host interpret a
	// different path from the one gbash checked. Keep guest slashes in
	// the name passed to os.Root so path errors use the same spelling.
	if _, err := filepath.Localize(name); err != nil {
		return "", fs.ErrInvalid
	}
	return name, nil
}

// os.File errors can contain the full host path even when opened via os.Root.
// Retain the underlying error and the optional seek support used by gbash.
type bashWorkspaceFile struct {
	file *os.File
}

func (f bashWorkspaceFile) Read(p []byte) (int, error) {
	n, err := f.file.Read(p)
	return n, bashWorkspaceFileError(err)
}

func (f bashWorkspaceFile) Write(p []byte) (int, error) {
	n, err := f.file.Write(p)
	return n, bashWorkspaceFileError(err)
}

func (f bashWorkspaceFile) Seek(offset int64, whence int) (int64, error) {
	n, err := f.file.Seek(offset, whence)
	return n, bashWorkspaceFileError(err)
}

func (f bashWorkspaceFile) Stat() (fs.FileInfo, error) {
	info, err := f.file.Stat()
	return bashGuestInfo(info, bashWorkspaceFileError(err))
}

func (f bashWorkspaceFile) Close() error {
	return bashWorkspaceFileError(f.file.Close())
}

func bashWorkspaceFileError(err error) error {
	if pathErr, ok := err.(*os.PathError); ok {
		return pathErr.Err
	}
	return err
}
