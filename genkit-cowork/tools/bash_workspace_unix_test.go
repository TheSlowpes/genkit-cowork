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
	"os"
	"testing"
	"time"

	gbfs "github.com/ewhauser/gbash/fs"
)

func TestBashGuestID(t *testing.T) {
	const guest = gbfs.DefaultOwnerUID
	for _, host := range []uint32{501, 1001, guest} {
		for id, want := range map[uint32]uint32{host: guest, guest: host, 42: 42} {
			if got := bashGuestID(id, host, guest); got != want {
				t.Errorf("host %d: guest ID for %d = %d, want %d", host, id, got, want)
			}
		}
	}
}

func TestBashWorkspaceLchtimesCanceled(t *testing.T) {
	root, err := os.OpenRoot(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	defer root.Close()
	workspace := bashWorkspace{root: root}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	// Opening the missing parent would return a filesystem error.
	stamp := time.Unix(1, 0)
	if err := workspace.Lchtimes(ctx, "missing/link", stamp, stamp); err != context.Canceled {
		t.Errorf("Lchtimes() = %v, want %v", err, context.Canceled)
	}
}
