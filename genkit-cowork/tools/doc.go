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

// Package tools provides pluggable Genkit tool implementations for agent
// capabilities, including bash, find, read, edit, and write operations.
// FilesystemTools registers all five against a shared Workspace and its
// directory mounts. ReadOnlyTools registers only find and read.
//
// Bash uses the host shell by default and accepts an opt-in confined operator
// bound to caller-granted directories on Linux, macOS, and Windows.
// The confined operator enforces execution limits and can retain complete
// transcripts at the main workspace root.
// Only the built-in host Bash tool saves full output to host temporary files.
package tools
