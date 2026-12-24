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

// Package flows provides agent execution flows for genkit-cowork, including
// model/tool turn loops, session-backed messaging, periodic heartbeats, and
// channel-routed reply delivery.
//
// Workspace configurations enable AgentLoopConfig.EnforceTools. The loop
// advertises only the selected tools, refuses a whole batch containing a
// forbidden request, and rejects forbidden restarts before dispatch. Other
// callers retain Genkit's default tool handling unless they opt in.
package flows
