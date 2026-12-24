# genkit-cowork

A coworking framework for [Firebase Genkit](https://github.com/firebase/genkit) (Go) that gives AI agents pluggable capabilities for autonomous and interactive work.

```
go get github.com/TheSlowpes/genkit-cowork
```

## Development

Install [Task](https://taskfile.dev/installation/) and the Go version in
`go.mod`. Run `task --list` to see the available commands and `task ci` to
run the same checks as GitHub Actions.

## Quick Start

### 1. Create a Genkit instance and session store

```go
package main

import (
    "context"

    "github.com/TheSlowpes/genkit-cowork/genkit-cowork/flows"
    "github.com/TheSlowpes/genkit-cowork/genkit-cowork/memory"
    "github.com/firebase/genkit/go/ai"
    "github.com/firebase/genkit/go/genkit"
)

func main() {
    ctx := context.Background()
    g := genkit.Init(ctx, genkit.WithDefaultModel("googleai/gemini-2.0-flash"))
    store := memory.NewSession()

    // ...
}
```

### 2. Register tools

Each tool is a standalone `ai.Tool` that works with any Genkit instance:

```go
import "github.com/TheSlowpes/genkit-cowork/genkit-cowork/tools"

bashTool := tools.NewBashTool(g, "/working/dir",
    tools.WithCommandPrefix("#!/bin/bash\nset -e\n"),
)
findTool  := tools.NewFindTool(g, "/working/dir")
readTool  := tools.NewReadTool(g, "/working/dir")
editTool  := tools.NewEditTool(g, "/working/dir")
writeTool := tools.NewWriteTool(g, "/working/dir")
```

### 3. Set up message handling

`HandleMessageFlow` is a session-backed chat flow. It loads or creates session state, runs the Genkit-backed agent loop, and persists every new model/tool message produced by the run:

```go
messageFlow := flows.NewHandleMessageFlow(g, store,
    flows.WithCustomAgentConfig(flows.AgentLoopConfig{
        Model:    "googleai/gemini-2.0-flash",
        Tools:    []string{"bash", "find", "read", "edit", "write"},
        MaxTurns: 25,
    }),
)

output, err := messageFlow.Run(ctx, &flows.HandleMessageInput{
    SessionID: "session-1",
    TenantID:  "tenant-1",
    Origin:    memory.UIMessage,
    Content:   ai.Message{Role: ai.RoleUser, Content: []*ai.Part{ai.NewTextPart("Hello")}},
})
```

The agent loop delegates tool execution, interrupt annotation, resume handling,
and max-turn enforcement to `genkit.Generate`. `MaxTurns` is passed through to
Genkit; when it is zero, cowork applies a generous bounded default.

#### Interrupt resume

When a tool interrupts, `HandleMessageOutput.FinishReason` is
`ai.FinishReasonInterrupted` and `Interrupts` contains the interrupted tool
request parts. The interrupted model message is persisted in session history, so
a later request can resume without resending user content:

```go
first, err := messageFlow.Run(ctx, &flows.HandleMessageInput{
    SessionID: "session-1",
    TenantID:  "tenant-1",
    Origin:    memory.UIMessage,
    Content:   *ai.NewUserTextMessage("Deploy the app"),
})
if err != nil {
    return err
}

if first.FinishReason == ai.FinishReasonInterrupted {
    responses := make([]*ai.Part, 0, len(first.Interrupts))
    for _, interrupt := range first.Interrupts {
        responses = append(responses, ai.NewToolResponsePart(&ai.ToolResponse{
            Name:   interrupt.ToolRequest.Name,
            Ref:    interrupt.ToolRequest.Ref,
            Output: map[string]any{"approved": true},
        }))
    }

    resumed, err := messageFlow.Run(ctx, &flows.HandleMessageInput{
        SessionID:     "session-1",
        TenantID:      "tenant-1",
        ToolResponses: responses,
    })
    _ = resumed
    return err
}
```

Use `ToolRestarts` instead of `ToolResponses` when the original tool should be
re-executed with resume metadata or replacement input.

### 4. Set up heartbeat monitoring

`Heartbeat` runs the same Genkit-backed agent loop on a schedule against existing session state, classifying results as `ack`, `alert`, `skipped`, or `error`:

```go
heartbeat := flows.NewHeartbeat(g, store, flows.HeartbeatConfig{
    Interval:  5 * time.Minute,
    SessionID: "heartbeat-session",
    TenantID:  "tenant-1",
    ActiveHours: &flows.ActiveHours{
        Start:    "09:00",
        End:      "17:00",
        Timezone: "America/New_York",
    },
    Delivery: flows.DefaultHeartbeatDelivery(),
    Target:   flows.HeartbeatTargetLast,
    To:       memory.WhatsAppMessage,
    AgentConfig: &flows.AgentLoopConfig{
        Model: "googleai/gemini-2.0-flash",
    },
}, flows.WithHeartbeatOnResult(func(output *flows.HeartbeatOutput) {
    if output.ShouldDeliver {
        // Forward to sendReply flow
    }
}))

heartbeat.Start(ctx)
defer heartbeat.Stop()
```

### 5. Set up reply delivery

`SendReplyFlow` routes agent output to external channels via the `ChannelHandler` interface:

```go
// Implement ChannelHandler for your channels
type WhatsAppHandler struct { /* ... */ }

func (h *WhatsAppHandler) Setup(ctx context.Context, tenantID string) error { /* ... */ }
func (h *WhatsAppHandler) SendReply(ctx context.Context, input *flows.SendReplyInput) error { /* ... */ }
func (h *WhatsAppHandler) Acknowledge(ctx context.Context, input *flows.AcknowledgeInput) error { /* ... */ }

// Register handlers by channel
senders := map[memory.MessageOrigin]flows.ChannelHandler{
    memory.WhatsAppMessage: &WhatsAppHandler{},
    memory.ZoomMessage:     &ZoomHandler{},
}

// Run per-tenant channel setup (webhooks, token verification, etc.)
if err := flows.SetupSenders(ctx, "tenant-1", senders); err != nil {
    log.Fatal(err)
}

// Create the flow
replyFlow := flows.NewSendReplyFlow(g, senders)
```

### 6. Wire heartbeat to reply delivery

```go
heartbeat := flows.NewHeartbeat(g, store, cfg,
    flows.WithHeartbeatOnResult(func(output *flows.HeartbeatOutput) {
        if !output.ShouldDeliver {
            return
        }
        replyFlow.Run(ctx, &flows.SendReplyInput{
            SessionID: output.SessionID,
            Sender:    flows.Sender{TenantID: cfg.TenantID, DisplayName: "Agent"},
            Content:   output.Response,
            Channel:   cfg.To,
            Target:    cfg.Target,
            Destination: flows.Destination{
                ChatID: "resolved-chat-id",
            },
        })
    }),
)
```

### 7. Add observability with EventBus

The `EventBus` provides typed lifecycle events for agent, turn, message, and tool execution stages:

```go
bus := flows.NewEventBus()

flows.Subscribe[flows.ToolExecutionContext](bus, flows.ToolExecutionEnd,
    func(ctx context.Context, event *flows.Event[flows.ToolExecutionContext]) error {
        log.Printf("tool %s completed in %s", event.Data.ToolName, event.Data.Duration)
        return nil
    },
)

// Pass the bus to flows
messageFlow := flows.NewHandleMessageFlow(g, store,
    flows.WithHandleMessageEventBus(bus),
)
heartbeat := flows.NewHeartbeat(g, store, cfg,
    flows.WithHeartbeatEventBus(bus),
)
```

## Architecture

The framework is built around four pillars:

```
┌─────────────────────────────────────────────────┐
│                 genkit-cowork                    │
│                                                  │
│   ┌───────────┐  ┌───────────┐                   │
│   │   Flows   │  │   Tools   │                   │
│   │           │  │           │                   │
│   │  agent    │  │  bash     │                   │
│   │  loop     │  │  find     │                   │
│   │  message  │  │  read     │                   │
│   │  heartbeat│  │  edit     │                   │
│   │  reply    │  │  write    │                   │
│   └───────────┘  └───────────┘                   │
│                                                  │
│   ┌───────────┐  ┌───────────┐                   │
│   │  Memory   │  │  Skills   │                   │
│   │           │  │           │                   │
│   │  sessions │  │  discover │                   │
│   │  file     │  │  list     │                   │
│   │  vector   │  │  resolve  │                   │
│   └───────────┘  └───────────┘                   │
│                                                  │
│          ┌─────────────────┐                     │
│          │  Genkit Runtime  │                     │
│          └─────────────────┘                     │
└─────────────────────────────────────────────────┘
```

Each pillar can be adopted independently. Use the full framework or pick individual pieces:

- **Tools only** — register `NewBashTool`, `NewFindTool`, `NewReadTool`, `NewEditTool`, `NewWriteTool` with any Genkit instance.
- **Flows only** — use the agent loop, message handling, heartbeat, or reply flows.
- **Memory only** — use `NewSession` with in-memory, file-backed, or vector-augmented operators.
- **Skills only** — register the `Skills` plugin to discover and serve domain knowledge.
- **Mix and match** — combine pillars based on your use case.

## Flows

| Flow | Registration | Purpose |
|------|-------------|---------|
| `agentLoop` | `genkit.NewFlow` (internal) | Core Genkit-backed model/tool loop |
| `handleMessage` | `genkit.DefineFlow` | Session-backed chat |
| `heartbeat` | `genkit.DefineFlow` | Scheduled background monitoring |
| `sendReply` | `genkit.DefineFlow` | Channel-routed reply delivery |

## Tools

| Tool | Constructor | Description |
|------|------------|-------------|
| Bash | `NewBashTool(g, cwd, ...opts)` | Shell command execution with timeout, env, spawn hooks |
| Find | `NewFindTool(g, cwd, ...opts)` | Glob-based file discovery with `**`, `.gitignore`, and truncation |
| Read | `NewReadTool(g, cwd, ...opts)` | File/image reading with pagination, truncation, auto-resize |
| Edit | `NewEditTool(g, cwd, ...opts)` | Find-and-replace with exact/fuzzy matching, unified diff |
| Write | `NewWriteTool(g, cwd, ...opts)` | File creation with auto-mkdir, operator interface |

Use `tools.DefaultMaxLines`, `tools.DefaultMaxBytes`, and `tools.ContextLines`
for output and diff limits. The old uppercase names remain deprecated aliases.

## Memory

Memory is implemented through a `Session` store plus pluggable `SessionOperator` backends.

### Core types

| Type | Constructor / API | Description |
|------|-------------------|-------------|
| Session store | `NewSession(...opts)` | Implements `session.Store[SessionState]` for Genkit flows |
| Persistence mode | `WithPersistenceMode(mode, n)` | Load behavior: `All`, `SlidingWindow`, `TailEndsPruning`, `TokenBudget` |
| Media asset store | `WithMediaAssetStore(store)` | Normalizes media data URI parts into persisted files and tracks `SessionAsset` metadata |
| Tenant binding | `WithTenantID(id)` / `ForTenant(id)` | Scopes `Get`/`Save` operations to a tenant in a `session.Store`-compatible API |
| Ledger validation | `ValidateSessionLedger(state)` | Validates append-only sequencing and immutable-prefix constraints for a session ledger |
| Replay window | `MessagesForTurn(state, turn)` | Reconstructs the exact message slice represented by a persisted turn sequence range |
| In-memory backend | default (`defaultSessionOperator`) | Process-local map-based state storage |
| File backend | `NewFileSessionOperator(rootDir, tenantID)` | Durable JSON state at `rootDir/{tenantID}/{sessionID}/state.json` |
| Vector wrapper | `NewVectorOperator(base, backend, rootDir)` | Wraps a base operator and indexes new messages for semantic retrieval |
| Local vector backend | `NewLocalVecBackend(g, name, cfg)` | `localvec`-based implementation of `VectorBackend` |
| File media asset backend | `NewFileMediaAssetStore(rootDir)` | Filesystem-backed asset persistence at `rootDir/{tenantID}/{sessionID}/assets` with document loading and chunk index files |

### File-backed sessions

`NewFileSessionOperator` provides durable session state with per-session locks, atomic writes, append-only validation, and tenant consistency checks.

```go
fileOp := memory.NewFileSessionOperator("./data/sessions", "tenant-1")
```

### Vector-augmented retrieval

`VectorOperator` composes on top of a base `SessionOperator`. It indexes new messages by `messageID` and supports semantic lookup with `Search`.

```go
fileOp := memory.NewFileSessionOperator("./data/sessions", "tenant-1")

vecBackend, _ := memory.NewLocalVecBackend(g, "session-memory", memory.LocalVecConfig{
    Embedder: embedder,            // any ai.Embedder
    IndexDir: "./data/localvec", // localvec persistence directory
})

vecOp := memory.NewVectorOperator(fileOp, vecBackend, "./data/sessions")

store := memory.NewSession(
    memory.WithCustomSessionOperator(vecOp),
    memory.WithTenantID("tenant-1"),
)

results, err := vecOp.Search(ctx, "tenant-1", "session-1", "customer asked about invoice", 5)
_ = results
_ = err
```

### Session assets

Use `WithMediaAssetStore` to persist media/data URI parts to disk and track
`SessionAsset` metadata in session state.

```go
assetStore := memory.NewFileMediaAssetStore("./data/assets")

store := memory.NewSession(
    memory.WithTenantID("tenant-1"),
    memory.WithMediaAssetStore(assetStore),
)

// During Session.Save, data URI media parts are normalized to absolute files
// under ./data/assets/{tenantID}/{sessionID}/assets.
```

### Stored message model

Each `SessionMessage` stores `MessageID`, `Origin`, `Kind`, `Content`, and `Timestamp`.

- `Kind` is auto-derived when missing: tool-role messages become `instrumental`, others default to `episodic`.
- Additional kinds (`semantic`, `procedural`) are available for higher-level memory workflows.
- `Session.Save` auto-fills missing `MessageID` and `Timestamp`.

### Examples

- `examples/pgvector/main.go` shows pgvector wiring for session memory only by wrapping the Genkit PostgreSQL plugin as a `memory.VectorBackend` and plugging it into `memory.NewVectorOperator`.
- `examples/tui-chat/main.go` wires tools, flows, memory, and reply delivery into a terminal chat. Set `READ_ONLY=1` to restrict the agent to only the `find` and `read` tools.

### Choose a role for terminal chat

Create a trusted directory with one nonblank Markdown file named `instructions.md`.
With `GEMINI_API_KEY` set, run:

```sh
mkdir reviewer
printf '%s\n' 'You review Go code. Lead with the most important finding.' > reviewer/instructions.md
AGENT_DIR=./reviewer READ_ONLY=1 task dev
```

The TUI reads the file once at startup. If `AGENT_DIR` is unset or empty, it uses
its built-in prompt and ignores local definitions. Selecting a role leaves the
working directory and session history location unchanged. The host controls tool permissions.

### Restrict chat with agent.yaml

Save this optional file as `reviewer/agent.yaml` and run `AGENT_DIR=./reviewer READ_ONLY=1 task dev`.
Ask the reviewer to find Go files. It can list matches but cannot read their contents.

```yaml
model: googleai/gemini-2.5-pro
maxTurns: 3
tools: [find]
```

Omitted settings inherit the TUI defaults: `googleai/gemini-2.5-flash`, 20 tool
call iterations and all tools the host permits. The TUI also allows the Pro
model shown above. `maxTurns` must be a positive integer. `READ_ONLY=1` limits
selection to `find` and `read`, even if other tools are registered. Use `tools: []`
to disable all chat tools. Unknown keys and forbidden selections stop startup.
If the model requests a forbidden tool, no tool in that response runs.
The loop returns a policy refusal in place of the model response. Chat saves
the refusal alongside completed tool calls from earlier turns.
If `ToolRestarts` includes a forbidden tool, the loop returns an error before
any tool restarts.
The file cannot register tools, grant filesystem access or configure credentials.

Other hosts can import `github.com/TheSlowpes/genkit-cowork/genkit-cowork/workspace`
and call `workspace.Load(ctx, dir)`. Use `workspace.WithFileOperator` to supply
a reader for both the definition and its skills. After registering models and tools, call
`def.ChatConfig(g, defaults, additionalModels...)` with a `flows.AgentLoopConfig`
whose `Tools` list contains only approved names. Pass the result to
`flows.WithCustomAgentConfig`. Workspace chat and heartbeat configurations set
`EnforceTools`, so the model sees only the approved list even when generation
options supply other tools. Plain flow configurations retain Genkit's default
dispatch behavior. The host controls per-message overrides.

### Schedule a conversation review

The TUI checks for outstanding tasks every 30 minutes. To change the schedule,
add this section to `reviewer/agent.yaml`:

```yaml
heartbeat:
  enabled: true
  interval: 5m
```

Save the review prompt in `reviewer/heartbeat.md`:

```markdown
Review the conversation for overdue tasks. Name the next action for each one.
If nothing is overdue, reply with HEARTBEAT_OK.
```

Restart with `AGENT_DIR=./reviewer task dev` and mention an overdue task.
The next review sends alerts to the same terminal. `HEARTBEAT_OK` stays silent.
Only reviews receive `heartbeat.md`. The TUI uses Flash, five turns and no tools
for reviews, regardless of chat settings.

Each file and setting is optional. Set `enabled: false` to skip scheduling.
Use a positive Go duration such as `30s` or `1h15m`. Invalid intervals and
unreadable or blank prompts stop startup even when reviews are disabled.

Other hosts call `cfg, err := def.HeartbeatConfig(defaults)` with a separate
`flows.HeartbeatConfig`. Check the error and start `flows.NewHeartbeat` only
when `cfg.Interval > 0`. A nonpositive host interval disables scheduling and
rejects explicit `enabled: true`. Only tools in `defaults.AgentConfig.Tools`
are available to reviews.

### Add team guidance

Keep the role in `instructions.md`. Add optional guidance beside it and restart chat:

```sh
mkdir -p reviewer/context
printf '%s\n' 'Check that each claim has a policy number.' > reviewer/context/10-claims.md
printf '%s\n' 'Omit customer names from summaries.' > reviewer/context/20-privacy.md
AGENT_DIR=./reviewer READ_ONLY=1 task dev
```

The TUI adds direct `.md` files under `context/` to the system prompt after the
role, using filenames as headings in ascending order. It skips subdirectories
and other extensions. The session stores only the conversation.

The TUI and `workspace.Load` default to **65,536 bytes** across all context file
contents, excluding filenames, headings and `instructions.md`. The exact limit
is allowed. Unreadable files, symbolic links named `*.md` and excess bytes
stop startup with the offending path. `def.ChatConfig` includes context automatically.
Hosts that build their own prompt can set a different limit and pass
`def.ContextFiles` to `flows.SystemPromptOptions.ContextFiles`:

```go
def, err := workspace.Load(ctx, dir, workspace.WithContextByteLimit(32<<10))
if err != nil {
    return nil, err
}
return flows.BuildSystemPrompt(flows.SystemPromptOptions{
    CustomPrompt: def.Instructions,
    ContextFiles: def.ContextFiles,
}), nil
```

### Package a procedure with the TUI agent

Save `reviewer/skills/claim-review/SKILL.md` beside the agent's other files:

```markdown
---
name: claim-review
description: Check a claim summary for missing details.
---
List the policy number and loss date. Ask for any missing value.
```

Set `tools: [resolve-skill]` in `reviewer/agent.yaml`. With `READ_ONLY` unset,
run `AGENT_DIR=./reviewer task dev` and ask: "Use claim-review on this summary:
policy 123, windshield damage." The model sees the name and description first
and can request the procedure by name.

The TUI accepts all valid skills under the selected agent's `skills/` directory.
It never searches the launch directory for other skills. Omit `tools` to include
the resolver when skills are available. Requesting it explicitly without a valid
skill or with `READ_ONLY=1` stops startup.

Discovery skips skills with blank bodies. The resolver reads the full body
when called, so changes to the procedure take effect without restarting.

Hosts that permit the resolver can call `def.DefineSkillTool(ctx, g, "claim-review")`
before `ChatConfig` to restrict discovery and lookup to that name. Check the
error and append `tool.Name()` to `defaults.Tools` only for a non-nil tool.
Omitting the names allows all packaged skills.

## Skills

Skills are domain-specific knowledge modules discovered from a directory of `SKILL.md` files. The skills system is implemented as a Genkit plugin.

### Registration

```go
import "github.com/TheSlowpes/genkit-cowork/genkit-cowork/plugins/skills"

g := genkit.Init(ctx,
    genkit.WithDefaultModel("googleai/gemini-2.0-flash"),
    genkit.WithPlugins(&skills.Skills{
        SkillsDir:     "./skills", // optional; falls back to default search paths
        AllowedSkills: []string{"my-skill"}, // optional whitelist; all skills exposed when empty
    }),
)
```

When `SkillsDir` is not set, the plugin searches for the first existing directory among: `./skills`, `./SKILLS`, `./.agent/skills`, `./agent/skills`, `./docs/skills`. If none are found, the plugin starts with an empty skill set and does not panic.

After `Init`, register the tool with a Genkit instance:

```go
s := &skills.Skills{SkillsDir: "./skills"}
// after genkit.Init with the plugin...
skillTool := s.SkillTool(g)
```

### Skill Format

Each skill lives in a subdirectory and must contain a `SKILL.md` file with YAML frontmatter:

```markdown
---
name: my-skill
description: What the skill does
license: MIT
metadata:
  key: value
---
Skill content in Markdown...
```

### Tools

The plugin provides a single tool for agent use:

| Tool | Name | Description |
|------|------|-------------|
| `SkillTool(g)` | `resolve-skill` | Lists all available skills in the tool description; accepts a skill name and returns the full SKILL.md body and metadata |

### Discovery

On `Init`, the plugin resolves the skills directory (checking `defaultSkillsDirs` when `SkillsDir` is unset), then scans top-level subdirectories for `SKILL.md` files, parses frontmatter, validates required fields (`name`, `description`), and catalogs all files in the skill directory (including one level of subdirectories). Invalid skills are silently skipped. Skill body content is loaded lazily only when `resolve-skill` is called.

When `AllowedSkills` is non-empty, only skills whose names appear in that list are exposed by `SkillTool` and `ListSkills`.

## Plugins

Plugins can be used independently of the rest of the framework.

| Plugin | Purpose |
| --- | --- |
| [Skills](#skills) | Discover and load domain knowledge from `SKILL.md` files |
| [Yzma](genkit-cowork/plugins/yzma/README.md) | Run local GGUFs in-process for chat, completion, tool calling, constrained JSON, image prompts, text embeddings, speech synthesis, and typed decisions |

The Yzma guide covers Dev UI discovery, constrained JSON, [native Genkit tool calling and accepted call formats](genkit-cowork/plugins/yzma/README.md#tool-calling), and [bounding boxes with a grounding check](genkit-cowork/plugins/yzma/README.md#predict-a-bounding-box).
It also includes examples for [local speech synthesis](genkit-cowork/plugins/yzma/README.md#speech-output) and [typed System One decisions](genkit-cowork/plugins/yzma/README.md#typed-system-one-decisions).
For speech recognition, see [transcribe an inline WAV](genkit-cowork/plugins/yzma/README.md#transcribe-an-inline-wav).

The [Yzma embedding example](genkit-cowork/plugins/yzma/README.md#run-the-embedding-example) embeds text locally through Genkit.
The [Yzma video example](genkit-cowork/plugins/yzma/README.md#ask-a-vision-model-about-a-video) sends an inline MP4 to a local vision model.

## Design Patterns

- **Functional options** — all constructors accept variadic option functions for clean, extensible configuration.
- **Operator interfaces** — `BashOperator`, `ReadOperator`, `EditOperator`, `WriteOperator`, `SessionOperator`, `AgentLoopOperator` abstract I/O behind interfaces for testability and sandboxing.
- **Hook system** — lifecycle hooks (spawn hooks, event bus) allow interception and mutation before operations run.

## Package Layout

```
genkit-cowork/
├── flows/              # Flow definitions
│   ├── agent_loop.go         # Core Genkit-backed model/tool loop
│   ├── agent_loop_recorder.go # Event and turn metadata recorder middleware
│   ├── message.go            # Session-backed message handling
│   ├── heartbeat.go          # Scheduled heartbeat runner
│   ├── heartbeat_config.go   # Heartbeat configuration types
│   ├── heartbeat_result.go   # Result parsing and classification
│   ├── reply.go              # Channel-routed reply delivery
│   ├── event.go              # EventBus and typed lifecycle events
│   └── event_context.go      # Event payload types
├── tools/              # Tool definitions
│   ├── bash.go               # Shell command execution
│   ├── read.go               # File/image reading
│   ├── edit.go               # Find-and-replace editing
│   ├── write.go              # File creation with auto-mkdir
│   ├── edit_diff.go          # Text normalization, fuzzy matching, diffs
│   ├── diff.go               # LCS-based line diff algorithm
│   ├── truncate.go           # Output truncation utilities
│   ├── path.go               # Path resolution utilities
│   ├── constants.go          # Output limits
│   └── memory_retrieval.go   # Tenant/session memory retrieval tools
├── plugins/            # Genkit plugins
│   ├── skills/               # Skill discovery and serving
│   │   ├── skills.go          # Plugin struct, Init, tool registration
│   │   ├── skill_parser.go    # SKILL.md frontmatter parsing
│   │   └── skill_scanner.go   # Directory scanning, skill discovery
│   └── yzma/                 # Local GGUF model loading and lifecycle management
├── media/              # MIME detection and processing
│   ├── mime.go               # Image MIME detection, image resizing
│   ├── registry.go           # MIME to DocumentProcessor registry
│   ├── documents.go          # DocumentProcessor interface
│   ├── shared.go             # Shared chunking and processor helpers
│   └── *_processor.go        # One file per MIME-specific DocumentProcessor
├── memory/             # Session persistence and retrieval
│   ├── sessions.go           # Session store, message models, persistence modes
│   ├── turns.go              # Turn ledger records and ledger validation
│   ├── snapshots.go          # State snapshot records and checksum support
│   ├── assets.go             # Session asset model and media asset store interface
│   ├── file_assets.go        # Filesystem media asset store implementation
│   ├── file_sessions.go      # File-backed SessionOperator (JSON + atomic write)
│   ├── vector_sessions.go    # VectorOperator wrapper + semantic search
│   └── vector_backend.go     # Vector backend interface + localvec backend
└── utils/              # Shared utilities
    ├── shell.go              # Shell environment management
    └── path_segment.go       # Path segment validation for filesystem safety
```
