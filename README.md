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

#### Share a workspace across filesystem tools

`FilesystemTools` registers confined `bash`, `find`, `read`, `edit`, and
`write` against one workspace on Linux, macOS, and Windows. Use `ReadOnlyTools`
for just `find` and `read`. The guest mount defaults to `/workspace`. This
example configures `/project`:

```go
workspace, err := tools.NewWorkspace(".", tools.WithGuestPath("/project"))
if err != nil {
    return err
}
defer workspace.Close() // Close after the application has stopped using the tools.
_, err = tools.FilesystemTools(g, workspace,
    tools.WithCommandPrefix("#!/bin/bash\nset -e\n"),
    tools.WithBeforeSpawnHook(func(spawn tools.BashSpawnContext) tools.BashSpawnContext {
        spawn.Env = []string{"PROJECT=example"}
        return spawn
    }),
)
if err != nil {
    return err
}
```

Try these calls with the registered tools. They use the same files on disk:

1. In `bash`, run `printf 'draft\n' > /project/notes.txt`.
2. Call `find` with `{"path":"/project","pattern":"*.txt"}` and `read` with `{"path":"/project/notes.txt"}`.
3. Call `edit` with `{"path":"/project/notes.txt","old_text":"draft","new_text":"final"}` and `write` with `{"path":"status.txt","content":"ready\n"}`.
4. In `bash`, run `cat notes.txt /project/status.txt` to see `final` and `ready`.

For individual registration, use `NewWorkspaceBashTool`, `NewWorkspaceFindTool`,
`NewWorkspaceReadTool`, `NewWorkspaceEditTool`, or `NewWorkspaceWriteTool`.
Each uses the supplied workspace. The file tools accept relative paths and
guest absolute paths and reject `..` components. `find` returns paths relative
to its search directory and identifies that directory by its guest path.
The workspace file tools may follow a relative symlink when its target stays
inside the same mount. `find` does not walk through symlink entries but can
read a `.gitignore` that links to another file in the same mount. Bash rejects
symlink traversal even for targets inside the mount, so use the underlying
path when passing a linked file from a workspace file tool to Bash.
Retargeting the host symlink used to configure the workspace does not change
the grant. On Linux and macOS, the grant stays bound to the directory if it
is renamed. On Windows, the open handle prevents renaming the directory.
Standalone file tools retain their host path behavior. Use the workspace
variants when you want file tools to accept the same guest paths as Bash,
including transcript paths.

#### Bash default and host migration

`NewBashTool(g, cwd)` now grants `cwd` to confined Bash at `/workspace`.
The `bash` tool name and input fields are unchanged. The result keeps
`content`, `exitCode`, and optional `fullOutputPath`. It adds optional
`outputIncomplete` and `stopReason`. This is a breaking behavior change for
scripts that relied on the host shell. To keep running host binaries such as
`git` and `go`, or Windows `.cmd` scripts, register the legacy operator explicitly:

```go
bashTool := tools.NewBashTool(g, cwd,
    tools.WithCustomBashOperator(tools.NewHostBashOperator()),
)
```

The host operator uses Bash on Linux and macOS and CMD on Windows. For example,
run `git status` on the host or `.\build.cmd` on Windows. It keeps the host
working directory and environment behavior and saves truncated output to a host
temp file. Its spawn hook starts with the host shell environment, including the
legacy PATH setup.

If you use a custom `BashOperator`, including a wrapper around the host
operator, the spawn hook now starts with an empty environment. Set `spawn.Env`
to the `NAME=value` entries your operator needs and manage any transcript
retention in your implementation. If you need the legacy hook environment
and automatic `fullOutputPath` for host transcripts, pass
`NewHostBashOperator()` directly as shown above. A wrapper that forwards to the
host operator still executes the host shell. Pass an explicit environment if
the process should use something other than its normal inherited environment.

The standalone confined tool opens `cwd` at registration and retains the
grant for the tool's lifetime. Use `NewWorkspace` and `NewWorkspaceBashTool`
when you want to close the grant explicitly. Confined Bash scripts start at
the guest mount and changes there persist on disk. Use Bash syntax and
slash-separated guest paths on Linux, macOS, and Windows.
Subshells such as `(cd /project && [[ -r notes.txt ]] && cat notes.txt)` run
in the same interpreter. On Linux and macOS, Bash maps the host process's
effective user and group to the guest user and group for permission checks.
Host permissions and read-only mount restrictions still apply.
Use `source ./script.sh` in place of the separate `bash` command.
The working directory, variables, functions, and virtual files are fresh on
each call. The command prefix runs before the command; the spawn hook sees
both together and can select an existing subdirectory using a host path
under the original configured path. The interpreter supplies virtual
environment defaults and applies the hook's explicit values. It cannot run
host binaries or use the network.

#### Confined Bash commands and flags

The command registry includes `cat`, `cp`, `grep`, `head`, `ls`, `mkdir`,
`mv`, `printenv`, `pwd`, `rm`, `sed`, `sort`, `tail`, `touch`, `tr`, `uniq`,
and `wc`, alongside shell builtins. There are no shell `bash`, `env`, or
`find` commands. Use `printenv NAME` to inspect a variable and the separate
`find` tool to discover files.

`task test:tools` checks this supported subset:

| Workflow | Commands and flags |
| --- | --- |
| Shell setup | `set -e`, `shopt -s expand_aliases`, `alias`, `printf`, `cd`, subshells, `source`, `pwd`, and `printenv NAME` |
| Read and count | `cat file`, `sed -n '2p' file \| head -c 80`, and `cat file \| wc -c` |
| Change workspace files | `mkdir -p dir/subdir`, `sed -i 's/old/new/' file`, `mv old new`, `rm file`, `touch file`, `touch -d "2001-02-03 04:05:06 UTC" file`, and `cp --preserve=mode source dest` |

Other command forms and flags are best effort. Bash cannot traverse
directory junctions on Windows. The disk mount rejects opening special
files such as named pipes or devices. Grant a directory whose contents and
nested mounts you trust.

The 10 MiB limit on opening regular files for reading does not apply to `touch`.
On Linux and macOS, `touch` and `cp --preserve=mode` require a readable file
descriptor for metadata updates. Mode copying drops setuid, setgid, and
sticky bits. On Windows, mode copying uses the read-only attribute and
timestamp updates on links are unsupported. The `chmod` command and ownership
changes such as `cp --preserve=ownership` are unsupported.

Confined Bash uses [gbash v0.0.41](https://github.com/ewhauser/gbash/tree/v0.0.41)
at `7cc3528b7139d063e1ebc0edb19540c44ed32d40` and takes
[just-bash at `ec5ab76`](https://github.com/vercel-labs/just-bash/tree/ec5ab766551d479f2782b078b373d49ddc78bd26)
as the compatibility reference. It uses the published Go module and runs
inside a trusted application process.

##### Confined Bash execution limits and transcripts

Confined Bash stops cooperatively on caller cancellation or deadline. Each
call is limited to 30 seconds, 5,000 interpreter statement steps, and 1 MiB of
combined stdout and stderr in the order they reach the capture. Subshells,
functions, `eval`, and sourced scripts share the call's statement budget.
The 1 MiB limit counts only bytes emitted to the tool's stdout and stderr
capture. Data flowing inside a pipeline or command substitution and data
redirected to files do not count toward that limit. The pinned interpreter
has separate limits, including 8 MiB for its file-size checks and bounded
input helpers, 32 MiB per shell variable and per command substitution buffer,
256 MiB total across shell variables, and a substitution depth of 50.
These limits do not impose a single memory or intermediate output cap.
A positive `timeout` in seconds can shorten the 30-second limit. Zero or a
negative value expires before execution.

When execution stops early, `content` contains the available tail,
`outputIncomplete` is `true`, and `stopReason` is `timeout`, `canceled`,
`step_limit`, or `output_limit`. The interpreter's `select` statement is
unsupported and stops the script with `stopReason: "unsupported_syntax"`.
These results have no `fullOutputPath`; writes the script already made remain
in the workspace.

The regular tail preview keeps at most 2,000 lines or 50 KiB of script
output. When that preview omits any complete output, confined Bash attempts
to save the transcript as `.cowork-bash-<id>.log` at the main workspace
root, regardless of the script's working directory. The file persists
across calls and restarts. Each transcript is at most 1 MiB;
the application or workspace owner is responsible for deleting old transcripts.
If retention is canceled or the file cannot be saved, the preview still
returns without a path.
Preview truncation alone does not set `outputIncomplete`.

Pass `fullOutputPath` to workspace `read`, using the same workspace
registration as in the example above. For instance, if Bash runs
`printf '%s\n' {1..2200}` and returns a path, call
`read` with `{"path": "<fullOutputPath>", "offset": 1, "limit": 100}` to
inspect the first 100 lines.

#### Grant additional directories

Pass `WithMount` to `NewWorkspace` for each additional directory the tools
should see. All the registered workspace tools use the same guest paths.

```go
workspace, err := tools.NewWorkspace("./project",
    tools.WithMount(tools.WorkspaceMount{
        HostDir: "./reference", GuestPath: "/reference",
    }),
    tools.WithMount(tools.WorkspaceMount{
        HostDir: "./published", GuestPath: "/published", Writable: true,
    }),
)
if err != nil {
    return err
}
defer workspace.Close()
```

With this workspace, Bash can run `cat /reference/guide.txt`, `find` can
search `/reference`, and `read` can open `/reference/guide.txt`. All writes
through `/reference` are denied. With `FilesystemTools`, Bash, `edit`, and
`write` can modify files through `/published`. A registration without those
mounts has no access to them.

Host directories must already exist. Guest paths must be absolute,
slash-separated, and non-overlapping with the main workspace or each other.
Confined Bash also reserves `/bin`, `/usr/bin`, `/home/agent`, `/tmp`, and
`/dev`. Relative tool paths still start in the main workspace. Use separate
host directories for read-only data: a writable grant that includes the same
files still permits writes through that grant.

For example, `(cd /reference/notes && cat guide.txt)` reads a file from an
existing subdirectory in a read-only mount.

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
| Bash | `NewBashTool(g, cwd, ...opts)` | Confined Bash on Linux, macOS, and Windows with explicit host opt-in |
| Find | `NewFindTool(g, cwd, ...opts)` or `NewWorkspaceFindTool(g, workspace)` | Glob-based file discovery with `**`, `.gitignore`, and truncation |
| Read | `NewReadTool(g, cwd, ...opts)` or `NewWorkspaceReadTool(g, workspace)` | File/image reading with pagination, truncation, auto-resize |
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
