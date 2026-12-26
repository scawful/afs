# Compact startup and extension contracts

AFS supplies project facts, recoverable state, and enforced boundaries. The host
owns its reasoning loop, skill loading, and opaque provider conversation state.
This revision reduces generic prompt coaching and adds small extension APIs.
It does not install or update host configurations.

## Startup and prompt settings

```sh
afs session bootstrap --short --json
afs session bootstrap --native-skills --token-budget 2000 --no-write-artifacts --json
```

`--short` reads only `state.md` and `deferred.md` from the authorized scratchpad
scopes, at most 1,200 characters per note, and returns configured skill roots.
A longer note is cut at a line break and ends with a
`[truncated: N more chars, see <path>]` marker; its entry also carries
`truncated` and `more_chars`. It does not scan indexes, match
skills, register an agent, or write bootstrap artifacts. It is a brief, not a
complete health report. Omit `--short` for the existing full packet. The full
packet's token budget is an estimate, not a provider tokenizer limit.

Pending messages and handoffs appear only for a named agent: pass
`--agent-name NAME` or export `AFS_AGENT_NAME` (the flag wins). A bare name such
as `reviewer` also receives mail sent to `reviewer-<id>`, so a role keeps its
mail across sessions. Without a name, `pending` carries a hint instead.

The brief labels messages with their type and destination and shows the last
modification time of each working note. That time records a file change, not
verification of its contents. Check the source before acting on old notes.

### Inbox routing and automatic archive

Use `afs messages list --to NAME --category direct` for explicitly addressed
messages. The other categories are `inherited` for family matches and
`broadcast` for unnamed mail or all-agent recipients. An explicit match takes
precedence. A short brief selects up to five messages, giving action items
priority over routine updates. The total still counts all active messages.

`--mailbox automatic` shows routine traffic outside the active view.
Status updates move after 7 days, info after 14 days, claims and releases after
30 days. This is a query filter. No acknowledgment is added. Explicitly
addressed unread mail, replies and other types stay active. The filter relies
on types and structured fields. Use `request` or `handoff` for work, even when
the text of a status update might seem clear. Routine mail still follows the
existing TTL and cleanup policy.

Open requests, handoffs, tasks, blockers and structured action fields survive
cleanup. On expiry, `--mailbox expired` keeps them available for review.
The brief shows the count without replaying obsolete instructions.
Each exact recipient must finish a directed action before
cleanup can remove it. An inherited acknowledgment does not finish a named
recipient's work. Broadcast actions remain preserved. Document handoffs
continue to use their own lifecycle.

`--mailbox archived` selects deliberately archived messages. The CLI and
`messages.read` MCP tool accept the same category and mailbox values with
a recipient. Omit filters to see the combined active inbox.

### Inbox recovery

Run `afs messages archive --to NAME --path PROJECT` to preview the open
selection. Review the count and types. Repeat with `--apply SELECTION` using
the returned fingerprint. A change to the selected IDs or revisions invalidates
the preview. Save the returned batch ID. Use the same recipient and path with
`--restore BATCH` to reopen surviving messages. Normal expiry, retention and
done acknowledgments still apply. Archiving only changes this recipient's view.
It leaves the underlying messages, other inboxes and completion records intact.
`afs messages list --to NAME --include-done` includes archived records as well.
Older builds that predate archive support may still display them.

### Memory retrieval

Use a topic from the full bootstrap directly, for example
`afs memory search tag:deploy --limit 3 --json` or
`afs memory search domain:memory --limit 3 --json`. These selectors match
whole labels without regard to case. Plain text matches instructions, outputs,
domains and tags. AFS ranks task matches by subject or label, then phrase,
then all query words. Within a match tier it prefers project records over
common records, then verified evidence, then recency. Undated records sort
last within a tier. Check the source and evidence before relying on a previous conclusion.
The first visible record for an ID takes precedence across compatibility roots.

### Decisions and project summaries

```sh
afs memory record "Deployment route" --text "Use the staging workflow" --evidence "run-42" --path PROJECT
afs memory record "Deployment route" --text "Use the reviewed workflow" --evidence "run-47" --verified --supersedes OLD_ID --path PROJECT
afs memory coordination --path PROJECT
afs memory coordination --path PROJECT --write
afs memory search domain:coordination --json --path PROJECT
```

Recording appends to the project memory log. Verification is an explicit
attestation by the writer. The CLI requires an evidence reference but cannot
establish its truth. Supersession requires verification and an active ID in
the same log. Search and the bootstrap manifest omit replaced, rejected and
stale records. The original log remains available for audit.

Coordination uses local message metadata and groups records by type, with a
count and latest example ID per group. It reads the stored inventory,
including archived and completed traffic. The default is a preview. Writing
refreshes one project snapshot, `coordination.jsonl`, without copying message
bodies. In central layouts supply a registered project path. Generated
summaries are observations. They carry no verification claim.

Run `python scripts/eval_harness.py` in the AFS environment to check a disposable
5,855-message fixture. It measures three fresh CLI processes and checks a
five-second ceiling, an 8 KiB brief budget, action visibility, ranking,
supersession and summary counts. No live project is required.

The `afs.session.bootstrap` MCP prompt also accepts `short=true` and
`native_skills=true`. In a v2 context, supply the registered `project_path` to
select that project; omitted project scope follows the existing common-scope
rules. `afs fs ... messages` is a compatibility alias for the legacy `hivemind`
mount type; it does not move files or change serialized mount names.

Generated model prompts now default to `AFS_PROMPT_SCAFFOLDING=minimal`. This
omits the generic execution-profile block and prescribed repair loop. It keeps
base instructions, task facts, output schemas, repository policy, verification
requirements, and communication approval guidance. Set
`AFS_PROMPT_SCAFFOLDING=full` to restore the previous coaching for comparison.
Python callers can pass `scaffolding="minimal"` or `scaffolding="full"` directly.

Set `AFS_NATIVE_SKILLS=1` when assembling model prompts for a host that loads
skills itself. AFS supplies roots without repeating matched bodies. Use
`--native-skills` when building the full startup packet to also avoid the match
operation. Existing lifecycle-hook integrations retain their current behavior;
switch their startup command deliberately rather than running both loaders.

## Conditional file writes

```sh
afs fs read scratchpad notes/status.md --json
afs fs write scratchpad notes/status.md --input updated.md --if-match <sha256> --json
afs fs write scratchpad notes/new.md --input new.md --if-match missing --mkdirs --json
```

JSON reads return `sha256` for the exact raw bytes read, before newline or
decoding normalization. A write accepts that digest, or `missing` to require
creation. A mismatch returns a failure without changing the destination file.
Read again and reconcile the change; do not automatically retry without the
precondition. Appends also accept `--if-match` and publish a complete replacement
atomically. Existing ordinary writes participate in the same writer lock.
Existing files must permit writing. An unconditional overwrite does not require
read permission; appends and digest checks also need to read the existing bytes.

MCP `context.write` and compatibility `fs.write` accept `if_match`; both use the
same implementation as the filesystem API. `context.read` and `fs.read` return
the raw-byte digest. Python extensions can use
`ContextFileSystem.write_text(..., if_match=digest)` after normal scope resolution.

The lock coordinates these AFS file writers. Direct editor writes, file moves,
deletes, or other processes that do not use the contract are outside the
compare-and-write guarantee. Publication is atomic but does not promise
power-loss durability. POSIX writers lock the parent directory, open its
components without following links, and publish relative to that directory
descriptor. Windows uses a persistent sibling lock file and requires separate
platform acceptance testing.

## One-file delivery

```sh
afs fs push scratchpad notes/status.md \
  --host secondary-host \
  --remote-context-root /path/to/context \
  --remote-project /path/to/project \
  --if-match <destination-sha256> --json
```

This sends one UTF-8 text file over SSH to `afs fs write` on the destination.
The destination must run an AFS version supporting `--if-match`. Obtain the
destination hash with a destination read. Use `missing` only to create a new
file. `--destination`, `--destination-mount`, `--remote-afs`, and `--mkdirs` are
available when paths differ. SSH host configuration supplies authentication.

Content travels on stdin; command arguments are quoted separately. The
destination performs the conditional write under its own lock. The command
does not delete files, synchronize directories, or retry conflicts. After a
timeout or lost SSH connection, read the destination before retrying: the
remote write may have completed without delivering its receipt.

## Bind approval to final content

`WorkAssistantStore.create_approval` records `content_sha256` over a canonical
envelope containing `target_system`, `target_id`, `action`, and `preview`.
The preview must contain the final outgoing text, attachment content digests,
and delivery options. JSON object-key order is ignored. Text whitespace,
Unicode, array order, destinations, and message splitting change the digest.
Reusing a deduplication key with different content raises an error.
Legacy records without a digest compare against their stored content when a
deduplication key is reused; this does not grant or restore approval.

Existing approved records without a content digest return to pending when the
store opens. A new human decision binds their content. Approval decisions also
include the content digest in the human-authorization scope. Execution validates
the stored envelope both before and after claiming the approval.

Extensions own the actual send and must validate after their final transformation:

```python
from afs.approval_content import validate_approved_content

validate_approved_content(
    approval,
    target_system=final_target_system,
    target_id=final_target_id,
    action=final_action,
    preview=final_dispatch_payload,
)
send(final_dispatch_payload)
```

Use the approval supplied by the claimed executor payload. This helper validates
the content and human-confirmed status; the existing store owns claims, retries,
and execution results. It does not make arbitrary extension code safe if that
code omits the check or changes the payload afterward. Generic supervisor
`ApprovalGate` requests retain their existing agent/action/detail contract;
use the work approval store for content-bound external dispatch.

## Events, hooks, and hidden tools

```sh
afs events emit task.completed --source private-agent \
  --data '{"task_id":"example","result":"checked"}' --json
```

Python callers use `afs.external_events.emit_event`. Core assigns the event ID,
timestamp, type `external`, and source `afs.events.emit`. The reporting source
is metadata; caller data stays inside the payload. Data must be a JSON object
of at most 32 KiB. Core history redaction and logging settings apply. Disabled
logging produces a failure instead of a success receipt. These events never
create work-assistant approval state.

`afs doctor` warns about hook names core never emits and AFS package entry-point
groups it never loads. Custom hooks remain possible when an extension explicitly
dispatches them. Use `extension.toml` module declarations for discovery.

Extension tools omitted from the active catalog cannot be called just by knowing
their name. To allow deferred calls, an extension must set
`allow_hidden_call=True` on its `MCPToolDefinition`, or
`"allow_hidden_call": True` in a returned Python tool dictionary. This is per-tool
authorization. Agent `AFS_ALLOWED_TOOLS` restrictions still apply. Visible tools
remain callable under the existing agent restrictions; core compatibility tools
retain their existing behavior. Audit extensions before upgrading because
previously hidden extension tools may now be denied.

## Harness overhead and extension improvements

Start with the five context tools (`AFS_MCP_TOOL_CATALOG=core`) when the host
provides native skills and orchestration. Use the slim catalog for swarm
coordination or the `work` tool profile for professional work. Use a short
bootstrap once, retrieve specific evidence by path, and only load long
bodies when needed. `afs session quota` reports calls and recorded cost from
local AFS guardrails. Host subscription and provider account balances live
with the host. The search character budget and session pack token estimate
help bound the input sent to those hosts.

- Anthropic removed per-sprint planning and grading for a newer Claude
  model while keeping structured handoffs and a final evaluation. Treat
  extra agents and repeated coaching as changes to test on the current
  model. Its November memory study also distinguishes raw history,
  working notes, and consolidated memory.
  [Anthropic, Harness design for long-running apps](https://www.anthropic.com/research/harness-design-long-running-apps),
  [Anthropic, The components of agent memory](https://www.anthropic.com/research/components-of-agent-memory)
- Microsoft Copilot Studio hands large result sets to the agent as files.
  Microsoft Research's HarnessFlow evaluates candidate harness changes under
  a fixed trial budget. Keep AFS documents and receipts addressable by path
  and use a small matched eval before changing the catalog.
  [Copilot Studio harness](https://techcommunity.microsoft.com/t5/s/gxcuf89792/attachments/gxcuf89792/copilot-studio-blog/61/1/MSFT%20harness%20in%20MCS%20Quality%20November%202026.pdf),
  [Microsoft Research, HarnessFlow](https://www.microsoft.com/en-us/research/publication/harnessflow-mcts-guided-harness-optimization-for-llm-agents/)
- OpenAI defers integrations, caps tool output, and preserves prompt prefixes
  for caching. Prefer stable catalogs and bounded results, then let the host
  load a specialized tool when the task calls for it.
  [OpenAI, Frontier intelligence and efficiency](https://openai.com/index/gpt-5-6-frontier-intelligence-efficiency/)

For repeated friction, scoped `afs insights reflect --limit 50` can produce a
deduplicated candidate backed by local history without a model call. The
[reflection agent](INSIGHTS.md) provides an opt-in scheduled version. Review the
candidate alongside a reproduction, then use `afs guide extensions` when the gap
is workspace-specific. Each adapter uses the open `extension.toml` contract
for CLI modules, MCP tools, [context sources](CONTEXT_SOURCES.md), and
[research providers](INSIGHTS.md). Use the existing content-bound approval
API for external writes. Compare the same representative tasks with and without
the adapter and record task success, tool calls, tokens, and elapsed time.

## Evidence and remaining evaluation

Provider guidance supports reducing generic coaching while retaining concrete
requirements. Anthropic discusses progressive disclosure and prompt simplification
in its [Claude 5 context engineering guidance](https://claude.dev/blog/the-new-rules-of-context-engineering-for-claude-5-generation-models/).
Google recommends concise prompts with native thinking in the
[Gemini 3 developer guide](https://ai.google.dev/gemini-api/docs/gemini-3).
These are design inputs, not measurements of AFS performance.

Keep model settings separate: consult the
[Opus 5.5 guide](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-opus-5-5),
[Gemini Flash migration guide](https://ai.google.dev/gemini-api/docs/latest-model),
and [Gemini thinking guide](https://ai.google.dev/gemini-api/docs/thinking)
for the selected API and model. Sampling parameters and provider conversation
state are adapter concerns; this patch does not change them.

Compare minimal and full prompts on the same real tasks with the same model,
effort, tools, and acceptance criteria. Measure completed artifacts, permission
violations, tokens, elapsed time, and recovery after interruption. Unit tests
establish the local contracts; they do not establish a model-quality improvement,
remote-host acceptance, or the memory savings from retiring helper processes.
