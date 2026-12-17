# Changelog

All notable changes to AFS are documented here. AFS follows Semantic Versioning while it is pre-1.0: minor versions may refine public APIs, and patch versions are bugfix-only.

## [Unreleased]

### Added

- Expanded `FROZEN_SLIM_MCP_TOOLS` from 19 to 28 tools with swarm coordination
  parity (`coord.status`, `claim.acquire`, `claim.release`, `claim.list`,
  `work.ready`, `work.claim`, `work.update`, `handoff.agree`) and progressive
  discovery (`afs.discover`). Deprecated `fs.*` and `hivemind.*` aliases are
  hidden from `tools/list` while remaining callable by name. Added MCP
  `resources/templates/list` and `isError: true` responses for runtime tool
  execution failures.
- `afs setup --yes --apply` has portable defaults and supports a JSON apply
  receipt. `afs setup --upgrade` verifies existing workspace state and
  extension manifests after an install update. Index rebuilds are opt-in.
- `afs plugins --manifest` validates a local extension before activation, and
  `afs plugins --check` provides a failing exit status for configured errors.
- Linux and Windows run the same installed-wheel workflow through workspace
  setup, task coordination, extension CLI and source activation, upgrade
  verification, and MCP queries.

- Five-tool `core` MCP catalog and opt-in `work` tool profile. Task lists now
  page compact, scope-filtered summaries with owner and due-date filters.
  `afs tasks create`, `list --due-by`, and `complete` work without MCP.
- `afs session quota` reports local AFS guardrail usage. `context.query` caps
  result text and skips implicit indexing and refresh in swarm mode.
- `afs guide work` and `afs guide extensions` document portable workspace
  setup and the extension contract. Scoped reflection can suggest an adapter
  after repeated MCP failures.

- Slim MCP catalog grows by three swarm tools: `handoff.ack`, `approvals.list`,
  and `task.list` (still frozen in `FROZEN_SLIM_MCP_TOOLS`; CHANGELOG required).
- `afs coord status [--json] [--agent NAME]`: one-shot pending coordination poll
  (messages, handoffs, agent-jobs, tasks, approvals, board leases).
- Path/repo claims: `.afs/claims.sqlite3` with `afs claims claim|list|renew|release`,
  surfaced in `coord status` / session brief, and overlap warnings in `afs doctor`.
- Atomic work claims: `.afs/work_claims.sqlite3` gates `afs jobs claim`,
  `afs tasks claim`, and MCP `task.claim` / `agent.job.claim` (lease + race-safe).
- Swarm profile (`AFS_SWARM_PROFILE=1` or `active_profile=swarm`): accepted
  agreements default, `.afs/swarm` session/doorbell stubs via `afs doctor --fix`,
  and `coord status` session registration fields.
- Windows: native PowerShell install and task-flow smoke, junction and
  extended-path checks, and a migration test that verifies apply fails closed.
- `afs session bootstrap` takes its agent name from `AFS_AGENT_NAME` when
  `--agent-name` is not given, so a harness can export it once and every
  bootstrap shows that agent's messages and handoffs. Without any name, the
  short brief's `pending` now carries a hint instead of silently omitting mail.
- **afs-lite boundary** ([docs/AFS_LITE_BOUNDARY.md](docs/AFS_LITE_BOUNDARY.md)):
  core agent surface is files, mail, status, handoffs, and skill roots.
  Training and embeddings CLI/MCP entry points fail closed unless
  `afs[training]` / `afs[embeddings]` (or provider SDKs) are present or
  `AFS_ENABLE_TRAINING=1` / `AFS_ENABLE_EMBEDDINGS=1` is set. The repo
  `./scripts/afs` wrapper enables both by default.
- History / scratchpad retention defaults (`history.retention_days=30`,
  `scratchpad.retention_days=14`) with `afs history reap --dry-run|--apply`
  and an `afs doctor` dry-run suggestion. Daily event logs still gzip via
  `afs events archive`; indexers continue to exclude `embeddings/` and `*.bak*`.
- Frozen slim MCP catalog (`afs.mcp.catalog.FROZEN_SLIM_MCP_TOOLS`) guarded in
  CI; builtin tool schemas live in `afs.mcp.builtin_tools`.

### Changed

- The short session brief no longer cuts `state.md`/`deferred.md` silently: a
  note over 1,200 characters is cut at a line break and ends with
  `[truncated: N more chars, see <path>]`, and its entry carries `more_chars`.
- Soft-deprecate MCP `fs.*` aliases (removal scheduled for 0.3) and mark
  legacy `afs.search` / `afs.codebase.*` as prefer-`context.query` surfaces.
- Removed unreachable packages: benchmark(s), evaluation, quality, deployment,
  comparison, pretraining, moe, registry, notifications (health retained).

### Fixed

- `afs context validate` no longer fails on contexts without the retired
  `hivemind/` directory: `messages/` satisfies that role (a custom directory
  mapping is still required as configured).
- `afs health status` no longer reports CRITICAL for a healthy setup: the
  overall score is normalized by the weights of the categories that ran, so a
  basic check that only scores "system" reads 0.8 as 0.8 instead of 0.2.
- The test suite isolates the agent registry (`AFS_AGENT_REGISTRY_PATH` per
  test), so running tests no longer leaves fake entries in
  `~/.afs/agent_registry.json`.
- `afs services status` and the `afs health` maintenance line report a service
  that runs under an installed systemd/launchd unit as running; only processes
  started by `afs services start` used to count, so active units showed
  `stopped`.

### Added (earlier)

- Compact, read-only session startup with native skill roots and optional full
  prompt scaffolding. Task constraints, schemas, and approval guidance remain.
- SHA-256 conditional text writes shared by CLI and MCP, plus single-file SSH
  delivery with a destination-side precondition and no automatic conflict retry.
- Content-bound work approvals, external event ingestion, diagnostics for inert
  extension declarations, and explicit authorization for hidden extension tools.
  Legacy approvals without a content digest require a new human decision;
  identical legacy requests retain their existing record without gaining approval.
- Native Anthropic Messages API support with stable-system prompt caching, a
  configurable `claude-sonnet-5` default, and preserved tool-call IDs across
  provider-neutral agent loops. A separate `AFS_GEMINI_SUBTASK_MODEL` route
  defaults bounded delegated work to stable `gemini-3.8-flash` while leaving
  provider endpoints and credentials under host control.
- An opt-in version 2 central context layout with six human-facing categories,
  stable project/common scopes, a project registry, and hash-bound private
  migration plans. Mapping schema v2 adds reason-bearing `retained_sources`
  and nested `retained_paths`; plans containing these source-only exclusions
  use schema v3 and prove both whole-source and candidate-copy totals. Excluded
  paths are not copied, but remain fingerprinted, and links or non-portable
  names are allowed only within an explicit exclusion. Mapping schema v1 and
  plan schema v2 remain supported. Reviewed generic mappings still accept
  exact unknown top-level names only and target `<category>/common/...` or
  `.afs/compat/imported/...`. Version 1 discovery and compatibility aliases
  remain available; AFS never migrates a live root implicitly.
- A fail-closed `afs layout migrate --plan PLAN` preview and destination-only
  apply path. Preview is read-only; apply requires `--apply`, a `--because`
  rationale, and controlling-terminal confirmation. Migration requires a
  separate nonexistent destination, never modifies or deletes the source,
  distinguishes whole-source evidence from `copy_bytes` capacity, blocks
  unreviewed links, copied non-portable names, hard links, and special files,
  and publishes the v2 marker last.
  Caught pre-marker failures are quarantined as `.failed-*` when the rename
  succeeds; a hard process or host interruption may leave an unmarked partial
  destination for explicit inspection and relocation before retry.
  Activation/swap, rollback, and cleanup remain separate future human-gated
  operations; any rollback manifest is informational and records source
  preservation rather than restoring data. Windows audit and planning remain
  available, while migration preview/apply fail closed until private-DACL
  support lands. Exit codes distinguish ready/applied/already-applied (`0`),
  invalid/blocked/refused (`2`), an authorized apply failure with its retained
  path when available (`3`), and a generic internal CLI failure (`1`).
- Plain-language, scope-aware CLI and MCP workflows for starting sessions,
  searching and listing files, durable notes, immutable handoff revisions,
  messages, projects, jobs, missions, health checks, and repair guidance.
- Local-first scoped hybrid search with explicit semantic opt-in, atomic index
  publication, consent-aware project coverage, and stable
  `gemini-embedding-2` defaults at 768 dimensions.
- Scoped Insights workflows: locally refreshed `research`, explicit semantic
  and allowlisted internet extensions, deterministic payload-free reflection
  of repeated failures (routine completion/activity is ignored), and
  human-reviewed candidates with no automatic promotion. The optional
  scheduled research and reflection agents are not enabled by default;
  research writes scratchpad-only reports and requires literal network
  consent plus a provider and domains before using the internet.
- Session packs and prepared-client packs now require explicit `--semantic`
  (or MCP `semantic=true`) before creating or invoking a remote query embedder.
- Engagement primitives that keep human judgment in the loop: approvals
  approve/reject on both surfaces now require a `--because` rationale and an
  interactive human confirmation (headless approval fails closed), with
  reviewer provenance recorded in history; missions carry a human-authored
  `acceptance` field with recorded provenance; `afs calibration review`
  resurfaces the window's decisions with their rationales for outcome
  scoring (`afs calibration score` is itself confirmation-gated with
  scored-by provenance, rejects unknown refs, and stores global gate-
  decision outcomes globally so they never resurface unscored in another
  context; `--markdown` emits a weekly-review digest);
  `afs session bootstrap --engage` asks for a top-priority prediction before
  revealing the queue (never in `--json` mode) and logs it to the calibration
  trail; and the `implementation-plan` schema gains a `human_intent` section
  agents must never author, enforced structurally by
  `afs schema validate --skeleton`.
- Human judgments now cross a decision-scoped store capability minted by a
  cross-platform controlling-terminal broker, with UID/SID-derived identity
  and fail-closed refusal when OS identity is unavailable. Capabilities bind
  the exact store, record, rationale/note, and process and are single-use.
  Programmatic store APIs cannot forge authorization or calibration
  provenance; programmatic predictions are excluded from human calibration;
  mission text becomes an `acceptance_suggestion` without the capability;
  approval clearing archives crash-repaired decision history; active approval
  state is corruption-failing, atomically replaced, refreshed across processes,
  and bound to exact action details; work approvals use an atomic execution
  claim and reopen legacy unconfirmed approvals for human review; calibration
  JSONL appends are locked, fsynced, and repair torn tails; mission updates are
  serialized and bounded human-confirmed acceptance now reaches bootstrap
  prompts; and malformed or changed `human_intent` anchors fail with correction
  guidance.
- Versioned, packaged JSON Schema contracts for optimization evaluation,
  policy, and decision records.
- Pure `afs optimize decide` evidence gate with deterministic hashes, stable
  reason codes, and no execution or promotion authority.
- Cross-language optimization protocol documentation and runnable fixtures.
- Versioned execution request, inspection, and record schemas plus a public
  typed Python policy-checking API.
- Read-only `afs execution inspect` and a portable process backend with bounded
  time/output, scrubbed environments, and redacted audit records.
- Structured verification executions routed through the execution broker.
- Focused execution-contract CI coverage on Linux, macOS, and Windows.
- Bounded matched-skill body delivery in session bootstrap and prepared client
  prompts, with optional CLI and MCP bootstrap focus arguments.
- Bundled operating skills included in wheel and source distributions.
- Bounded `skill.match` and root-contained `skill.read` MCP tools in the
  default slim catalog, including every session tool profile.
- Twelve bundled workflow skills covering sessions, missions, search, health,
  events, memory, approvals, schemas, verification, authoring, and CLI routing.
- Validated per-tool and `[mcp_tools]` catalog controls for extension discovery.
- A conservative default supervisor set for empty profiles: daily context
  audit, knowledge/memory index refresh, weekly skill mining, and a daily
  scratchpad briefing. Defaults are configurable and never augment a custom
  agent list implicitly.
- Versioned extension-manifest validation with bounded diagnostics, isolated
  CLI registration failures, and surfaced doctor/plugin reports.
- Event reactor: `on_event` agent start conditions match history events and
  hivemind messages with `"<kind>[:<detail>]"` fnmatch patterns. Delivery is
  transactional — bounded source checkpoints and a coalesced per-agent
  pending-route outbox commit together under an exclusive lock, so blocked
  routes retry without pinning unrelated backlog and a failed state save loses
  neither side. Complete positional/exact-identity records are delivered on
  durable arrival regardless of untrusted future or skewed timestamps.
  Unknown `on_event_action` values fail closed; the `job` action passes the
  same supervisor gates as spawns and embeds only opaque route audit IDs in
  prompts; debounce (`event_debounce`, default 5m) is persisted at ack so it
  also covers job actions, while failed/future start clocks cannot suppress a
  retry; recovery config edits preserve parked routes; hivemind sends publish
  atomically and exact file identities preserve newly copied/backdated
  messages; finite discovery/file rounds plus exact retry identities prevent
  unreadable files, copied/backdated ingress, or partial history tails from
  starving one another across bounded scans;
  timestamp-only v1/v2
  state conservatively replays extant source content once when upgrading to
  positional/exact checkpoints, while tuple-based v3 state does the same for
  its unprovable hivemind inventory; stable malformed records, including
  strict-JSON violations, unsafe timestamp offsets, invalid provided expiries,
  and oversized complete
  history records are skipped and counted; transient history mount loss fails
  closed without pruning offsets; initialized markers/checkpoints use bounded
  ASCII parsing; source checkpoint names must be UTF-8 and lock/source I/O
  failures preserve durable state; persistent process-launch failures reuse
  restart backoff and circuit-breaker gates without advancing debounce; the
  hivemind bus is canonical (history mirrors of sends are excluded); and
  `AgentConfig` round-trips now preserve custom mapping keys. Version-5 cursor
  and job-queue replacements are flushed before publication (including Windows
  write-through moves), job receipts require a later durable confirmation,
  event reasons carry only opaque route/source fingerprints, active-job
  coalesces are exported as the per-cycle `reactor_jobs_coalesced` metric, and
  the cooperative trust boundary is documented.

### Changed

- Claude setup now installs one `SessionStart` grounding hook by default,
  omits duplicate skill bodies, and offers explicit per-prompt or MCP-only
  modes. Generated setup no longer embeds a user-specific context path.
- Refreshed GitHub Actions dependencies to current Node-runtime-compatible releases.
- Narrowed CI type checking to the release-critical slice while broader type debt remains tracked in `ROADMAP.md`.
- Fixed hcode/OpenCode wrappers to request the supported generic session-pack
  model while retaining their client-specific prompt profile.
- Deprecated verification string commands; they are blocked by default, require
  an explicit legacy-shell opt-in during migration, and will be removed in
  `0.4.0`.
- Supervisor child processes now inherit an explicit `AFS_CONFIG_PATH`, watch
  signatures follow symlink-mounted sources, and missing completion records
  fail closed instead of looking like successful scheduled runs.

## [0.2.0] - 2026-07-09

### Added

- Executive-friendly overview in `docs/EXECUTIVE_SUMMARY.md`.
- Research lineage map in `docs/LINEAGE.md`.
- MCP tool-name compatibility for clients that require underscore-safe tool names.
- Release, contribution, security, and roadmap documentation.
- Version metadata in package code, packaging metadata, and release workflow.
- Extension authoring guide and hello-world extension example.

### Changed

- Core AFS is now framed as a generic agentic filesystem/context platform.
- Domain-specific training, cost, quality-gate, and private workflows are documented as extension-owned.
- README, setup, and development docs now prioritize quick onboarding and staged release flow.
- License metadata and root license file now agree on MIT.

### Removed

- Stale core examples for moved extension modules (`afs.continuous`, `afs.cost`, `afs.gates`) from the public example set.
- Main-branch CI references to project-specific model names and private deployment assumptions.

## [0.1.0] - 2026-01-14

### Added

- Initial core AFS runtime with context roots, MCP server, session bootstrap, context packs, memory consolidation, agent harness support, and guardrailed tooling.

[Unreleased]: https://github.com/scawful/afs/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/scawful/afs/compare/v0.1...v0.2.0
[0.1.0]: https://github.com/scawful/afs/releases/tag/v0.1
