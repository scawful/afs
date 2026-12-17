# AGENTS.md

Purpose: make AFS itself get used in an AFS-first way.

Startup Contract
1. Start with `./scripts/afs session bootstrap --short --json` or the MCP prompt `afs.session.bootstrap` with `short=true`. Add `--agent-name NAME` (or export `AFS_AGENT_NAME`) to see messages and handoffs addressed to you. Load the full bootstrap only when the task needs its diagnostics.
2. If bootstrap is unavailable, call `context.status`, then `context.query`; use `context.read`/`context.list` for scratchpad follow-up.
3. Read scratchpad state and deferred notes before major edits.
4. Use `context.query` before asking for context that may already be in memory, knowledge, or scratchpad.
5. Prefer scratchpad/task/hivemind updates for handoff instead of ad hoc summaries.

MCP tool names here are canonical AFS names (`context.query`). Hosts using `AFS_MCP_TOOL_NAME_STYLE=claude` (Antigravity, Claude) expose them with underscores (`context_query`); hosts without MCP prompt support use the CLI bootstrap.

Working Rules
1. Clarify goals, constraints, and done criteria before major edits.
2. Prefer the smallest working change over architecture churn.
3. Touch only task-related files.
4. Keep hygiene high: no dead code or commented-out leftovers.
5. Follow `docs/ENGINEERING_PRACTICES.md` for exceptions, atomic file
   writes, typing, and tests. Never add entries to the ruff/mypy ratchet
   baselines in `pyproject.toml`; shrink them when touching listed files.
6. Run the fastest relevant verification command before finishing.
7. If checks cannot run, report exactly why and residual risk.
8. Ask before destructive actions (`rm`, force-push, history rewrite).

Delivery Contract
- Report what changed.
- Report what was verified.
- Report known gaps or follow-ups.

AFS Defaults
- Treat `scratchpad` as the default writable working area.
- Treat `memory` and `knowledge` as deliberate, durable updates.
- Use `items` for queued work and `hivemind` for cross-agent handoffs only when a task spans turns or tools.
- Do not start training, embeddings, background agents, or domain MCP tooling unless the task explicitly needs that surface.
- Use the host's native skill loader when available; AFS supplies skill roots and task context. Generic workflow coaching is optional; keep task constraints, permissions, and required checks.

Swarm coordination
- Poll `afs coord status --json` before multi-tool pending checks.
- Claim work (`afs jobs claim` / `afs tasks claim`) and paths (`afs claims claim`) before editing shared trees.
- Enable swarm profile with `AFS_SWARM_PROFILE=1` or `active_profile = "swarm"`; then accepted agreements (`afs handoff agree` / `afs board accepted`) are the default agreement surface. Non-swarm contexts stay opt-in.
- `afs doctor --fix` creates `.afs/swarm/session.json` + doorbell stubs when swarm is on. Export `AFS_AGENT_NAME` for stream-scoped mail.

Reference Material
- Agent harness upgrade guide: `docs/AGENT_INTEGRATION_UPGRADE.md`
- Compact startup and extension contracts: `docs/AGENT_CONTRACTS.md`
- Guided setup and approachable CLI guide: `docs/SETUP_GUIDE.md`
- Detailed agent/runtime docs: `docs/AGENT_SURFACES.md`
- MCP surface docs: `docs/MCP_SERVER.md`
- CLI docs: `docs/CLI_REFERENCE.md`
