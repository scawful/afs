# AFS Core Architecture

## Design Goal

AFS treats context as first-class filesystem state so agents can operate with explicit,
inspectable, and mountable working memory.

## Core Layers

### 1. Context Layer

- `AFSManager` manages `.context` roots and mount operations.
- Mount roles are typed (`MountType`) and policy-governed.
- Metadata defines directory role mapping and manual-protection behavior.
- Runtime surfaces resolve mount roots by role, so remapped directories remain
  valid across CLI, MCP, health, and background services.

Primary modules:

- `afs/manager.py`
- `afs/models.py`
- `afs/mapping.py`
- `afs/context_paths.py`
- `afs/context_fs.py`

### 2. Config Layer

- `afs.toml` + user config are merged into typed schema.
- Profiles resolve inheritance, env overrides, and extension overlays.
- Extensions are loaded from `extensions/*/extension.toml` and from opt-in
  companion repos named like `afs_<name>` / `afs-<name>`.

Primary modules:

- `afs/config.py`
- `afs/schema.py`
- `afs/profiles.py`
- `afs/extensions.py`

### 3. Policy and Grounding Layer

- Directory policy enforces read/write/execute capabilities per mount role.
- Hook events guard context IO and agent dispatch.
- Extension hooks can be composed with profile policy.

Primary modules:

- `afs/policy.py`
- `afs/grounding_hooks.py`

### 4. Interface Layer

- CLI (`afs`) for context, profile, workspace, skills, embeddings, health.
- MCP server for structured tool access (`context.read`, `context.write`, and
  compatibility aliases like `fs.read`/`fs.write`).
- Extension-provided MCP tools can be registered from manifests.

Primary modules:

- `afs/cli/`
- `afs/mcp_server.py`

### 5. Policy-Checked Execution Layer

- Immutable requests separate untrusted command intent from trusted execution
  policy.
- A pure inspection step resolves the executable and working directory, checks
  environment and backend permissions, and produces a deterministic request
  hash without launching a process.
- The portable backend re-inspects immediately before spawn, uses structured
  argv by default, bounds time and output, and emits redacted audit records.
- The current backend supports process isolation with inherited networking. It
  fails closed for sandbox, container, or network-deny requests.

Primary modules:

- `afs/execution/`
- `afs/protocols/execution/`
- `afs/cli/execution.py`

See `docs/EXECUTION_BROKER.md`.

### 6. Optimization Evidence Layer

- Versioned JSON Schema records define candidate evaluation, policy, and
  decision contracts independently of Python.
- A pure Pareto-style gate compares immutable evidence and returns only a
  review recommendation.
- Candidate generation, execution, activation, and rollback are separate trust
  boundaries; core does not treat an LLM proposal as authority.

Primary modules:

- `afs/protocols/optimization/`
- `afs/optimization/`
- `afs/cli/optimize.py`

See `docs/OPTIMIZATION_PROTOCOL.md`.

## Extensibility Model

AFS extension points are explicit:

- Plugins: Python module discovery
- Extensions: `extension.toml` mount/policy/CLI/agent declarations
- Companion repos: user-owned `afs_<name>` repos with their own manifest,
  import paths, MCP surface, and overrides
- Hooks: pre/post operation command hooks
- MCP tools/resources/prompts: extension module factories via `[mcp_tools]`
  or `[mcp_server]`

## Operational Diagnostics

`afs health` reports:

- active profile and mount state
- monorepo bridge freshness
- embedding index age summary
- extension and hook registration state
- MCP registration and runtime status

## Scope Boundary

Core AFS docs and code avoid domain-specific model-training, assistant, or
private connector workflows. Those belong in companion extensions.

Core AFS may still own generic training/feedback orchestration primitives when
they are reusable across repos and model families.
