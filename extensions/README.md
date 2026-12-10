# AFS Extensions

`extensions/` defines installable adapters that layer project-specific behavior onto core AFS without forking core code.

## Layout

Each extension lives in its own directory and must include `extension.toml`.

```text
extensions/
  workspace_adapter/
    extension.toml
    skills/
    knowledge/
```

## Run the bundled example

`example_work` registers a read-only task source with one fixture. From the
checkout root, point AFS at the extension directory and opt in.

```bash
export AFS_EXTENSION_DIRS="$PWD/extensions"
export AFS_ENABLED_EXTENSIONS=example_work
afs plugins --manifest extensions/example_work --json
afs plugins --check --json
afs sources list --json
afs sources status --path . --json
```

In PowerShell use `$env:AFS_EXTENSION_DIRS = Join-Path $PWD 'extensions'` and
`$env:AFS_ENABLED_EXTENSIONS = 'example_work'`. In a disposable v1 context,
preview records with `afs sources sync --provider example_work_tasks --path . --json`.
Use `--apply` to write them to that context. V2 supports listing and status
for sources; scoped source ingestion is pending.

Copy the example to a separate extension directory, give it unique extension,
provider, and Python module names, and replace the fixture with a narrowly
scoped read. Use the same API for calendar, CRM, ticket, or document adapters.
Add one representative workflow to the eval suite and measure task success,
tool calls, output size, and elapsed time before and after enabling the
extension. Use `afs guide extensions` to find the workflow from any install.

## Manifest Schema

```toml
name = "workspace_adapter"
description = "Private workspace adapter"
api_version = 1

knowledge_mounts = ["knowledge/work"]
skill_roots = ["skills"]
model_registries = ["config/chat_registry.toml"]
cli_modules = ["workspace_adapter.cli"]
policies = ["no_zelda"]

[hooks]
before_context_read = ["scripts/hooks/before_context_read.sh"]

[mcp_tools]
module = "workspace_adapter.mcp_tools"
factory = "register_mcp_tools"
# Optional extension-wide default for this factory; defaults to "full".
catalog = "slim"
```

## Config + Env

- `afs.toml`:

```toml
[extensions]
auto_discover = true
enabled_extensions = ["workspace_adapter"]
extension_dirs = ["./extensions"]
```

- Environment overrides:
- `AFS_EXTENSION_DIRS` (OS path separator, semicolon on Windows and colon on POSIX)
- `AFS_ENABLED_EXTENSIONS` (comma/space separated)

## MCP Tool Extension Point

If an extension needs custom MCP tools, implement a Python module and declare it in
`[mcp_tools]`.

Factory contract:

- callable name defaults to `register_mcp_tools`
- return value is `list[dict]`
- each dict requires:
  - `name`
  - `description`
  - `inputSchema` (or `input_schema`)
  - `handler` callable (`handler(arguments)` or `handler(arguments, manager)`)
  - optional `catalog`: `"slim"` opts into the default `tools/list`; `"full"`
    keeps the tool full-catalog-only

Catalog behavior is fail-closed:

- `[mcp_tools].catalog` defaults to `"full"` and applies only to tools from the
  `[mcp_tools]` factory.
- A per-tool `catalog` overrides that default. This is how one tool opts out of
  an extension-wide `"slim"` setting.
- `[mcp_server]` and profile-contributed tools default to `"full"`; they opt in
  per tool.
- Only `"full"` and `"slim"` are valid manifest and per-tool values. An invalid
  value rejects the affected manifest or MCP surface rather than exposing it.

## Validation

Run `afs plugins --manifest <extension-directory> --json` to check a local
manifest before enabling it. Run `afs plugins --check --json` once it is
configured. The latter returns a nonzero exit status for validation errors and
enabled names that cannot be found. To exercise the implementation, call the
extension's CLI command, source preview, or MCP tool in a fresh AFS process.
CLI modules declared via `cli_modules` expose `register_parsers(subparsers)`.

Manifests are validated at load time. `api_version` is optional and defaults
to `1` (the only supported version); declaring an unsupported version is a
hard error. Existing `schema_version = "0.1"` manifests remain compatible.
Wrong-typed fields, malformed nested tables, invalid module names, and an
`[mcp_tools]` section without a module are errors. Unknown keys produce bounded
warnings with did-you-mean hints. A manifest that fails validation is skipped
(with a logged warning) while the rest still load. Inspect problems with
`afs doctor` or `afs plugins --json`
(`extension_errors` + per-extension `warnings`).

## Notes

Core `afs` should only ship generic primitives. Domain-specific content belongs in separate extension repos and is mounted via manifests.
