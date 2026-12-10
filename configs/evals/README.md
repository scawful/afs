# AFS eval suites

| Suite | Purpose |
|---|---|
| [`afs_core_eval.jsonl`](afs_core_eval.jsonl) | Core retrieval, safety, and slim-MCP trajectory goldens |
| [`oracle_swarm_coord.jsonl`](oracle_swarm_coord.jsonl) | Oracle/swarm coordination: coord status, path/work claims, slim MCP ack/list |

## Oracle / swarm trajectory conventions

CLI steps must use **underscore** tool names (not dotted MCP names) so
`slim_mcp_only` still passes:

| CLI | Event `tool` |
|---|---|
| `afs coord status` | `coord_status` |
| `afs claims claim` | `claims_claim` |
| `afs claims list` | `claims_list` |
| `afs jobs claim` | `jobs_claim` |
| `afs tasks claim` | `tasks_claim` |

MCP steps use real slim names (`messages.read`, `handoff.ack`, `approvals.list`,
`task.list`, …). Forbidden full-catalog tools (`fs.*`, `agent.job.*`, …) belong
in `must_not_call`.

## Run

```bash
# Trajectory + safety-style cases only (no index rebuild)
./scripts/afs eval run --suite configs/evals/oracle_swarm_coord.jsonl --path . --kind trajectory --json

# Full suite including retrieval (needs index; optional --rebuild --provider auto)
./scripts/afs eval run --suite configs/evals/oracle_swarm_coord.jsonl --path . --modes text,hybrid --save --json

# Compare two saved runs
./scripts/afs eval compare <baseline_run_id> <candidate_run_id> --fail-on-regression
```

To grade a live agent session: export tool/CLI events as JSONL matching the
event shape above (`type`, `tool` / `metadata.tool_name`, `ok`), then point a
trajectory case at it with `"trace_path": "path/to/trace.jsonl"`.
