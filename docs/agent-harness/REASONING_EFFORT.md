# Choose reasoning effort by task

Start bounded work at `medium` when selection is available and authorized. This is a house recommendation, not a change to model defaults or settings. Honor explicit user choices and the selected host's supported controls. Choose higher effort from the start when complexity warrants it; optimize for the accepted outcome and total work, not the lowest setting.

| Effort | Use it for this work. |
|---|---|
| `low` | Find symbols, format text, update ID-alias docs, or make a narrow edit whose solution is already known. |
| `medium` | Implement a bounded feature, adjust scene configuration, add focused tests, or review a contained change. |
| `high` | Debug uncertain mapper/camera state across subsystems, reason about 65816 timing/register invariants, or weigh coupled design choices. |
| `xhigh` | Resolve deep ambiguity left after a focused evidence-based attempt, or a consequential architecture decision such as AFS ownership/persistence boundaries. |
| `max` | Use for demanding problems when substantial reasoning serves the outcome; no arbitrary failed-attempt count is required. |
| `ultracode` | Include this additional effort exposed in Justin's UI when the task or his preference calls for it. Use the actual available selector; its API identifier remains unverified. |

Use these as flexible starting points, not rigid ceilings or guarantees. Higher effort can be useful; keep context focused and preserve required verification at every level.

Escalate for a specific unresolved question, conflicting evidence, or interacting invariants. Pause for missing data instead of retrying with more reasoning. Isolate the hard decision, then downshift mechanical follow-through. Preserve decisions, evidence, tests, and remaining uncertainty in the existing handoff so the next worker doesn't redo discovery. Explain an escalation briefly when useful; don't announce a ritual on every call.

## Model roles and assignment gates

December 3, 2026 policy based on the user's Oracle/Yaze transcript review. These are deployment choices for this workflow, not a universal model ranking. Apply them before dispatch or taking a task into a different kind of work. They do not authorize new agents, spending, provider changes or messages. Explicit user assignment to a model can override a role restriction for that task; choosing a model in the UI alone does not expand the task.

| Work | Assignment rule |
|---|---|
| Cross-system debugging, 65816 invariants, difficult Yaze implementation, independent technical review | GPT-6.2 Astra is eligible. Give it the concrete defect or outcome, current source and meaningful acceptance evidence. |
| Implementing an accepted design or correcting a named visual defect | Astra is eligible when the baseline, protected features and reference are explicit. Use native editable assets and compare the actual result; approval of one component does not approve redesigning the rest. |
| Open-ended art direction, terrain composition, character invention or exploratory encounter identity | Do not assign Astra as the default autonomous creative owner. Use the existing authorized designer or prepare the reference, options and bounded implementation work. Astra takes creative ownership only when the user deliberately assigns that role to Astra; do not silently route it to another provider. |
| Mechanical edits, inventory, routine checks and formatting | Use the existing capable worker or a lighter supported model when model selection is authorized. Do not start an expensive reviewer or increase effort just for administrative work. |
| Continuing cross-chat coordination | Assign a coordinator with the full objective, known authority, current owners and continuation condition. Astra may own a bounded integration/verification program; a broad continuing coordinator role requires an explicit assignment and must survive chat rotations intact. |

For a mixed task, keep technical work moving and separate only the creative decision. If the present model is outside its role and no authorized designer is available, prepare the matched reference and exact handoff, then ask one bounded routing question. Do not repeatedly request permission inside a role the user already authorized. Do not replace the user's desired design with the easiest thing to verify.

At rejection, first reassess the reference, baseline, medium and acceptance criterion. More reasoning effort is not a remedy for a wrong task interpretation. After a failed approach, require a changed hypothesis or reference before another expensive attempt. Keep accepted work, and honor a stop or requested transfer immediately.

These gates are agent instructions at task assignment and scope changes. They are not a runtime interception of the host's model selector. Verify model availability using the current host before an authorized dispatch; do not invent aliases or claim a model switch occurred when none did.

## Distinguish the controls

Confirm the actual choices exposed by the selected host. Justin reports `max` and `ultracode` as additional UI efforts; include them even when a cached API catalog differs. Model choice, effort, service/fast mode, and plan quota remain separate. Don't silently map `ultracode` to `ultra` or send an unverified API identifier. Catalog capabilities don't grant delegation or spending authority.

Observed `~/.codex/models_cache.json` on 2026-10-30 with `fetched_at=2026-10-30T23:16:30.511430Z`: it lists `low`, `medium`, `high`, `xhigh`, and `max`; some models also list `ultra`. It has no `ultracode` entry, which differs from Justin's reported UI; `ultra` remains a distinct catalog identifier. Service tiers are separate fields. Recheck support when changing models or hosts. This snapshot doesn't establish billing, remaining quota, or a linear usage/latency benefit from lowering effort.

Justin reports fast mode as roughly 1.5× speed with more usage. Treat that as his observed tradeoff, not a constant speed guarantee or billing multiplier. Prefer the actual exposed control.

The task-role gates above supersede the older blanket preference for Astra on “big problems.” Keep model availability, observed task performance and speculative model internals separate.

## Compare only when useful

An optional matched comparison can hold the task, inputs, acceptance criteria, and verification constant while comparing medium with a chosen higher effort. Record accepted outcomes, rework, elapsed time, and actual usage with source/time/units when exposed; mark missing usage unknown. Avoid concurrent duplicate writers. This proposes a comparison, not a benchmark run or new spending authority.
