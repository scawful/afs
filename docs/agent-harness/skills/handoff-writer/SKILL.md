---
name: handoff-writer
description: Write durable, task-specific handoff notes for another agent or future session. Use when asked for a handoff, continuation prompt, next-agent prompt, AFS handoff, breakpoint note, or when work must pause cleanly.
---

# Handoff Writer

## Goal
Leave enough verified state for the next agent to continue without reconstructing the conversation.

Follow the [shared transfer and usage rules](../../AGENT_HARNESS_CONTRACT.md#handoffs-and-ownership) and [compact payload guidance](../../AGENT_COMMUNICATION_STANDARD.md#agent-to-agent-handoffs).

## Workflow
1. Find the canonical location.
   - AFS task: discover context and write under `scratchpad/handoffs/`.
   - Repo task: use an existing `docs/`, `scratchpad/`, or handoff file pattern.
   - Chat-only request: return a concise copy-paste prompt.
2. Capture only useful facts:
   - original goal, done criteria and the full unfinished responsibility
   - accepted artifact/version, protected edits, rejected approaches and the user's exact consequential rulings
   - files changed or intentionally left alone
   - commands run and outcomes
   - current blockers, exact next step and what follows that milestone
   - authorized model role and task scope; distinguish actual user restrictions from the sender's suggested plan
   - important paths, commit hashes, ports, device names, model IDs, socket paths
3. Mark evidence as verified, inferred, or unverified.
4. Avoid dumping chat history. Prefer concise routing and proof handles. A coordinator transfers the ongoing role; a completed support check does not complete the parent goal. Check that the successor prompt neither drops responsibilities nor invents stop/approval gates.
5. If the user asked for an AFS handoff, write the actual file before final response.

## Output Shape
Use the shared compact payload headings (`State`, `Action`, `Result`, `Blocker`, `Next`) unless the task has an established handoff format.

## Guardrails
- Do not update `memory` or `knowledge` mounts unless explicitly requested.
- Do not invent completed verification.

On an explicit stop-and-handoff request, preserve the exact current artifact and pending changes. Do not perform another design pass. A request to review archived work does not itself authorize waking owners; archive and activation are separate actions.
