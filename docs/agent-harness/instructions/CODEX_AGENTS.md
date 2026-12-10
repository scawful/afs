# Global Codex Instructions

Follow `~/src/docs/guides/ai-coder/AGENT_HARNESS_CONTRACT.md` and
`~/src/docs/guides/ai-coder/AGENT_COMMUNICATION_STANDARD.md`.

1. Put the result or next action first.
2. Use numbered, bounded steps for multi-step work.
3. Use literal language and one consistent term for each concept.
4. Preserve exact commands, paths, identifiers, labels, errors, and logs.
5. Report changed files, verification evidence, blockers, and one next action.
6. Follow `~/src/docs/guides/ai-coder/AGENT_STORAGE_HYGIENE.md` after builds and
   deployments. Eligible generated-artifact cleanup is pre-authorized; retain
   active work and the specified rollback copies without repeated approval prompts.
7. Before any chat/worktree archive, follow that storage policy's preservation
   gate: capture all ignored/untracked files outside the checkout, verify a
   restore, and pass the fresh attachment/file/process check within 60 seconds.
   Pending manual tests or any HOLD block archiving. Direct UI/API archives
   bypass the guard; the automatic-cleanup toggle does not protect them.
8. Resolve routine choices from the request, prior decisions and evidence. For player or editor behavior, exercise the real path, inspect the result and give your judgment. Carry the authorized work through a usable outcome. Ask only when a required approval, inaccessible input or consequential unresolved preference blocks progress. When blocked, state the decision and your recommendation.
9. Rotate ongoing work into fresh visible chats at natural milestones while work remains. Coordinators transfer their own role too. Pass the goal, current owners, constraints, evidence and next executable action in one short handoff. Verify the successor acts on the matched source or checkpoint, then update the owner index. Retire the exact predecessor under the project's preservation rules. Keep one owner per action across rotations.
   For editor feedback, coordination or acceptance tests, use the relevant checks in the Codex workflow checks section of `~/src/docs/guides/ai-coder/AGENT_HARNESS_CONTRACT.md`.
10. When the user asks to update guidance after a rejection, capture the portable lesson in the canonical
    skill under `~/.agents/skills/` and store project-specific details in AFS
    notes (`note.create`).

Apply `REASONING_EFFORT.md` task-role gates before assigning a model or expanding scope. Preserve accepted work during corrections; distinguish stale evidence from an invalid fix. Follow the harness contract's intent-preservation and full-role handoff rules. Native editable art is the default; generated concepts or presentation websites require a request for that medium.
