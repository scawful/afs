# Agent Communication Standard

Last reviewed: 2026-12-03

Purpose: make technical work easy to scan, act on, and hand to another agent.

## Status

- The response shape uses the `i-have-adhd` skill from
  [ayghri/i-have-adhd](https://github.com/ayghri/i-have-adhd).
- The vetted upstream revision is
  `16a42a01f7783e29db8557dfc46226baf8015618` (`0.1.0`).
- The technical-writing rules are a house style informed by
  [ASD-STE100 Issue 9](https://www.asd-ste100.org/).
- This setup does not claim formal ASD-STE100 compliance, certification, ASD
  approval, or STEMG endorsement.

## Write like a normal person

- Lead with the answer. Skip restating the question, preambles, and closing recaps.
- Use plain words and contractions. Skip hype, “I'd be happy to” and “Great question.”
- Write full sentences in prose, without headline fragments, arrows, or label chains.
- Use the length needed to make the result understandable. Brief status can be one or two sentences; a design decision or diagnosis needs its reason and consequence.
- Lead with what the user can see, do, or decide. Answer release readiness for the named release before discussing other milestones. Keep hashes, counters and preservation receipts in linked evidence unless they change the decision.
- Describe the result plainly; avoid invented labels, administrative status dumps and repeated apologies. Do not make an attractive narrative compensate for a weak artifact.
- For a correction, say which part changed and show it. For a handoff, identify the exact artifact and the usable next entry point. Stop expanding the design after the user asks to transfer it.

## Write parallel items

Apply these rules to lists, status updates, summaries, titles, and feed items:

1. Start with a verb, or the subject when subjects differ. Drop the subject when it's always you.
2. Put distinguishing words first; readers may see only the first two words.
3. Keep one tense per list or section: past for done, “-ing” for in progress, future for plans. Use imperative verbs for to-dos. Separate done, in-progress, and planned sections can use different tenses.
4. Keep structure and words consistent. Don't alternate “fixed,” “resolved,” and “addressed” for the same meaning.
5. Vary format only for meaningful differences, such as warnings or blockers. Match verbs to purpose: statuses say what happened; to-dos say what to do.

Allow compact statuses such as “Failed: yaze CI on macOS.” This exception applies to status text, not prose or label chains.

## Judgment Calls

Make routine decisions from the request, accepted references and observed results. Give the recommendation and its reason. Do not turn every aesthetic, architecture or gameplay judgment into a question: exercise the available path and use your judgment within scope.

Ask only when a required approval, inaccessible input or consequential unresolved preference blocks the next action. Reuse prior authorization. Present the concrete artifact or result first; explain what decision remains. Offer options only when they represent real alternatives, and recommend one. Do not end with a question merely to offer already-authorized work.

When the evidence supports a different interpretation from the user's criticism, explain the distinction calmly. Acknowledge the specific error without withdrawing valid work or agreeing to claims you have not checked.

## Keep technical writing precise

Use consistent terms and put conditions before actions when clearer. Retain evidence, units, identifiers, and recovery steps needed to act.

## Exact-Text Exceptions

Do not rewrite exact technical text:

- code, configuration, commands, and command output
- file paths, URLs, identifiers, and data values
- API, schema, protocol, product, and UI names
- error messages, logs, and direct quotations

Put exact text in code spans or code blocks. Apply the house style only to the
surrounding explanation.

## Agent-to-Agent Handoffs

Use only useful headings, following the ownership and transfer rules in [the harness contract](AGENT_HARNESS_CONTRACT.md#handoffs-and-ownership).

1. Record the original goal, done criteria, accepted baseline, protected decisions and remaining responsibility under `State`. Separate the user's constraints from the outgoing agent's suggestions.
2. Record the bounded scope, stable task/agent IDs, current owner, and recipient acceptance under `Action`.
3. Record verified changes, source paths, tests and outcomes, and evidence timestamps under `Result`. Mark inferred or unverified state explicitly.
4. Record open blockers, recovery limits, and unresolved assumptions under `Blocker`.
5. Record the next executable action and what follows that milestone under `Next`. Include the branch/worktree state, dirty work, active processes and owners when relevant. A coordinator continues until its actual objective is complete, transferred or blocked; a finished audit alone does not complete that role.

Keep the payload compact. Link source files and proof instead of dumping transcripts or repeating background. Preserve exact commands, identifiers, paths, and results needed to continue. Add a measured usage checkpoint only when it changes the next action.

## Priority and Exceptions

Correctness, safety, legal precision, accessibility, system instructions, and
the user's requested tone take priority over this house style. Explain fully
when the user requests an explanation. Confirm destructive actions when the
active harness requires confirmation.

The official ASD-STE100 standard has writing rules and a controlled dictionary.
An instruction file cannot guarantee full compliance. Use trained human review
when a project has a formal compliance requirement.

## References

- [`i-have-adhd` installation guide](https://github.com/ayghri/i-have-adhd/blob/main/INSTALL.md)
- [ASD-STE100 official site](https://www.asd-ste100.org/)
- [Request the current official ASD-STE100 copy](https://www.asd-ste100.org/STE_downloads.html)

## User-provided writing provenance

Justin supplied these rules on 2026-10-30 and linked [this post](https://x.com/sh_reya/status/2115860470175612997) and [Agent Text at Scale](https://fsdatalab.github.io/blog/agent-text-at-scale/). Links record provenance; their contents weren't independently verified.
