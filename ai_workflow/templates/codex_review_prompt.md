# Codex Review Request: {{EXP_NAME}}

Review this experiment as the research lead and code reviewer.

Do not assume the executor implemented the task correctly. Use the task, report, diff, logs, metrics, and scope check as evidence.

Return a review with this structure:

## Decision

Choose exactly one:

- ACCEPT
- REJECT
- NEEDS_FIX
- NEEDS_ABLATION
- NEEDS_MORE_RUNS

## Implementation Correctness

- Did the diff implement the task?
- Any shape, dtype, device, gradient, randomness, checkpoint, or config bugs?
- Any silent failure risks?

## Scope Control

- Did the executor modify files outside the allowed scope?
- Did the executor touch forbidden data, split, metric, eval, or baseline behavior?

## Experiment Validity

- Are train/eval commands aligned with the baseline?
- Are metrics comparable to the baseline?
- Is more evidence needed, such as multiple seeds, ablations, or smoke tests?

## Required Fixes

List mandatory fixes before this experiment can be trusted.

## Next Action

Provide the next executable task, or state that no next task should be run.
