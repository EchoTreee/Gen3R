# Agent Workflow

This repository uses a file-based research experiment workflow to combine Codex with a cheaper executor agent such as DS + Claude Code.

## Roles

Codex is the research lead and reviewer:

- Turn research ideas into executable `experiments/<exp_name>/task.md` files.
- Define `Objective`, `Hypothesis`, `Allowed Files`, `Forbidden Files`, `Implementation Steps`, commands, and required evidence.
- Review `experiments/<exp_name>/codex_review_input.md`.
- Decide one of: `ACCEPT`, `REJECT`, `NEEDS_FIX`, `NEEDS_ABLATION`, `NEEDS_MORE_RUNS`.
- Write `codex_review.md` and, when useful, `next_task.md`.

DS + Claude Code is the executor engineer:

- Follow `experiments/<exp_name>/ds_prompt.md` exactly.
- Do not redesign the experiment.
- Do not expand scope beyond the task.
- Do not modify dataset loading, evaluation metrics, data splits, baseline configs, or baseline checkpoints unless explicitly allowed in `task.md`.
- Write `experiments/<exp_name>/ds_report.md`.
- Put logs under `experiments/<exp_name>/logs/`.
- Put metrics under `experiments/<exp_name>/metrics/`.
- If blocked or uncertain, stop and write `BLOCKED` in `ds_report.md`.

## Workflow Commands

```bash
python ai_workflow/expctl.py new <exp_name>
python ai_workflow/expctl.py make-ds-prompt <exp_name>
python ai_workflow/expctl.py collect <exp_name>
python ai_workflow/expctl.py make-review-pack <exp_name>
python ai_workflow/expctl.py status
```

## Standard Loop

1. Create an experiment directory with `expctl.py new`.
2. Put the research idea in `experiments/<exp_name>/idea.md`.
3. Codex writes or replaces `experiments/<exp_name>/task.md`.
4. Generate `ds_prompt.md` with `expctl.py make-ds-prompt`.
5. DS + Claude Code executes `ds_prompt.md`.
6. Run `expctl.py collect` to capture git status, changed files, diff, and scope checks.
7. Run `expctl.py make-review-pack` to create `codex_review_input.md`.
8. Codex reviews the evidence and writes the final decision.

## Review Rules

- Treat any forbidden-scope warning as a blocker until explained.
- Do not trust successful metrics without checking the diff and evaluation path.
- Prefer narrow tasks and preserve the original baseline path.
- Keep experiment-specific artifacts under `experiments/<exp_name>/`.
- Use `git diff` and logs as evidence; do not rely on executor summaries alone.

## New Session Prompt

When starting a fresh Codex or Claude Code session, first read this file and `ai_workflow/README.md`.

For Codex sessions:

```text
You are the planning and review agent. Do not implement experiment code unless explicitly requested. Generate task.md from idea.md, or review codex_review_input.md and produce codex_review.md / next_task.md.
```

For DS + Claude Code sessions:

```text
You are the executor engineer. Strictly follow ds_prompt.md. Do not redesign experiments, expand scope, or modify dataset/eval/metric/split/baseline files unless task.md explicitly allows it.
```
