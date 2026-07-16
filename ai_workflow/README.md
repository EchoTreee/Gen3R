# AI Experiment Workflow

This workflow keeps Codex focused on planning and review while a cheaper executor agent handles mechanical code edits and command execution.

## Roles

- Codex: writes `task.md`, reviews evidence, decides next action.
- DS + Claude Code: follows `ds_prompt.md`, edits code, runs commands, writes `ds_report.md`.
- `expctl.py`: creates experiment folders, collects diffs/logs/metrics, and builds the Codex review pack.

## Commands

```bash
python ai_workflow/expctl.py new exp_001_name
python ai_workflow/expctl.py make-ds-prompt exp_001_name
python ai_workflow/expctl.py collect exp_001_name
python ai_workflow/expctl.py make-review-pack exp_001_name
python ai_workflow/expctl.py status
```

## Recommended Loop

1. Create an experiment:

   ```bash
   python ai_workflow/expctl.py new exp_001_name
   ```

2. Fill `experiments/exp_001_name/idea.md`.

3. Ask Codex to turn the idea into `experiments/exp_001_name/task.md`.

4. Generate the executor prompt:

   ```bash
   python ai_workflow/expctl.py make-ds-prompt exp_001_name
   ```

5. Give `experiments/exp_001_name/ds_prompt.md` to DS + Claude Code.

6. After execution, make sure DS wrote:

   - `experiments/exp_001_name/ds_report.md`
   - logs under `experiments/exp_001_name/logs/`
   - metrics under `experiments/exp_001_name/metrics/`

7. Collect evidence:

   ```bash
   python ai_workflow/expctl.py collect exp_001_name
   ```

8. Build the Codex review input:

   ```bash
   python ai_workflow/expctl.py make-review-pack exp_001_name
   ```

9. Ask Codex to review `experiments/exp_001_name/codex_review_input.md` and write `codex_review.md`.

## Guardrails

Keep each task narrow. Put all allowed and forbidden file paths in `task.md`; `collect` will check changed files against those lists. Treat any forbidden-scope warning as a Codex review blocker until explained.
