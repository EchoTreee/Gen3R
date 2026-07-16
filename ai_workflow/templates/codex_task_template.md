# Experiment Task: {{EXP_NAME}}

## Objective

Describe the concrete research question this experiment should answer.

## Hypothesis

State the expected mechanism and the metric movement that would support it.

## Baseline

- Baseline config/checkpoint:
- Baseline command:
- Baseline metric:

## Allowed Files

- TBD

## Forbidden Files

- datasets/
- eval/
- metrics/
- splits/
- baseline configs/checkpoints unless explicitly copied into a new experiment config

## Implementation Steps

1. TBD
2. Preserve baseline behavior when the new option is disabled.
3. Add or update only experiment-specific config/scripts when possible.

## Expected Behavior

- Training starts without shape/device/dtype errors.
- Evaluation uses the same data split and metric code as the baseline.
- The original baseline remains runnable.

## Commands

```bash
# smoke test

# train

# evaluate
```

## Required Evidence From Executor

- `experiments/{{EXP_NAME}}/ds_report.md`
- train/eval logs under `experiments/{{EXP_NAME}}/logs/`
- metrics under `experiments/{{EXP_NAME}}/metrics/`
- `git diff --stat`
- `git diff`
- clear statement of any deviation from this task
