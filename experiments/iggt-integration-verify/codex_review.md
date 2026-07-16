# Codex Review: iggt-integration-verify

## Decision

NEEDS_ABLATION

Stage 2 official-standard 49f training is technically runnable through global step 100, but Stage 1 should not be treated as accepted yet. Continuing Stage 1 from ckpt-10000 to ckpt-12000 completed successfully and improved several scalar metrics, but the adapter-vs-IGGT visualization still shows that `Adapter part PCA` is visibly much smoother than the IGGT reference. This is direct evidence that local part structure is still being lost through the adapter bottleneck.

Stage 2 should remain paused. The next useful step is a focused Stage 1 ablation for stronger part-structure preservation, not a blind Stage 2 run.

## Implementation Correctness

The latest continuation evidence is internally consistent:

- Script: `experiments/iggt-integration-verify/run_stage2_official_standard_100step_resume20.sh`
- Status file: `experiments/iggt-integration-verify/metrics/stage2_official_standard_100step_resume20_status.txt`
- Metrics JSON: `experiments/iggt-integration-verify/metrics/stage2_official_standard_100step_resume20_metrics.json`
- Exit code: 0
- Resume checkpoint: `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-20`
- Final global step: 100
- Final step loss: 0.0972
- OOM / traceback / runtime error markers: none

The script intentionally did not add `--use_8bit_adam`, because the source `checkpoint-20` was produced with the default AdamW optimizer. Keeping the optimizer class fixed was the correct resume choice.

## Scope Control

`scope_check.txt` still warns about:

- `gen3r/models/iggt/block.py`
- `gen3r/models/iggt/part_head.py`
- `gen3r/utils/common_utils.py`

These are the previously approved Blackwell/VRAM/PartHead support changes. The 100-step gate itself only added experiment-local script/report/metrics artifacts. No changed file matches forbidden scope.

## Experiment Validity

Latest Stage 1 candidate:

```text
output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_12000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors
```

Stage 2 training used:

- 49 frames
- stride 2
- `train_batch_size=1`
- `gradient_accumulation_steps=8`
- effective batch 8
- full DiT training via `trainable_modules "."`
- `lambda_part_dit=0.1`
- DL3DV + RealEstate10K training data
- RealEstate10K validation data

Validation `part_feat_cos_sim` stayed stable:

| Step | part_feat_cos_sim |
|---:|---:|
| 20 initial sample 1 | 0.8573 |
| 20 initial sample 2 | 0.8779 |
| 40 | 0.8561 |
| 60 | 0.8574 |
| 80 | 0.8566 |
| 100 | 0.8558 |

Artifacts are present: 45 validation files, 0 zero-byte files. Checkpoints exist for 40/60/80/100 and `checkpoint-last`.

Stage 1 checkpoint comparison:

| Checkpoint | val/loss | val/recon_loss | val/part cos | viz depth MAE | viz point L2 | viz part cos | viz conf MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| ckpt-8000 | 0.5567 | 0.4405 | 0.8201 | 0.0244 | 0.1100 | 0.9096 | 0.8233 |
| ckpt-10000 | 0.5067 | 0.3875 | 0.8101 | 0.0164 | 0.0935 | 0.9073 | 0.8160 |
| ckpt-12000 | 0.4998 | 0.3845 | 0.8174 | 0.0182 | 0.0864 | 0.9125 | 0.7833 |

Detailed comparison:

```text
experiments/iggt-integration-verify/metrics/stage1_visual_checkpoint_comparison.json
```

The scalar metrics do not override the visual defect: Adapter part PCA is still over-smoothed relative to IGGT part PCA at ckpt-12000. This means the current Stage 1 checkpoint is a runnable Stage 2 start, but not a sufficiently trusted adapter for the main experiment.

## Required Fixes

No model-code fix is required before the next run. One experiment-local validation script was corrected to pass the actual `geo_adapter.safetensors` file path because the saved checkpoint directory contains `geo_adapter.safetensors`, not `diffusion_pytorch_model.safetensors`.

Operational constraints:

- Do not launch further Stage 2 long runs until Stage 1 part PCA structure improves.
- Do not select Stage 1 based only on scalar `part_feat_cos_sim`.
- Continue Stage 1 only with clean validation and adapter-vs-IGGT visual panels after each candidate checkpoint.
- Prefer a targeted Stage 1 ablation over more of the same `lambda_part=0.5` continuation.

## Next Action

Write a new task for a Stage 1 part-structure ablation. The first low-risk option is a short gated run from ckpt-12000 with stronger semantic supervision, for example `lambda_part=1.0`, while keeping 21f, `frames_chunk_size=1`, clean validation, and the adapter-vs-IGGT visualization gate. If scalar metrics improve but part PCA remains over-smoothed, add an explicit local structure / feature-variance preservation loss instead of continuing the same objective.
