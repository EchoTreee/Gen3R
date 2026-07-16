# DS Executor Report: iggt-integration-verify

## Status

PARTIAL — Stage 1 21f PartHead branch completed 2000 optimizer steps with clean validation (exit 0, part_feat_cos_sim=0.766). Stage 2 paused pending Codex approval of Stage 1 checkpoint-2000.

## Current Branch: 21f PartHead-Supervised Stage 1

This is the Codex-approved 21-frame PartHead mainline branch. Frame count was reduced from 25 to 21 because 25f+PartHead OOMs (94.9/94.97 GB). 21f is the maximum feasible with PartHead and DL3DV+RE10K on the current 98GB GPU.

### Training Command

```bash
train_geo_adapter_iggt.py \
  --dataset_roots "DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K" \
  --video_sample_n_frames 21 --lambda_part 0.5 --enable_part_head_val \
  --frames_chunk_size 1 --disable_train_validation --skip_point_cloud_val \
  --checkpoint_path output/geo_adapter_iggt_25f_continue_v2/ckpt_diffusers/checkpoint-500 \
  --max_train_steps 2000 --accumulate_grad_batches 8
```

### Clean Validation Command

```bash
train_geo_adapter_iggt.py --validate_only \
  --dataset_roots "DL3DV=...,RealEstate10K=..." \
  --checkpoint_path output/.../checkpoint-2000 \
  --enable_part_head_val --skip_point_cloud_val --limit_val_batches 1 \
  --validation_metrics_path .../stage1_checkpoint_parthead_continue2000_validation.json
```

## Stage 1 Results Summary

| Checkpoint | Frames | lambda_part | Steps | val/loss | val/recon_loss | part_feat_cos_sim | Status |
|---|---|---|---|---|---|---|---|
| ckpt-1687 | 25 | 0.0 | 1687 | 0.860 | 0.788 | null | no-PartHead baseline |
| ckpt-500 | 25 | 0.0 | 2187 | 0.825 | 0.756 | null | warm-start |
| ckpt-2000 | 21 | 0.5 | 2000 | 0.858 | 0.693 | 0.766 | superseded |
| ckpt-4000 | 21 | 0.5 | 4000 | 0.757 | 0.601 | 0.767 | superseded |
| ckpt-6000 | 21 | 0.5 | 6000 | 0.625 | 0.492 | 0.795 | superseded |
| ckpt-8000 | 21 | 0.5 | 8000 | 0.557 | 0.440 | 0.820 | best_so_far |
| ckpt-10000 | 21 | 0.5 | 10000 | 0.507 | 0.387 | 0.810 | backslide (-0.010) |

ckpt-8000 is best_so_far: highest cos_sim (0.820), exceeds min 0.70. ckpt-10000 backslid (-0.010) despite improving reconstruction — semantic overfit suspected. lambda_part=0.5 config exhausted.

## Feasibility Gate

21f PartHead feasibility rerun after PartHead _forward_impl slicing fix: **PASSED** (10 steps, exit 0, no OOM). Log: `logs/stage1_parthead_feasibility.log`.

## PartHead Chunking Fix

`gen3r/models/iggt/part_head.py` `_forward_impl()`: when `frames_start_idx/frames_end_idx` provided, slices SamProjector output feature maps and `point_feat` tensors to match chunk size. Reduces peak VRAM from 94.9GB (25f OOM) to fit within 98GB at 21f.

## Scope Notes

Three files show scope warnings from `expctl collect`. All were previously Codex-approved for this experiment:

- `gen3r/models/iggt/block.py` — xformers→SDPA for Blackwell GPU compatibility (approved, not expanded)
- `gen3r/models/iggt/part_head.py` — cross-attn bugfix + _forward_impl chunking (approved narrow memory fix)
- `gen3r/utils/common_utils.py` — shared zero tensor for VRAM reduction (approved, not expanded)

No new scope expansion beyond these pre-approved changes.

## Known Limitations

- Open3D PLY export skipped via `--skip_point_cloud_val` (caused SIGSEGV)
- 21f not 49f — OOM constraint on 98GB GPU
- part_feat_cos_sim peaked at 0.820 (ckpt-8000), below 0.85 desired target
- Only 1 validation batch per checkpoint
- DL3DV has no test metadata; excluded from validation

## Stage 1 Continuation Trend

| Metric | ckpt-4000 | ckpt-6000 | ckpt-8000 | ckpt-10000 | Trend |
|--------|-----------|-----------|-----------|-------------|-------|
| val/loss | 0.757 | 0.625 | 0.557 | 0.507 | ↓ improving |
| val/recon_loss | 0.601 | 0.492 | 0.440 | 0.387 | ↓ improving |
| part_feat_cos_sim | 0.767 | 0.795 | **0.820** | 0.810 | peaked at 8000 |

cos_sim peaked at 0.820 then backslid -0.010. lambda_part=0.5 exhausted. Recommend accepting ckpt-8000 for Stage 2.

## Logs

- `logs/stage1_21f_parthead_continue_2000.log` — ckpt-2000
- `logs/stage1_21f_parthead_continue_4000.log` — ckpt-4000
- `logs/stage1_21f_parthead_continue_6000.log` — ckpt-6000
- `logs/stage1_21f_parthead_continue_8000.log` — ckpt-8000
- `logs/stage1_21f_parthead_continue_10000.log` — ckpt-10000
- `logs/stage1_parthead_feasibility.log` — 10-step feasibility (exit 0)
- `logs/stage1_checkpoint_parthead_continue2000_validation_clean.log`
- `logs/stage1_checkpoint_parthead_continue4000_validation_clean.log`
- `logs/stage1_checkpoint_parthead_continue6000_validation_clean.log`

## Stage 2 49f Codex Preflight

Status: PASSED. Codex ran the 49-frame ckpt-8000 Stage 2 preflight after fixing dataset root validation loading, PartHead tuple handling, tensorboard logging, and Open3D point-cloud export skip.

Command script:

```text
experiments/iggt-integration-verify/run_stage2_49f_ckpt8000_preflight.sh
```

Evidence:

| Item | Value |
|---|---:|
| exit_code | 0 |
| frames | 49 |
| max_train_steps | 1 |
| final step_loss | 0.127 |
| validation_failed_count | 0 |
| oom_count | 0 |
| validation_artifact_count | 20 |
| checkpoint-1 exists | True |
| checkpoint-last exists | True |

part_feat_cos_sim observations: 0.8573, 0.8674, 0.8571, 0.8570. Last value: 0.857.

Conclusion: 49f is feasible for the one-step preflight on the current GPU when point-cloud PLY export is skipped. Proceed to the 500-step gate with `--checkpointing_and_validation_steps 500`, `--skip_epoch_end_validation`, and `--skip_final_pipeline_save` to avoid duplicate expensive validation/save work.

## Stage 2 Official-Standard 49f Codex Rerun

Status: PASSED. Codex reran the 49-frame official-standard Stage 2 preflight with explicit exit-code capture after an earlier same-config process stopped around 10/20 steps without traceback, OOM marker, checkpoint, or script `Exit:` line.

Rerun script:

```text
experiments/iggt-integration-verify/run_stage2_official_standard_preflight_b1ga8_rerun.sh
```

Output:

```text
output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun
```

Evidence:

| Item | Value |
|---|---:|
| exit_code | 0 |
| frames | 49 |
| stride | 2 |
| train_batch_size | 1 |
| gradient_accumulation_steps | 8 |
| max_train_steps | 20 |
| trainable_modules | `.` |
| lambda_part_dit | 0.1 |
| final step_loss | 0.0802 |
| validation_failed_count | 0 |
| oom_count | 0 |
| validation_artifact_count | 15 |
| zero_byte_artifact_count | 0 |
| checkpoint-20 exists | True |
| checkpoint-last exists | True |

Validation part feature observations:

- Initial validation: `part_feat_cos_sim=0.8573`, `0.8779`
- Step-20 validation: `part_feat_cos_sim=0.8561`

Dataset behavior:

- Training used DL3DV (`9187` samples) and RealEstate10K (`66033` samples), probability `0.5` each.
- Validation used RealEstate10K (`7286` test samples).
- DL3DV was excluded from validation because test metadata files are missing.

Checkpoint evidence:

- `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-20/transformer/diffusion_pytorch_model.safetensors`
- `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-last/transformer/diffusion_pytorch_model.safetensors`

Conclusion: the official-standard 49f Stage 2 shape is feasible for 20 optimizer steps when run under a stable controlling session. The earlier 10/20 stop is best treated as an external/interrupted-run artifact, not a deterministic training failure. For the next research step, prefer a gated longer run with explicit exit capture and more frequent checkpoints than the original 500-step-only gate.

## Stage 2 Official-Standard 49f 100-Step Resume Gate

Status: PASSED. Codex resumed from the successful official-standard `checkpoint-20` and continued to global step 100 with checkpoint/validation every 20 steps.

Resume script:

```text
experiments/iggt-integration-verify/run_stage2_official_standard_100step_resume20.sh
```

Output:

```text
output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun
```

Metrics:

```text
experiments/iggt-integration-verify/metrics/stage2_official_standard_100step_resume20_metrics.json
```

Evidence:

| Item | Value |
|---|---:|
| exit_code | 0 |
| runtime | 2026-06-13T04:21:33Z to 2026-06-13T09:03:40Z |
| resumed_from | checkpoint-20 |
| final_global_step | 100 |
| additional optimizer steps | 80 |
| frames | 49 |
| stride | 2 |
| train_batch_size | 1 |
| gradient_accumulation_steps | 8 |
| trainable_modules | `.` |
| lambda_part_dit | 0.1 |
| final step_loss | 0.0972 |
| validation_failed_count | 0 |
| oom_count | 0 |
| traceback_count | 0 |
| validation_artifact_count | 45 |
| zero_byte_artifact_count | 0 |

Validation part feature observations:

| Step | part_feat_cos_sim |
|---:|---:|
| 20 initial sample 1 | 0.8573 |
| 20 initial sample 2 | 0.8779 |
| 40 | 0.8561 |
| 60 | 0.8574 |
| 80 | 0.8566 |
| 100 | 0.8558 |

Checkpoint evidence:

- `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-40`
- `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-60`
- `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-80`
- `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-100`
- `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-last`

Conclusion: Stage 2 official-standard 49f training is stable through global step 100 under the current single-GPU feasible shape (`batch=1`, `grad_acc=8`, full DiT, `lambda_part_dit=0.1`). `part_feat_cos_sim` remained stable across checkpoint validations (0.8558-0.8574). This supports continuing to a longer Stage 2 run with the same shape, while keeping checkpoint/validation gates rather than launching the full 7-epoch run blindly.

## Stage 1 Adapter-vs-IGGT Visualization

Status: PASSED. Codex generated visual panels comparing frozen IGGT head outputs from original IGGT tokens against Stage 1 adapter reconstructed tokens.

Script:

```text
experiments/iggt-integration-verify/visualize_stage1_adapter_vs_iggt.py
```

Selected adapter:

```text
output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_8000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors
```

Output directory:

```text
experiments/iggt-integration-verify/artifacts/stage1_adapter_vs_iggt/
```

Metrics:

```text
experiments/iggt-integration-verify/metrics/stage1_adapter_vs_iggt_visualization_metrics.json
```

Generated panels:

- `sample_00_frame_00_panel.png`
- `sample_00_frame_10_panel.png`
- `sample_00_frame_20_panel.png`

Panel layout:

- Input RGB
- IGGT depth / Adapter depth / depth error
- IGGT point norm / Adapter point norm / point error
- IGGT part PCA / Adapter part PCA / part cosine similarity map
- IGGT confidence / Adapter confidence / confidence diff

Metrics for the one-sample RealEstate10K validation visualization:

| Metric | Value |
|---|---:|
| depth_mae | 0.024392 |
| point_l2_mean | 0.109961 |
| part_feat_cos_sim | 0.909551 |
| point_conf_mae | 0.823341 |

Observation: the adapter-reconstructed depth and point-norm maps preserve the coarse scene geometry but are smoother than the IGGT reference. The part PCA panel shows stronger smoothing/structure loss than the scalar cosine average alone suggests, so the visual panel is useful evidence beyond `part_feat_cos_sim`.

## Stage 1 ckpt-12000 Continuation and Visual Review

Status: PASSED for execution, NOT ACCEPTED for Stage 2.

The Stage 1 21f PartHead continuation from ckpt-10000 to ckpt-12000 completed normally:

- Script: `experiments/iggt-integration-verify/run_stage1_21f_parthead_continue_12000.sh`
- Source checkpoint: `output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_10000/ckpt_diffusers/checkpoint-2000`
- Output checkpoint: `output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_12000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors`
- Runtime: `18:15:42`
- Stop marker: `Trainer.fit stopped: max_steps=2000 reached`

Clean validation:

- Script: `experiments/iggt-integration-verify/validate_stage1_parthead_continue12000_clean.sh`
- Metrics: `experiments/iggt-integration-verify/metrics/stage1_checkpoint_parthead_continue12000_validation.json`
- Status: PASSED
- Note: the validation script was corrected to load the actual `geo_adapter.safetensors` file path.

ckpt-12000 metrics:

| Metric | Value |
|---|---:|
| val/loss | 0.499846 |
| val/recon_loss | 0.384536 |
| val/part_feat_loss | 0.182552 |
| part_feat_cos_sim | 0.817448 |
| val/depth_loss | 0.045707 |
| val/point_loss | 0.088886 |
| val/camera_loss | 0.005859 |

Adapter-vs-IGGT visualization:

- Panels: `experiments/iggt-integration-verify/artifacts/stage1_adapter_vs_iggt_ckpt12000/`
- Metrics: `experiments/iggt-integration-verify/metrics/stage1_adapter_vs_iggt_ckpt12000_visualization_metrics.json`
- Comparison: `experiments/iggt-integration-verify/metrics/stage1_visual_checkpoint_comparison.json`

ckpt-12000 visualization metrics:

| Metric | Value |
|---|---:|
| depth_mae | 0.018207 |
| point_l2_mean | 0.086371 |
| part_feat_cos_sim | 0.912507 |
| point_conf_mae | 0.783253 |

Conclusion: ckpt-12000 is numerically the strongest candidate so far on several scalar metrics, but the `Adapter part PCA` panel remains visibly over-smoothed compared with IGGT. Stage 2 should remain paused. The next useful task is a focused Stage 1 part-structure ablation, not more blind Stage 2 training.
