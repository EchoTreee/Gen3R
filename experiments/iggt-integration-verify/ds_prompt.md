# Executor Prompt: iggt-integration-verify

You are the executor engineer. You are not the research designer.

Follow the Codex task exactly. Do not expand the scope, redesign the experiment, or modify data loading, evaluation metrics, dataset splits, or baseline behavior unless the task explicitly allows it.

If the task is ambiguous or impossible, stop and write `BLOCKED` in `experiments/iggt-integration-verify/ds_report.md` with the exact blocker. Do not invent results.

Write all command outputs or copied log files under:

- Logs: `experiments/iggt-integration-verify/logs`
- Metrics: `experiments/iggt-integration-verify/metrics`
- Report: `experiments/iggt-integration-verify/ds_report.md`

After implementation, run the commands requested by the task when feasible. If a command is too expensive, run the requested smoke test and record why the full command was not run.

Your final report must include:

1. Files changed
2. Why each file changed
3. Commands run
4. Success/failure of each command
5. Final metrics, if available
6. Any deviations from the Codex task
7. Any unresolved risks or blockers

## Codex Task

# Experiment Task: iggt-integration-verify

## Objective

Run the second SemGen3R IGGT training attempt in a controlled two-stage sequence: first train the Stage 1 IGGT GeometryAdapter, then train the Stage 2 IGGT DiT from the selected Stage 1 adapter checkpoint, with validation and stop gates after every epoch or training segment.

This is a real two-stage training task, not only an integration smoke test. It must still begin with short initial validation gates so validation/data issues are caught before expensive training continues.

## Research Question

Given that IGGT integration already trained once but produced poor results, can we train both the Stage 1 adapter and Stage 2 DiT with 49-frame data, official multi-dataset training, stronger part feature preservation, and reliable validation so the best checkpoint can be selected before overtraining or wasting GPU time?

## Hypothesis

The first run failed mainly because the training/validation setup was not comparable to inference:

- Stage 1 trained on 9 frames and Stage 2 trained on 17 frames, while inference used 49 frames.
- Stage 2 validation failed every time, so training had no visual feedback.
- `lambda_part=0.05` made `part_feat` preservation too weak.
- Resume from a late cosine schedule made Stage 1 learning rate too small.

If the data root uses the official Gen3R multi-dataset layout, validation succeeds every epoch, Stage 1 uses 49 frames with larger `lambda_part`, and Stage 2 uses 49 frames with validation artifacts, then controlled epoch-gated training should produce meaningful losses, validation videos, and `part_feat` metrics that can guide checkpoint selection and early stopping.

## Baseline

The baseline is the first SemGen3R IGGT training described in `第一次train.md`:

- Stage 1: `train_geo_adapter_iggt.py`, 9 frames, stride 4, `lambda_part=0.05`, InsScene-15K only, resumed from `version_7`.
- Stage 2: `train_dit_iggt.py`, 17 frames, stride 4, `lambda_part_dit=0.0`, validation failed 9 times.
- Inference: 49 frames, poor RGB video and fragmented `part_feat` clustering.

Do not compare against a newly changed VGGT baseline in this task. Preserve existing VGGT/default paths, but this task focuses on the existing IGGT-specific scripts.

## Required Dataset Policy

Use the official Gen3R training dataset root, not the single InsScene-15K internal folder used by the first run.

Preferred root:

```bash
/workspace/projects/Gen3R/datasets
```

The executor must inspect this root and record the discovered official datasets in `ds_report.md`. Expected dataset directories may include names such as `re10k`, `dl3dv`, `co3d`, `acid`, `mvimgnet`, `waymo`, `kitti360`, `vkitti`, `wildrgbd`, `tartanair`, and `InsScene-15K`.

Rules:

- Do not silently fall back to a single dataset.
- Do not silently continue if zero datasets are discovered.
- If RealEstate10K is present under a different directory name than `re10k`, document the actual name and adapt only the config-discovery logic, not the dataset implementation.
- For every discovered dataset used in training, verify that the expected metadata files are readable: `train_videos_dirs.txt`, `train_cameras_paths.txt`, `train_captions_paths.txt`.
- For validation, verify readable test metadata: `test_videos_dirs.txt`, `test_cameras_paths.txt`, `test_captions_paths.txt`.
- If a dataset lacks test metadata, exclude it from validation and report that exclusion. Do not exclude it from training unless train metadata is missing.

## Allowed Files

The executor may modify only these code files if needed:

- `train_geo_adapter_iggt.py`
- `train_dit_iggt.py`
- `gen3r/utils/data_utils.py`

The executor may create or update experiment-specific files under:

- `experiments/iggt-integration-verify/`

Recommended experiment-specific additions:

- `experiments/iggt-integration-verify/run_stage1_49f_training.sh`
- `experiments/iggt-integration-verify/run_stage2_49f_training.sh`
- `experiments/iggt-integration-verify/metrics/dataset_inventory.json`
- `experiments/iggt-integration-verify/metrics/stage1_metrics.json`
- `experiments/iggt-integration-verify/metrics/stage2_metrics.json`

The executor must write:

- `experiments/iggt-integration-verify/ds_report.md`
- logs under `experiments/iggt-integration-verify/logs/`
- metrics under `experiments/iggt-integration-verify/metrics/`

## Forbidden Files

Do not modify:

- `gen3r/data/dataset.py`
- `gen3r/utils/eval_utils.py`
- `gen3r/utils/loss_utils.py`
- `gen3r/utils/seg_utils.py`
- `train_geo_adapter_pl.py`
- `train_dit.py`
- `infer.py`
- `gen3r/pipeline/`
- `gen3r/models/` except for reading only
- dataset files or metadata under `/workspace/projects/Gen3R/datasets`
- checkpoint files under `/workspace/projects/Gen3R/checkpoints*`
- previous output checkpoints except for reading existing paths
- baseline configs/checkpoints

Do not change evaluation metrics, data splits, dataset loading classes, baseline model code, or checkpoint contents.

## Training Scope

This task must train both trainable components:

1. **Stage 1 GeometryAdapter training**
   - Train the IGGT GeometryAdapter on 49-frame samples from the official Gen3R multi-dataset root.
   - Use a larger `lambda_part` than the first run, starting with `0.5`.
   - Save checkpoints and validation metrics after each epoch or configured validation segment.
   - Select a best adapter checkpoint based on finite validation loss, non-degrading reconstruction metrics, and `part_feat_cos_sim`.

2. **Stage 2 DiT training**
   - Train the IGGT DiT using the selected Stage 1 adapter checkpoint.
   - Use 49-frame samples from the official Gen3R multi-dataset root.
   - Run validation before/at the start of training and after each epoch or configured validation segment.
   - Save checkpoints and validation artifacts so a best DiT checkpoint can be selected.

The executor must not skip Stage 2 merely because Stage 1 sanity succeeds. Stage 2 may be skipped only if Stage 1 fails, produces no usable checkpoint, or hits a blocker documented in `ds_report.md`.

## Implementation Steps

### 1. Inventory the official dataset root

Inspect `/workspace/projects/Gen3R/datasets` and build a machine-readable inventory of datasets that have train and test metadata.

Write:

```text
experiments/iggt-integration-verify/metrics/dataset_inventory.json
```

Required fields per dataset:

```json
{
  "dataset_name": "re10k",
  "data_root": "/workspace/projects/Gen3R/datasets/re10k",
  "has_train_videos": true,
  "has_train_cameras": true,
  "has_train_captions": true,
  "has_test_videos": true,
  "has_test_cameras": true,
  "has_test_captions": true,
  "train_count": 0,
  "test_count": 0,
  "used_for_training": true,
  "used_for_validation": true
}
```

Use actual counts, not zeros. If no valid training datasets are found, stop and write `BLOCKED` in `ds_report.md`.

### 2. Fix dataset config discovery for the official multi-dataset root

In `gen3r/utils/data_utils.py`, make `create_dataset_config(args)` robust for the official root.

Required behavior:

- Return only datasets whose train metadata files all exist.
- Return dataset names and weights aligned with the returned configs.
- Print or log the selected datasets and sample counts.
- Raise a clear `ValueError` if no valid datasets are found.
- Preserve existing callers that pass a root with official dataset subdirectories.

Do not edit `gen3r/data/dataset.py`.

### 3. Fix Stage 2 validation selection

`train_dit_iggt.py` currently reads validation metadata from `args.train_data_dir/test_*.txt`, which failed in the first run. Update validation preparation so it can collect validation samples from the valid dataset subdirectories discovered under the official root.

Required behavior:

- Validation must use fixed, repeatable samples when `--seed` is set.
- Validation must not fail with `FileNotFoundError: test_captions_paths.txt` when the root is `/workspace/projects/Gen3R/datasets`.
- Validation must not fail with `ValueError: No available datasets found in remaining paths` when valid dataset test metadata exists.
- If validation has zero usable samples, stop before training and report `BLOCKED`.
- Keep generated validation artifacts under the Stage 2 output directory, then copy or summarize paths in `experiments/iggt-integration-verify/metrics/stage2_metrics.json` and `ds_report.md`.

### 4. Make Stage 1 use the official multi-dataset root for this sanity run

Stage 1 currently takes `--dataset_path` pointing to one video list. Add a narrow IGGT-specific option or adapter in `train_geo_adapter_iggt.py` so the training run can sample from the official multi-dataset root without editing `gen3r/data/dataset.py`.

Acceptable approaches:

- Add `--train_data_dir` to `train_geo_adapter_iggt.py` and use the existing `BalancedDatasetWithResizeCrop` output, mapping `pixel_values` to the existing Stage 1 `frames` input.
- Or create an IGGT-only lightweight dataset wrapper inside `train_geo_adapter_iggt.py` that combines valid `train_videos_dirs.txt` files from the official dataset root and returns the existing `frames` key.

Required behavior:

- The old `--dataset_path` path must still work.
- The new official-root path must use more than one dataset when more than one valid dataset is present.
- The run must log selected datasets and counts.
- Do not change `gen3r/data/dataset.py`.

### 5. Add short-run controls and epoch-level validation evidence

For Stage 1, add safe short-run controls if they are missing:

- `--max_train_steps` or an equivalent Lightning `max_steps` path.
- A way to limit validation batches for initial gates if full validation is too slow.
- Per-validation logging for `recon_loss`, `align_kl_loss`, `part_feat_loss`, and `part_feat_cos_sim`.

For Stage 2, use existing `--max_train_steps`, `--sanity_check`, and end-of-epoch validation. Adjust only if validation still cannot run reliably.

Every epoch or training segment must save enough evidence to decide whether to continue. The executor must not launch an unbounded blind run, but it must continue beyond the initial sanity gate when the continue criteria are met.

### 6. Create experiment-specific run scripts

Create scripts under `experiments/iggt-integration-verify/` instead of modifying root-level run scripts.

Stage 1 script requirements:

```bash
/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
  --train_data_dir /workspace/projects/Gen3R/datasets \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
  --video_sample_size 560 \
  --video_sample_stride 4 \
  --video_sample_n_frames 49 \
  --train_batch_size 1 \
  --accumulate_grad_batches 8 \
  --dataloader_num_workers 2 \
  --num_train_epochs 10 \
  --max_train_steps 2000 \
  --learning_rate 1e-5 \
  --seed 42 \
  --output_dir output/geo_adapter_iggt_49f_training \
  --report_to tensorboard \
  --lambda_part 0.5
```

If `--max_train_steps` is implemented with a different name, use the implemented name and explain it in `ds_report.md`.

Stage 2 script requirements:

```bash
/workspace/miniconda3/envs/gen3r/bin/python -u train_dit_iggt.py \
  --pretrained_wan_name_or_path /workspace/projects/Gen3R/checkpoints \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --geo_adapter_path "$STAGE1_CHECKPOINT_DIR" \
  --config_path ./gen3r/config/gen3r.yaml \
  --train_data_dir /workspace/projects/Gen3R/datasets \
  --video_sample_size 560 \
  --video_sample_stride 4 \
  --video_sample_n_frames 49 \
  --validate_video_sample_stride 4 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --dataloader_num_workers 2 \
  --num_train_epochs 7 \
  --max_train_steps 5000 \
  --checkpointing_and_validation_steps 500 \
  --learning_rate 1e-5 \
  --lr_scheduler cosine \
  --lr_warmup_steps 10 \
  --seed 42 \
  --output_dir output/dit_iggt_49f_training \
  --mixed_precision bf16 \
  --adam_weight_decay 3e-2 \
  --adam_epsilon 1e-10 \
  --max_grad_norm 0.25 \
  --initial_grad_norm_ratio 2 \
  --uniform_sampling \
  --use_8bit_adam \
  --trainable_modules cross_attn ffn head.head \
  --report_to tensorboard \
  --gradient_checkpointing \
  --sanity_check \
  --lambda_part_dit 0.1
```

The Stage 2 script must set `STAGE1_CHECKPOINT_DIR` to the actual latest or best Stage 1 checkpoint directory produced by the Stage 1 training run before invoking this command. If Stage 1 fails to produce a checkpoint, do not run Stage 2.

### 7. Run gated two-stage training

Run in this order:

1. Dataset inventory and import checks.
2. Stage 2 validation dry-run or `--sanity_check` path before expensive training.
3. Stage 1 49-frame initial gate, then continue Stage 1 epoch-by-epoch while continue criteria are met.
4. Select and record the best Stage 1 GeoAdapter checkpoint.
5. Stage 2 49-frame initial gate using the selected adapter, then continue Stage 2 epoch-by-epoch while continue criteria are met.
6. Select and record the best Stage 2 DiT checkpoint.

Stop immediately and write `BLOCKED` or `FAILED` in `ds_report.md` if any of these happen:

- No valid official datasets are found.
- Validation metadata cannot be loaded.
- 49-frame Stage 1 cannot fit in GPU memory after reasonable short-run reductions such as validation batch limits.
- Stage 1 cannot produce a checkpoint.
- Stage 2 validation still fails.
- Any command requires editing forbidden files.

Do not continue training when stop criteria are met. Otherwise, this task is allowed to continue to the configured multi-epoch Stage 1 and Stage 2 limits, because both adapter and DiT are intended to be trained in this experiment.

## Epoch-Level Continue Criteria

This task should produce evidence for a human/Codex decision after each epoch or training segment. The executor may stop early when metrics plateau, validation fails, or a target threshold is reached, but should otherwise continue training both Stage 1 and Stage 2 to the configured limits.

Continue only if all are true:

- Training loss is finite.
- Validation runs successfully.
- Checkpoint is saved.
- Stage 1 logs include `part_feat_cos_sim` and it is not degrading across validation points.
- Stage 2 validation artifacts exist and can be opened as files.

Stop and report partial results if any are true:

- Loss becomes NaN or Inf.
- Validation fails.
- `part_feat_cos_sim` is below 0.70 after the sanity run and shows no upward movement.
- Generated validation videos are missing or zero-byte.
- GPU memory makes 49-frame training infeasible with batch size 1.

Target thresholds for stopping or checkpoint selection:

- Stage 1 `part_feat_cos_sim >= 0.85` is the desired target. If reached with stable reconstruction metrics, save the best checkpoint and Stage 1 may stop early.
- Stage 1 `part_feat_cos_sim >= 0.70` is the minimum hard threshold from the first-run diagnosis. If it remains below 0.70 and does not improve across validation points, stop and report partial results.
- Stage 2 validation must produce RGB/depth/part_feat_pca artifacts before continuing beyond the initial Stage 2 gate.
- Stage 2 may stop early if validation artifacts are clearly degrading, loss diverges, or the best checkpoint has not improved for multiple validation points.

## Expected Behavior

- Dataset discovery reports multiple official Gen3R datasets when they exist under `/workspace/projects/Gen3R/datasets`.
- Stage 2 validation no longer fails because of root-level missing `test_captions_paths.txt`.
- Stage 2 validation no longer fails with `No available datasets found in remaining paths` when valid dataset test metadata exists.
- Stage 1 trains the GeometryAdapter with 49 frames from the official dataset root and `lambda_part=0.5`.
- Stage 2 trains the DiT with 49 frames from the official dataset root using the selected Stage 1 adapter checkpoint.
- Both stages trigger validation at least once, and preferably after every epoch or configured validation segment.
- Existing single-dataset `--dataset_path` behavior in Stage 1 remains available.
- Existing VGGT/default files remain untouched.

## Commands To Run

Before running training, record environment and dataset inventory:

```bash
/workspace/miniconda3/envs/gen3r/bin/python -V
nvidia-smi
find /workspace/projects/Gen3R/datasets -maxdepth 2 -type f \( -name "train_videos_dirs.txt" -o -name "test_videos_dirs.txt" -o -name "train_captions_paths.txt" -o -name "test_captions_paths.txt" \) | sort
```

Then run the experiment-specific scripts created in this task:

```bash
bash experiments/iggt-integration-verify/run_stage1_49f_training.sh 2>&1 | tee experiments/iggt-integration-verify/logs/stage1_49f_training.log
bash experiments/iggt-integration-verify/run_stage2_49f_training.sh 2>&1 | tee experiments/iggt-integration-verify/logs/stage2_49f_training.log
```

If Stage 1 fails or does not produce a checkpoint, do not run Stage 2. If Stage 1 succeeds, Stage 2 training is required unless a blocker is documented.

## Required Evidence From Executor

Write `experiments/iggt-integration-verify/ds_report.md` with:

- Final status: `DONE`, `PARTIAL`, `BLOCKED`, or `FAILED`.
- Dataset inventory summary and path to `metrics/dataset_inventory.json`.
- Files changed.
- Exact commands run.
- Stage 1 checkpoint path, if produced.
- Stage 2 checkpoint path, if produced.
- Stage 1 metrics: train loss, val loss, `part_feat_loss`, `part_feat_cos_sim`, `align_kl_loss`.
- Stage 2 metrics: train loss, validation step or epoch, validation artifact paths, `part_feat` validation status.
- Whether validation succeeded before continuing beyond the initial gates.
- Best Stage 1 checkpoint selection rationale.
- Best Stage 2 checkpoint selection rationale.
- Whether the executor recommends continuing, stopping, or changing the next experiment.
- Any deviation from this task.

Put raw logs under:

```text
experiments/iggt-integration-verify/logs/
```

Put metrics JSON under:

```text
experiments/iggt-integration-verify/metrics/
```

The executor must also leave enough evidence for Codex review:

```bash
git diff --stat
git diff
python ai_workflow/expctl.py collect iggt-integration-verify
python ai_workflow/expctl.py make-review-pack iggt-integration-verify
```

## Review Notes For Codex

Codex should treat the task as `NEEDS_FIX` or `BLOCKED` if:

- Any forbidden file was modified without explanation.
- The dataset inventory does not show official multi-dataset usage.
- Stage 2 validation still fails.
- The executor skipped either Stage 1 training or Stage 2 training without a documented blocker.
- The executor continued expensive training without first producing validation evidence.
- Metrics are reported only in prose without logs or JSON artifacts.
- Generated validation files are missing or empty.
