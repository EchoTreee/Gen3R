# Next Task: Stage 1 Part-Structure Ablation

## Objective

Do not start Stage 2 yet. The Stage 1 ckpt-12000 continuation completed successfully and is numerically stronger than ckpt-10000, but the adapter-vs-IGGT visualization still shows that `Adapter part PCA` is over-smoothed and lacks IGGT's local part boundaries.

The next goal is to test whether stronger part-structure supervision can preserve local semantic structure in the adapter output before using it as Stage 2 conditioning.

## Current Evidence

| Checkpoint | val/loss | val/recon_loss | val/part cos | viz depth MAE | viz point L2 | viz part cos | viz conf MAE | Visual part PCA |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| ckpt-8000 | 0.5567 | 0.4405 | 0.8201 | 0.0244 | 0.1100 | 0.9096 | 0.8233 | over-smoothed |
| ckpt-10000 | 0.5067 | 0.3875 | 0.8101 | 0.0164 | 0.0935 | 0.9073 | 0.8160 | over-smoothed |
| ckpt-12000 | 0.4998 | 0.3845 | 0.8174 | 0.0182 | 0.0864 | 0.9125 | 0.7833 | still over-smoothed |

Detailed comparison:

```text
experiments/iggt-integration-verify/metrics/stage1_visual_checkpoint_comparison.json
```

Representative ckpt-12000 panel:

```text
experiments/iggt-integration-verify/artifacts/stage1_adapter_vs_iggt_ckpt12000/sample_00_frame_10_panel.png
```

## Required Work

### 1. Create a short gated Stage 1 ablation

Create:

```text
experiments/iggt-integration-verify/run_stage1_21f_parthead_lambda1_ablation.sh
```

Use ckpt-12000 as the starting checkpoint:

```text
output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_12000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors
```

Required settings:

- `--dataset_roots "DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K"`
- `--video_sample_n_frames 21`
- `--video_sample_stride 4`
- `--train_batch_size 1`
- `--accumulate_grad_batches 8`
- `--max_train_steps 1000`
- `--learning_rate 1e-5`
- `--lambda_part 1.0`
- `--enable_part_head_val`
- `--frames_chunk_size 1`
- `--disable_train_validation`
- `--skip_point_cloud_val`
- output dir: `output/geo_adapter_iggt_21f_parthead_lambda1_from12000_1000`
- log: `experiments/iggt-integration-verify/logs/stage1_21f_parthead_lambda1_from12000_1000.log`

### 2. Clean validation

Run `train_geo_adapter_iggt.py --validate_only` on:

```text
output/geo_adapter_iggt_21f_parthead_lambda1_from12000_1000/ckpt_diffusers/checkpoint-1000/geo_adapter.safetensors
```

Write:

```text
experiments/iggt-integration-verify/logs/stage1_lambda1_from12000_1000_validation_clean.log
experiments/iggt-integration-verify/metrics/stage1_lambda1_from12000_1000_validation.json
```

### 3. Adapter-vs-IGGT visualization

Run `visualize_stage1_adapter_vs_iggt.py` with the same sample settings used for ckpt-8000/10000/12000:

- `--num_samples 1`
- `--frame_indices 0,10,20`
- `--frames_chunk_size 1`
- `--tile_size 224`

Write:

```text
experiments/iggt-integration-verify/artifacts/stage1_adapter_vs_iggt_lambda1_from12000_1000/
experiments/iggt-integration-verify/metrics/stage1_adapter_vs_iggt_lambda1_from12000_1000_visualization_metrics.json
```

### 4. Decision comparison

Compare ckpt-12000 vs lambda1-ablation:

- validation loss
- reconstruction loss
- part feature loss / cosine
- depth / point / confidence visualization metrics
- qualitative part PCA structure

Write:

```text
experiments/iggt-integration-verify/metrics/stage1_lambda1_ablation_comparison.json
experiments/iggt-integration-verify/ds_report.md
experiments/iggt-integration-verify/codex_review.md
```

Then run:

```bash
python ai_workflow/expctl.py collect iggt-integration-verify
python ai_workflow/expctl.py make-review-pack iggt-integration-verify
```

## Decision Criteria

Accept the ablation only if:

- validation loss remains finite and does not regress sharply
- `val/recon_loss` is stable or only slightly worse than ckpt-12000
- `part_feat_cos_sim` improves or remains stable
- Adapter part PCA visibly recovers more IGGT-like local boundaries
- confidence diff does not become worse over broad regions

If `lambda_part=1.0` improves scalar part cosine but the PCA is still over-smoothed, do not proceed to Stage 2. The next task should add an explicit local part-structure loss, such as feature-gradient matching, local variance preservation, or edge-aware structure preservation on PartHead features.

## Stop Conditions

Stop and report `BLOCKED` if:

- lambda1 training OOMs
- validation fails
- PartHead validation OOMs
- checkpoint save fails
- visualization panels or metrics are missing / zero-byte
- additional code changes outside experiment-local scripts/reports become necessary
