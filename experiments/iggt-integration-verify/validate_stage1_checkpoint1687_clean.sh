#!/bin/bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

CKPT="output/geo_adapter_iggt_25f_training/ckpt_diffusers/checkpoint-1687"
OUT="output/geo_adapter_iggt_ckpt1687_val_clean_skip_ply"
LOG="experiments/iggt-integration-verify/logs/stage1_checkpoint1687_validation_clean.log"
METRICS="experiments/iggt-integration-verify/metrics/stage1_checkpoint1687_validation.json"

echo "=== Stage 1 validate_only ==="
echo "Checkpoint: $CKPT"
echo "Output: $OUT"
echo "Metrics: $METRICS"
echo "Started at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
  --validate_only \
  --train_data_dir /workspace/projects/Gen3R/datasets \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
  --video_sample_size 560 --video_sample_stride 4 --video_sample_n_frames 25 \
  --train_batch_size 1 --accumulate_grad_batches 1 --dataloader_num_workers 2 \
  --num_train_epochs 1 --max_train_steps 1 --limit_val_batches 1 --learning_rate 1e-5 --seed 42 \
  --checkpoint_path "$CKPT" \
  --output_dir "$OUT" --report_to tensorboard \
  --lambda_part 0.0 \
  --skip_point_cloud_val \
  --validation_metrics_path "$METRICS" 2>&1 | tee "$LOG"

echo "Finished at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
