#!/bin/bash
# Clean validation for the Stage 1 lambda_part=1.0 +2000-step gated checkpoint.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

CKPT="${1:-output/geo_adapter_iggt_21f_parthead_lambda1_from12000_2000/ckpt_diffusers/checkpoint-1000/geo_adapter.safetensors}"
OUT="output/geo_adapter_iggt_21f_parthead_lambda1_from12000_2000_val_clean"
LOG="experiments/iggt-integration-verify/logs/stage1_lambda1_from12000_2000_validation_clean.log"
METRICS="experiments/iggt-integration-verify/metrics/stage1_lambda1_from12000_2000_validation.json"

mkdir -p "$(dirname "$LOG")" "$(dirname "$METRICS")"

echo "=== Stage 1 lambda_part=1.0 +2000 clean validation ==="
echo "Checkpoint: $CKPT"
echo "Output: $OUT"
echo "Datasets: DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv, RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K"
echo "Started at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
  --validate_only \
  --dataset_roots DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
  --video_sample_size 560 \
  --video_sample_stride 4 \
  --video_sample_n_frames 21 \
  --train_batch_size 1 \
  --accumulate_grad_batches 1 \
  --dataloader_num_workers 2 \
  --num_train_epochs 1 \
  --max_train_steps 1 \
  --limit_val_batches 1 \
  --learning_rate 1e-5 \
  --seed 42 \
  --checkpoint_path "$CKPT" \
  --output_dir "$OUT" \
  --report_to tensorboard \
  --lambda_part 1.0 \
  --enable_part_head_val \
  --frames_chunk_size 1 \
  --skip_point_cloud_val \
  --validation_metrics_path "$METRICS" 2>&1 | tee "$LOG"

echo "Exit code: $?"
echo "Finished at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
