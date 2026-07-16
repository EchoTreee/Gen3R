#!/bin/bash
# Stage 1: IGGT GeometryAdapter training — 49-frame multi-dataset run
set -euo pipefail

# Fix CUDA memory fragmentation (OOM with 696MiB reserved but unallocated)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

echo "=== Stage 1: IGGT GeometryAdapter 49-frame training ==="
echo "Working directory: $(pwd)"
echo "Started at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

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
  --lambda_part 0.0 \
  --frames_chunk_size 8

echo "=== Stage 1 finished at: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
