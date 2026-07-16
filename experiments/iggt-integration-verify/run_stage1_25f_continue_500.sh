#!/bin/bash
# Stage 1 continuation: resume from checkpoint-1687, 500 additional optimizer steps
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

CKPT="output/geo_adapter_iggt_25f_training/ckpt_diffusers/checkpoint-1687"
LOG="experiments/iggt-integration-verify/logs/stage1_25f_continue_500.log"

echo "=== Stage 1 continuation: checkpoint-1687 + 500 steps ==="
echo "Checkpoint: $CKPT"
echo "Started at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
  --train_data_dir /workspace/projects/Gen3R/datasets \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
  --video_sample_size 560 --video_sample_stride 4 --video_sample_n_frames 25 \
  --train_batch_size 1 --accumulate_grad_batches 8 --dataloader_num_workers 2 \
  --num_train_epochs 5 --max_train_steps 500 --learning_rate 1e-5 --seed 42 \
  --checkpoint_path "$CKPT" \
  --output_dir output/geo_adapter_iggt_25f_continue --report_to tensorboard \
  --lambda_part 0.0 2>&1 | tee "$LOG"

echo "Exit code: $?"
echo "Finished at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
