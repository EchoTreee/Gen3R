#!/bin/bash
# Direct validation of Stage 1 checkpoint-1687
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

CKPT="output/geo_adapter_iggt_25f_training/ckpt_diffusers/checkpoint-1687"
LOG="experiments/iggt-integration-verify/logs/stage1_checkpoint1687_validation.log"

echo "=== Validating checkpoint-1687 ==="
echo "Checkpoint: $CKPT"
echo "Started at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
  --train_data_dir /workspace/projects/Gen3R/datasets \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
  --video_sample_size 560 --video_sample_stride 4 --video_sample_n_frames 25 \
  --train_batch_size 1 --accumulate_grad_batches 1 --dataloader_num_workers 2 \
  --num_train_epochs 1 --max_train_steps 3 --learning_rate 1e-5 --seed 42 \
  --checkpoint_path "$CKPT" \
  --output_dir output/geo_adapter_iggt_ckpt1687_val --report_to tensorboard \
  --lambda_part 0.0 2>&1 | tee "$LOG"

EXIT=$?
echo "Exit code: $EXIT"
echo "Finished at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
