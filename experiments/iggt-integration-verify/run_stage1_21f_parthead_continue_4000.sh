#!/bin/bash
# Stage 1 21f PartHead: checkpoint-2000 + 2000 more optimizer steps
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

CKPT="output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_2000/ckpt_diffusers/checkpoint-2000"
LOG="experiments/iggt-integration-verify/logs/stage1_21f_parthead_continue_4000.log"

echo "=== Stage 1 21f PartHead: ckpt-2000 + 2000 steps ==="
echo "Started at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
  --dataset_roots "DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K" \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
  --video_sample_size 560 --video_sample_stride 4 --video_sample_n_frames 21 \
  --train_batch_size 1 --accumulate_grad_batches 8 --dataloader_num_workers 2 \
  --num_train_epochs 10 --max_train_steps 2000 --learning_rate 1e-5 --seed 42 \
  --checkpoint_path "$CKPT" \
  --output_dir output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_4000 --report_to tensorboard \
  --lambda_part 0.5 --enable_part_head_val --frames_chunk_size 1 --disable_train_validation \
  --skip_point_cloud_val 2>&1 | tee "$LOG"

echo "Exit: $? | Finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
