#!/bin/bash
# Stage 2: IGGT DiT training — 49-frame multi-dataset run
# Requires STAGE1_CHECKPOINT_DIR to be set before running.
set -euo pipefail

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

if [ -z "${STAGE1_CHECKPOINT_DIR:-}" ]; then
    echo "ERROR: STAGE1_CHECKPOINT_DIR must be set to the Stage 1 checkpoint directory."
    echo "Example: STAGE1_CHECKPOINT_DIR=output/geo_adapter_iggt_49f_training/ckpt_diffusers/checkpoint-2000"
    exit 1
fi

echo "=== Stage 2: IGGT DiT 49-frame training ==="
echo "Working directory: $(pwd)"
echo "Stage 1 checkpoint: ${STAGE1_CHECKPOINT_DIR}"
echo "Started at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

/workspace/miniconda3/envs/gen3r/bin/python -u train_dit_iggt.py \
  --pretrained_wan_name_or_path /workspace/projects/Gen3R/checkpoints \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --geo_adapter_path "${STAGE1_CHECKPOINT_DIR}" \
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

echo "=== Stage 2 finished at: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
