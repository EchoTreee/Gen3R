#!/bin/bash
# Stage 2: IGGT DiT 25-frame ablation (Codex-approved ablation branch)
# Uses Stage 1 checkpoint-1687. Short gated run: max 500 steps, validation every 100.
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

STAGE1_CHECKPOINT_DIR="output/geo_adapter_iggt_25f_training/ckpt_diffusers/checkpoint-1687"

if [ ! -f "${STAGE1_CHECKPOINT_DIR}/diffusion_pytorch_model.safetensors" ]; then
    echo "ERROR: Stage 1 checkpoint not found at ${STAGE1_CHECKPOINT_DIR}"
    exit 1
fi

echo "=== Stage 2: IGGT DiT 25f ablation ==="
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
  --video_sample_n_frames 25 \
  --validate_video_sample_stride 4 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --dataloader_num_workers 2 \
  --num_train_epochs 5 \
  --max_train_steps 500 \
  --checkpointing_and_validation_steps 100 \
  --learning_rate 1e-5 \
  --lr_scheduler cosine \
  --lr_warmup_steps 10 \
  --seed 42 \
  --output_dir output/dit_iggt_25f_ablation \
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
  --lambda_part_dit 0.0

echo "=== Stage 2 finished at: $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
