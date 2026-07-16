#!/bin/bash
# Stage 2: 49f ckpt-8000 gate. Run only after preflight passes.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

GEO_ADAPTER="output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_8000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors"
if [ ! -f "$GEO_ADAPTER" ]; then
  echo "ERROR: Stage 1 geo_adapter not found: $GEO_ADAPTER"
  exit 1
fi

echo "=== Stage 2 49f ckpt-8000 gate ==="
echo "Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

/workspace/miniconda3/envs/gen3r/bin/python -u train_dit_iggt.py \
  --pretrained_wan_name_or_path /workspace/projects/Gen3R/checkpoints \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --geo_adapter_path "$GEO_ADAPTER" \
  --config_path ./gen3r/config/gen3r.yaml \
  --dataset_roots "DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K" \
  --video_sample_size 560 \
  --video_sample_stride 4 \
  --video_sample_n_frames 49 \
  --validate_video_sample_stride 4 \
  --train_batch_size 1 \
  --dataloader_num_workers 2 \
  --learning_rate 1e-5 \
  --lr_scheduler cosine \
  --lr_warmup_steps 10 \
  --seed 42 \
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
  --lambda_part_dit 0.1 \
  --skip_point_cloud_val \
  --skip_epoch_end_validation \
  --skip_final_pipeline_save \
  --gradient_accumulation_steps 8 \
  --num_train_epochs 5 \
  --max_train_steps 500 \
  --checkpointing_and_validation_steps 500 \
  --output_dir output/dit_iggt_49f_ckpt8000_gate \
  2>&1 | tee experiments/iggt-integration-verify/logs/stage2_49f_ckpt8000_gate.log

echo "Exit: $? | Finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
