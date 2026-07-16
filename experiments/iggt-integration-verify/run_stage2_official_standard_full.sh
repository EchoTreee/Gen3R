#!/bin/bash
# Stage 2 official-standard IGGT full run.
# Run only after the batch=1, grad_acc=8 official-standard preflight passes.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

GEO_ADAPTER="output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_8000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors"
if [ ! -f "$GEO_ADAPTER" ]; then
  echo "ERROR: Stage 1 geo_adapter not found: $GEO_ADAPTER"
  exit 1
fi

# Current dataset size is 75,220 and effective batch is 8, so one epoch is ceil(75220/8)=9403 steps.
# 7 official epochs = 65,821 steps. We pass this explicitly because train_dit_iggt.py builds its scheduler
# before auto-filling max_train_steps from num_train_epochs.
LOG="experiments/iggt-integration-verify/logs/stage2_official_standard_full.log"
echo "=== Stage 2 official-standard IGGT full run ==="
echo "Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
STATUS="experiments/iggt-integration-verify/metrics/stage2_official_standard_full_status.txt"
mkdir -p "$(dirname "$LOG")" "$(dirname "$STATUS")"

echo "Config: 49f, stride=2, batch=1, grad_acc=8, trainable_modules='.', lambda_part_dit=0.1, no DeepSpeed, 7 epochs / 65821 steps"

/workspace/miniconda3/envs/gen3r/bin/python -u train_dit_iggt.py \
  --pretrained_wan_name_or_path /workspace/projects/Gen3R/checkpoints \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --geo_adapter_path "$GEO_ADAPTER" \
  --config_path ./gen3r/config/gen3r.yaml \
  --dataset_roots "DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K" \
  --video_sample_size 560 \
  --video_sample_stride 2 \
  --video_sample_n_frames 49 \
  --validate_video_sample_stride 2 \
  --train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --dataloader_num_workers 2 \
  --num_train_epochs 7 \
  --max_train_steps 65821 \
  --checkpointing_and_validation_steps 50 \
  --learning_rate 1e-5 \
  --lr_scheduler cosine \
  --lr_warmup_steps 50 \
  --seed 42 \
  --mixed_precision bf16 \
  --adam_weight_decay 3e-2 \
  --adam_epsilon 1e-10 \
  --max_grad_norm 0.25 \
  --initial_grad_norm_ratio 2 \
  --uniform_sampling \
  --trainable_modules . \
  --report_to tensorboard \
  --gradient_checkpointing \
  --sanity_check \
  --lambda_part_dit 0.1 \
  --skip_point_cloud_val \
  --output_dir output/dit_iggt_stage2_official_standard_full \
  2>&1 | tee "$LOG"

python_exit=${PIPESTATUS[0]}
finished="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
{
  echo "exit_code=$python_exit"
  echo "finished=$finished"
  echo "log=$LOG"
  echo "output_dir=output/dit_iggt_stage2_official_standard_full"
} > "$STATUS"
echo "Exit: $python_exit | Finished: $finished"
exit "$python_exit"
