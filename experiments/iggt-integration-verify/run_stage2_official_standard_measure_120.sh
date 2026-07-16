#!/bin/bash
# Temporary Stage 2 measurement run: resume official-standard DiT training from checkpoint-100 to step 120.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

GEO_ADAPTER="output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_8000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors"
OUTPUT_DIR="output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun"
RESUME_CHECKPOINT="checkpoint-100"
RESUME_PATH="$OUTPUT_DIR/checkpoints/$RESUME_CHECKPOINT"
LOG="experiments/iggt-integration-verify/logs/stage2_official_standard_measure_120.log"
STATUS="experiments/iggt-integration-verify/metrics/stage2_official_standard_measure_120_status.txt"

mkdir -p "$(dirname "$LOG")" "$(dirname "$STATUS")"

if [ ! -f "$GEO_ADAPTER" ]; then
  echo "ERROR: Stage 1 geo_adapter not found: $GEO_ADAPTER" | tee "$LOG"
  echo "exit_code=1" > "$STATUS"
  exit 1
fi

if [ ! -d "$RESUME_PATH" ]; then
  echo "ERROR: resume checkpoint not found: $RESUME_PATH" | tee "$LOG"
  echo "exit_code=1" > "$STATUS"
  exit 1
fi

started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
{
  echo "=== Stage 2 official-standard IGGT measurement run ==="
  echo "Started: $started"
  echo "Config: 49f, stride=2, batch=1, grad_acc=8, trainable_modules='.', lambda_part_dit=0.1, no DeepSpeed"
  echo "Resume: $RESUME_CHECKPOINT"
  echo "Target max_train_steps: 120"
  echo "Output: $OUTPUT_DIR"
} | tee "$LOG"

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
  --num_train_epochs 1 \
  --max_train_steps 120 \
  --checkpointing_and_validation_steps 20 \
  --learning_rate 1e-5 \
  --lr_scheduler cosine \
  --lr_warmup_steps 5 \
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
  --skip_epoch_end_validation \
  --skip_final_pipeline_save \
  --resume_from_checkpoint "$RESUME_CHECKPOINT" \
  --output_dir "$OUTPUT_DIR" \
  2>&1 | tee -a "$LOG"

python_exit=${PIPESTATUS[0]}
finished="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
{
  echo "exit_code=$python_exit"
  echo "started=$started"
  echo "finished=$finished"
  echo "log=$LOG"
  echo "output_dir=$OUTPUT_DIR"
  echo "resume_checkpoint=$RESUME_PATH"
} > "$STATUS"
echo "Exit: $python_exit | Finished: $finished" | tee -a "$LOG"
exit "$python_exit"
