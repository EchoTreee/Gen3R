#!/bin/bash
# Run one standalone Stage 2 inference/validation pass from checkpoint-100.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

GEO_ADAPTER="output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_8000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors"
TRANSFORMER="output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-100/transformer/diffusion_pytorch_model.safetensors"
OUTPUT_DIR="output/dit_iggt_stage2_inference_once_ckpt100"
LOG="experiments/iggt-integration-verify/logs/stage2_inference_once_ckpt100.log"
STATUS="experiments/iggt-integration-verify/metrics/stage2_inference_once_ckpt100_status.txt"

mkdir -p "$(dirname "$LOG")" "$(dirname "$STATUS")"

if [ ! -f "$GEO_ADAPTER" ]; then
  echo "ERROR: Stage 1 geo_adapter not found: $GEO_ADAPTER" | tee "$LOG"
  echo "exit_code=1" > "$STATUS"
  exit 1
fi

if [ ! -f "$TRANSFORMER" ]; then
  echo "ERROR: Stage 2 transformer checkpoint not found: $TRANSFORMER" | tee "$LOG"
  echo "exit_code=1" > "$STATUS"
  exit 1
fi

started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
{
  echo "=== Stage 2 standalone inference once ==="
  echo "Started: $started"
  echo "Config: 49f, stride=2, validation stride=2, 560px, bf16, guidance_scale=5, default 50 inference steps"
  echo "Transformer: $TRANSFORMER"
  echo "GeoAdapter: $GEO_ADAPTER"
  echo "Output: $OUTPUT_DIR"
} | tee "$LOG"

/workspace/miniconda3/envs/gen3r/bin/python -u train_dit_iggt.py \
  --pretrained_wan_name_or_path /workspace/projects/Gen3R/checkpoints \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --geo_adapter_path "$GEO_ADAPTER" \
  --transformer_path "$TRANSFORMER" \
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
  --max_train_steps 1 \
  --checkpointing_and_validation_steps 999999 \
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
  --lambda_part_dit 0.1 \
  --skip_point_cloud_val \
  --skip_epoch_end_validation \
  --skip_final_pipeline_save \
  --validate_only \
  --validate_only_num_samples 2 \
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
  echo "transformer=$TRANSFORMER"
} > "$STATUS"
echo "Exit: $python_exit | Finished: $finished" | tee -a "$LOG"
exit "$python_exit"
