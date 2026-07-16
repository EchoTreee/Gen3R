#!/bin/bash
# Resume Stage 1 from the latest completed LoRA checkpoint before standard visualization.
# This is a weight resume from geo_adapter_lora.safetensors, not a Lightning optimizer-state resume.
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_PROJECT="${WANDB_PROJECT:-gen3r-stage1}"
export WANDB_NAME="${WANDB_NAME:-stage1_lora_attention_49f_stochastic_part_resume_from18806}"

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

BASE_ADAPTER="/workspace/projects/Gen3R/checkpoints/geo_adapter"
LORA_CKPT="output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_10epoch_wandb/ckpt_diffusers/checkpoint-18806"
OUT="output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_resume_from18806_wandb"
LOG="experiments/iggt-integration-verify/logs/stage1_lora_attention_49f_stochastic_part_resume_from18806_wandb.log"
START_JSON="experiments/iggt-integration-verify/metrics/stage1_lora_attention_49f_stochastic_part_resume_from18806_start.json"
DATASET_ROOTS="DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K"
NUM_EPOCHS=8
MAX_STEPS=75224

export WANDB_DIR="${WANDB_DIR:-$OUT/wandb}"

if [ ! -d "$BASE_ADAPTER" ]; then
  echo "ERROR: official Gen3R geo_adapter not found: $BASE_ADAPTER"
  exit 1
fi
if [ ! -f "$LORA_CKPT/geo_adapter_lora.safetensors" ]; then
  echo "ERROR: LoRA checkpoint not found: $LORA_CKPT/geo_adapter_lora.safetensors"
  exit 1
fi

mkdir -p "$(dirname "$LOG")" "$(dirname "$START_JSON")" "$OUT" "$WANDB_DIR"

STARTED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
cat > "$START_JSON" <<JSON
{
  "status": "STARTING",
  "started_utc": "$STARTED_UTC",
  "method": "resume official_geo_adapter_base_attention_lora_49f_stochastic_part from checkpoint-18806",
  "base_adapter": "$BASE_ADAPTER",
  "geo_adapter_lora_path": "$LORA_CKPT",
  "output_dir": "$OUT",
  "log_path": "$LOG",
  "dataset_roots": "$DATASET_ROOTS",
  "video_sample_n_frames": 49,
  "video_sample_stride": 4,
  "video_sample_size": 560,
  "train_batch_size": 1,
  "accumulate_grad_batches": 8,
  "num_train_epochs": $NUM_EPOCHS,
  "max_train_steps": $MAX_STEPS,
  "lambda_part": 1.0,
  "part_supervision": "stochastic part: frames_chunk_size=1, part_loss_chunks_per_step=1",
  "geo_adapter_lora_targets": "attention",
  "geo_adapter_lora_rank": 8,
  "geo_adapter_lora_alpha": 16,
  "resume_note": "Weight-only resume. The interrupted epoch2 partial progress after checkpoint-18806 is not included."
}
JSON

{
  echo "=== Stage 1 attention LoRA 49f resume-from18806 wandb run ==="
  echo "Started: $STARTED_UTC"
  echo "Base adapter: $BASE_ADAPTER"
  echo "LoRA checkpoint: $LORA_CKPT"
  echo "Output: $OUT"
  echo "Config: 49f, stride=4, batch=1, grad_acc=8, epochs=$NUM_EPOCHS, max_steps=$MAX_STEPS, lambda_part=1.0"
} | tee "$LOG"

/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
  --dataset_roots "$DATASET_ROOTS" \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
  --video_sample_size 560 --video_sample_stride 4 --video_sample_n_frames 49 \
  --train_batch_size 1 --accumulate_grad_batches 8 --dataloader_num_workers 2 \
  --num_train_epochs "$NUM_EPOCHS" --max_train_steps "$MAX_STEPS" --learning_rate 1e-4 --seed 42 \
  --checkpoint_path "$BASE_ADAPTER" \
  --output_dir "$OUT" --report_to wandb \
  --limit_val_batches 1 \
  --lambda_part 1.0 --enable_part_head_val --frames_chunk_size 1 --part_loss_chunks_per_step 1 \
  --skip_point_cloud_val --skip_validation_videos \
  --geo_adapter_lora --geo_adapter_lora_path "$LORA_CKPT" \
  --geo_adapter_lora_rank 8 --geo_adapter_lora_alpha 16 \
  --geo_adapter_lora_dropout 0.0 --geo_adapter_lora_targets attention \
  2>&1 | tee -a "$LOG"

FINISHED_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Exit: 0 | Finished: $FINISHED_UTC" | tee -a "$LOG"
