#!/bin/bash
# Stage 1 official-geo-adapter LoRA preflight.
# Purpose: start from the official Gen3R geo_adapter and train only small Conv-LoRA
# adapters against IGGT supervision, without updating the base adapter weights.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

BASE_ADAPTER="/workspace/projects/Gen3R/checkpoints/geo_adapter"
OUT="output/geo_adapter_iggt_official_base_lora_attention_21f_preflight"
LOG="experiments/iggt-integration-verify/logs/stage1_official_geo_adapter_lora_21f_preflight.log"

if [ ! -d "$BASE_ADAPTER" ]; then
  echo "ERROR: official Gen3R geo_adapter not found: $BASE_ADAPTER"
  exit 1
fi

mkdir -p "$(dirname "$LOG")"

echo "=== Stage 1 official-geo-adapter LoRA 21f preflight ==="
echo "Base adapter: $BASE_ADAPTER"
echo "Output: $OUT"
echo "Config: 21f, stride=4, batch=1, grad_acc=8, lambda_part=1.0, attention Conv-LoRA r=8 alpha=16, 20 optimizer steps"
echo "Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
  --dataset_roots "DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K" \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
  --video_sample_size 560 --video_sample_stride 4 --video_sample_n_frames 21 \
  --train_batch_size 1 --accumulate_grad_batches 8 --dataloader_num_workers 2 \
  --num_train_epochs 1 --max_train_steps 20 --learning_rate 1e-4 --seed 42 \
  --checkpoint_path "$BASE_ADAPTER" \
  --output_dir "$OUT" --report_to tensorboard \
  --lambda_part 1.0 --enable_part_head_val --frames_chunk_size 1 --disable_train_validation \
  --skip_point_cloud_val \
  --geo_adapter_lora --geo_adapter_lora_rank 8 --geo_adapter_lora_alpha 16 \
  --geo_adapter_lora_dropout 0.0 --geo_adapter_lora_targets attention \
  2>&1 | tee "$LOG"

echo "Exit: $? | Finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
