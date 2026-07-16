#!/bin/bash
# SemGen3R Stage 1: Train GeometryAdapter with IGGT tokens + part_feat consistency loss
# Single GPU, no torchrun

set -e

export TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export NCCL_DEBUG=ERROR
export CUDA_HOME=/workspace/miniconda3/envs/gen3r
export LD_LIBRARY_PATH=/workspace/miniconda3/envs/gen3r/lib:$LD_LIBRARY_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# --- Paths ---
IGGT_PATH="${IGGT_PATH:-/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth}"
WAN_VAE_PATH="${WAN_VAE_PATH:-/workspace/projects/Gen3R/checkpoints/wan_vae}"
DATASET_PATH="${DATASET_PATH:-/workspace/projects/Gen3R/datasets/InsScene-15K/InsScene-15K/train_videos_dirs.txt}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/geo_adapter_iggt}"

echo "=== SemGen3R Stage 1: GeoAdapter Training ==="
echo "IGGT: $IGGT_PATH"
echo "Wan VAE: $WAN_VAE_PATH"
echo "Dataset: $DATASET_PATH"
echo "Output: $OUTPUT_DIR"

python -u train_geo_adapter_iggt.py \
    --dataset_path "$DATASET_PATH" \
    --iggt_path "$IGGT_PATH" \
    --wan_vae_path "$WAN_VAE_PATH" \
    --video_sample_size 560 \
    --video_sample_stride 4 \
    --video_sample_n_frames 13 \
    --train_batch_size 1 \
    --accumulate_grad_batches 8 \
    --dataloader_num_workers 4 \
    --num_train_epochs 10 \
    --learning_rate 1e-5 \
    --seed 42 \
    --output_dir "$OUTPUT_DIR" \
    --report_to tensorboard \
    --lambda_part 0.05

echo "=== Stage 1 complete ==="
