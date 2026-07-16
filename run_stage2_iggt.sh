#!/bin/bash
# SemGen3R Stage 2: Train WanTransformer3D (DiT) with IGGT + IGGT-trained GeoAdapter
# Single GPU 96GB Blackwell — 8-bit Adam (no DeepSpeed needed)
set -e

export TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export NCCL_DEBUG=ERROR
export CUDA_HOME=/workspace/miniconda3/envs/gen3r
export LD_LIBRARY_PATH=/workspace/miniconda3/envs/gen3r/lib:$LD_LIBRARY_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WAN_PATH="/workspace/projects/Gen3R/checkpoints"
IGGT_PATH="/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth"
GEO_ADAPTER_PATH="output/geo_adapter_iggt/ckpt_diffusers/checkpoint-1830"
TRAIN_DATA_DIR="/workspace/projects/Gen3R/datasets"
OUTPUT_DIR="output/dit_iggt"

mkdir -p /workspace/tmp

echo "=== SemGen3R Stage 2: DiT Training (IGGT) ==="
echo "Wan:           $WAN_PATH"
echo "IGGT:          $IGGT_PATH"
echo "GeoAdapter:    $GEO_ADAPTER_PATH"
echo "Data:          $TRAIN_DATA_DIR"
echo "Output:        $OUTPUT_DIR"
echo "GPU:           $(nvidia-smi --query-gpu=gpu_name --format=csv,noheader)"
echo "VRAM:          $(nvidia-smi --query-gpu=memory.total --format=csv,noheader)"
echo "Mode:          8-bit Adam, no DeepSpeed"
echo "=============================================="

cd /workspace/projects/Gen3R/.worktrees/gen3r-baseline-worktree

/workspace/miniconda3/envs/gen3r/bin/python -u ./train_dit_iggt.py \
    --pretrained_wan_name_or_path "$WAN_PATH" \
    --iggt_path "$IGGT_PATH" \
    --geo_adapter_path "$GEO_ADAPTER_PATH" \
    --config_path ./gen3r/config/gen3r.yaml \
    --train_data_dir "$TRAIN_DATA_DIR" \
    --video_sample_size 560 \
    --video_sample_stride 2 \
    --video_sample_n_frames 49 \
    --train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --dataloader_num_workers 4 \
    --num_train_epochs 7 \
    --max_train_steps 1281 \
    --checkpointing_and_validation_steps 500 \
    --learning_rate 1e-5 \
    --lr_scheduler cosine \
    --lr_warmup_steps 100 \
    --seed 42 \
    --output_dir "$OUTPUT_DIR" \
    --mixed_precision bf16 \
    --adam_weight_decay 3e-2 \
    --adam_epsilon 1e-10 \
    --max_grad_norm 0.25 \
    --initial_grad_norm_ratio 2 \
    --uniform_sampling \
    --use_8bit_adam \
    --trainable_modules "cross_attn" "ffn" "head.head" \
    --report_to tensorboard \
    --gradient_checkpointing \
    2>&1 | tee /workspace/tmp/training_stage2.log

echo "=== Stage 2 finished ==="
