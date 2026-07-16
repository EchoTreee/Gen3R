#!/bin/bash
# SemGen3R Stage 2: Train WanTransformer3D (DiT) with IGGT + IGGT-trained GeoAdapter
# Single GPU with DeepSpeed ZeRO-2 + CPU offload

set -e

get_free_port() {
  python -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()"
}

export TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export NCCL_DEBUG=ERROR
export CUDA_HOME=/workspace/miniconda3/envs/gen3r
export LD_LIBRARY_PATH=/workspace/miniconda3/envs/gen3r/lib:$LD_LIBRARY_PATH

# --- Paths ---
WAN_PATH="${WAN_PATH:-/workspace/projects/Gen3R/checkpoints}"
IGGT_PATH="${IGGT_PATH:-/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth}"
GEO_ADAPTER_PATH="${GEO_ADAPTER_PATH:-./output/geo_adapter_iggt/ckpt_diffusers/checkpoint-1830}"
TRAIN_DATA_DIR="${TRAIN_DATA_DIR:-/workspace/projects/Gen3R/datasets}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/dit_iggt}"

echo "=== SemGen3R Stage 2: DiT Training ==="
echo "Wan: $WAN_PATH"
echo "IGGT: $IGGT_PATH"
echo "GeoAdapter: $GEO_ADAPTER_PATH"
echo "Data: $TRAIN_DATA_DIR"
echo "Output: $OUTPUT_DIR"

ACCELERATE_USE_DEEPSPEED=true accelerate launch \
    --num_processes 1 \
    --num_machines 1 \
    --machine_rank 0 \
    --main_process_port $(get_free_port) \
    --main_process_ip localhost \
    --deepspeed_multinode_launcher standard \
    --use_deepspeed \
    ./train_dit_iggt.py \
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
    --trainable_modules "cross_attn" "ffn" "head.head" \
    --report_to tensorboard \
    --gradient_checkpointing

echo "=== Stage 2 complete ==="
