#!/bin/bash
set -euo pipefail

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

BASE_ADAPTER="/workspace/projects/Gen3R/checkpoints/geo_adapter"
LORA_DIR="output/geo_adapter_iggt_official_base_lora_bottleneck_49f_stochastic_part_preflight/ckpt_diffusers/checkpoint-20"
OUT_DIR="experiments/iggt-integration-verify/artifacts/stage1_adapter_vs_iggt_lora_bottleneck_49f_preflight"
METRICS="experiments/iggt-integration-verify/metrics/stage1_adapter_vs_iggt_lora_bottleneck_49f_preflight_visualization_metrics.json"

/workspace/miniconda3/envs/gen3r/bin/python -u experiments/iggt-integration-verify/visualize_stage1_adapter_vs_iggt.py \
  --adapter_path "$BASE_ADAPTER" \
  --geo_adapter_lora \
  --geo_adapter_lora_path "$LORA_DIR" \
  --geo_adapter_lora_rank 8 \
  --geo_adapter_lora_alpha 16 \
  --geo_adapter_lora_dropout 0.0 \
  --geo_adapter_lora_targets bottleneck \
  --video_sample_n_frames 49 \
  --video_sample_stride 4 \
  --video_sample_size 560 \
  --frames_chunk_size 1 \
  --frame_indices 0,24,48 \
  --output_dir "$OUT_DIR" \
  --metrics_path "$METRICS"
