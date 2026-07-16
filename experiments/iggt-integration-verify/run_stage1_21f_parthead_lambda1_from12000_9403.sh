#!/bin/bash
# Stage 1 21f PartHead continuation:
# ckpt-12000 + 2000 lambda_part=1.0 steps, then +7403 steps to reach one effective epoch.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

CKPT="output/geo_adapter_iggt_21f_parthead_lambda1_from12000_2000/ckpt_diffusers/checkpoint-1000/geo_adapter.safetensors"
OUT="output/geo_adapter_iggt_21f_parthead_lambda1_from12000_9403"
LOG="experiments/iggt-integration-verify/logs/stage1_21f_parthead_lambda1_from12000_9403.log"
STATUS="experiments/iggt-integration-verify/metrics/stage1_21f_parthead_lambda1_from12000_9403_status.txt"

mkdir -p "$(dirname "$LOG")" "$(dirname "$STATUS")"

if [ ! -f "$CKPT" ]; then
  echo "ERROR: checkpoint not found: $CKPT" | tee "$LOG"
  echo "exit_code=1" > "$STATUS"
  exit 1
fi

started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
{
  echo "=== Stage 1 21f PartHead lambda_part=1.0 continuation to one effective epoch ==="
  echo "Checkpoint: $CKPT"
  echo "Output: $OUT"
  echo "Dataset samples: 75220"
  echo "Effective batch: 8"
  echo "One effective epoch: ceil(75220 / 8) = 9403 optimizer steps"
  echo "Already completed lambda1 steps: 2000"
  echo "Segment max_train_steps: 7403"
  echo "Total lambda1 steps after segment: 9403"
  echo "Started: $started"
} | tee "$LOG"

/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
  --dataset_roots "DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K" \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
  --video_sample_size 560 --video_sample_stride 4 --video_sample_n_frames 21 \
  --train_batch_size 1 --accumulate_grad_batches 8 --dataloader_num_workers 2 \
  --num_train_epochs 10 --max_train_steps 7403 --learning_rate 1e-5 --seed 42 \
  --checkpoint_path "$CKPT" \
  --output_dir "$OUT" --report_to tensorboard \
  --lambda_part 1.0 --enable_part_head_val --frames_chunk_size 1 --disable_train_validation \
  --skip_point_cloud_val 2>&1 | tee -a "$LOG"

python_exit=${PIPESTATUS[0]}
finished="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
{
  echo "exit_code=$python_exit"
  echo "started=$started"
  echo "finished=$finished"
  echo "log=$LOG"
  echo "output_dir=$OUT"
  echo "checkpoint=$CKPT"
  echo "segment_max_train_steps=7403"
  echo "total_lambda1_steps=9403"
} > "$STATUS"
echo "Exit: $python_exit | Finished: $finished" | tee -a "$LOG"
exit "$python_exit"
