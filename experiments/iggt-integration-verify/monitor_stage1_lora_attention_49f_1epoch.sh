#!/bin/bash
set -euo pipefail

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

OUT="output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_1epoch_wandb"
LOG="experiments/iggt-integration-verify/logs/stage1_lora_attention_49f_stochastic_part_1epoch_wandb.log"
PID_FILE="experiments/iggt-integration-verify/logs/stage1_lora_attention_49f_stochastic_part_1epoch_wandb.pid"
LAUNCHER_LOG="experiments/iggt-integration-verify/logs/stage1_lora_attention_49f_stochastic_part_1epoch_wandb.launcher.log"

echo "=== Stage1 LoRA attention 49f 1epoch monitor ==="
echo "UTC: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

if [ -f "$PID_FILE" ]; then
  PID="$(cat "$PID_FILE")"
  if ps -p "$PID" >/dev/null 2>&1; then
    echo "PID: $PID (running)"
  else
    echo "PID: $PID (not running)"
  fi
else
  echo "PID: missing $PID_FILE"
fi

echo
echo "--- nvidia-smi ---"
nvidia-smi

echo
echo "--- checkpoints ---"
if [ -d "$OUT/ckpt_diffusers" ]; then
  find "$OUT/ckpt_diffusers" -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' | sort -V
else
  echo "No checkpoint directory yet: $OUT/ckpt_diffusers"
fi

echo
echo "--- validation artifact count ---"
if [ -d "$OUT/validations" ]; then
  find "$OUT/validations" -type f | wc -l
  find "$OUT/validations" -maxdepth 2 -type d | sort | tail -n 20
else
  echo "No validations directory yet: $OUT/validations"
fi

echo
echo "--- wandb offline runs ---"
if [ -d "$OUT/wandb" ]; then
  find "$OUT/wandb" -maxdepth 2 -type d | sort | tail -n 20
else
  echo "No wandb directory yet: $OUT/wandb"
fi

echo
echo "--- launcher log tail ---"
if [ -f "$LAUNCHER_LOG" ]; then
  tail -n 40 "$LAUNCHER_LOG"
else
  echo "No launcher log yet: $LAUNCHER_LOG"
fi

echo
echo "--- training log tail ---"
if [ -f "$LOG" ]; then
  tail -n 80 "$LOG"
else
  echo "No training log yet: $LOG"
fi
