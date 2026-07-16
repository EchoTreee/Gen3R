#!/bin/bash
# Wait for the lambda1 +2000 training session to finish, then run clean validation.
set -euo pipefail

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

TRAIN_SESSION="stage1_lambda1_2000"
CKPT="output/geo_adapter_iggt_21f_parthead_lambda1_from12000_2000/ckpt_diffusers/checkpoint-1000/geo_adapter.safetensors"
WATCH_LOG="experiments/iggt-integration-verify/logs/stage1_lambda1_from12000_2000_validation_watcher.log"

mkdir -p "$(dirname "$WATCH_LOG")"

{
  echo "=== Stage 1 lambda1 +2000 validation watcher ==="
  echo "Watching tmux session: $TRAIN_SESSION"
  echo "Expected checkpoint: $CKPT"
  echo "Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

  while tmux has-session -t "$TRAIN_SESSION" 2>/dev/null; do
    echo "Training still running: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    sleep 300
  done

  echo "Training session ended: $(date -u +%Y-%m-%dT%H:%M:%SZ)"

  if [[ ! -f "$CKPT" ]]; then
    echo "BLOCKED: expected checkpoint not found: $CKPT"
    exit 1
  fi

  bash experiments/iggt-integration-verify/validate_stage1_lambda1_from12000_2000_clean.sh "$CKPT"
  python ai_workflow/expctl.py collect iggt-integration-verify
  python ai_workflow/expctl.py make-review-pack iggt-integration-verify

  echo "Validation and review pack complete: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "$WATCH_LOG"
