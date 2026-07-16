#!/bin/bash
# Sample real GPU state while the temporary Stage 2 measurement run is active.
set -uo pipefail

WORKTREE_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$WORKTREE_ROOT"

OUT="experiments/iggt-integration-verify/logs/stage2_official_standard_measure_120_gpu.csv"
mkdir -p "$(dirname "$OUT")"

echo "sample_utc,kind,timestamp,index,name,memory_used_mib,memory_total_mib,gpu_util_pct,mem_util_pct,power_w,pid,process_name,process_used_memory_mib" > "$OUT"

seen_process=0
deadline=$((SECONDS + 900))

while true; do
  now="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  nvidia-smi --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw --format=csv,noheader,nounits \
    | sed "s/^/$now,gpu,/" >> "$OUT"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits \
    | sed "s/^/$now,process,,,,,,,,/" >> "$OUT"

  if pgrep -f "train_dit_iggt.py.*stage2_official_standard_preflight_b1ga8_rerun" >/dev/null; then
    seen_process=1
  elif [ "$seen_process" -eq 1 ]; then
    sleep 2
    if ! pgrep -f "train_dit_iggt.py.*stage2_official_standard_preflight_b1ga8_rerun" >/dev/null; then
      break
    fi
  elif [ "$SECONDS" -gt "$deadline" ]; then
    break
  fi

  sleep 1
done
