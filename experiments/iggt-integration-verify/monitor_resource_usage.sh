#!/bin/bash
# Monitor GPU plus CPU utilization for a target training/inference process.
set -uo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <output_csv> <target_regex> [deadline_seconds]" >&2
  exit 2
fi

OUT="$1"
TARGET_REGEX="$2"
DEADLINE_SECONDS="${3:-900}"

mkdir -p "$(dirname "$OUT")"

CPU_COUNT="$(nproc 2>/dev/null || echo 1)"
echo "sample_utc,kind,timestamp,index,name,gpu_memory_used_mib,gpu_memory_total_mib,gpu_util_pct,gpu_mem_util_pct,power_w,system_cpu_util_pct,process_pid,process_cpu_pct_one_core,process_cpu_pct_total,process_mem_pct,process_rss_kib,process_name" > "$OUT"

read_cpu_totals() {
  awk '/^cpu / {
    idle=$5+$6
    total=0
    for (i=2; i<=NF; i++) total += $i
    print total, idle
  }' /proc/stat
}

read prev_total prev_idle < <(read_cpu_totals)
seen_process=0
deadline=$((SECONDS + DEADLINE_SECONDS))

while true; do
  now="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  sleep 1
  read cur_total cur_idle < <(read_cpu_totals)

  total_delta=$((cur_total - prev_total))
  idle_delta=$((cur_idle - prev_idle))
  if [ "$total_delta" -gt 0 ]; then
    system_cpu="$(awk -v total="$total_delta" -v idle="$idle_delta" 'BEGIN { printf "%.2f", (total-idle)*100.0/total }')"
  else
    system_cpu="0.00"
  fi
  prev_total="$cur_total"
  prev_idle="$cur_idle"

  pid="$(pgrep -f "$TARGET_REGEX" | head -n 1 || true)"
  if [ -n "$pid" ]; then
    seen_process=1
    ps_line="$(ps -p "$pid" -o pid=,pcpu=,pmem=,rss=,comm= 2>/dev/null || true)"
    if [ -n "$ps_line" ]; then
      proc_pid="$(awk '{print $1}' <<< "$ps_line")"
      proc_cpu="$(awk '{print $2}' <<< "$ps_line")"
      proc_mem="$(awk '{print $3}' <<< "$ps_line")"
      proc_rss="$(awk '{print $4}' <<< "$ps_line")"
      proc_name="$(awk '{print $5}' <<< "$ps_line")"
      proc_cpu_total="$(awk -v c="$proc_cpu" -v n="$CPU_COUNT" 'BEGIN { printf "%.2f", c/n }')"
    else
      proc_pid=""
      proc_cpu=""
      proc_cpu_total=""
      proc_mem=""
      proc_rss=""
      proc_name=""
    fi
  else
    proc_pid=""
    proc_cpu=""
    proc_cpu_total=""
    proc_mem=""
    proc_rss=""
    proc_name=""
  fi

  nvidia-smi --query-gpu=timestamp,index,name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw --format=csv,noheader,nounits \
    | while IFS= read -r gpu_line; do
        echo "$now,gpu,$gpu_line,$system_cpu,$proc_pid,$proc_cpu,$proc_cpu_total,$proc_mem,$proc_rss,$proc_name" >> "$OUT"
      done

  if [ -n "$pid" ]; then
    continue
  fi
  if [ "$seen_process" -eq 1 ]; then
    break
  fi
  if [ "$SECONDS" -gt "$deadline" ]; then
    break
  fi
done
