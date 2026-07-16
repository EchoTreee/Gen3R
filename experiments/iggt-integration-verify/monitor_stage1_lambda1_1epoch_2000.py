#!/usr/bin/env python3
import datetime as dt
import json
import os
import re
import subprocess
import time
from pathlib import Path


LOG = Path("experiments/iggt-integration-verify/logs/stage1_21f_parthead_lambda1_from12000_9403.log")
REPORT = Path("experiments/iggt-integration-verify/metrics/stage1_lambda1_1epoch_progress_2000.md")
STATE = Path("experiments/iggt-integration-verify/metrics/stage1_lambda1_1epoch_progress_2000_state.json")

PRIOR_LAMBDA1_STEPS = 2000
GRAD_ACC = 8
TOTAL_LAMBDA1_STEPS = 9403
THRESHOLDS = [4000, 6000, 8000, 9403]
POLL_SECONDS = 300


def utc_now():
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def read_text(path):
    try:
        return path.read_bytes().decode("utf-8", errors="ignore").replace("\r", "\n")
    except FileNotFoundError:
        return ""


def parse_progress(text):
    matches = re.findall(r"Epoch\s+0:.*?\|\s*(\d+)/75220.*?train/loss=([0-9.]+)", text)
    if not matches:
        return None
    parsed = [(int(step), float(loss)) for step, loss in matches]
    microbatch, latest_loss = parsed[-1]
    current_segment_optim = microbatch // GRAD_ACC
    current_total = PRIOR_LAMBDA1_STEPS + current_segment_optim
    recent = [loss for _, loss in parsed[-200:]]
    recent_mean = sum(recent) / len(recent)
    return {
        "microbatch": microbatch,
        "segment_optimizer_step": current_segment_optim,
        "total_lambda1_step": current_total,
        "latest_loss": latest_loss,
        "recent_loss_mean": recent_mean,
        "num_loss_points": len(parsed),
    }


def gpu_snapshot():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        mem_used, mem_total, util, power, temp = [x.strip() for x in out.split(",")]
        return {
            "gpu_mem_gb": float(mem_used) / 1024,
            "gpu_total_gb": float(mem_total) / 1024,
            "gpu_util": int(float(util)),
            "power_w": float(power),
            "temp_c": int(float(temp)),
        }
    except Exception:
        return {
            "gpu_mem_gb": None,
            "gpu_total_gb": None,
            "gpu_util": None,
            "power_w": None,
            "temp_c": None,
        }


def process_alive():
    try:
        subprocess.check_call(
            "pgrep -f 'train_geo_adapter_iggt.py .*lambda1_from12000_9403' >/dev/null",
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except subprocess.CalledProcessError:
        return False


def load_state():
    if STATE.exists():
        try:
            return json.loads(STATE.read_text())
        except Exception:
            return {"reported": []}
    return {"reported": []}


def save_state(state):
    STATE.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")


def ensure_report():
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    if not REPORT.exists():
        REPORT.write_text(
            "# Stage1 lambda1 1-epoch progress\n\n"
            "| Time | Total lambda1 step | Segment opt step | Microbatch | Latest train/loss | Recent loss mean | GPU mem | GPU util | Power | Temp |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        )


def append_row(progress, gpu, threshold):
    mem = "NA" if gpu["gpu_mem_gb"] is None else f"{gpu['gpu_mem_gb']:.1f}GB/{gpu['gpu_total_gb']:.1f}GB"
    util = "NA" if gpu["gpu_util"] is None else f"{gpu['gpu_util']}%"
    power = "NA" if gpu["power_w"] is None else f"{gpu['power_w']:.0f}W"
    temp = "NA" if gpu["temp_c"] is None else f"{gpu['temp_c']}C"
    with REPORT.open("a") as f:
        f.write(
            f"| {utc_now()} | {threshold} | {progress['segment_optimizer_step']} | "
            f"{progress['microbatch']} | {progress['latest_loss']:.4f} | "
            f"{progress['recent_loss_mean']:.4f} | {mem} | {util} | {power} | {temp} |\n"
        )


def main():
    ensure_report()
    state = load_state()
    reported = set(state.get("reported", []))

    while True:
        progress = parse_progress(read_text(LOG))
        if progress:
            for threshold in THRESHOLDS:
                if threshold not in reported and progress["total_lambda1_step"] >= threshold:
                    append_row(progress, gpu_snapshot(), threshold)
                    reported.add(threshold)
                    state["reported"] = sorted(reported)
                    save_state(state)

        if len(reported) == len(THRESHOLDS):
            return
        if not process_alive():
            if progress and TOTAL_LAMBDA1_STEPS not in reported:
                append_row(progress, gpu_snapshot(), progress["total_lambda1_step"])
            return
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
