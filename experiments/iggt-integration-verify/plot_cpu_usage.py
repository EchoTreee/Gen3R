#!/usr/bin/env python3
import csv
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path("experiments/iggt-integration-verify")
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
FONT_PATH = FIG_DIR / "NotoSansCJKsc-Regular.otf"


def read_rows(path: Path):
    rows = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("process_name") != "python":
                continue
            try:
                t = datetime.fromisoformat(row["sample_utc"].replace("Z", "+00:00"))
                rows.append(
                    {
                        "t": t,
                        "system_cpu": float(row["system_cpu_util_pct"]),
                        "proc_cpu_core": float(row["process_cpu_pct_one_core"]),
                        "proc_cpu_total": float(row["process_cpu_pct_total"]),
                    }
                )
            except (KeyError, ValueError):
                continue
    if not rows:
        raise RuntimeError(f"No python process CPU samples found in {path}")
    t0 = rows[0]["t"]
    for row in rows:
        row["minutes"] = (row["t"] - t0).total_seconds() / 60.0
    return rows


def moving_average(values, window=7):
    out = []
    for i in range(len(values)):
        start = max(0, i - window + 1)
        out.append(sum(values[start : i + 1]) / (i - start + 1))
    return out


def plot_cpu(path: Path, title: str, subtitle: str, output: Path):
    rows = read_rows(path)
    minutes = [r["minutes"] for r in rows]
    system_cpu = [r["system_cpu"] for r in rows]
    proc_total = [r["proc_cpu_total"] for r in rows]
    proc_core = [r["proc_cpu_core"] for r in rows]

    avg_system = sum(system_cpu) / len(system_cpu)
    max_system = max(system_cpu)
    avg_proc_total = sum(proc_total) / len(proc_total)
    max_proc_total = max(proc_total)
    avg_proc_core = sum(proc_core) / len(proc_core)
    max_proc_core = max(proc_core)

    if FONT_PATH.exists():
        font_manager.fontManager.addfont(str(FONT_PATH))
        chinese_font = font_manager.FontProperties(fname=str(FONT_PATH)).get_name()
    else:
        chinese_font = "DejaVu Sans"

    plt.rcParams.update(
        {
            "font.family": chinese_font,
            "font.size": 12,
            "axes.titlesize": 18,
            "axes.labelsize": 12,
            "legend.fontsize": 11,
            "figure.dpi": 160,
            "axes.unicode_minus": False,
        }
    )
    fig, ax = plt.subplots(figsize=(12, 6.4))
    fig.patch.set_facecolor("#f7f9fc")
    ax.set_facecolor("#ffffff")

    ax.plot(
        minutes,
        moving_average(system_cpu),
        color="#2563eb",
        linewidth=2.6,
        label="整机 CPU 利用率（%）",
    )
    ax.plot(
        minutes,
        moving_average(proc_total),
        color="#dc2626",
        linewidth=2.6,
        label="DiT 进程 CPU 利用率（按整机归一化，%）",
    )

    ax.fill_between(minutes, moving_average(system_cpu), color="#2563eb", alpha=0.10)
    ax.fill_between(minutes, moving_average(proc_total), color="#dc2626", alpha=0.10)

    ax.set_title(title, loc="left", pad=18, fontweight="bold")
    ax.text(0.0, 1.02, subtitle, transform=ax.transAxes, fontsize=11, color="#475569")
    ax.set_xlabel("运行时间（分钟）")
    ax.set_ylabel("CPU 利用率（%）")
    ax.grid(True, color="#e2e8f0", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, facecolor="#ffffff", edgecolor="#e2e8f0")

    summary = (
        f"整机 CPU：平均 {avg_system:.2f}% / 峰值 {max_system:.2f}%\n"
        f"DiT 进程：平均 {avg_proc_total:.2f}% / 峰值 {max_proc_total:.2f}%（整机口径）\n"
        f"DiT 进程：平均 {avg_proc_core:.0f}% / 峰值 {max_proc_core:.0f}%（单核口径）"
    )
    ax.text(
        0.02,
        0.96,
        summary,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=11,
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.98),
    )

    fig.tight_layout(pad=2.0)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)

    return {
        "samples": len(rows),
        "avg_system": avg_system,
        "max_system": max_system,
        "avg_proc_total": avg_proc_total,
        "max_proc_total": max_proc_total,
        "avg_proc_core": avg_proc_core,
        "max_proc_core": max_proc_core,
        "output": str(output),
    }


def main():
    training = plot_cpu(
        ROOT / "logs/stage2_official_standard_measure_120_resource.csv",
        "DiT 训练阶段 CPU 利用率",
        "Stage2 DiT 全参数训练 / 训练态验证，49 帧，batch=1，grad_acc=8",
        FIG_DIR / "dit_training_cpu_usage_zh.png",
    )
    inference = plot_cpu(
        ROOT / "logs/stage2_inference_once_ckpt100_resource.csv",
        "DiT 推理阶段 CPU 利用率",
        "Standalone inference / validation-only，RealEstate10K test 2 个样本，batch=1",
        FIG_DIR / "dit_inference_cpu_usage_zh.png",
    )

    for name, stats in (("training", training), ("inference", inference)):
        print(name)
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
