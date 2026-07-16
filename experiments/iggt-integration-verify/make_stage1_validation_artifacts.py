#!/usr/bin/env python
"""Build lightweight Stage1 comparison panels from validation PNG artifacts.

This script is CPU-only. It does not load IGGT, GeometryAdapter, PartHead, or
DepthHead, so it can safely run while the long Stage1 training job owns the GPU.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


DEFAULT_VALIDATIONS_DIR = Path(
    "output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_10epoch_wandb/validations"
)
DEFAULT_OUTPUT_ROOT = Path(
    "experiments/iggt-integration-verify/artifacts/stage1_lora_attention_49f_10epoch_validation_panels"
)
DEFAULT_STATE_PATH = Path(
    "experiments/iggt-integration-verify/metrics/stage1_lora_attention_49f_10epoch_validation_artifacts_state.json"
)


def _step_number(path: Path) -> int:
    match = re.search(r"step_(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def _open_image(path: Path, max_width: int = 360) -> Image.Image:
    image = Image.open(path).convert("RGB")
    if image.width > max_width:
        scale = max_width / image.width
        image = image.resize((max_width, max(1, int(image.height * scale))), Image.Resampling.LANCZOS)
    return image


def _label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str) -> None:
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    draw.text(xy, text, fill=(20, 20, 20), font=font)


def _paste_cell(canvas: Image.Image, draw: ImageDraw.ImageDraw, image: Image.Image, x: int, y: int, title: str) -> None:
    _label(draw, (x, y), title)
    canvas.paste(image, (x, y + 28))


def _available_frame_ids(step_dir: Path, prefix: str) -> list[int]:
    batch_dir = step_dir / "feature_pca" / prefix / "rank_0" / "batch_0"
    ids = []
    for path in batch_dir.glob(f"{prefix}_feature_*.png"):
        match = re.search(r"_feature_(\d+)\.png$", path.name)
        if match:
            ids.append(int(match.group(1)))
    return sorted(set(ids))


def _select_frames(step_dir: Path, requested: list[int] | None) -> list[int]:
    ids = _available_frame_ids(step_dir, "gt")
    if not ids:
        return []
    if requested:
        selected = [frame for frame in requested if frame in ids]
        if selected:
            return selected
    candidates = [ids[0], ids[len(ids) // 2], ids[-1]]
    return sorted(set(candidates))


def _path_for(step_dir: Path, prefix: str, kind: str, frame_id: int) -> Path:
    return step_dir / "feature_pca" / prefix / "rank_0" / "batch_0" / f"{prefix}_{kind}_{frame_id}.png"


def build_step_panels(
    step_dir: Path,
    output_root: Path,
    requested_frames: list[int] | None = None,
    overwrite: bool = False,
) -> list[Path]:
    step = _step_number(step_dir)
    if step < 0:
        return []

    frames = _select_frames(step_dir, requested_frames)
    if not frames:
        return []

    out_dir = output_root / f"step_{step:06d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for frame_id in frames:
        input_path = _path_for(step_dir, "gt", "input", frame_id)
        gt_feature_path = _path_for(step_dir, "gt", "feature", frame_id)
        recon_feature_path = _path_for(step_dir, "recon", "feature", frame_id)
        ada_feature_path = _path_for(step_dir, "ada", "feature", frame_id)
        wan_feature_path = _path_for(step_dir, "wan", "feature", frame_id)

        required = [input_path, gt_feature_path, recon_feature_path]
        if not all(path.exists() for path in required):
            continue

        out_path = out_dir / f"sample_00_frame_{frame_id:02d}_validation_panel.png"
        if out_path.exists() and not overwrite:
            written.append(out_path)
            continue

        cells = [
            ("RGB input", _open_image(input_path, max_width=260)),
            ("IGGT target token PCA", _open_image(gt_feature_path, max_width=360)),
            ("Adapter recon token PCA", _open_image(recon_feature_path, max_width=360)),
        ]
        if ada_feature_path.exists():
            cells.append(("Adapter latent PCA", _open_image(ada_feature_path, max_width=260)))
        if wan_feature_path.exists():
            cells.append(("Wan latent PCA", _open_image(wan_feature_path, max_width=260)))

        gap = 18
        title_h = 30
        margin = 22
        widths = [img.width for _, img in cells]
        heights = [img.height for _, img in cells]
        total_w = sum(widths) + gap * (len(cells) - 1) + margin * 2
        total_h = max(heights) + title_h + 70
        canvas = Image.new("RGB", (total_w, total_h), (248, 248, 248))
        draw = ImageDraw.Draw(canvas)
        _label(draw, (margin, 12), f"Stage1 validation step {step} | frame {frame_id}")

        x = margin
        y = 46
        for title, image in cells:
            _paste_cell(canvas, draw, image, x, y, title)
            x += image.width + gap

        canvas.save(out_path)
        written.append(out_path)

    manifest = {
        "step": step,
        "source": str(step_dir),
        "output_dir": str(out_dir),
        "frames": frames,
        "panels": [str(path) for path in written],
        "note": "CPU-only panel composed from validation PNGs; no extra model inference.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return written


def load_done_steps(state_path: Path) -> set[int]:
    if not state_path.exists():
        return set()
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return {int(step) for step in data.get("done_steps", [])}
    except Exception:
        return set()


def save_done_steps(state_path: Path, done_steps: set[int]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    data = {"done_steps": sorted(done_steps), "updated_unix": time.time()}
    state_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_once(args: argparse.Namespace) -> int:
    validations_dir = Path(args.validations_dir)
    output_root = Path(args.output_root)
    state_path = Path(args.state_path)
    requested_frames = [int(item) for item in args.frames.split(",") if item.strip()] if args.frames else None

    done_steps = set() if args.overwrite else load_done_steps(state_path)
    step_dirs = sorted(
        [path for path in validations_dir.glob("step_*") if path.is_dir()],
        key=_step_number,
    )

    generated = 0
    every_n_validations = max(1, int(args.every_n_validations))
    for validation_index, step_dir in enumerate(step_dirs):
        step = _step_number(step_dir)
        if step < 0:
            continue
        if validation_index % every_n_validations != 0:
            continue
        if step in done_steps and not args.overwrite:
            continue
        panels = build_step_panels(step_dir, output_root, requested_frames=requested_frames, overwrite=args.overwrite)
        if panels:
            generated += len(panels)
            done_steps.add(step)
            print(f"generated step {step}: {len(panels)} panel(s)")

    save_done_steps(state_path, done_steps)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validations_dir", default=str(DEFAULT_VALIDATIONS_DIR))
    parser.add_argument("--output_root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--state_path", default=str(DEFAULT_STATE_PATH))
    parser.add_argument("--frames", default="0,24,48")
    parser.add_argument(
        "--every_n_validations",
        type=int,
        default=1,
        help="Only generate panels for every Nth validation directory after sorting by step.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll_seconds", type=int, default=300)
    args = parser.parse_args()

    if args.watch:
        while True:
            run_once(args)
            time.sleep(args.poll_seconds)
    run_once(args)


if __name__ == "__main__":
    main()
