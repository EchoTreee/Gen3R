#!/usr/bin/env python3
"""Scan InsScene-15K dataset and create Gen3R-format index files.

InsScene-15K structure (post-extraction):
  processed_infinigen/scene_XXX/<hash>/
    frames/
      Image/camera_0/Image_*.png
      camview/camera_0/camview_*.npz   (K, T, HW)

Produces per extracted sub-sequence:
  - cameras.json  (Gen3R-compatible format)
  - prompt.txt    (placeholder if missing)
  - Symbolic link or copy of images

Then writes:
  train_videos_dirs.txt   — one image directory per line
  train_cameras_paths.txt — one cameras.json per line
  train_captions_paths.txt — one prompt.txt per line
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np


def npz_to_cameras_json(extract_dir: Path, output_json: Path) -> bool:
    """Convert NPZ camera files to Gen3R cameras.json format.

    Returns True on success.
    """
    camview_dir = extract_dir / "frames" / "camview" / "camera_0"
    image_dir = extract_dir / "frames" / "Image" / "camera_0"

    if not camview_dir.exists() or not image_dir.exists():
        return False

    npz_files = sorted(camview_dir.glob("camview_*.npz"))
    if len(npz_files) < 49:
        return False

    frames_data = []
    for npz_path in npz_files:
        try:
            data = np.load(npz_path)
            K = data["K"]       # 3x3 intrinsic
            T = data["T"]       # 4x4 world-to-camera (OpenCV)
            HW = data["HW"]     # [H, W]

            h, w = int(HW[0]), int(HW[1])

            # Parse frame index from filename: camview_N_0_0001_0.npz
            m = re.search(r"camview_(\d+)_", npz_path.name)
            frame_idx = int(m.group(1)) if m else 0
            image_name = f"Image_{frame_idx}_0_0001_0.png"

            frame_entry = {
                "w": w,
                "h": h,
                "fl_x": float(K[0, 0]),
                "fl_y": float(K[1, 1]),
                "cx": float(K[0, 2]),
                "cy": float(K[1, 2]),
                "transform_matrix": T.tolist(),
                "file_path": image_name,
            }
            frames_data.append(frame_entry)
        except Exception as e:
            print(f"  WARN: failed to parse {npz_path.name}: {e}")
            continue

    if len(frames_data) < 49:
        return False

    with open(output_json, "w") as f:
        json.dump({"frames": frames_data}, f, indent=2)
    return True


def ensure_images_dir(extract_dir: Path, output_images_dir: Path) -> bool:
    """Create a flat images directory or symlink.

    If images are already in output_images_dir, skip.
    Otherwise copy/symlink from extract_dir/frames/Image/camera_0/.
    """
    source_dir = extract_dir / "frames" / "Image" / "camera_0"
    if not source_dir.exists():
        return False

    pngs = sorted(source_dir.glob("Image_*.png"))
    if len(pngs) < 49:
        return False

    output_images_dir.mkdir(parents=True, exist_ok=True)

    # Check if images already exist
    existing = list(output_images_dir.glob("Image_*.png"))
    if len(existing) >= len(pngs):
        return True

    # Symlink individual files
    for png in pngs:
        dest = output_images_dir / png.name
        if not dest.exists():
            try:
                os.symlink(png.resolve(), dest)
            except OSError:
                shutil.copy2(png, dest)
    return True


def scan_subsequence(extract_dir: Path, output_base: Path) -> dict | None:
    """Process a single extracted sub-sequence directory.

    Creates cameras.json and images/ under output_base/<hash>/,
    returns dict with paths for index files.
    """
    name = extract_dir.name
    out_dir = output_base / name
    out_dir.mkdir(parents=True, exist_ok=True)

    cameras_json = out_dir / "cameras.json"
    images_dir = out_dir / "images"
    prompt_txt = out_dir / "prompt.txt"

    # Convert NPZ to cameras.json if needed
    if not cameras_json.exists():
        ok = npz_to_cameras_json(extract_dir, cameras_json)
        if not ok:
            return None

    # Ensure images directory
    if not ensure_images_dir(extract_dir, images_dir):
        return None

    # Create placeholder prompt if missing
    if not prompt_txt.exists():
        prompt_txt.write_text("A 3D scene.")

    return {
        "images_dir": str(images_dir.resolve()),
        "cameras_json": str(cameras_json.resolve()),
        "prompt_txt": str(prompt_txt.resolve()),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Prepare InsScene-15K index files for Gen3R training")
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Path to InsScene-15K root directory")
    parser.add_argument("--dataset_name", type=str, default="InsScene-15K",
                        help="Dataset name for output directory")
    parser.add_argument("--min_frames", type=int, default=49,
                        help="Minimum frames per sequence")
    parser.add_argument("--split", type=str, default="train",
                        help="Split name prefix for output files")
    parser.add_argument("--output_base", type=str, default=None,
                        help="Base dir for converted data (default: dataset_dir/<dataset_name>_converted)")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    output_dir = dataset_dir / args.dataset_name
    output_dir.mkdir(exist_ok=True)

    if args.output_base:
        converted_base = Path(args.output_base).resolve()
    else:
        converted_base = dataset_dir / f"{args.dataset_name}_converted"
    converted_base.mkdir(parents=True, exist_ok=True)

    videos_dirs = []
    cameras_paths = []
    captions_paths = []

    for source_name in ["processed_infinigen", "processed_re10k"]:
        source_dir = dataset_dir / source_name
        if not source_dir.exists():
            print(f"Source dir not found: {source_dir}, skipping")
            continue

        print(f"\nScanning {source_name}/ ...")
        scene_dirs = sorted([
            d for d in source_dir.iterdir()
            if d.is_dir() and d.name.startswith("scene_")
        ])

        if not scene_dirs:
            scene_dirs = [source_dir]

        total_sequences = 0
        for scene_dir in scene_dirs:
            # Each scene has extracted hash-named subdirectories
            # Check for zip files (un-extracted) vs directories
            sub_items = sorted(scene_dir.iterdir())

            # Find directories that contain frames/
            for item in sub_items:
                if not item.is_dir():
                    continue
                if item.suffix == '.zip':
                    continue

                # Check if this is an extracted sequence
                frames_dir = item / "frames"
                if not frames_dir.exists() or not frames_dir.is_dir():
                    continue

                result = scan_subsequence(item, converted_base)
                if result is None:
                    continue

                videos_dirs.append(result["images_dir"])
                cameras_paths.append(result["cameras_json"])
                captions_paths.append(result["prompt_txt"])
                total_sequences += 1

        print(f"  Found {total_sequences} valid sequences in {source_name}")

    print(f"\nTotal valid sequences: {len(videos_dirs)}")

    if len(videos_dirs) == 0:
        print("ERROR: No valid sequences found. Make sure zips are extracted first.")
        print("Run: cd dataset_dir/processed_infinigen/scene_000 && for z in *.zip; do unzip -o \"$z\" -d \"${z%.zip}/\"; done")
        return

    for name, paths in [
        ("videos_dirs", videos_dirs),
        ("cameras_paths", cameras_paths),
        ("captions_paths", captions_paths),
    ]:
        filename = output_dir / f"{args.split}_{name}.txt"
        with open(filename, "w") as f:
            f.write("\n".join(paths))
        print(f"  Wrote {len(paths)} entries to {filename}")

    print(f"\nDone. Converted data at: {converted_base}")
    print(f"Index files at: {output_dir}")
    print(f"Use --dataset_path {output_dir} for training.")


if __name__ == "__main__":
    main()
