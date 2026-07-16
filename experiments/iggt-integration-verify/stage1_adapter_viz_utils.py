from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA


def to_numpy_image(image: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert CHW/HWC tensor or array in [0, 1] to uint8 HWC RGB."""
    if isinstance(image, torch.Tensor):
        image = image.detach().float().cpu()
        if image.ndim == 3 and image.shape[0] in (1, 3):
            image = image.permute(1, 2, 0)
        image = image.numpy()
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    image = np.clip(image, 0.0, 1.0)
    return (image * 255.0).round().astype(np.uint8)


def normalize01(values: torch.Tensor | np.ndarray, low: float | None = None, high: float | None = None) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        values = values.detach().float().cpu().numpy()
    values = np.nan_to_num(values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if low is None:
        low = float(np.percentile(values, 2))
    if high is None:
        high = float(np.percentile(values, 98))
    if high <= low:
        high = low + 1e-6
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def colorize_scalar(values: torch.Tensor | np.ndarray, low: float | None = None, high: float | None = None) -> np.ndarray:
    normalized = normalize01(values, low=low, high=high)
    colored = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    return cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


def cosine_similarity_map(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Return per-pixel cosine map for tensors shaped [..., C, H, W]."""
    if left.shape != right.shape:
        raise ValueError(f"shape mismatch: {tuple(left.shape)} != {tuple(right.shape)}")
    return F.cosine_similarity(left.float(), right.float(), dim=-3)


def joint_pca_rgb(left: torch.Tensor, right: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Fit PCA once on both tensors and return comparable RGB arrays.

    Inputs must be shaped [F, C, H, W]. Outputs are [F, H, W, 3] uint8.
    """
    if left.shape != right.shape:
        raise ValueError(f"shape mismatch: {tuple(left.shape)} != {tuple(right.shape)}")
    if left.ndim != 4:
        raise ValueError(f"expected [F,C,H,W], got {tuple(left.shape)}")
    f, c, h, w = left.shape
    left_np = left.detach().float().cpu().permute(0, 2, 3, 1).reshape(-1, c).numpy()
    right_np = right.detach().float().cpu().permute(0, 2, 3, 1).reshape(-1, c).numpy()
    features = np.nan_to_num(np.concatenate([left_np, right_np], axis=0), nan=0.0, posinf=0.0, neginf=0.0)

    if c >= 3:
        projected = PCA(n_components=3).fit_transform(features)
    else:
        pad_width = 3 - c
        projected = np.pad(features, ((0, 0), (0, pad_width)))

    projected = normalize01(projected)
    left_rgb = projected[: left_np.shape[0]].reshape(f, h, w, 3)
    right_rgb = projected[left_np.shape[0] :].reshape(f, h, w, 3)
    return (left_rgb * 255).round().astype(np.uint8), (right_rgb * 255).round().astype(np.uint8)


def resize_rgb(image: np.ndarray, tile_size: tuple[int, int]) -> np.ndarray:
    width, height = tile_size
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)


def make_panel(rows: Sequence[Sequence[tuple[str, np.ndarray]]], tile_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Stack titled image rows into a single RGB uint8 panel."""
    max_cols = max(len(row) for row in rows)
    tile_w, tile_h = tile_size
    title_h = 24
    row_images = []
    for row in rows:
        tiles = []
        for title, image in row:
            image = to_numpy_image(image) if image.dtype != np.uint8 else image
            image = resize_rgb(image, tile_size)
            canvas = np.zeros((tile_h + title_h, tile_w, 3), dtype=np.uint8)
            canvas[title_h:] = image
            cv2.putText(
                canvas,
                title,
                (6, 17),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )
            tiles.append(canvas)
        while len(tiles) < max_cols:
            tiles.append(np.zeros((tile_h + title_h, tile_w, 3), dtype=np.uint8))
        row_images.append(np.concatenate(tiles, axis=1))
    return np.concatenate(row_images, axis=0)


def save_png(path, image: np.ndarray) -> None:
    import imageio.v2 as imageio

    imageio.imwrite(path, image.astype(np.uint8))
