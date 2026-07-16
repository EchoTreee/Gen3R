#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from gen3r.data import BalancedDatasetWithResizeCrop
from gen3r.utils.data_utils import create_dataset_config_from_roots
from train_geo_adapter_iggt import IGGTGeometryAdapterTrainer


def load_viz_utils():
    path = Path(__file__).with_name("stage1_adapter_viz_utils.py")
    spec = importlib.util.spec_from_file_location("stage1_adapter_viz_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


viz = load_viz_utils()


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize Stage1 adapter reconstructed IGGT head outputs.")
    parser.add_argument("--adapter_path", default="output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_8000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors")
    parser.add_argument("--iggt_path", default="/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth")
    parser.add_argument("--wan_vae_path", default="/workspace/projects/Gen3R/checkpoints/wan_vae")
    parser.add_argument("--dataset_roots", default="DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K")
    parser.add_argument("--output_dir", default="experiments/iggt-integration-verify/artifacts/stage1_adapter_vs_iggt")
    parser.add_argument("--metrics_path", default="experiments/iggt-integration-verify/metrics/stage1_adapter_vs_iggt_visualization_metrics.json")
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--video_sample_n_frames", type=int, default=21)
    parser.add_argument("--video_sample_stride", type=int, default=4)
    parser.add_argument("--video_sample_size", type=int, default=560)
    parser.add_argument("--frames_chunk_size", type=int, default=1)
    parser.add_argument("--frame_indices", default="0,10,20")
    parser.add_argument("--tile_size", type=int, default=224)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--geo_adapter_lora", action="store_true", default=False)
    parser.add_argument("--geo_adapter_lora_path", default=None)
    parser.add_argument("--geo_adapter_lora_rank", type=int, default=8)
    parser.add_argument("--geo_adapter_lora_alpha", type=float, default=16.0)
    parser.add_argument("--geo_adapter_lora_dropout", type=float, default=0.0)
    parser.add_argument("--geo_adapter_lora_targets", default="attention")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_re10k_val_dataset(args):
    dataset_configs, dataset_names, dataset_weights = create_dataset_config_from_roots(args.dataset_roots)
    val_configs = []
    for cfg, name in zip(dataset_configs, dataset_names):
        ds_root = Path(cfg["data_root"])
        test_files = {
            "video_column": cfg["video_column"].replace("train_", "test_"),
            "camera_column": cfg["camera_column"].replace("train_", "test_"),
            "caption_column": cfg["caption_column"].replace("train_", "test_"),
        }
        if name != "RealEstate10K":
            continue
        if all((ds_root / file_name).is_file() for file_name in test_files.values()):
            val_configs.append(
                {
                    "data_root": cfg["data_root"],
                    "video_column": test_files["video_column"],
                    "camera_column": test_files["camera_column"],
                    "caption_column": test_files["caption_column"],
                    "dataset_name": name,
                }
            )
    if not val_configs:
        raise RuntimeError("No RealEstate10K validation config found from dataset_roots")
    return BalancedDatasetWithResizeCrop(
        dataset_configs=val_configs,
        max_num_frames=args.video_sample_n_frames,
        height=args.video_sample_size,
        width=args.video_sample_size,
        max_interval=args.video_sample_stride,
        fix_start_frame=0,
        dataset_weights=[1.0 for _ in val_configs],
    )


def build_trainer(args):
    trainer_args = SimpleNamespace(
        iggt_path=args.iggt_path,
        wan_vae_path=args.wan_vae_path,
        frames_chunk_size=args.frames_chunk_size,
        enable_part_head_val=True,
        use_deepspeed=False,
        memory_profile_only=False,
        skip_point_cloud_val=True,
        checkpoint_path=args.adapter_path,
        geo_adapter_lora=args.geo_adapter_lora,
        geo_adapter_lora_path=args.geo_adapter_lora_path,
        geo_adapter_lora_rank=args.geo_adapter_lora_rank,
        geo_adapter_lora_alpha=args.geo_adapter_lora_alpha,
        geo_adapter_lora_dropout=args.geo_adapter_lora_dropout,
        geo_adapter_lora_targets=args.geo_adapter_lora_targets,
    )
    model = IGGTGeometryAdapterTrainer(
        trainer_args,
        lambda_part=0.5,
        diffusers_checkpoint_path=args.adapter_path,
    )
    model.eval()
    return model


def unpack_sample(sample):
    frames = sample.get("pixel_values", sample.get("frames"))
    if frames is None:
        raise KeyError("sample must contain pixel_values or frames")
    return frames.unsqueeze(0)


def run_heads(model, frames):
    with torch.inference_mode():
        target_tokens_list, ps_idx = model.aggregator(frames)
        h = int(math.sqrt(target_tokens_list[0].shape[-2] - ps_idx))
        w = h
        d = target_tokens_list[0].shape[-1]
        b, n_frames = frames.shape[:2]

        target_cam_tokens = target_tokens_list[-1][:, :, :1]
        target_cam_tokens_bc = target_cam_tokens.unsqueeze(2).repeat(1, 1, h, w, 1)
        target_tokens_list_5d = [
            rearrange(target_tokens_list[i][:, :, ps_idx:], "b f (h w) c -> b f h w c", h=h, w=w)
            for i in model.intermediate_layer_idx
        ]
        target_tokens_list_5d.append(target_cam_tokens_bc)
        del target_tokens_list

        target_tokens = rearrange(torch.cat(target_tokens_list_5d, dim=-1), "b f h w c -> b c f h w")
        target_cam_tokens_bc_rearr = rearrange(target_cam_tokens_bc, "b f h w c -> b c f h w")
        posterior = model.model.encode(target_tokens).latent_dist
        z = posterior.mode()
        reconstructed_tokens = model.model.decode(z).sample

        gt_tokens, gt_frames = model._build_gt_token_list(
            target_tokens_list_5d, target_cam_tokens_bc_rearr, b, n_frames, h, w, d
        )
        recon_tokens, recon_frames = model._build_full_token_list(reconstructed_tokens, b, n_frames, h, w, d)

        gt_depth, gt_depth_conf = model.depth_head(gt_tokens, gt_frames, ps_idx)
        recon_depth, recon_depth_conf = model.depth_head(recon_tokens, recon_frames, ps_idx)
        gt_points, gt_point_conf, gt_point_feat = model.point_head(gt_tokens, gt_frames, ps_idx)
        recon_points, recon_point_conf, recon_point_feat = model.point_head(recon_tokens, recon_frames, ps_idx)

        gt_part_adapted, _ = model.part_adaptor(gt_tokens, images=gt_frames, patch_start_idx=ps_idx)
        gt_part, _ = model.part_head(
            list(gt_part_adapted.values()),
            point_feature=gt_point_feat,
            images=gt_frames,
            patch_start_idx=ps_idx,
            frames_chunk_size=model.frames_chunk_size,
        )
        recon_part_adapted, _ = model.part_adaptor(recon_tokens, images=recon_frames, patch_start_idx=ps_idx)
        recon_part, _ = model.part_head(
            list(recon_part_adapted.values()),
            point_feature=recon_point_feat,
            images=recon_frames,
            patch_start_idx=ps_idx,
            frames_chunk_size=model.frames_chunk_size,
        )

    return {
        "gt_depth": gt_depth.detach(),
        "recon_depth": recon_depth.detach(),
        "gt_depth_conf": gt_depth_conf.detach() if gt_depth_conf is not None else None,
        "recon_depth_conf": recon_depth_conf.detach() if recon_depth_conf is not None else None,
        "gt_points": gt_points.detach(),
        "recon_points": recon_points.detach(),
        "gt_point_conf": gt_point_conf.detach() if gt_point_conf is not None else None,
        "recon_point_conf": recon_point_conf.detach() if recon_point_conf is not None else None,
        "gt_part": gt_part.detach(),
        "recon_part": recon_part.detach(),
    }


def first_channel_map(tensor, frame_idx):
    data = tensor[0, frame_idx]
    if data.ndim == 3 and data.shape[-1] == 1:
        return data[..., 0]
    if data.ndim == 3 and data.shape[0] == 1:
        return data[0]
    return data


def safe_quantile(values, q, max_values=2_000_000):
    flat = values.flatten()
    if flat.numel() > max_values:
        idx = torch.arange(max_values, device=flat.device)
        idx = idx * (flat.numel() - 1) // (max_values - 1)
        flat = flat[idx]
    return torch.quantile(flat, q)


def save_sample_panels(args, sample_idx, frames, outputs):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    requested = [int(x) for x in args.frame_indices.split(",") if x.strip()]
    frame_indices = [idx for idx in requested if 0 <= idx < frames.shape[1]]
    if not frame_indices:
        frame_indices = [0, frames.shape[1] // 2, frames.shape[1] - 1]

    gt_part = outputs["gt_part"][0].detach().float().cpu()  # [F,C,H,W]
    recon_part = outputs["recon_part"][0].detach().float().cpu()
    gt_part_rgb, recon_part_rgb = viz.joint_pca_rgb(gt_part, recon_part)
    part_cos = viz.cosine_similarity_map(gt_part, recon_part).detach().cpu()

    gt_depth = outputs["gt_depth"][0].detach().float().cpu()
    recon_depth = outputs["recon_depth"][0].detach().float().cpu()
    depth_values = torch.cat([gt_depth.flatten(), recon_depth.flatten()])
    depth_low = float(safe_quantile(depth_values, 0.02))
    depth_high = float(safe_quantile(depth_values, 0.98))

    gt_point_norm = torch.linalg.norm(outputs["gt_points"][0].detach().float().cpu(), dim=-1)
    recon_point_norm = torch.linalg.norm(outputs["recon_points"][0].detach().float().cpu(), dim=-1)
    point_values = torch.cat([gt_point_norm.flatten(), recon_point_norm.flatten()])
    point_low = float(safe_quantile(point_values, 0.02))
    point_high = float(safe_quantile(point_values, 0.98))

    gt_conf = outputs["gt_point_conf"][0].detach().float().cpu()
    recon_conf = outputs["recon_point_conf"][0].detach().float().cpu()
    if gt_conf.ndim == 4 and gt_conf.shape[-1] == 1:
        gt_conf = gt_conf[..., 0]
    if recon_conf.ndim == 4 and recon_conf.shape[-1] == 1:
        recon_conf = recon_conf[..., 0]

    panel_paths = []
    for frame_idx in frame_indices:
        rgb = viz.to_numpy_image(frames[0, frame_idx].detach().cpu())
        depth_gt_img = viz.colorize_scalar(gt_depth[frame_idx], depth_low, depth_high)
        depth_recon_img = viz.colorize_scalar(recon_depth[frame_idx], depth_low, depth_high)
        depth_err_img = viz.colorize_scalar((gt_depth[frame_idx] - recon_depth[frame_idx]).abs())

        point_gt_img = viz.colorize_scalar(gt_point_norm[frame_idx], point_low, point_high)
        point_recon_img = viz.colorize_scalar(recon_point_norm[frame_idx], point_low, point_high)
        point_err_img = viz.colorize_scalar((gt_point_norm[frame_idx] - recon_point_norm[frame_idx]).abs())

        part_cos_img = viz.colorize_scalar(part_cos[frame_idx], -1.0, 1.0)
        conf_gt_img = viz.colorize_scalar(gt_conf[frame_idx])
        conf_recon_img = viz.colorize_scalar(recon_conf[frame_idx])
        conf_diff_img = viz.colorize_scalar((gt_conf[frame_idx] - recon_conf[frame_idx]).abs())

        panel = viz.make_panel(
            [
                [("Input RGB", rgb)],
                [("IGGT depth", depth_gt_img), ("Adapter depth", depth_recon_img), ("Depth error", depth_err_img)],
                [("IGGT point norm", point_gt_img), ("Adapter point norm", point_recon_img), ("Point error", point_err_img)],
                [("IGGT part PCA", gt_part_rgb[frame_idx]), ("Adapter part PCA", recon_part_rgb[frame_idx]), ("Part cosine", part_cos_img)],
                [("IGGT confidence", conf_gt_img), ("Adapter confidence", conf_recon_img), ("Confidence diff", conf_diff_img)],
            ],
            tile_size=(args.tile_size, args.tile_size),
        )
        panel_path = output_dir / f"sample_{sample_idx:02d}_frame_{frame_idx:02d}_panel.png"
        viz.save_png(panel_path, panel)
        panel_paths.append(str(panel_path))
    return panel_paths


def compute_metrics(outputs):
    gt_depth = outputs["gt_depth"].float()
    recon_depth = outputs["recon_depth"].float()
    gt_points = outputs["gt_points"].float()
    recon_points = outputs["recon_points"].float()
    gt_part = outputs["gt_part"].float()
    recon_part = outputs["recon_part"].float()
    gt_conf = outputs["gt_point_conf"].float()
    recon_conf = outputs["recon_point_conf"].float()

    part_cos = F.cosine_similarity(gt_part, recon_part, dim=2).mean()
    return {
        "depth_mae": float((gt_depth - recon_depth).abs().mean().item()),
        "point_l2_mean": float(torch.linalg.norm(gt_points - recon_points, dim=-1).mean().item()),
        "part_feat_cos_sim": float(part_cos.item()),
        "point_conf_mae": float((gt_conf - recon_conf).abs().mean().item()),
    }


def main():
    args = parse_args()
    seed_everything(args.sample_seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"

    dataset = build_re10k_val_dataset(args)
    model = build_trainer(args).to(args.device)

    metrics = {
        "status": "PASSED",
        "adapter_path": args.adapter_path,
        "geo_adapter_lora": args.geo_adapter_lora,
        "geo_adapter_lora_path": args.geo_adapter_lora_path,
        "geo_adapter_lora_targets": args.geo_adapter_lora_targets,
        "iggt_path": args.iggt_path,
        "dataset_roots": args.dataset_roots,
        "num_samples_requested": args.num_samples,
        "video_sample_n_frames": args.video_sample_n_frames,
        "video_sample_stride": args.video_sample_stride,
        "video_sample_size": args.video_sample_size,
        "frames_chunk_size": args.frames_chunk_size,
        "samples": [],
    }

    for sample_idx in range(args.num_samples):
        sample = dataset[sample_idx]
        frames = unpack_sample(sample).to(args.device)
        outputs = run_heads(model, frames)
        sample_metrics = compute_metrics(outputs)
        panel_paths = save_sample_panels(args, sample_idx, frames, outputs)
        sample_metrics.update(
            {
                "sample_index": sample_idx,
                "dataset_name": sample.get("dataset_name", "RealEstate10K"),
                "panel_paths": panel_paths,
            }
        )
        metrics["samples"].append(sample_metrics)

        del frames, outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if metrics["samples"]:
        for key in ["depth_mae", "point_l2_mean", "part_feat_cos_sim", "point_conf_mae"]:
            metrics[f"mean_{key}"] = float(np.mean([sample[key] for sample in metrics["samples"]]))

    metrics_path = Path(args.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"wrote {metrics_path}")
    print(f"wrote panels under {args.output_dir}")


if __name__ == "__main__":
    main()
