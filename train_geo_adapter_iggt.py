"""
Stage 1: GeometryAdapter pretraining with IGGT tokens.

Trains the GeometryAdapter (3D VAE) to compress IGGT aggregator tokens into
a compact latent representation, with part_feat consistency loss to preserve
instance segmentation features through the compression bottleneck.

Usage:
    python train_geo_adapter_iggt.py \
        --dataset_path /path/to/data \
        --iggt_path /path/to/iggt_checkpoint.pth \
        --wan_vae_path /path/to/wan_vae \
        --output_dir ./output \
        --video_sample_n_frames 49 \
        --video_sample_size 560 \
        --lambda_part 0.05
"""

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*gradient strides do not match bucket view strides.*")

import argparse
import cv2
import imageio
import json
import os
import wandb
import deepspeed
import random
import shutil
import torch.distributed as distributed
import open3d as o3d
import lightning as pl
import math
import numpy as np
import torch
import torch.nn.functional as F

from deepspeed.ops.adam import FusedAdam
from einops import rearrange
from sklearn.decomposition import PCA
from torchvision import transforms
from torch.utils.data import Dataset
from lightning.pytorch.strategies import DDPStrategy, DeepSpeedStrategy
from pathlib import Path
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

from gen3r.models import AutoencoderKLWan, GeometryAdapter
from gen3r.models.geometry_adapter.lora import (
    GeometryAdapterLoRAConfig,
    apply_geometry_adapter_lora,
    freeze_module,
    iter_lora_parameters,
    load_lora_weights,
    merge_geometry_adapter_lora,
    save_lora_weights,
)
from gen3r.models.iggt.models.iggt import IGGT
from gen3r.models.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from gen3r.models.vggt.utils.geometry import unproject_depth_map_to_point_map
from gen3r.utils.loss_utils import (
    compute_camera_loss, compute_depth_loss, compute_point_loss,
    calculate_adaptive_weight, check_and_fix_inf_nan,
)
from gen3r.utils.data_utils import load_extracted_videos, preprocess_extracted_video_with_resize_crop, create_dataset_config, create_dataset_config_from_roots
from gen3r.data import BalancedDatasetWithResizeCrop
try:
    from gen3r.utils.eval_utils import compute_chamfer_metrics
except ImportError:
    compute_chamfer_metrics = None
from gen3r.utils.common_utils import save_videos_grid, colorize_depth_map, convert_to_full_token_list
from gen3r.utils.seg_utils import part_feat_cosine_similarity


class VideoDataset(Dataset):
    def __init__(self, base_path, num_frames=49, frame_interval=1, height=560, width=560, split='train'):
        self.videos = load_extracted_videos(Path(base_path))

        self.split = split
        self.frame_interval = frame_interval
        self.height = height
        self.width = width
        self.target_num_frames = num_frames

        self.__frame_transform = transforms.Compose(
            [transforms.Lambda(lambda x: x / 255.0)]
        )

        if split == 'val':
            num_process = distributed.get_world_size() if distributed.is_initialized() else 8
            self.videos = self.videos[:num_process - 2] if num_process > 2 else self.videos[:8]
        else:
            print(f"Number of videos after filtering: {len(self.videos)}")

    def __getitem__(self, index):
        video = self.videos[index]
        frame_interval = random.randint(1, self.frame_interval) if (self.frame_interval > 1 and self.split == 'train') else self.frame_interval

        frames, _, _, _ = preprocess_extracted_video_with_resize_crop(
            video, self.height, self.width, num_frames=self.target_num_frames,
            frame_interval=frame_interval,
            fix_start_frame=0 if self.split == 'val' or self.split == 'test' else None
        )

        frames = self.__frame_transform(frames).clamp(0, 1)
        data = {"frames": frames}
        return data

    def __len__(self):
        return len(self.videos)


class IGGTGeometryAdapterTrainer(pl.LightningModule):
    def __init__(
        self,
        args,
        learning_rate=1e-5,
        recon_loss_weight=1.,
        similarity_loss_weight=1.,
        align_kl_loss_weight=1.,
        lambda_part=0.05,
        diffusers_checkpoint_path=None,
    ):
        super().__init__()

        self.args = args
        if diffusers_checkpoint_path is not None:
            additional_kwargs = {
                "latent_channels": 16,
                "hidden_dim": 128,
                "input_dim": 10240,
                "output_dim": 10240,
                "resample_scale": 10,
            }
            self.model = GeometryAdapter.from_pretrained(diffusers_checkpoint_path, additional_kwargs=additional_kwargs)
        else:
            self.model = GeometryAdapter(latent_channels=16, hidden_dim=128, input_dim=10240, output_dim=10240, resample_scale=10)

        self.learning_rate = learning_rate
        self.recon_loss_weight = recon_loss_weight
        self.similarity_loss_weight = similarity_loss_weight
        self.align_kl_loss_weight = align_kl_loss_weight
        self.lambda_part = lambda_part
        self.frames_chunk_size = getattr(args, 'frames_chunk_size', 8) if hasattr(args, 'frames_chunk_size') else 8
        self.enable_part_head_val = getattr(args, 'enable_part_head_val', False)
        self.geo_adapter_lora_config = None
        self.geo_adapter_lora_modules = []
        if getattr(args, "geo_adapter_lora", False):
            freeze_module(self.model)
            self.geo_adapter_lora_config = GeometryAdapterLoRAConfig(
                rank=args.geo_adapter_lora_rank,
                alpha=args.geo_adapter_lora_alpha,
                dropout=args.geo_adapter_lora_dropout,
                targets=args.geo_adapter_lora_targets,
                base_adapter_path=args.checkpoint_path,
            )
            self.geo_adapter_lora_modules = apply_geometry_adapter_lora(
                self.model,
                rank=args.geo_adapter_lora_rank,
                alpha=args.geo_adapter_lora_alpha,
                dropout=args.geo_adapter_lora_dropout,
                targets=args.geo_adapter_lora_targets,
            )
            print(
                "GeometryAdapter LoRA enabled: "
                f"rank={args.geo_adapter_lora_rank}, alpha={args.geo_adapter_lora_alpha}, "
                f"dropout={args.geo_adapter_lora_dropout}, targets={args.geo_adapter_lora_targets}, "
                f"modules={len(self.geo_adapter_lora_modules)}"
            )
            if getattr(args, "geo_adapter_lora_path", None):
                load_info = load_lora_weights(self.model, args.geo_adapter_lora_path)
                print(f"Loaded GeometryAdapter LoRA weights: {load_info}")

        # Load IGGT
        self.iggt = IGGT.from_pretrained(args.iggt_path)
        self.aggregator = self.iggt.aggregator
        self.depth_head = self.iggt.depth_head
        self.point_head = self.iggt.point_head  # use_point_feat=True, returns 3-tuple
        self.camera_head = self.iggt.camera_head
        self.part_adaptor = self.iggt.part_adaptor
        self.part_head = self.iggt.part_head
        self.intermediate_layer_idx = self.iggt.depth_head.intermediate_layer_idx

        self.wan_vae = AutoencoderKLWan.from_pretrained(args.wan_vae_path)

        # Freeze all IGGT components
        for module in [self.aggregator, self.depth_head, self.point_head,
                       self.camera_head, self.part_adaptor, self.part_head, self.wan_vae]:
            module.eval()
            for p in module.parameters():
                p.requires_grad = False

        self.save_hyperparameters()

        del self.iggt
        torch.cuda.empty_cache()

        self.val_step_logs = {}
        self.last_validation_metrics = {}
        self.memory_profile_records = []
        self.stage1_cache_items = {
            item.strip()
            for item in getattr(args, "stage1_cache_items", "").split(",")
            if item.strip()
        }

    def _memory_profile_mark(self, label):
        if not getattr(self.args, "memory_profile_only", False):
            return
        if not torch.cuda.is_available():
            return
        torch.cuda.synchronize()
        record = {
            "label": label,
            "allocated_gb": torch.cuda.memory_allocated() / 1024 ** 3,
            "reserved_gb": torch.cuda.memory_reserved() / 1024 ** 3,
            "max_allocated_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
            "max_reserved_gb": torch.cuda.max_memory_reserved() / 1024 ** 3,
        }
        self.memory_profile_records.append(record)
        print(
            "[MEM] {label}: allocated={allocated_gb:.2f}GB reserved={reserved_gb:.2f}GB "
            "peak_allocated={max_allocated_gb:.2f}GB peak_reserved={max_reserved_gb:.2f}GB".format(**record),
            flush=True,
        )

    def _stage1_cache_enabled(self, item):
        return bool(getattr(self.args, "stage1_cache_dir", None)) and item in self.stage1_cache_items

    def _batch_cache_key(self, batch):
        key = batch.get("cache_key")
        if key is None:
            return None
        if isinstance(key, (list, tuple)):
            return str(key[0])
        return str(key)

    def _stage1_cache_path(self, cache_key, item):
        cache_dir = Path(self.args.stage1_cache_dir) / cache_key[:2] / cache_key
        return cache_dir / f"{item}.pt"

    def _to_cpu_detached(self, value):
        if torch.is_tensor(value):
            return value.detach().cpu()
        if isinstance(value, list):
            return [self._to_cpu_detached(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self._to_cpu_detached(v) for v in value)
        if isinstance(value, dict):
            return {k: self._to_cpu_detached(v) for k, v in value.items()}
        return value

    def _to_device_nested(self, value, device=None):
        device = device or self.device
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, list):
            return [self._to_device_nested(v, device) for v in value]
        if isinstance(value, tuple):
            return tuple(self._to_device_nested(v, device) for v in value)
        if isinstance(value, dict):
            return {k: self._to_device_nested(v, device) for k, v in value.items()}
        return value

    def _load_stage1_cache(self, cache_key, item):
        if not cache_key or not self._stage1_cache_enabled(item):
            return None
        path = self._stage1_cache_path(cache_key, item)
        if not path.is_file():
            return None
        return self._to_device_nested(torch.load(path, map_location="cpu"))

    def _save_stage1_cache(self, cache_key, item, payload):
        if not cache_key or not self._stage1_cache_enabled(item):
            return
        path = self._stage1_cache_path(cache_key, item)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(".tmp")
        torch.save(self._to_cpu_detached(payload), tmp_path)
        os.replace(tmp_path, path)

    def _slice_frame_features(self, features, batch_size, full_num_frames, frames_start_idx, frames_end_idx, name):
        return self.part_head._slice_frame_features(
            features, batch_size, full_num_frames, frames_start_idx, frames_end_idx, name
        )

    def _compute_part_feat_loss_chunked(
        self,
        pred_aggregated_token_list,
        pred_frames,
        pred_point_feat,
        gt_aggregated_token_list,
        gt_frames,
        gt_point_feat,
        patch_start_idx,
        gt_part_feat=None,
    ):
        """Compute PartHead supervision in frame chunks to keep 49f memory bounded."""
        B, n_frames = pred_frames.shape[:2]
        frames_chunk_size = self.frames_chunk_size or n_frames
        frames_chunk_size = max(1, min(frames_chunk_size, n_frames))
        chunk_ranges = [
            (frames_start_idx, min(frames_start_idx + frames_chunk_size, n_frames))
            for frames_start_idx in range(0, n_frames, frames_chunk_size)
        ]
        chunks_per_step = getattr(self.args, "part_loss_chunks_per_step", 0)
        if self.training and chunks_per_step is not None and chunks_per_step > 0 and chunks_per_step < len(chunk_ranges):
            selected = torch.randperm(len(chunk_ranges), device=pred_frames.device)[:chunks_per_step].sort().values
            chunk_ranges = [chunk_ranges[i] for i in selected.detach().cpu().tolist()]

        loss_part_feat = None
        total_frames = 0
        for frames_start_idx, frames_end_idx in chunk_ranges:
            chunk_frames = frames_end_idx - frames_start_idx
            pred_frames_chunk = pred_frames[:, frames_start_idx:frames_end_idx].contiguous()

            if gt_part_feat is not None:
                part_feat_gt = gt_part_feat[:, frames_start_idx:frames_end_idx].contiguous()
            else:
                gt_frames_chunk = gt_frames[:, frames_start_idx:frames_end_idx].contiguous()
                with torch.no_grad():
                    output_gt, _ = self.part_adaptor(
                        gt_aggregated_token_list,
                        images=gt_frames,
                        patch_start_idx=patch_start_idx,
                        frames_start_idx=frames_start_idx,
                        frames_end_idx=frames_end_idx,
                    )
                    gt_point_feat_chunk = self._slice_frame_features(
                        gt_point_feat, B, n_frames, frames_start_idx, frames_end_idx, "GT PartHead point_feat"
                    )
                    part_feat_gt, _ = self.part_head(
                        list(output_gt.values()),
                        point_feature=gt_point_feat_chunk,
                        images=gt_frames_chunk,
                        patch_start_idx=patch_start_idx,
                        frames_chunk_size=None,
                    )

            output_pred, _ = self.part_adaptor(
                pred_aggregated_token_list,
                images=pred_frames,
                patch_start_idx=patch_start_idx,
                frames_start_idx=frames_start_idx,
                frames_end_idx=frames_end_idx,
            )
            pred_point_feat_chunk = self._slice_frame_features(
                pred_point_feat, B, n_frames, frames_start_idx, frames_end_idx, "Pred PartHead point_feat"
            )
            part_feat_pred, _ = self.part_head(
                list(output_pred.values()),
                point_feature=pred_point_feat_chunk,
                images=pred_frames_chunk,
                patch_start_idx=patch_start_idx,
                frames_chunk_size=None,
            )
            chunk_loss = 1.0 - part_feat_cosine_similarity(part_feat_pred, part_feat_gt)
            loss_part_feat = chunk_loss * chunk_frames if loss_part_feat is None else loss_part_feat + chunk_loss * chunk_frames
            total_frames += chunk_frames
            self._memory_profile_mark(f"after_part_chunk_{frames_start_idx}_{frames_end_idx}")

        if loss_part_feat is None or total_frames == 0:
            return torch.tensor(0.0, device=self.device)
        return loss_part_feat / total_frames

    def _compute_gt_part_feat_chunked(self, gt_aggregated_token_list, gt_frames, gt_point_feat, patch_start_idx):
        B, n_frames = gt_frames.shape[:2]
        frames_chunk_size = self.frames_chunk_size or n_frames
        frames_chunk_size = max(1, min(frames_chunk_size, n_frames))
        all_part_feat = []
        with torch.no_grad():
            for frames_start_idx in range(0, n_frames, frames_chunk_size):
                frames_end_idx = min(frames_start_idx + frames_chunk_size, n_frames)
                gt_frames_chunk = gt_frames[:, frames_start_idx:frames_end_idx].contiguous()
                output_gt, _ = self.part_adaptor(
                    gt_aggregated_token_list,
                    images=gt_frames,
                    patch_start_idx=patch_start_idx,
                    frames_start_idx=frames_start_idx,
                    frames_end_idx=frames_end_idx,
                )
                gt_point_feat_chunk = self._slice_frame_features(
                    gt_point_feat, B, n_frames, frames_start_idx, frames_end_idx, "GT PartHead point_feat"
                )
                part_feat_gt, _ = self.part_head(
                    list(output_gt.values()),
                    point_feature=gt_point_feat_chunk,
                    images=gt_frames_chunk,
                    patch_start_idx=patch_start_idx,
                    frames_chunk_size=None,
                )
                all_part_feat.append(part_feat_gt)
        return torch.cat(all_part_feat, dim=1)

    def _create_optimizer_scheduler(self, params):
        if self.args.use_deepspeed:
            optimizer = FusedAdam(
                params,
                lr=self.learning_rate,
                betas=(0.9, 0.999),
                weight_decay=1e-4
            )
        else:
            optimizer = torch.optim.AdamW(
                params,
                lr=self.learning_rate,
                betas=(0.9, 0.999),
                weight_decay=1e-4
            )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.trainer.estimated_stepping_batches,
            eta_min=self.learning_rate * 0.2
        )
        return optimizer, scheduler

    def configure_optimizers(self):
        if getattr(self.args, "geo_adapter_lora", False):
            trainable_modules = list(iter_lora_parameters(self.model))
        else:
            trainable_modules = [p[1] for p in self.model.named_parameters() if p[1].requires_grad]
        if len(trainable_modules) == 0:
            raise RuntimeError("No trainable GeometryAdapter parameters found.")
        optimizer, scheduler = self._create_optimizer_scheduler(trainable_modules)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "frequency": 1,
                "interval": "step",
            }
        }

    def train_dataloader(self):
        if getattr(self.args, 'dataset_roots', None) is not None:
            dataset_configs, dataset_names, dataset_weights = create_dataset_config_from_roots(self.args.dataset_roots)
            self.train_dataset = BalancedDatasetWithResizeCrop(
                dataset_configs=dataset_configs,
                max_num_frames=self.args.video_sample_n_frames,
                height=self.args.video_sample_size,
                width=self.args.video_sample_size,
                max_interval=self.args.video_sample_stride,
                dataset_weights=dataset_weights,
            )
        elif getattr(self.args, 'train_data_dir', None) is not None:
            # Multi-dataset: use BalancedDatasetWithResizeCrop
            dataset_configs, dataset_names, dataset_weights = create_dataset_config(self.args)
            self.train_dataset = BalancedDatasetWithResizeCrop(
                dataset_configs=dataset_configs,
                max_num_frames=self.args.video_sample_n_frames,
                height=self.args.video_sample_size,
                width=self.args.video_sample_size,
                max_interval=self.args.video_sample_stride,
                dataset_weights=dataset_weights,
            )
        else:
            # Single dataset (legacy path)
            self.train_dataset = VideoDataset(
                self.args.dataset_path,
                num_frames=self.args.video_sample_n_frames,
                frame_interval=self.args.video_sample_stride,
                width=self.args.video_sample_size,
                height=self.args.video_sample_size,
                split='train',
            )
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            self.train_dataset, drop_last=False, shuffle=True) if self.args.distributed or self.args.use_deepspeed else None
        train_dataloader = torch.utils.data.DataLoader(
            self.train_dataset,
            sampler=train_sampler,
            shuffle=(train_sampler is None),
            batch_size=self.args.train_batch_size,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2,
        )
        return train_dataloader

    def val_dataloader(self):
        if getattr(self.args, 'dataset_roots', None) is not None:
            dataset_configs, dataset_names, dataset_weights = create_dataset_config_from_roots(self.args.dataset_roots)
            val_configs = []
            val_names = []
            val_weights = []
            for cfg, name, w in zip(dataset_configs, dataset_names, dataset_weights):
                ds_root = Path(cfg['data_root'])
                has_test = all(
                    (ds_root / f.replace('train_', 'test_')).is_file()
                    for f in ['train_videos_dirs.txt', 'train_cameras_paths.txt', 'train_captions_paths.txt']
                )
                if has_test:
                    val_cfg = {
                        'data_root': cfg['data_root'],
                        'video_column': cfg['video_column'].replace('train_', 'test_'),
                        'camera_column': cfg['camera_column'].replace('train_', 'test_'),
                        'caption_column': cfg['caption_column'].replace('train_', 'test_'),
                        'dataset_name': cfg['dataset_name'],
                    }
                    val_configs.append(val_cfg)
                    val_names.append(name)
                    val_weights.append(w)
            if not val_configs:
                val_configs, val_names, val_weights = dataset_configs, dataset_names, dataset_weights
            self.val_dataset = BalancedDatasetWithResizeCrop(
                dataset_configs=val_configs,
                max_num_frames=self.args.video_sample_n_frames,
                height=self.args.video_sample_size,
                width=self.args.video_sample_size,
                max_interval=self.args.video_sample_stride,
                fix_start_frame=0,
                dataset_weights=val_weights,
            )
        elif getattr(self.args, 'train_data_dir', None) is not None:
            # Multi-dataset validation: collect datasets with valid test metadata
            dataset_configs, dataset_names, dataset_weights = create_dataset_config(self.args)
            val_configs = []
            val_names = []
            val_weights = []
            for cfg, name, w in zip(dataset_configs, dataset_names, dataset_weights):
                ds_root = Path(cfg['data_root'])
                has_test = all(
                    (ds_root / f.replace('train_', 'test_')).is_file()
                    for f in [cfg['video_column'], cfg['camera_column'], cfg['caption_column']]
                )
                if has_test:
                    val_cfg = {
                        'data_root': cfg['data_root'],
                        'video_column': cfg['video_column'].replace('train_', 'test_'),
                        'camera_column': cfg['camera_column'].replace('train_', 'test_'),
                        'caption_column': cfg['caption_column'].replace('train_', 'test_'),
                        'dataset_name': cfg['dataset_name'],
                    }
                    val_configs.append(val_cfg)
                    val_names.append(name)
                    val_weights.append(w)
            if not val_configs:
                # Fall back to train configs
                val_configs, val_names, val_weights = dataset_configs, dataset_names, dataset_weights
            self.val_dataset = BalancedDatasetWithResizeCrop(
                dataset_configs=val_configs,
                max_num_frames=self.args.video_sample_n_frames,
                height=self.args.video_sample_size,
                width=self.args.video_sample_size,
                max_interval=self.args.video_sample_stride,
                fix_start_frame=0,
                dataset_weights=val_weights,
            )
        else:
            # Single dataset (legacy path)
            self.val_dataset = VideoDataset(
                self.args.dataset_path.replace('train', 'test'),
                num_frames=self.args.video_sample_n_frames,
                frame_interval=self.args.video_sample_stride,
                width=self.args.video_sample_size,
                height=self.args.video_sample_size,
                split='val',
            )
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            self.val_dataset, drop_last=False, shuffle=False) if self.args.distributed or self.args.use_deepspeed else None
        val_dataloader = torch.utils.data.DataLoader(
            self.val_dataset,
            sampler=val_sampler,
            shuffle=False,
            batch_size=1,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=True,
        )
        return val_dataloader

    def on_save_checkpoint(self, checkpoint):
        keys_to_remove = []
        for key in checkpoint['state_dict'].keys():
            if not key.startswith('model.'):
                keys_to_remove.append(key)
        for key in keys_to_remove:
            del checkpoint['state_dict'][key]

    def on_load_checkpoint(self, checkpoint):
        current_state = self.state_dict()
        for key in current_state:
            if key not in checkpoint['state_dict']:
                checkpoint['state_dict'][key] = current_state[key]

    def _build_full_token_list(self, reconstructed_tokens, B, n_frames, h, w, D):
        """Convert 4-layer compressed tokens to 24-element list via convert_to_full_token_list."""
        aggregated_token_list, frames = convert_to_full_token_list(
            rearrange(reconstructed_tokens, 'b c f h w -> b f h w c'),
            self.aggregator.patch_size,
            intermediate_layer_idx=self.intermediate_layer_idx,
        )
        return aggregated_token_list, frames

    def _build_gt_token_list(self, target_tokens_list, cam_tokens, B, F, h, w, D):
        """Build ground-truth 24-element token list from aggregator output.

        Unused layers share a single zero tensor to save VRAM (6+ GB).
        IGGT heads only access layers at intermediate_layer_idx.
        """
        ps_idx = 5
        frames = torch.zeros(
            (B, F, 3, h * self.aggregator.patch_size, w * self.aggregator.patch_size),
            device=cam_tokens.device, dtype=cam_tokens.dtype,
        )
        cam_register_tokens = rearrange(cam_tokens, 'b c f h w -> b f h w c').mean(dim=(2, 3)).unsqueeze(2).repeat(1, 1, ps_idx, 1)

        # Shared zero placeholder for all unused layers (saves ~6.4 GB for 25 frames)
        _zero_placeholder = torch.zeros(
            B, F, ps_idx + h * w, D,
            device=cam_tokens.device, dtype=cam_tokens.dtype,
        )

        aggregated_token_list = []
        for i in range(24):
            if i in self.intermediate_layer_idx:
                idx = self.intermediate_layer_idx.index(i)
                tokens = torch.cat([
                    cam_register_tokens,
                    target_tokens_list[idx].reshape(B, F, -1, D),
                ], dim=2)
            elif i == self.intermediate_layer_idx[-1]:
                tokens = torch.cat([
                    rearrange(cam_tokens, 'b c f h w -> b f h w c').mean(dim=(2, 3)).unsqueeze(2).repeat(1, 1, ps_idx, 1),
                    target_tokens_list[-1].reshape(B, F, -1, D),
                ], dim=2) if len(self.intermediate_layer_idx) > 0 else _zero_placeholder
            else:
                tokens = _zero_placeholder  # shared — heads never read these
            aggregated_token_list.append(tokens)

        return aggregated_token_list, frames

    def on_train_start(self):
        if self.args.resume_from is not None:
            self.trainer.progress_bar_callback.on_train_epoch_start(self.trainer)

    def on_train_end(self):
        """Save checkpoint when training ends mid-epoch (e.g. max_steps reached)."""
        try:
            if not torch.distributed.is_initialized() or self.trainer.is_global_zero:
                final_dir = os.path.join(self.logger.save_dir, 'ckpt_diffusers', f'checkpoint-{self.global_step}')
                os.makedirs(final_dir, exist_ok=True)
                if getattr(self.args, "geo_adapter_lora", False):
                    save_lora_weights(self.model, final_dir, self.geo_adapter_lora_config)
                    merged = merge_geometry_adapter_lora(self.model)
                    print(f"Merged {len(merged)} GeometryAdapter LoRA modules for full-adapter save.")
                self.model.save_pretrained_safetensors(final_dir)
                print(f"Final checkpoint saved to {final_dir}")
        except Exception as e:
            print(f"on_train_end: failed to save checkpoint: {e}")

    def training_step(self, batch, batch_idx):
        if getattr(self.args, "memory_profile_only", False) and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            self.memory_profile_records = []
            self._memory_profile_mark("step_start")

        # Handle both multi-dataset (pixel_values) and single-dataset (frames) formats
        frames = batch.get("pixel_values", batch.get("frames"))
        if frames is None:
            raise KeyError("Batch must contain 'frames' or 'pixel_values'")
        frames = frames.to(self.device)
        frames = check_and_fix_inf_nan(frames, loss_name="frames", hard_max=None)
        B, n_frames = frames.shape[:2]
        cache_key = self._batch_cache_key(batch)
        self._memory_profile_mark("frames_to_device")

        iggt_cache = self._load_stage1_cache(cache_key, "iggt")
        wan_cache = self._load_stage1_cache(cache_key, "wan")
        if iggt_cache is not None:
            target_tokens_list_5d = iggt_cache["target_tokens_list_5d"]
            target_tokens = iggt_cache["target_tokens"]
            target_cam_tokens_bc_rearr = iggt_cache["target_cam_tokens_bc_rearr"]
            ps_idx = int(iggt_cache["ps_idx"])
            h = int(iggt_cache["h"])
            w = int(iggt_cache["w"])
            D = int(iggt_cache["D"])
        else:
            with torch.no_grad():
                target_tokens_list, ps_idx = self.aggregator(frames)

            h = int(math.sqrt(target_tokens_list[0].shape[-2] - ps_idx))
            w = h
            D = target_tokens_list[0].shape[-1]

            target_cam_tokens = target_tokens_list[-1][:, :, :1]
            target_cam_tokens_bc = target_cam_tokens.unsqueeze(2).repeat(1, 1, h, w, 1)

            target_tokens_list_5d = [
                rearrange(target_tokens_list[i][:, :, ps_idx:], 'b f (h w) c -> b f h w c', h=h, w=w)
                for i in self.intermediate_layer_idx
            ]
            target_tokens_list_5d.append(target_cam_tokens_bc)

            # Free 24-layer aggregator tokens (~7.7 GB)
            del target_tokens_list

            target_tokens = rearrange(torch.cat(target_tokens_list_5d, dim=-1), 'b f h w c -> b c f h w')
            target_cam_tokens_bc_rearr = rearrange(target_cam_tokens_bc, 'b f h w c -> b c f h w')
            self._save_stage1_cache(cache_key, "iggt", {
                "target_tokens_list_5d": target_tokens_list_5d,
                "target_tokens": target_tokens,
                "target_cam_tokens_bc_rearr": target_cam_tokens_bc_rearr,
                "ps_idx": ps_idx,
                "h": h,
                "w": w,
                "D": D,
            })

        if wan_cache is not None:
            wan_posterior = DiagonalGaussianDistribution(wan_cache["moments"])
        else:
            wan_frames = rearrange((frames * 2 - 1).clamp(-1, 1), 'b f c h w -> b c f h w')
            with torch.no_grad():
                wan_posterior = self.wan_vae.encode(wan_frames).latent_dist
            self._save_stage1_cache(cache_key, "wan", {"moments": wan_posterior.parameters})
            del wan_frames
        self._memory_profile_mark("after_iggt_aggregator_and_wan_vae")
        self._memory_profile_mark("after_pack_target_tokens")

        # Encode → Decode
        posterior = self.model.encode(target_tokens).latent_dist
        z = posterior.sample()
        reconstructed_tokens = self.model.decode(z).sample
        self._memory_profile_mark("after_geo_adapter_encode_decode")

        reconstructed_image_tokens = reconstructed_tokens[:, :4 * D]
        reconstructed_cam_tokens = reconstructed_tokens[:, 4 * D:]

        # --- Token reconstruction losses ---
        image_token_loss = F.smooth_l1_loss(reconstructed_image_tokens, target_tokens[:, :4 * D], beta=0.15).mean()
        camera_token_loss = F.smooth_l1_loss(
            reconstructed_cam_tokens.mean(dim=(3, 4)), target_cam_tokens_bc_rearr.mean(dim=(3, 4)), beta=0.1).mean()

        # --- Head supervision losses ---
        # Ground truth side is frozen/no_grad and can be cached on disk.
        gt_geometry_cache = self._load_stage1_cache(cache_key, "gt_geometry")
        gt_part_cache = self._load_stage1_cache(cache_key, "gt_part")
        gt_aggregated_token_list = None
        gt_frames = None
        if gt_geometry_cache is not None:
            gt_pose_enc = gt_geometry_cache["gt_pose_enc"]
            gt_depth_map = gt_geometry_cache["gt_depth_map"]
            gt_point_map = gt_geometry_cache["gt_point_map"]
            gt_point_feat = gt_geometry_cache["gt_point_feat"]
        else:
            with torch.no_grad():
                gt_aggregated_token_list, gt_frames = self._build_gt_token_list(
                    target_tokens_list_5d, target_cam_tokens_bc_rearr, B, n_frames, h, w, D)
                gt_pose_enc = self.camera_head(gt_aggregated_token_list)
                gt_depth_map, _ = self.depth_head(gt_aggregated_token_list, gt_frames, ps_idx)
                gt_point_map, gt_point_conf, gt_point_feat = self.point_head(gt_aggregated_token_list, gt_frames, ps_idx)
            self._save_stage1_cache(cache_key, "gt_geometry", {
                "gt_pose_enc": gt_pose_enc,
                "gt_depth_map": gt_depth_map,
                "gt_point_map": gt_point_map,
                "gt_point_feat": gt_point_feat,
            })

        gt_part_feat = gt_part_cache["gt_part_feat"] if gt_part_cache is not None else None
        if self._stage1_cache_enabled("gt_part") and gt_part_feat is None and self.lambda_part > 0 and self.enable_part_head_val:
            if gt_aggregated_token_list is None or gt_frames is None:
                gt_aggregated_token_list, gt_frames = self._build_gt_token_list(
                    target_tokens_list_5d, target_cam_tokens_bc_rearr, B, n_frames, h, w, D)
            gt_part_feat = self._compute_gt_part_feat_chunked(gt_aggregated_token_list, gt_frames, gt_point_feat, ps_idx)
            self._save_stage1_cache(cache_key, "gt_part", {"gt_part_feat": gt_part_feat})
        self._memory_profile_mark("after_gt_heads_no_grad")

        # Reconstructed: pass reconstructed tokens through heads
        reconstructed_aggregated_token_list, recon_frames = self._build_full_token_list(
            reconstructed_tokens, B, n_frames, h, w, D)
        reconstructed_pose_enc = self.camera_head(reconstructed_aggregated_token_list)
        reconstructed_depth_map, _ = self.depth_head(reconstructed_aggregated_token_list, recon_frames, ps_idx)
        reconstructed_point_map, _, reconstructed_point_feat = self.point_head(
            reconstructed_aggregated_token_list, recon_frames, ps_idx)
        self._memory_profile_mark("after_reconstructed_geometry_heads")

        camera_loss = compute_camera_loss(reconstructed_pose_enc, gt_pose_enc, loss_type="l1")
        depth_loss = compute_depth_loss(reconstructed_depth_map, gt_depth_map, power=False)
        point_loss = compute_point_loss(reconstructed_point_map, gt_point_map, power=False)

        recon_loss = image_token_loss + camera_token_loss + 10 * camera_loss + 2 * depth_loss + point_loss

        # Cosine similarity loss
        image_similarity_loss = 1 - F.cosine_similarity(reconstructed_image_tokens, target_tokens[:, :4 * D], dim=1).mean()
        camera_similarity_loss = 1 - F.cosine_similarity(
            reconstructed_cam_tokens.mean(dim=(3, 4)), target_cam_tokens_bc_rearr.mean(dim=(3, 4)), dim=1).mean()
        similarity_loss = image_similarity_loss + camera_similarity_loss

        loss = self.recon_loss_weight * recon_loss + self.similarity_loss_weight * similarity_loss

        # KL alignment loss
        if self.align_kl_loss_weight > 0:
            kl_loss = posterior.kl(wan_posterior).mean()
            with torch.no_grad():
                kl_weight = calculate_adaptive_weight(self.recon_loss_weight * recon_loss, kl_loss) * 0.1
            align_loss = kl_weight * kl_loss
            loss += self.align_kl_loss_weight * align_loss
        else:
            kl_loss = posterior.kl().mean()
            with torch.no_grad():
                kl_weight = calculate_adaptive_weight(self.recon_loss_weight * recon_loss, kl_loss)
            loss = loss + kl_weight * kl_loss

        # --- Part feature consistency loss ---
        # SamProjector/PartHead params are frozen (requires_grad=False), but forward is NOT
        # under torch.no_grad() → gradients flow through to reconstructed_tokens → GeoAdapter.decode
        if self.lambda_part > 0 and self.enable_part_head_val:
            loss_part_feat = self._compute_part_feat_loss_chunked(
                reconstructed_aggregated_token_list,
                recon_frames,
                reconstructed_point_feat,
                gt_aggregated_token_list,
                gt_frames,
                gt_point_feat,
                ps_idx,
                gt_part_feat=gt_part_feat,
            )
            loss = loss + self.lambda_part * loss_part_feat
            self._memory_profile_mark("after_part_head_pred")
        else:
            loss_part_feat = torch.tensor(0.0, device=self.device)

        mean, mean_std, std = posterior.mean.mean(), posterior.mean.std(), posterior.std.mean()
        wan_mean, wan_mean_std, wan_std = wan_posterior.mean.mean(), wan_posterior.mean.std(), wan_posterior.std.mean()

        if not getattr(self.args, "memory_profile_only", False):
            self.log("train/loss", loss, prog_bar=True, sync_dist=True)
            self.log("train/image_token_loss", image_token_loss, prog_bar=False, sync_dist=True)
            self.log("train/camera_token_loss", camera_token_loss, prog_bar=False, sync_dist=True)
            self.log("train/camera_loss", camera_loss, prog_bar=False, sync_dist=True)
            self.log("train/depth_loss", depth_loss, prog_bar=False, sync_dist=True)
            self.log("train/point_loss", point_loss, prog_bar=False, sync_dist=True)
            self.log("train/part_feat_loss", loss_part_feat, prog_bar=False, sync_dist=True)
            self.log("train/recon_loss", self.recon_loss_weight * recon_loss, prog_bar=False, sync_dist=True)
            if self.align_kl_loss_weight > 0:
                self.log("train/align_loss", self.align_kl_loss_weight * align_loss, prog_bar=False, sync_dist=True)
            self.log("train/mean", mean, prog_bar=False, sync_dist=True)
            self.log("train/mean_std", mean_std, prog_bar=False, sync_dist=True)
            self.log("train/std", std, prog_bar=False, sync_dist=True)
            self.log("train/mean_wan", wan_mean, prog_bar=False, sync_dist=True)
            self.log("train/mean_std_wan", wan_mean_std, prog_bar=False, sync_dist=True)
            self.log("train/std_wan", wan_std, prog_bar=False, sync_dist=True)

        loss = check_and_fix_inf_nan(loss, loss_name="loss", hard_max=None)
        self._memory_profile_mark("before_backward")
        return loss

    def on_after_backward(self):
        total_norm = 0.0
        for p in self.model.parameters():
            if self.args.use_deepspeed:
                grad_data = deepspeed.utils.safe_get_full_grad(p)
            else:
                grad_data = p.grad
            if grad_data is not None:
                param_norm = grad_data.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        self.log("train/grad_norm", total_norm)

    def on_validation_epoch_start(self):
        if torch.distributed.is_initialized():
            if not self.trainer.is_global_zero:
                return
        try:
            os.makedirs(os.path.join(self.logger.save_dir, 'ckpt_diffusers', f'checkpoint-{self.global_step}'), exist_ok=True)
            checkpoint_dir = os.path.join(self.logger.save_dir, 'ckpt_diffusers')
            checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.startswith('checkpoint-')]
            checkpoint_files.sort(key=lambda x: int(x.split('-')[1]))
            if len(checkpoint_files) > 3:
                try:
                    for file in checkpoint_files[:-3]:
                        shutil.rmtree(os.path.join(checkpoint_dir, file))
                except Exception as e:
                    print(f"Error removing checkpoint: {e}")
            checkpoint_path = os.path.join(self.logger.save_dir, f'ckpt_diffusers/checkpoint-{self.global_step}')
            if getattr(self.args, "geo_adapter_lora", False):
                save_lora_weights(self.model, checkpoint_path, self.geo_adapter_lora_config)
            else:
                self.model.save_pretrained_safetensors(checkpoint_path)
        except Exception as e:
            print(f"Error saving checkpoint: {e}")

        if isinstance(self.logger, pl.pytorch.loggers.WandbLogger):
            self.logger.experiment.define_metric("media_step")
            self.logger.experiment.define_metric("media/*", step_metric="media_step")

    def validation_step(self, batch, batch_idx):
        try:
            batch_idx = batch_idx * torch.distributed.get_world_size() + self.trainer.global_rank
            if batch_idx >= len(self.trainer.fit_loop.epoch_loop.val_loop._data_source.instance.val_dataset):
                return torch.tensor(0.)
        except:
            batch_idx = batch_idx

        frames = batch.get("pixel_values", batch.get("frames"))
        if frames is None:
            return torch.tensor(0.)
        frames = frames.to(self.device)
        frames = check_and_fix_inf_nan(frames, loss_name="frames", hard_max=None)
        B, n_frames = frames.shape[:2]
        assert B == 1

        wan_frames = rearrange((frames * 2 - 1).clamp(-1, 1), 'b f c h w -> b c f h w')

        with torch.inference_mode():
            target_tokens_list, ps_idx = self.aggregator(frames)
            wan_posterior = self.wan_vae.encode(wan_frames).latent_dist
            wan_latents = wan_posterior.mode()

        h, w = int(math.sqrt(target_tokens_list[0].shape[-2] - ps_idx)), int(math.sqrt(target_tokens_list[0].shape[-2] - ps_idx))
        D = target_tokens_list[0].shape[-1]

        target_cam_tokens = target_tokens_list[-1][:, :, :1]
        target_cam_tokens_bc = target_cam_tokens.unsqueeze(2).repeat(1, 1, h, w, 1)

        target_tokens_list_5d = [
            rearrange(target_tokens_list[i][:, :, ps_idx:], 'b f (h w) c -> b f h w c', h=h, w=w)
            for i in self.intermediate_layer_idx
        ]
        target_tokens_list_5d.append(target_cam_tokens_bc)

        # Free the 24-layer aggregator token list (~7.7 GB) now that we extracted the 4 needed layers
        del target_tokens_list

        target_tokens = rearrange(torch.cat(target_tokens_list_5d, dim=-1), 'b f h w c -> b c f h w')
        target_cam_tokens_bc_rearr = rearrange(target_cam_tokens_bc, 'b f h w c -> b c f h w')

        posterior = self.model.encode(target_tokens).latent_dist
        z = posterior.sample()
        reconstructed_tokens = self.model.decode(z).sample

        reconstructed_image_tokens = reconstructed_tokens[:, :4 * D]
        reconstructed_cam_tokens = reconstructed_tokens[:, 4 * D:]

        image_token_loss = F.smooth_l1_loss(reconstructed_image_tokens, target_tokens[:, :4 * D], beta=0.15).mean()
        camera_token_loss = F.smooth_l1_loss(
            reconstructed_cam_tokens.mean(dim=(3, 4)), target_cam_tokens_bc_rearr.mean(dim=(3, 4)), beta=0.1).mean()

        reconstructed_aggregated_token_list, recon_frames = self._build_full_token_list(
            reconstructed_tokens, B, n_frames, h, w, D)
        reconstructed_pose_enc = self.camera_head(reconstructed_aggregated_token_list)
        reconstructed_depth_map, _ = self.depth_head(reconstructed_aggregated_token_list, recon_frames, ps_idx)
        reconstructed_point_map, _, reconstructed_point_feat = self.point_head(
            reconstructed_aggregated_token_list, recon_frames, ps_idx)

        with torch.no_grad():
            gt_aggregated_token_list, gt_frames = self._build_gt_token_list(
                target_tokens_list_5d, target_cam_tokens_bc_rearr, B, n_frames, h, w, D)
            gt_pose_enc = self.camera_head(gt_aggregated_token_list)
            gt_depth_map, _ = self.depth_head(gt_aggregated_token_list, gt_frames, ps_idx)
            gt_point_map, _, gt_point_feat = self.point_head(gt_aggregated_token_list, gt_frames, ps_idx)

        camera_loss = compute_camera_loss(reconstructed_pose_enc, gt_pose_enc, loss_type="l1")
        depth_loss = compute_depth_loss(reconstructed_depth_map, gt_depth_map, power=False)
        point_loss = compute_point_loss(reconstructed_point_map, gt_point_map, power=False)

        recon_loss = image_token_loss + camera_token_loss + 10 * camera_loss + 2 * depth_loss + point_loss

        image_similarity_loss = 1 - F.cosine_similarity(reconstructed_image_tokens, target_tokens[:, :4 * D], dim=1).mean()
        camera_similarity_loss = 1 - F.cosine_similarity(
            reconstructed_cam_tokens.mean(dim=(3, 4)), target_cam_tokens_bc_rearr.mean(dim=(3, 4)), dim=1).mean()
        similarity_loss = image_similarity_loss + camera_similarity_loss

        loss = self.recon_loss_weight * recon_loss + self.similarity_loss_weight * similarity_loss

        if self.align_kl_loss_weight > 0:
            kl_loss = posterior.kl(wan_posterior).mean()
            with torch.no_grad():
                kl_weight = calculate_adaptive_weight(self.recon_loss_weight * recon_loss, kl_loss) * 0.1
            align_loss = kl_weight * kl_loss
            loss += self.align_kl_loss_weight * align_loss
        else:
            kl_loss = posterior.kl().mean()
            with torch.no_grad():
                kl_weight = calculate_adaptive_weight(self.recon_loss_weight * recon_loss, kl_loss)
            loss = loss + kl_weight * kl_loss

        # Part feat loss
        if self.lambda_part > 0 and self.enable_part_head_val:
            loss_part_feat = self._compute_part_feat_loss_chunked(
                reconstructed_aggregated_token_list,
                recon_frames,
                reconstructed_point_feat,
                gt_aggregated_token_list,
                gt_frames,
                gt_point_feat,
                ps_idx,
            )
            loss = loss + self.lambda_part * loss_part_feat
        else:
            loss_part_feat = torch.tensor(0.0, device=self.device)

        mean, mean_std, std = posterior.mean.mean(), posterior.mean.std(), posterior.std.mean()
        wan_mean, wan_mean_std, wan_std = wan_posterior.mean.mean(), wan_posterior.mean.std(), wan_posterior.std.mean()

        loss = check_and_fix_inf_nan(loss, loss_name="loss", hard_max=None)

        self.val_step_logs = {
            'val/loss': loss.item(),
            'val/image_token_loss': image_token_loss.item(),
            'val/camera_token_loss': camera_token_loss.item(),
            'val/camera_loss': camera_loss.item(),
            'val/depth_loss': depth_loss.item(),
            'val/point_loss': point_loss.item(),
            'val/part_feat_loss': loss_part_feat.item(),
            'val/recon_loss': self.recon_loss_weight * recon_loss.item(),
            'val/image_similarity_loss': image_similarity_loss.item(),
            'val/camera_similarity_loss': camera_similarity_loss.item(),
            'val/similarity_loss': self.similarity_loss_weight * similarity_loss.item(),
            'val/mean_wan': wan_mean.item(),
            'val/mean_std_wan': wan_mean_std.item(),
            'val/std_wan': wan_std.item(),
            'val/mean': mean.item(),
            'val/mean_std': mean_std.item(),
            'val/std': std.item(),
        }
        if self.align_kl_loss_weight > 0:
            self.val_step_logs['val/align_kl_loss'] = self.align_kl_loss_weight * align_loss.item()

        # Visualizations
        reconstructed_image_tokens_vis = rearrange(reconstructed_image_tokens, 'b c f h w -> b f h w c')
        self.visualize_features(batch_idx, frames.float(), reconstructed_image_tokens_vis, prefix='recon')
        self.visualize_features(batch_idx, frames.float(), rearrange(target_tokens[:, :4 * D], 'b c f h w -> b f h w c'), prefix='gt')
        self.visualize_features(batch_idx, frames.float(), rearrange(z, 'b c f h w -> b f h w c'), prefix='ada')
        self.visualize_features(batch_idx, frames.float(), rearrange(wan_latents, 'b c f h w -> b f h w c'), prefix='wan')

        reconstructed_point_map, reconstructed_point_map_by_unprojection = self.get_geometry(
            frames.float(), reconstructed_aggregated_token_list, recon_frames, batch_idx, prefix='recon')
        gt_point_map, gt_point_map_by_unprojection = self.get_geometry(
            frames.float(), gt_aggregated_token_list, gt_frames, batch_idx, prefix='gt')

        if compute_chamfer_metrics is not None:
            point_map_accuracy, point_map_completeness, point_map_chamfer_distance, point_map_relative_percent, _ = \
                compute_chamfer_metrics(reconstructed_point_map, gt_point_map)
            point_map_by_unprojection_accuracy, point_map_by_unprojection_completeness, point_map_by_unprojection_chamfer_distance, point_map_by_unprojection_relative_percent, _ = \
                compute_chamfer_metrics(reconstructed_point_map_by_unprojection, gt_point_map_by_unprojection)

            self.val_step_logs['val/point_map_accuracy'] = point_map_accuracy.item()
            self.val_step_logs['val/point_map_completeness'] = point_map_completeness.item()
            self.val_step_logs['val/point_map_chamfer_distance'] = point_map_chamfer_distance.item()
            self.val_step_logs['val/point_map_relative_percent'] = point_map_relative_percent.item()
            self.val_step_logs['val/point_map_by_unprojection_accuracy'] = point_map_by_unprojection_accuracy.item()
            self.val_step_logs['val/point_map_by_unprojection_completeness'] = point_map_by_unprojection_completeness.item()
            self.val_step_logs['val/point_map_by_unprojection_chamfer_distance'] = point_map_by_unprojection_chamfer_distance.item()
            self.val_step_logs['val/point_map_by_unprojection_relative_percent'] = point_map_by_unprojection_relative_percent.item()

        return loss

    def on_validation_epoch_end(self):
        if torch.distributed.is_initialized():
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, self.val_step_logs)
            torch.distributed.barrier()
            if not self.trainer.is_global_zero:
                self.val_step_logs = {}
                return
            self.val_step_logs = {k: [sublist[k] for sublist in gathered] for k in self.val_step_logs}

        for key in self.val_step_logs:
            val = self.val_step_logs[key]
            if isinstance(val, list):
                self.val_step_logs[key] = sum(val) / len(val)
            self.logger.log_metrics({key: self.val_step_logs[key]}, step=self.global_step)
        self.last_validation_metrics = dict(self.val_step_logs)
        self.val_step_logs = {}

    def visualize_features(self, batch_idx, frames, features, prefix='recon'):
        B, num_feat_frames, h, w, C = features.shape
        assert B == 1

        pca = PCA(n_components=3)
        for i in range(features.shape[1]):
            if prefix == 'recon' or prefix == 'gt':
                feature = features[:, i].float()
                feature_chunks = torch.chunk(feature, 4, dim=-1)
                feature_pca_list = []
                for j in range(4):
                    feature_chunk = feature_chunks[j]
                    feature_pca = pca.fit_transform(feature_chunk.reshape(-1, feature_chunk.shape[-1]).cpu().numpy())
                    min_val = feature_pca.min(axis=(0, 1), keepdims=True)
                    max_val = feature_pca.max(axis=(0, 1), keepdims=True)
                    feature_pca = (feature_pca - min_val) / (max_val - min_val + 1e-8)
                    feature_pca = feature_pca.reshape(h, w, 3)
                    feature_pca_list.append(feature_pca)

                feature_pca = np.concatenate([
                    np.concatenate(
                        [cv2.resize(feature_pca_list[0], (frames.shape[4], frames.shape[3]), interpolation=cv2.INTER_NEAREST),
                         cv2.resize(feature_pca_list[1], (frames.shape[4], frames.shape[3]), interpolation=cv2.INTER_NEAREST)], axis=1),
                    np.concatenate(
                        [cv2.resize(feature_pca_list[2], (frames.shape[4], frames.shape[3]), interpolation=cv2.INTER_NEAREST),
                         cv2.resize(feature_pca_list[3], (frames.shape[4], frames.shape[3]), interpolation=cv2.INTER_NEAREST)], axis=1)
                ], axis=0)

                save_path = os.path.join(
                    self.logger.save_dir, f'validations/step_{self.global_step}/feature_pca/{prefix}',
                    f"rank_{self.trainer.global_rank}", f"batch_{batch_idx}", f"{prefix}_feature_{i}.png")
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                imageio.imwrite(save_path, (feature_pca * 255).astype(np.uint8))

                input_frame = rearrange(frames[0, i], 'c h w -> h w c')
                save_path = os.path.join(
                    self.logger.save_dir, f'validations/step_{self.global_step}/feature_pca/{prefix}',
                    f"rank_{self.trainer.global_rank}", f"batch_{batch_idx}", f"{prefix}_input_{i}.png")
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                imageio.imwrite(save_path, (input_frame.cpu().numpy() * 255).astype(np.uint8))

            elif prefix == 'ada' or prefix == 'wan':
                feature = features[:, i].float()
                feature_pca = pca.fit_transform(feature.reshape(-1, feature.shape[-1]).cpu().numpy())
                min_val = feature_pca.min(axis=(0, 1), keepdims=True)
                max_val = feature_pca.max(axis=(0, 1), keepdims=True)
                feature_pca = (feature_pca - min_val) / (max_val - min_val + 1e-8)
                feature_pca = feature_pca.reshape(h, w, 3)

                save_path = os.path.join(
                    self.logger.save_dir, f'validations/step_{self.global_step}/feature_pca/{prefix}',
                    f"rank_{self.trainer.global_rank}", f"batch_{batch_idx}", f"{prefix}_feature_{i}.png")
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                feature_pca = cv2.resize(feature_pca, (frames.shape[4], frames.shape[3]), interpolation=cv2.INTER_NEAREST)
                imageio.imwrite(save_path, (feature_pca * 255).astype(np.uint8))

        if prefix == 'ada' or prefix == 'wan':
            for i in range(frames.shape[1]):
                input_frame = rearrange(frames[0, i], 'c h w -> h w c')
                save_path = os.path.join(
                    self.logger.save_dir, f'validations/step_{self.global_step}/feature_pca/{prefix}',
                    f"rank_{self.trainer.global_rank}", f"batch_{batch_idx}", f"{prefix}_input_{i}.png")
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                imageio.imwrite(save_path, (input_frame.cpu().numpy() * 255).astype(np.uint8))

    def get_geometry(self, frames, aggregated_token_list, fake_frames, batch_idx, prefix='recon'):
        with torch.no_grad():
            pose_enc = self.camera_head(aggregated_token_list)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, fake_frames.shape[-2:])

            depth_map, _ = self.depth_head(aggregated_token_list, fake_frames, 5)
            point_map, _conf, _feat = self.point_head(aggregated_token_list, fake_frames, 5)
            point_map_by_unprojection = torch.from_numpy(
                unproject_depth_map_to_point_map(depth_map.squeeze(0), extrinsic.squeeze(0), intrinsic.squeeze(0))
            ).to(point_map.device)

        if not getattr(self.args, 'skip_validation_videos', False):
            save_path = os.path.join(
                self.logger.save_dir, f'validations/step_{self.global_step}/rgb_depth_map/{prefix}',
                f"rank_{self.trainer.global_rank}_{prefix}_rgb_depth_map_{batch_idx}.mp4")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            colored_depth_map = colorize_depth_map(depth_map.squeeze())[None, ...]
            combined = torch.cat([frames.permute(0, 1, 3, 4, 2).float(), colored_depth_map], dim=-2).cpu()
            save_videos_grid(rearrange(combined, "b f h w c -> b c f h w"), save_path, rescale=False)

            if isinstance(self.logger, pl.pytorch.loggers.WandbLogger):
                self.logger.experiment.log(
                    {f"media/rank_{self.trainer.global_rank}_{prefix}_rgb_depth_map_{batch_idx}": wandb.Video(save_path),
                     "media_step": self.global_step},
                )

        if getattr(self.args, 'skip_point_cloud_val', False):
            return point_map, point_map_by_unprojection

        # Save point map
        save_path = os.path.join(
            self.logger.save_dir, f'validations/step_{self.global_step}/point_map/{prefix}',
            f"rank_{self.trainer.global_rank}_{prefix}_point_map_{batch_idx}.ply")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        point_map_flat = point_map.view(-1, 3).contiguous().float()
        color = torch.clip(rearrange(frames, 'b f c h w -> (b f h w) c').float(), 0.0, 1.0)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_map_flat.cpu().numpy())
        pcd.colors = o3d.utility.Vector3dVector(color.cpu().numpy())
        pcd_downsampled = pcd.voxel_down_sample_and_trace(voxel_size=0.004, min_bound=pcd.get_min_bound(), max_bound=pcd.get_max_bound())[0]
        o3d.io.write_point_cloud(save_path, pcd_downsampled)

        save_path = os.path.join(
            self.logger.save_dir, f'validations/step_{self.global_step}/point_map_by_unprojection/{prefix}',
            f"rank_{self.trainer.global_rank}_{prefix}_point_map_unprojection_{batch_idx}.ply")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        point_map_by_unprojection_flat = point_map_by_unprojection.view(-1, 3).contiguous().float()
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_map_by_unprojection_flat.cpu().numpy())
        pcd.colors = o3d.utility.Vector3dVector(color.cpu().numpy())
        pcd_downsampled = pcd.voxel_down_sample_and_trace(voxel_size=0.004, min_bound=pcd.get_min_bound(), max_bound=pcd.get_max_bound())[0]
        o3d.io.write_point_cloud(save_path, pcd_downsampled)

        return point_map, point_map_by_unprojection


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _count_validation_artifacts(output_dir):
    validations_dir = Path(output_dir) / "validations"
    if not validations_dir.exists():
        return 0, []
    files = sorted(p for p in validations_dir.rglob("*") if p.is_file())
    return len(files), [str(p) for p in files]


def _write_validation_metrics(args, model, validate_result, exit_code=0, crash_note=None):
    artifact_count, artifact_inventory = _count_validation_artifacts(args.output_dir)
    validation_losses = getattr(model, "last_validation_metrics", {})
    status = "PASSED" if exit_code == 0 and artifact_count > 0 and validation_losses else "FAILED"

    # Compute part_feat_cos_sim from validation losses if available
    part_feat_cos_sim = None
    part_feat_cos_sim_reason = "PartHead validation disabled (--enable_part_head_val not set)."
    if "val/part_feat_loss" in validation_losses:
        part_feat_loss = validation_losses["val/part_feat_loss"]
        part_feat_cos_sim = 1.0 - part_feat_loss
        part_feat_cos_sim_reason = "computed as 1 - val/part_feat_loss"

    metrics = {
        "command": " ".join(os.sys.argv),
        "exit_code": exit_code,
        "checkpoint_path": args.checkpoint_path,
        "checkpoint_loaded": args.checkpoint_path is not None,
        "validation_status": status,
        "validation_artifact_count": artifact_count,
        "validation_artifact_inventory": artifact_inventory,
        "validation_losses": validation_losses,
        "part_feat_cos_sim": part_feat_cos_sim,
        "part_feat_cos_sim_reason": part_feat_cos_sim_reason,
        "crash_note": crash_note,
    }
    if args.validation_metrics_path is not None:
        metrics_path = Path(args.validation_metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics



def _run_memory_profile(args, model):
    if not torch.cuda.is_available():
        raise RuntimeError("--memory_profile_only requires CUDA.")

    device = torch.device("cuda")
    model.to(device)
    model.train()

    dataloader = model.train_dataloader()
    batch = next(iter(dataloader))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model.training_step(batch, 0)
        model._memory_profile_mark("after_forward_autocast")
        loss.backward()
        model._memory_profile_mark("after_backward")
        print(f"[MEM] loss={loss.detach().float().item():.6f}", flush=True)
    except torch.cuda.OutOfMemoryError as exc:
        model._memory_profile_mark("oom")
        print(f"[MEM] OOM: {exc}", flush=True)
        raise
    finally:
        if getattr(args, "memory_profile_path", None):
            profile_path = Path(args.memory_profile_path)
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            profile_path.write_text(json.dumps({
                "command": " ".join(os.sys.argv),
                "video_sample_n_frames": args.video_sample_n_frames,
                "video_sample_size": args.video_sample_size,
                "lambda_part": args.lambda_part,
                "enable_part_head_val": args.enable_part_head_val,
                "frames_chunk_size": args.frames_chunk_size,
                "records": model.memory_profile_records,
            }, indent=2) + "\n", encoding="utf-8")


def train(args):
    set_seed(args.seed)

    args.output_dir = Path(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[Output Dir] {args.output_dir}")

    model = IGGTGeometryAdapterTrainer(
        args=args,
        learning_rate=args.learning_rate,
        recon_loss_weight=args.recon_loss_weight,
        similarity_loss_weight=args.similarity_loss_weight,
        align_kl_loss_weight=args.align_kl_loss_weight,
        lambda_part=args.lambda_part,
        diffusers_checkpoint_path=args.checkpoint_path,
    )

    if args.memory_profile_only:
        return _run_memory_profile(args, model)

    if args.report_to == "tensorboard":
        logger = pl.pytorch.loggers.TensorBoardLogger(save_dir=args.output_dir)
    elif args.report_to == "wandb":
        logger = pl.pytorch.loggers.WandbLogger(
            save_dir=args.output_dir,
            name=args.output_dir.name,
            project="gen3r_geo_adapter_iggt",
        )

    if args.distributed:
        strategy = DDPStrategy(
            find_unused_parameters=True,
            static_graph=True,
            gradient_as_bucket_view=True,
            bucket_cap_mb=100,
            broadcast_buffers=True,
        )
    elif args.use_deepspeed:
        strategy = DeepSpeedStrategy(
            stage=2,
            pin_memory=True,
        )
    else:
        strategy = "auto"

    trainer = pl.Trainer(
        max_epochs=args.num_train_epochs,
        max_steps=args.max_train_steps if getattr(args, 'max_train_steps', None) is not None else -1,
        num_sanity_val_steps=0 if (args.validate_only or args.disable_train_validation) else 1,
        limit_val_batches=0 if args.disable_train_validation else args.limit_val_batches,
        accelerator="gpu",
        devices="auto",
        num_nodes=1,
        precision="bf16-mixed",
        strategy=strategy,
        default_root_dir=args.output_dir,
        accumulate_grad_batches=args.accumulate_grad_batches,
        callbacks=[
            pl.pytorch.callbacks.LearningRateMonitor(logging_interval='step'),
        ],
        logger=logger,
        log_every_n_steps=1,
        val_check_interval=0.2,
        # num_sanity_val_steps set above
        sync_batchnorm=True,
        gradient_clip_val=0.5,
    )

    torch.serialization.add_safe_globals([argparse.Namespace, __import__('pathlib').PosixPath, __import__('pathlib').WindowsPath, __import__('pathlib').PurePosixPath, __import__('pathlib').PureWindowsPath])
    if args.validate_only:
        try:
            validate_result = trainer.validate(model)
        except Exception as exc:
            _write_validation_metrics(args, model, [], exit_code=1, crash_note=repr(exc))
            raise
        metrics = _write_validation_metrics(args, model, validate_result)
        if metrics["validation_status"] != "PASSED":
            raise RuntimeError(f"Validation did not produce complete evidence: {metrics}")
        return validate_result
    trainer.fit(model, ckpt_path=args.resume_from)


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 1: GeoAdapter pretraining with IGGT.")
    parser.add_argument("--dataset_path", type=str, default=None, help="Single dataset path (legacy).")
    parser.add_argument("--train_data_dir", type=str, default=None,
                        help="Multi-dataset root directory (overrides --dataset_path for training).")
    parser.add_argument("--dataset_roots", type=str, default=None,
                        help="Comma-separated NAME=PATH pairs, e.g. 'DL3DV=/path/to/dl3dv,RE10K=/path/to/re10k'.")
    parser.add_argument("--disable_train_validation", action="store_true", default=False,
                        help="Skip periodic validation during training (saves time/VRAM).")
    parser.add_argument("--output_dir", type=str, default="./", help="Path to save the model.")
    parser.add_argument("--resume_from", type=str, default=None, help="Path to the state file to resume from.")
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path to pretrained GeoAdapter checkpoint.")
    parser.add_argument("--validate_only", action="store_true", help="Run validation and exit without entering trainer.fit().")
    parser.add_argument("--validation_metrics_path", type=str, default=None, help="Optional JSON path for validation evidence.")
    parser.add_argument("--dataloader_num_workers", type=int, default=8, help="Number of data loading subprocesses.")
    parser.add_argument("--learning_rate", type=float, default=5e-5, help="Learning rate.")
    parser.add_argument("--accumulate_grad_batches", type=int, default=1, help="Gradient accumulation batches.")
    parser.add_argument("--num_train_epochs", type=int, default=25, help="Number of epochs.")
    parser.add_argument("--max_train_steps", type=int, default=None, help="Max training steps (overrides num_train_epochs if set).")
    parser.add_argument("--limit_val_batches", type=int, default=5, help="Number of validation batches to run.")
    parser.add_argument("--recon_loss_weight", type=float, default=0.5, help="Reconstruction loss weight.")
    parser.add_argument("--similarity_loss_weight", type=float, default=0.1, help="Cosine similarity loss weight.")
    parser.add_argument("--align_kl_loss_weight", type=float, default=2., help="Align KL loss weight.")
    parser.add_argument("--lambda_part", type=float, default=0.05, help="Part feature consistency loss weight.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--distributed", action="store_true", help="Enable distributed training.")
    parser.add_argument("--use_deepspeed", action="store_true", help="Enable deepspeed training.")
    parser.add_argument("--train_batch_size", type=int, default=1, help="Batch size per GPU.")
    parser.add_argument("--video_sample_n_frames", type=int, default=8, help="Number of frames to sample.")
    parser.add_argument("--video_sample_stride", type=int, default=1, help="Stride of frames.")
    parser.add_argument("--video_sample_size", type=int, default=518, help="Video sample size.")
    parser.add_argument("--iggt_path", type=str, default=None, help="Path to the IGGT checkpoint.")
    parser.add_argument("--wan_vae_path", type=str, default=None, help="Path to the wan_vae checkpoint.")
    parser.add_argument("--report_to", type=str, default="tensorboard", choices=["tensorboard", "wandb"], help="Logging backend.")
    parser.add_argument("--frames_chunk_size", type=int, default=8, help="Chunk size for PartHead frame processing (lower = less VRAM).")
    parser.add_argument("--part_loss_chunks_per_step", type=int, default=0,
                        help="Training only: randomly supervise this many PartHead frame chunks per micro-step; 0 means all chunks.")
    parser.add_argument("--enable_part_head_val", action="store_true", default=False,
                        help="Enable PartHead computation during validation (needs extra VRAM).")
    parser.add_argument("--skip_point_cloud_val", action="store_true", default=False,
                        help="Skip Open3D PLY point-cloud writes during validation.")
    parser.add_argument("--skip_validation_videos", action="store_true", default=False,
                        help="Skip validation MP4 writes and wandb video uploads; keep scalar metrics and PNG artifacts.")
    parser.add_argument("--memory_profile_only", action="store_true", default=False,
                        help="Run one training batch with CUDA memory checkpoints and exit.")
    parser.add_argument("--memory_profile_path", type=str, default=None,
                        help="Optional JSON path for --memory_profile_only records.")
    parser.add_argument("--stage1_cache_dir", type=str, default=None,
                        help="Optional lazy on-disk cache directory for frozen Stage1 targets.")
    parser.add_argument("--stage1_cache_items", type=str, default="",
                        help="Comma-separated cache items: iggt,wan,gt_geometry,gt_part.")
    parser.add_argument("--geo_adapter_lora", action="store_true", default=False,
                        help="Freeze GeometryAdapter base weights and train Conv-LoRA adapters only.")
    parser.add_argument("--geo_adapter_lora_path", type=str, default=None,
                        help="Optional geo_adapter_lora.safetensors file or checkpoint directory to resume LoRA weights.")
    parser.add_argument("--geo_adapter_lora_rank", type=int, default=8,
                        help="Rank for GeometryAdapter Conv-LoRA layers.")
    parser.add_argument("--geo_adapter_lora_alpha", type=float, default=16.0,
                        help="Alpha scaling for GeometryAdapter Conv-LoRA layers.")
    parser.add_argument("--geo_adapter_lora_dropout", type=float, default=0.0,
                        help="Dropout for GeometryAdapter Conv-LoRA branch.")
    parser.add_argument("--geo_adapter_lora_targets", type=str, default="attention",
                        help="Comma-separated LoRA targets: attention,bottleneck,io,residual,all_conv3d.")
    args = parser.parse_args()

    # Validate: at least one dataset source must be provided
    if args.dataset_path is None and args.train_data_dir is None and args.dataset_roots is None:
        parser.error("One of --dataset_path, --train_data_dir, or --dataset_roots must be provided.")
    return args


if __name__ == '__main__':
    args = parse_args()
    train(args)
