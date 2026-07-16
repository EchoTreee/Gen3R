# IGGT: VGGT extended with SamProjector + PartHead for per-pixel instance segmentation.
#
# Ported from IGGT_official/iggt/models/vggt.py
# Uses: baseline Aggregator/CameraHead + ported IGGT DPTHead/SamProjector/PartHead
# Skip: TrackHead (not needed for Gen3R)

from typing import List, Optional

import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin

# Baseline components (identical to IGGT_official)
from gen3r.models.vggt.models.aggregator import Aggregator
from gen3r.models.vggt.heads.camera_head import CameraHead

# Ported IGGT-specific components
from gen3r.models.iggt.dpt_head import DPTHead
from gen3r.models.iggt.adaptor import SamProjector
from gen3r.models.iggt.part_head import PartHead


class IGGT(nn.Module, PyTorchModelHubMixin):
    """IGGT model: VGGT + SamProjector + PartHead.

    Args:
        img_size: Input image size. Default 518.
        patch_size: Patch size for DINOv2 ViT. Default 14.
        embed_dim: Embedding dimension. Default 1024 (DINOv2 ViT-L).
    """

    def __init__(self, img_size=518, patch_size=14, embed_dim=1024):
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        # Core backbone (same as VGGT)
        self.aggregator = Aggregator(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        self.camera_head = CameraHead(dim_in=2 * embed_dim)

        # DPT heads (ported version with use_point_feat support)
        self.point_head = DPTHead(
            dim_in=2 * embed_dim, output_dim=4,
            activation="inv_log", conf_activation="expp1",
            use_point_feat=True,
        )
        self.depth_head = DPTHead(
            dim_in=2 * embed_dim, output_dim=2,
            activation="exp", conf_activation="expp1",
            use_point_feat=False,
        )

        # IGGT-specific: SamProjector + PartHead
        self.part_adaptor = SamProjector(
            dim_in=2 * embed_dim,
            out_channels=[256, 256, 256, 256],
            pos_embed=False,
        )
        self.part_head = PartHead(
            dim_in=2 * embed_dim,
            output_dim=8,
            activation="norm",
        )

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(
        self,
        images: torch.Tensor,
        query_points: Optional[torch.Tensor] = None,
    ) -> dict:
        """Forward pass.

        Args:
            images: [S,3,H,W] or [B,S,3,H,W], range [0,1].
            query_points: Not used (kept for API compatibility).

        Returns:
            dict with keys:
                - pose_enc: camera pose encoding list
                - depth, depth_conf: depth predictions
                - world_points, world_points_conf: 3D point predictions
                - part_feat: per-pixel instance features [B,S,8,H,W] (tuple of preds, conf)
                - images: original images
        """
        if len(images.shape) == 4:
            images = images.unsqueeze(0)
        if query_points is not None and len(query_points.shape) == 2:
            query_points = query_points.unsqueeze(0)

        aggregated_tokens_list, patch_start_idx = self.aggregator(images)
        predictions = {}

        with torch.amp.autocast("cuda", enabled=False):
            if self.camera_head is not None:
                pose_enc_list = self.camera_head(aggregated_tokens_list)
                predictions["pose_enc"] = pose_enc_list

            if self.depth_head is not None:
                depth, depth_conf = self.depth_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx,
                )
                predictions["depth"] = depth
                predictions["depth_conf"] = depth_conf

            if self.point_head is not None:
                pts3d, pts3d_conf, point_feat = self.point_head(
                    aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx,
                )
                predictions["world_points"] = pts3d
                predictions["world_points_conf"] = pts3d_conf

            # SamProjector + PartHead for per-pixel instance features
            output, pos = self.part_adaptor(
                aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx,
            )
            part_feat, _ = self.part_head(
                list(output.values()), point_feature=point_feat,
                images=images, patch_start_idx=patch_start_idx,
                frames_chunk_size=images.shape[1],
            )
            predictions["part_feat"] = part_feat

        predictions["images"] = images
        return predictions

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        """Load IGGT from a checkpoint, handling module. prefix and missing TrackHead keys."""
        import os

        if os.path.isfile(pretrained_model_name_or_path):
            checkpoint = torch.load(pretrained_model_name_or_path, map_location="cpu")
            # Strip 'module.' prefix if present (DistributedDataParallel wrapper)
            if any(k.startswith("module.") for k in checkpoint.keys()):
                checkpoint = {k.replace("module.", ""): v for k, v in checkpoint.items()}

            model = cls(**kwargs)
            model_state = model.state_dict()

            # Load matching keys, skip TrackHead and other missing keys
            loaded_keys = []
            skipped_keys = []
            for k, v in checkpoint.items():
                if k in model_state and model_state[k].shape == v.shape:
                    model_state[k].copy_(v)
                    loaded_keys.append(k)
                else:
                    skipped_keys.append(k)

            if skipped_keys:
                track_keys = [k for k in skipped_keys if "track" in k.lower()]
                other_keys = [k for k in skipped_keys if "track" not in k.lower()]
                if track_keys:
                    print(f"IGGT: skipped {len(track_keys)} TrackHead keys (not used in Gen3R)")
                if other_keys:
                    print(f"IGGT: skipped {len(other_keys)} unexpected keys: {other_keys[:5]}...")

            print(f"IGGT: loaded {len(loaded_keys)}/{len(loaded_keys) + len(skipped_keys)} keys")
            return model
        else:
            return super().from_pretrained(pretrained_model_name_or_path, **kwargs)
