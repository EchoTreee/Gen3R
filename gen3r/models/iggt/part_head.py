# Ported from IGGT_official/iggt/heads/part_head.py
# Changes: removed nn.quantized.FloatFunctional(), local imports

from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn

from .block import MemEffCrossAttention
from .dpt_head import (
    DPTHead,
    FeatureFusionBlock,
    ResidualConvUnit,
    _make_fusion_block,
    _make_scratch,
    custom_interpolate,
)
from .window_sa import SwinCA, SwinSA


class PartHead(DPTHead):
    """PartHead outputs per-pixel instance segmentation features (8-dim).

    Extends DPTHead with:
    - Cross-attention (MemEffCrossAttention) at refinenet3/4 with point_feat
    - Window cross-attention (SwinCA) at refinenet2 with point_feat
    - Window self-attention (SwinSA) after scratch_forward
    """

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        output_dim: int = 8,
        activation: str = "norm",
        features: int = 256,
        out_channels: List[int] = None,
        intermediate_layer_idx: List[int] = None,
        pos_embed: bool = True,
        feature_only: bool = False,
        down_ratio: int = 1,
        for_tracker: bool = False,
    ) -> None:
        if out_channels is None:
            out_channels = [256, 256, 256, 256]

        super().__init__(dim_in=dim_in)
        self.for_tracker = for_tracker
        self.patch_size = patch_size
        self.activation = activation
        self.pos_embed = pos_embed
        self.feature_only = feature_only
        self.down_ratio = down_ratio
        self.intermediate_layer_idx = intermediate_layer_idx or [4, 11, 17, 23]

        head_features_1 = features
        head_features_2 = 32

        self.scratch = _make_scratch(out_channels, features, expand=False)
        self.scratch.stem_transpose = None

        self.scratch.refinenet1 = _make_fusion_block(features)
        self.scratch.refinenet2 = _make_fusion_block(features)
        self.scratch.refinenet3 = _make_fusion_block(features)
        self.scratch.refinenet4 = _make_fusion_block(features, has_residual=False)

        self.scratch.output_conv1 = nn.Conv2d(
            head_features_1, head_features_1 // 2, kernel_size=3, stride=1, padding=1
        )
        conv2_in_channels = head_features_1 // 2

        self.scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(conv2_in_channels, head_features_2, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_features_2, output_dim, kernel_size=1, stride=1, padding=0),
        )

        self.cross_attention_2 = MemEffCrossAttention(
            dim=head_features_1, num_heads=8, qkv_bias=True,
            attn_drop=0.0, proj_drop=0.0, qk_norm=False,
        )
        self.cross_attention_1 = MemEffCrossAttention(
            dim=head_features_1, num_heads=8, qkv_bias=True,
            attn_drop=0.0, proj_drop=0.0, qk_norm=False,
        )

        self.window_self_atten = SwinSA(
            img_size=512, out_chans=conv2_in_channels, embed_dim=conv2_in_channels,
            num_heads=4, window_size=8,
        )
        self.window_cross_attention = SwinCA(
            img_size=128, out_chans=head_features_1, embed_dim=head_features_1,
            num_heads=4, window_size=8,
        )

    def forward(
        self,
        aggregated_tokens_list: List[torch.Tensor],
        images: torch.Tensor,
        patch_start_idx: int,
        frames_chunk_size: int = None,
        point_feature: List[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, S, _, H, W = images.shape

        if frames_chunk_size is None or frames_chunk_size >= S:
            return self._forward_impl(aggregated_tokens_list, images, patch_start_idx, point_feat=point_feature)

        assert frames_chunk_size > 0
        all_preds = []
        all_conf = []

        for frames_start_idx in range(0, S, frames_chunk_size):
            frames_end_idx = min(frames_start_idx + frames_chunk_size, S)
            chunk_preds, chunk_conf = self._forward_impl(
                aggregated_tokens_list, images, patch_start_idx, frames_start_idx, frames_end_idx,
                point_feat=point_feature,
            )
            all_preds.append(chunk_preds)
            all_conf.append(chunk_conf)

        return torch.cat(all_preds, dim=1), torch.cat(all_conf, dim=1)

    def scratch_forward(
        self, features: List[torch.Tensor], point_feat: List[torch.Tensor] = None
    ) -> torch.Tensor:
        layer_1, layer_2, layer_3, layer_4 = features

        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        del layer_4_rn, layer_4

        if point_feat is not None:
            out4 = out.flatten(2).permute(0, 2, 1)
            point_feat_4 = point_feat[2].flatten(2).permute(0, 2, 1)
            out4 = self.cross_attention_2(out4, point_feat_4, point_feat_4)
            out4 = out4.permute(0, 2, 1)
            out4 = out4.view_as(out)

        out = self.scratch.refinenet3(out4, layer_3_rn, size=layer_2_rn.shape[2:])
        del layer_3_rn, layer_3

        if point_feat is not None:
            out3 = out.flatten(2).permute(0, 2, 1)
            point_feat_3 = point_feat[1].flatten(2).permute(0, 2, 1)
            out3 = self.cross_attention_1(out3, point_feat_3, point_feat_3)
            out3 = out3.permute(0, 2, 1)
            out3 = out3.view_as(out)

        out = self.scratch.refinenet2(out3, layer_2_rn, size=layer_1_rn.shape[2:])
        del layer_2_rn, layer_2

        if point_feat is not None:
            out2 = out.permute(0, 2, 3, 1)
            point_feat_2 = point_feat[0].permute(0, 2, 3, 1)
            out2 = self.window_cross_attention(out2, point_feat_2, point_feat_2)
            out2 = out2.permute(0, 3, 1, 2)

        out = self.scratch.refinenet1(out2, layer_1_rn)
        del layer_1_rn, layer_1
        del point_feat, out2, out3, out4

        out = self.scratch.output_conv1(out)
        return out

    @staticmethod
    def _slice_frame_features(
        features: List[torch.Tensor],
        batch_size: int,
        full_num_frames: int,
        frames_start_idx: int,
        frames_end_idx: int,
        name: str,
    ) -> List[torch.Tensor]:
        chunk_num_frames = frames_end_idx - frames_start_idx
        sliced = []
        for feat in features:
            full_rows = batch_size * full_num_frames
            chunk_rows = batch_size * chunk_num_frames
            if feat.shape[0] == chunk_rows:
                sliced.append(feat)
                continue
            if feat.shape[0] != full_rows:
                raise ValueError(
                    f"{name} has incompatible leading dimension {feat.shape[0]} "
                    f"for batch={batch_size}, frames={full_num_frames}, "
                    f"chunk={frames_start_idx}:{frames_end_idx}"
                )
            sliced.append(
                feat.view(batch_size, full_num_frames, *feat.shape[1:])
                [:, frames_start_idx:frames_end_idx]
                .reshape(-1, *feat.shape[1:])
                .contiguous()
            )
        return sliced

    def _forward_impl(
        self,
        input: List[torch.Tensor],
        images: torch.Tensor,
        patch_start_idx: int,
        frames_start_idx: int = None,
        frames_end_idx: int = None,
        point_feat: List[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, _, H, W = images.shape
        S_out = S
        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        # Slice input feature maps to match frame chunk (memory optimization).
        # input tensors have shape [B*S_full, C, H_f, W_f]. Without slicing,
        # scratch_forward + window_self_atten process ALL frames at once and OOMs
        # at 25+ frames. Chunking reduces peak VRAM roughly by S/S_chunk.
        if frames_start_idx is not None and frames_end_idx is not None:
            if frames_start_idx < 0 or frames_end_idx > S or frames_start_idx >= frames_end_idx:
                raise ValueError(f"Invalid frame chunk {frames_start_idx}:{frames_end_idx} for {S} frames")
            S_out = frames_end_idx - frames_start_idx
            input = self._slice_frame_features(input, B, S, frames_start_idx, frames_end_idx, "PartHead input")
            if point_feat is not None:
                point_feat = self._slice_frame_features(
                    point_feat, B, S, frames_start_idx, frames_end_idx, "PartHead point_feat"
                )

        out = input

        out = self.scratch_forward(out, point_feat)

        out = out.permute(0, 2, 3, 1).contiguous()
        out = self.window_self_atten(out)
        out = out.permute(0, 3, 1, 2).contiguous()

        out = custom_interpolate(
            out,
            (int(patch_h * self.patch_size / self.down_ratio), int(patch_w * self.patch_size / self.down_ratio)),
            mode="bilinear", align_corners=True,
        )

        out = self.scratch.output_conv2(out)
        preds = out.view(B, S_out, *out.shape[1:])
        return preds, preds  # (preds, conf) — PartHead doesn't use conf but DPTHead's chunking expects a tuple
