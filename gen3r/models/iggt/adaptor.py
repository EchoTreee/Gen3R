# Ported from IGGT_official/iggt/heads/adaptor.py
# Removed dependencies: detectron2 (ShapeSpec), sam2 (PositionEmbeddingSine)

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

# Reuse existing utilities from baseline VGGT (identical to IGGT_official)
from gen3r.models.vggt.heads.utils import create_uv_grid, position_grid_to_embed


class PositionEmbeddingSine(nn.Module):
    """Local replacement for sam2.modeling.position_encoding.PositionEmbeddingSine."""

    def __init__(self, num_pos_feats=256, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and not normalize:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        mask = torch.ones(B, H, W, dtype=torch.bool, device=x.device)
        not_mask = ~mask
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos


class Projects(nn.Module):
    """Residual conv block: 1x1 proj → 2×3x3 conv with residual → 1x1 proj."""

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Conv2d(dim_in, dim_out, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(dim_out),
            nn.ReLU(inplace=True),
        )
        self.residual_conv = nn.Sequential(
            nn.Conv2d(dim_out, dim_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(dim_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim_out, dim_out, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(dim_out),
        )
        self.output_proj = nn.Conv2d(dim_out, dim_out, kernel_size=1)

    def forward(self, x):
        x = self.input_proj(x)
        residual = x
        x = self.residual_conv(x)
        x = x + residual
        x = self.output_proj(x)
        return x


class GeoProjector(nn.Module):
    """Project multi-scale tokens to feature maps at 4 resolutions."""

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        pos_embed: bool = False,
        intermediate_layer_idx: List[int] = None,
        out_channels: List[int] = None,
    ):
        super().__init__()
        self.out_channels = out_channels or [256, 256, 256, 256]
        self.intermediate_layer_idx = intermediate_layer_idx or [4, 11, 17, 23]
        self.patch_size = patch_size
        self.pos_embed = pos_embed

        self.norm = nn.LayerNorm(dim_in)

        self.projects = nn.ModuleList([
            nn.Conv2d(in_channels=dim_in, out_channels=oc, kernel_size=1, stride=1, padding=0)
            for oc in self.out_channels
        ])

        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(in_channels=self.out_channels[0], out_channels=self.out_channels[0],
                               kernel_size=4, stride=4, padding=0),
            nn.ConvTranspose2d(in_channels=self.out_channels[1], out_channels=self.out_channels[1],
                               kernel_size=2, stride=2, padding=0),
            nn.Identity(),
            nn.Conv2d(in_channels=self.out_channels[3], out_channels=self.out_channels[3],
                      kernel_size=3, stride=2, padding=1),
        ])

    def _apply_pos_embed(self, x: torch.Tensor, W: int, H: int, ratio: float = 0.1) -> torch.Tensor:
        patch_w = x.shape[-1]
        patch_h = x.shape[-2]
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=W / H, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1])
        pos_embed = pos_embed * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed

    def forward(
        self,
        aggregated_tokens_list: List[torch.Tensor],
        images: torch.Tensor,
        patch_start_idx: int,
        frames_start_idx: int = None,
        frames_end_idx: int = None,
    ) -> Dict[str, torch.Tensor]:
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        B, S, _, H, W = images.shape
        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        out = {}
        dpt_idx = 0
        keys = ["res2", "res3", "res4", "res5"]

        for layer_idx, key in zip(self.intermediate_layer_idx, keys):
            x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]
            x = x.view(B * S, -1, x.shape[-1])
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.projects[dpt_idx](x)
            if self.pos_embed:
                x = self._apply_pos_embed(x, W, H)
            x = self.resize_layers[dpt_idx](x)
            out[key] = x
            dpt_idx += 1

        return out


class SamProjector(GeoProjector):
    """Extended GeoProjector with Projects blocks and position encoding."""

    def __init__(
        self,
        dim_in: int,
        patch_size: int = 14,
        pos_embed: bool = False,
        intermediate_layer_idx: List[int] = None,
        out_channels: List[int] = None,
    ):
        if out_channels is None:
            out_channels = [256, 256, 256, 256]
        super().__init__(dim_in, patch_size, pos_embed, intermediate_layer_idx, out_channels)

        oc = out_channels
        self.resize_layers = nn.ModuleList([
            nn.Sequential(
                nn.ConvTranspose2d(oc[0], oc[0], kernel_size=4, stride=2, padding=1),
                Projects(dim_in=oc[0], dim_out=oc[0]),
                nn.ConvTranspose2d(oc[0], oc[0], kernel_size=4, stride=2, padding=1),
                Projects(dim_in=oc[0], dim_out=oc[0]),
            ),
            nn.Sequential(
                nn.ConvTranspose2d(oc[1], oc[1], kernel_size=2, stride=2, padding=0),
                Projects(dim_in=oc[1], dim_out=oc[1]),
            ),
            nn.Sequential(
                nn.Identity(),
                Projects(dim_in=oc[2], dim_out=oc[2]),
            ),
            nn.Sequential(
                nn.Conv2d(oc[3], oc[3], kernel_size=3, stride=2, padding=1),
                Projects(dim_in=oc[3], dim_out=oc[3]),
            ),
        ])
        self.pes = PositionEmbeddingSine(num_pos_feats=256)

    def output_shape(self):
        return {
            "res1": {"channels": self.out_channels[0], "stride": 2},
            "res2": {"channels": self.out_channels[1], "stride": 4},
            "res3": {"channels": self.out_channels[2], "stride": 8},
            "res4": {"channels": self.out_channels[3], "stride": 16},
        }

    def forward(
        self,
        aggregated_tokens_list: List[torch.Tensor],
        images: torch.Tensor,
        patch_start_idx: int,
        frames_start_idx: int = None,
        frames_end_idx: int = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        if frames_start_idx is not None and frames_end_idx is not None:
            images = images[:, frames_start_idx:frames_end_idx].contiguous()

        B, S, _, H, W = images.shape
        patch_h, patch_w = H // self.patch_size, W // self.patch_size

        out, pos = {}, {}
        dpt_idx = 0
        keys = ["res1", "res2", "res3", "res4"]

        for layer_idx, key in zip(self.intermediate_layer_idx, keys):
            x = aggregated_tokens_list[layer_idx][:, :, patch_start_idx:]
            if frames_start_idx is not None and frames_end_idx is not None:
                x = x[:, frames_start_idx:frames_end_idx]
            x = x.view(B * S, -1, x.shape[-1])
            x = self.norm(x)
            x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], patch_h, patch_w))
            x = self.projects[dpt_idx](x)
            x = self.resize_layers[dpt_idx](x)
            out[key] = x
            pos[key] = self.pes(x)
            dpt_idx += 1

        return out, pos
