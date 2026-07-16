import json
import os
from dataclasses import asdict, dataclass
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .geometry_adapter import CausalConv3d


@dataclass
class GeometryAdapterLoRAConfig:
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    targets: str = "attention"
    base_adapter_path: str | None = None


class LoRAConv2d(nn.Module):
    def __init__(self, base: nn.Conv2d, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if base.groups != 1:
            raise ValueError("LoRAConv2d currently supports groups=1 only.")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_down = nn.Conv2d(
            base.in_channels,
            rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            bias=False,
        )
        self.lora_up = nn.Conv2d(rank, base.out_channels, kernel_size=1, bias=False)
        for p in self.base.parameters():
            p.requires_grad = False
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_up.weight)

    def forward(self, x):
        return self.base(x) + self.lora_up(self.lora_down(self.dropout(x))) * self.scaling

    def merged_base(self):
        base = self.base
        delta = torch.einsum(
            "orxy,rihw->oihw",
            self.lora_up.weight.data,
            self.lora_down.weight.data,
        ) * self.scaling
        base.weight.data.add_(delta.to(device=base.weight.device, dtype=base.weight.dtype))
        return base


class LoRACausalConv3d(nn.Module):
    def __init__(self, base: CausalConv3d, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if base.groups != 1:
            raise ValueError("LoRACausalConv3d currently supports groups=1 only.")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_down = nn.Conv3d(
            base.in_channels,
            rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=0,
            dilation=base.dilation,
            bias=False,
        )
        self.lora_up = nn.Conv3d(rank, base.out_channels, kernel_size=1, bias=False)
        for p in self.base.parameters():
            p.requires_grad = False
        nn.init.kaiming_uniform_(self.lora_down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.lora_up.weight)

    def _prepare_input(self, x, cache_x=None):
        padding = list(self.base._padding)
        if cache_x is not None and self.base._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        return F.pad(x, padding)

    def forward(self, x, cache_x=None):
        base_out = self.base(x, cache_x)
        lora_in = self._prepare_input(self.dropout(x), cache_x)
        return base_out + self.lora_up(self.lora_down(lora_in)) * self.scaling

    def merged_base(self):
        base = self.base
        delta = torch.einsum(
            "orxyz,riabc->oiabc",
            self.lora_up.weight.data,
            self.lora_down.weight.data,
        ) * self.scaling
        base.weight.data.add_(delta.to(device=base.weight.device, dtype=base.weight.dtype))
        return base


def _target_set(targets: str | Iterable[str]) -> set[str]:
    if isinstance(targets, str):
        return {item.strip() for item in targets.split(",") if item.strip()}
    return set(targets)


def _matches_lora_target(name: str, module: nn.Module, targets: set[str]) -> bool:
    if "attention" in targets and isinstance(module, nn.Conv2d):
        return name.endswith(".to_qkv") or name.endswith(".proj")
    if "bottleneck" in targets and isinstance(module, CausalConv3d):
        return name in {
            "model.encoder.head.2",
            "model.conv1",
            "model.conv2",
            "model.decoder.conv1",
        }
    if "io" in targets and isinstance(module, CausalConv3d):
        return name in {
            "model.encoder.conv1",
            "model.encoder.head.2",
            "model.conv1",
            "model.conv2",
            "model.decoder.conv1",
            "model.decoder.head.2",
        }
    if "residual" in targets and isinstance(module, CausalConv3d):
        return ".residual." in name or name.endswith(".shortcut")
    if "all_conv3d" in targets and isinstance(module, CausalConv3d):
        return True
    return False


def _set_child(root: nn.Module, name: str, child: nn.Module) -> None:
    parts = name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = child
    else:
        setattr(parent, last, child)


def freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


def apply_geometry_adapter_lora(
    geometry_adapter: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    targets: str = "attention",
) -> list[str]:
    if rank <= 0:
        raise ValueError("--geo_adapter_lora_rank must be positive.")
    target_names = _target_set(targets)
    replacements = []
    for name, module in list(geometry_adapter.named_modules()):
        if not _matches_lora_target(name, module, target_names):
            continue
        if isinstance(module, CausalConv3d):
            replacements.append((name, LoRACausalConv3d(module, rank=rank, alpha=alpha, dropout=dropout)))
        elif isinstance(module, nn.Conv2d):
            replacements.append((name, LoRAConv2d(module, rank=rank, alpha=alpha, dropout=dropout)))

    for name, wrapped in replacements:
        _set_child(geometry_adapter, name, wrapped)

    if not replacements:
        raise ValueError(f"No GeometryAdapter modules matched LoRA targets: {targets}")
    return [name for name, _ in replacements]


def iter_lora_parameters(module: nn.Module):
    for submodule in module.modules():
        if isinstance(submodule, (LoRAConv2d, LoRACausalConv3d)):
            yield from submodule.lora_down.parameters()
            yield from submodule.lora_up.parameters()


def lora_state_dict(module: nn.Module):
    return {
        name: value.detach().cpu()
        for name, value in module.state_dict().items()
        if ".lora_down." in name or ".lora_up." in name
    }


def save_lora_weights(module: nn.Module, save_directory: str, config: GeometryAdapterLoRAConfig) -> None:
    os.makedirs(save_directory, exist_ok=True)
    save_file(lora_state_dict(module), os.path.join(save_directory, "geo_adapter_lora.safetensors"))
    with open(os.path.join(save_directory, "geo_adapter_lora_config.json"), "w") as f:
        json.dump(asdict(config), f, indent=2, sort_keys=True)


def load_lora_weights(module: nn.Module, checkpoint_path: str) -> dict:
    weights_path = checkpoint_path
    if os.path.isdir(weights_path):
        weights_path = os.path.join(weights_path, "geo_adapter_lora.safetensors")
    state = load_file(weights_path)
    expected = set(lora_state_dict(module).keys())
    actual = set(state.keys())
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(
            "LoRA checkpoint does not match current GeometryAdapter LoRA modules: "
            f"missing={missing}, unexpected={unexpected}"
        )
    module.load_state_dict(state, strict=False)
    return {"weights_path": weights_path, "loaded_tensors": len(state)}


def merge_geometry_adapter_lora(module: nn.Module) -> list[str]:
    merged = []
    for name, child in list(module.named_modules()):
        if isinstance(child, (LoRAConv2d, LoRACausalConv3d)):
            _set_child(module, name, child.merged_base())
            merged.append(name)
    return merged
