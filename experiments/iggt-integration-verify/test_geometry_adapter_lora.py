import unittest
import tempfile

import torch
import torch.nn as nn

from gen3r.models.geometry_adapter.geometry_adapter import CausalConv3d
from gen3r.models.geometry_adapter.lora import (
    GeometryAdapterLoRAConfig,
    LoRAConv2d,
    LoRACausalConv3d,
    apply_geometry_adapter_lora,
    freeze_module,
    load_lora_weights,
    merge_geometry_adapter_lora,
    save_lora_weights,
)


class TinyGeometryAdapterLike(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.encoder = nn.Module()
        self.model.encoder.conv1 = CausalConv3d(2, 3, 3, padding=1)
        self.model.encoder.head = nn.Sequential(
            nn.Identity(),
            nn.Identity(),
            CausalConv3d(3, 4, 3, padding=1),
        )
        self.model.conv1 = CausalConv3d(4, 4, 1)
        self.model.conv2 = CausalConv3d(2, 2, 1)
        self.model.decoder = nn.Module()
        self.model.decoder.conv1 = CausalConv3d(2, 3, 3, padding=1)
        self.model.encoder.middle = nn.Module()
        self.model.encoder.middle.attn = nn.Module()
        self.model.encoder.middle.attn.to_qkv = nn.Conv2d(3, 9, 1)
        self.model.encoder.middle.attn.proj = nn.Conv2d(3, 3, 1)


class GeometryAdapterLoRATests(unittest.TestCase):
    def test_lora_conv2d_initially_preserves_output(self):
        torch.manual_seed(0)
        base = nn.Conv2d(4, 5, kernel_size=3, padding=1)
        wrapped = LoRAConv2d(base, rank=2, alpha=4.0)
        x = torch.randn(2, 4, 8, 8)

        self.assertTrue(torch.allclose(wrapped(x), base(x), atol=1e-6))
        self.assertFalse(wrapped.base.weight.requires_grad)
        self.assertTrue(wrapped.lora_down.weight.requires_grad)
        self.assertTrue(wrapped.lora_up.weight.requires_grad)

    def test_lora_causal_conv3d_initially_preserves_output(self):
        torch.manual_seed(0)
        base = CausalConv3d(4, 5, kernel_size=3, padding=1)
        wrapped = LoRACausalConv3d(base, rank=2, alpha=4.0)
        x = torch.randn(2, 4, 3, 8, 8)

        self.assertTrue(torch.allclose(wrapped(x), base(x), atol=1e-6))
        self.assertFalse(wrapped.base.weight.requires_grad)
        self.assertTrue(wrapped.lora_down.weight.requires_grad)
        self.assertTrue(wrapped.lora_up.weight.requires_grad)

    def test_apply_and_merge_attention_lora(self):
        torch.manual_seed(0)
        module = TinyGeometryAdapterLike()
        freeze_module(module)
        names = apply_geometry_adapter_lora(module, rank=2, alpha=4.0, targets="attention")

        self.assertEqual(names, [
            "model.encoder.middle.attn.to_qkv",
            "model.encoder.middle.attn.proj",
        ])
        self.assertIsInstance(module.model.encoder.middle.attn.to_qkv, LoRAConv2d)
        self.assertIsInstance(module.model.encoder.middle.attn.proj, LoRAConv2d)
        self.assertTrue(module.model.encoder.middle.attn.to_qkv.lora_up.weight.requires_grad)
        self.assertFalse(module.model.encoder.conv1.weight.requires_grad)

        x = torch.randn(2, 3, 8, 8)
        before = module.model.encoder.middle.attn.proj(x)
        merged = merge_geometry_adapter_lora(module)
        after = module.model.encoder.middle.attn.proj(x)

        self.assertEqual(merged, [
            "model.encoder.middle.attn.to_qkv",
            "model.encoder.middle.attn.proj",
        ])
        self.assertIsInstance(module.model.encoder.middle.attn.proj, nn.Conv2d)
        self.assertTrue(torch.allclose(before, after, atol=1e-5))

    def test_save_and_load_lora_weights(self):
        torch.manual_seed(0)
        module = TinyGeometryAdapterLike()
        freeze_module(module)
        apply_geometry_adapter_lora(module, rank=2, alpha=4.0, targets="attention")
        with torch.no_grad():
            module.model.encoder.middle.attn.proj.lora_up.weight.fill_(0.25)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_lora_weights(
                module,
                tmpdir,
                GeometryAdapterLoRAConfig(rank=2, alpha=4.0, targets="attention", base_adapter_path="/base"),
            )

            restored = TinyGeometryAdapterLike()
            freeze_module(restored)
            apply_geometry_adapter_lora(restored, rank=2, alpha=4.0, targets="attention")
            load_info = load_lora_weights(restored, tmpdir)

        self.assertEqual(load_info["loaded_tensors"], 4)
        self.assertTrue(torch.allclose(
            module.model.encoder.middle.attn.proj.lora_up.weight,
            restored.model.encoder.middle.attn.proj.lora_up.weight,
        ))

    def test_apply_bottleneck_lora(self):
        module = TinyGeometryAdapterLike()
        freeze_module(module)
        names = apply_geometry_adapter_lora(module, rank=2, alpha=4.0, targets="bottleneck")

        self.assertEqual(names, [
            "model.encoder.head.2",
            "model.conv1",
            "model.conv2",
            "model.decoder.conv1",
        ])
        self.assertIsInstance(module.model.encoder.head[2], LoRACausalConv3d)
        self.assertIsInstance(module.model.conv1, LoRACausalConv3d)
        self.assertIsInstance(module.model.conv2, LoRACausalConv3d)
        self.assertIsInstance(module.model.decoder.conv1, LoRACausalConv3d)


if __name__ == "__main__":
    unittest.main()
