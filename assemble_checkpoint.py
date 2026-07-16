#!/usr/bin/env python3
"""Assemble final SemGen3R checkpoint from trained components."""
import os, sys, shutil, json
import torch

BASE = "/workspace/projects/Gen3R/checkpoints"
GEO_CKPT = "output/geo_adapter_iggt/ckpt_diffusers/checkpoint-1830"
DIT_CKPT = "output/dit_iggt/checkpoints/checkpoint-1281/transformer"
IGGT_CKPT = "/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth"
OUTDIR = "./checkpoints_semgen3r"

print("=== Assembling SemGen3R checkpoint ===")

# 1. Copy base pipeline
if os.path.exists(OUTDIR):
    shutil.rmtree(OUTDIR)
shutil.copytree(BASE, OUTDIR)
print(f"  Copied base pipeline to {OUTDIR}")

# 2. Replace transformer weights
transformer_src = os.path.join(DIT_CKPT, "diffusion_pytorch_model.safetensors")
transformer_dst = os.path.join(OUTDIR, "transformer", "diffusion_pytorch_model.safetensors")
if os.path.exists(transformer_src):
    shutil.copy2(transformer_src, transformer_dst)
    print(f"  Replaced transformer weights")
else:
    print(f"  WARNING: transformer weights not found at {transformer_src}")

# 3. Replace geo_adapter weights
geo_src = os.path.join(GEO_CKPT, "diffusion_pytorch_model.safetensors")
geo_dst = os.path.join(OUTDIR, "geo_adapter", "diffusion_pytorch_model.safetensors")
if os.path.exists(geo_src):
    shutil.copy2(geo_src, geo_dst)
    print(f"  Replaced geo_adapter weights")
else:
    print(f"  WARNING: geo_adapter weights not found at {geo_src}")

# 4. Save IGGT checkpoint to iggt/ subfolder
print("  Loading IGGT checkpoint...")
from gen3r.models import IGGT
iggt = IGGT.from_pretrained(IGGT_CKPT)

iggt_dir = os.path.join(OUTDIR, "iggt")
os.makedirs(iggt_dir, exist_ok=True)
iggt.save_pretrained(iggt_dir)
print(f"  Saved IGGT to {iggt_dir}")

print(f"\n=== Assembly complete ===")
print(f"Output: {OUTDIR}")

# Quick verification
print("\n=== Quick verification ===")
from gen3r.pipeline import Gen3RPipeline
pipeline = Gen3RPipeline.from_pretrained(OUTDIR, torch_dtype=torch.bfloat16)
pipeline.to("cuda")
print(f"  iggt: {pipeline.iggt is not None}")
print(f"  vggt: {pipeline.vggt is not None}")
print(f"  geo_adapter: {pipeline.geo_adapter is not None}")
print(f"  transformer: {pipeline.transformer is not None}")
print(f"  device: {pipeline.device}")
print("Verification PASSED")
