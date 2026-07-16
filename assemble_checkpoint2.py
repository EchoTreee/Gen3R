#!/usr/bin/env python3
"""Assemble final SemGen3R checkpoint by constructing pipeline programmatically."""
import os, sys, json, shutil
import torch
import gc

BASE = "/workspace/projects/Gen3R/checkpoints"
GEO_CKPT = "output/geo_adapter_iggt/ckpt_diffusers/checkpoint-1830"
DIT_CKPT = "output/dit_iggt/checkpoints/checkpoint-1281/transformer"
IGGT_CKPT = "/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth"
OUTDIR = "./checkpoints_semgen3r"

print("=== Assembling SemGen3R checkpoint ===")

from omegaconf import OmegaConf
from gen3r.models import (
    AutoTokenizer, CLIPModel, WanT5EncoderModel, WanTransformer3DModel,
    IGGT, GeometryAdapter, AutoencoderKLWan,
)
from diffusers import FlowMatchEulerDiscreteScheduler

config = OmegaConf.load('gen3r/config/gen3r.yaml')

# 1. Load text encoder & tokenizer
print("Loading text encoder...")
text_encoder = WanT5EncoderModel.from_pretrained(
    os.path.join(BASE, 'text_encoder'),
    additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']),
)
tokenizer = AutoTokenizer.from_pretrained(os.path.join(BASE, 'tokenizer'))
print(f"  Done. VRAM: {torch.cuda.memory_allocated()/1e9:.1f}GB")

# 2. Load transformer (trained)
print("Loading transformer (trained)...")
transformer = WanTransformer3DModel.from_pretrained(DIT_CKPT)
print(f"  Done. VRAM: {torch.cuda.memory_allocated()/1e9:.1f}GB")

# 3. Load CLIP image encoder
print("Loading CLIP image encoder...")
clip_image_encoder = CLIPModel.from_pretrained(os.path.join(BASE, 'clip_image_encoder'))

# 4. Load scheduler
print("Loading scheduler...")
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(os.path.join(BASE, 'scheduler'))

# 5. Load GeoAdapter (trained)
print("Loading geo_adapter (trained)...")
geo_adapter = GeometryAdapter.from_pretrained(GEO_CKPT, additional_kwargs={
    'latent_channels': 16, 'hidden_dim': 128, 'input_dim': 10240, 'output_dim': 10240,
    'resample_scale': 10, 'temporal_compression_ratio': 4, 'spatial_compression_ratio': 8,
})
print(f"  Done. VRAM: {torch.cuda.memory_allocated()/1e9:.1f}GB")

# 6. Load WanVAE
print("Loading WanVAE...")
wan_vae = AutoencoderKLWan.from_pretrained(
    os.path.join(BASE, 'wan_vae'),
    additional_kwargs=OmegaConf.to_container(config['vae_kwargs']),
)
print(f"  Done. VRAM: {torch.cuda.memory_allocated()/1e9:.1f}GB")

# 7. Load IGGT
print("Loading IGGT...")
iggt = IGGT.from_pretrained(IGGT_CKPT)
print(f"  Done. VRAM: {torch.cuda.memory_allocated()/1e9:.1f}GB")

# 8. Construct pipeline
print("Constructing pipeline...")
from gen3r.pipeline import Gen3RPipeline
pipeline = Gen3RPipeline(
    tokenizer=tokenizer,
    text_encoder=text_encoder,
    transformer=transformer,
    clip_image_encoder=clip_image_encoder,
    scheduler=scheduler,
    geo_adapter=geo_adapter,
    wan_vae=wan_vae,
    vggt=None,
    iggt=iggt,
)
print("Pipeline constructed successfully")

# 9. Save pipeline
print(f"Saving pipeline to {OUTDIR}...")
if os.path.exists(OUTDIR):
    shutil.rmtree(OUTDIR)
pipeline.save_pretrained(OUTDIR)
print(f"Pipeline saved to {OUTDIR}")

# Verify loading
print("\n=== Verification: reload pipeline ===")
del pipeline
gc.collect()
torch.cuda.empty_cache()

loaded = Gen3RPipeline.from_pretrained(OUTDIR, torch_dtype=torch.bfloat16)
loaded.to("cuda")
print(f"  iggt: {loaded.iggt is not None}")
print(f"  vggt: {loaded.vggt is None}")
print(f"  geo_adapter: {loaded.geo_adapter is not None}")
print(f"  transformer: {loaded.transformer is not None}")
print(f"  device: {loaded.device}")

# Quick inference test
print("\n=== Quick inference test ===")
dummy_images = torch.randn(1, 2, 3, 560, 560, device='cuda', dtype=torch.bfloat16)
dummy_cameras = torch.zeros(1, 49, 6, 560, 560, device='cuda', dtype=torch.bfloat16)
with torch.no_grad():
    out = loaded(
        prompt="a test scene",
        control_images=dummy_images,
        control_cameras=dummy_cameras,
        num_frames=49, height=560, width=560,
        guidance_scale=1.0,
        num_inference_steps=5,
        return_dict=True,
    )
print(f"  RGB shape: {out.rgbs.shape}")
print(f"  Part feat present: {out.part_feat is not None}")
if out.part_feat is not None:
    print(f"  Part feat shape: {out.part_feat.shape}")
print("Verification PASSED")
