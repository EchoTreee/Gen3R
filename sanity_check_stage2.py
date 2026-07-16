#!/usr/bin/env python3
"""Quick sanity test: load all models and run 1 training step."""
import os, sys, torch, random, numpy as np, inspect, math
from einops import rearrange

os.chdir('/workspace/projects/Gen3R/.worktrees/gen3r-baseline-worktree')
sys.path.insert(0, os.getcwd())

from omegaconf import OmegaConf
torch.backends.cuda.matmul.allow_tf32 = True

print("=== 1/5 Loading config... ===")
config = OmegaConf.load('gen3r/config/gen3r.yaml')
WAN_PATH = '/workspace/projects/Gen3R/checkpoints'
IGGT_PATH = '/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth'
GEO_PATH = 'output/geo_adapter_iggt/ckpt_diffusers/checkpoint-1830'

print("=== 2/5 Loading frozen models (IGGT, GeoAdapter, WanVAE, T5, CLIP)... ===")
from gen3r.models import WanT5EncoderModel, CLIPModel, AutoencoderKLWan, GeometryAdapter
from gen3r.models.iggt.models.iggt import IGGT
from transformers import AutoTokenizer

device = 'cuda'; dtype = torch.bfloat16

tokenizer = AutoTokenizer.from_pretrained(os.path.join(WAN_PATH, 'tokenizer'))
print("  tokenizer OK")

text_encoder = WanT5EncoderModel.from_pretrained(
    os.path.join(WAN_PATH, 'text_encoder'),
    additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']),
    low_cpu_mem_usage=True).eval().to(device, dtype=dtype)
print(f"  text_encoder OK ({sum(p.numel() for p in text_encoder.parameters())/1e9:.1f}B params)")

wan_vae = AutoencoderKLWan.from_pretrained(
    os.path.join(WAN_PATH, 'wan_vae'),
    additional_kwargs=OmegaConf.to_container(config['vae_kwargs'])).eval().to(device, dtype=dtype)
print(f"  wan_vae OK ({sum(p.numel() for p in wan_vae.parameters())/1e6:.1f}M params)")

iggt = IGGT.from_pretrained(IGGT_PATH).eval().to(device, dtype=dtype)
print(f"  iggt OK ({sum(p.numel() for p in iggt.parameters())/1e6:.1f}M params)")

geo_adapter = GeometryAdapter.from_pretrained(GEO_PATH, additional_kwargs={
    'latent_channels': 16, 'hidden_dim': 128, 'input_dim': 10240, 'output_dim': 10240,
    'resample_scale': 10, 'temporal_compression_ratio': 4, 'spatial_compression_ratio': 8,
}).eval().to(device, dtype=dtype)
print(f"  geo_adapter OK ({sum(p.numel() for p in geo_adapter.parameters())/1e6:.1f}M params)")

clip = CLIPModel.from_pretrained(
    os.path.join(WAN_PATH, 'clip_image_encoder')).eval().to(device, dtype=dtype)
print(f"  clip OK ({sum(p.numel() for p in clip.parameters())/1e6:.1f}M params)")

print("=== 3/5 Loading WanTransformer3D... ===")
from gen3r.models.videoxfun_wan.wan_transformer3d import WanTransformer3DModel
transformer = WanTransformer3DModel.from_pretrained(
    os.path.join(WAN_PATH, 'transformer'),
    transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
    torch_dtype=torch.float32).to(device, dtype=dtype)
transformer.train()
for name, p in transformer.named_parameters():
    for trainable in ["cross_attn", "ffn", "head.head"]:
        if trainable in name:
            p.requires_grad = True
            break
    else:
        p.requires_grad = False
trainable_count = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
print(f"  transformer OK ({trainable_count/1e6:.1f}M trainable / {sum(p.numel() for p in transformer.parameters())/1e9:.1f}B total)")

print("=== 4/5 Loading a batch from InsScene-15K... ===")
from gen3r.utils.data_utils import create_dataset_config
from gen3r.data import BalancedDatasetWithResizeCrop
import argparse

class FakeArgs:
    train_data_dir = '/workspace/projects/Gen3R/datasets'
    video_sample_n_frames = 49
    video_sample_size = 560
    video_sample_stride = 2

fake_args = FakeArgs()
dataset_configs, dataset_names, dataset_weights = create_dataset_config(fake_args)
train_ds = BalancedDatasetWithResizeCrop(
    dataset_configs=dataset_configs, max_num_frames=49, height=560, width=560,
    max_interval=2, dataset_weights=dataset_weights)
print(f"  Dataset size: {len(train_ds)} sequences")

batch = train_ds[0]
print(f"  Sample batch: pixel_values {batch['pixel_values'].shape}, text='{batch['text'][:50]}...'")
print(f"  c2ws {batch['c2ws'].shape}, Ks {batch['Ks'].shape}")

print("=== 5/5 Running full encoding + single training step... ===")
from train_dit_iggt import batch_encode_latents_iggt, get_noise_pred
from gen3r.utils.data_utils import compute_rays
import math

# Add batch dim
pv = batch['pixel_values'].unsqueeze(0).to(device, dtype=dtype)  # [1, F, 3, H, W]

# Run IGGT + GeoAdapter + VAE encode
with torch.no_grad():
    combined_latents, iggt_latents_s, wan_latents_s = batch_encode_latents_iggt(pv, iggt, geo_adapter, wan_vae)

print(f"  combined_latents: {list(combined_latents.shape)}")
print(f"  Memory after encode: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")

# Compute plucker rays
c2ws = batch['c2ws'].unsqueeze(0).to(device)
Ks = batch['Ks'].unsqueeze(0).to(device)
rays_o, rays_d = compute_rays(c2ws[0], Ks[0], h=560, w=560, device=device)
o_cross_d = torch.cross(rays_o, rays_d, dim=1)
plucker = torch.cat([o_cross_d, rays_d], dim=1).to(dtype)  # [F, 6, H, W]

# Encode text
prompt_ids = tokenizer(
    batch['text'], padding="max_length", max_length=512,
    truncation=True, add_special_tokens=True, return_tensors="pt")
text_input_ids = prompt_ids.input_ids.to(device)
prompt_embeds = text_encoder(text_input_ids, attention_mask=prompt_ids.attention_mask.to(device))[0]
seq_lens = prompt_ids.attention_mask.gt(0).sum(dim=1).long()
prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
prompt_embeds = torch.stack([
    torch.cat([u, u.new_zeros(512 - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0)

# Noise and forward
from diffusers import FlowMatchEulerDiscreteScheduler
scheduler_kwargs = OmegaConf.to_container(config['scheduler_kwargs'])
scheduler_kwargs = {k: v for k, v in scheduler_kwargs.items() if k in set(
    inspect.signature(FlowMatchEulerDiscreteScheduler.__init__).parameters.keys()) - {'self', 'cls'}}
scheduler = FlowMatchEulerDiscreteScheduler(**scheduler_kwargs)

noise = torch.randn_like(combined_latents)
timestep = torch.tensor([500]).long()
sigmas = scheduler.sigmas[timestep].to(device, dtype=combined_latents.dtype)
while len(sigmas.shape) < combined_latents.ndim:
    sigmas = sigmas.unsqueeze(-1)
noisy = (1.0 - sigmas) * combined_latents.float() + sigmas * noise.float()
noisy = noisy.to(dtype)

# Prepare plucker for transformer format (simplified for test)
F = combined_latents.shape[2]
plucker_4d = rearrange(plucker.unsqueeze(0), 'b f c h w -> b c f h w')
plucker_4d = torch.cat([plucker_4d[:, :, :1].repeat(1,1,4,1,1), plucker_4d[:, :, 1:]], dim=2)
f_groups = (F + 3) // 4
plucker_4d = plucker_4d.view(1, plucker_4d.shape[1], f_groups, 4, 560, 560)
plucker_4d = plucker_4d.transpose(2, 3).reshape(1, plucker_4d.shape[1], 4*f_groups, 560, 560)
plucker_4d = plucker_4d.transpose(1, 2)
plucker_cat = torch.cat([plucker_4d, plucker_4d], dim=-1)

# Create dummy control latents and masks (allview mode)
B, C, F_latent, H_latent, W_latent = combined_latents.shape
half_w = W_latent // 2
masks = torch.ones(B, f_groups, 4, H_latent, W_latent).to(device, dtype=dtype)
control_latents = torch.cat([combined_latents, masks], dim=1)

seq_len = math.ceil((H_latent * W_latent) / (2 * 2) * F_latent)

# Forward pass with gradient
import inspect
with torch.no_grad():
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, transformer.parameters()), lr=1e-5)
    optimizer.zero_grad()

t = scheduler.timesteps[timestep].to(device)
noise_pred = get_noise_pred(
    transformer, noisy, plucker_cat, t,
    prompt_embeds, seq_len, control_latents, None)

loss = torch.nn.functional.mse_loss(noise_pred.float(), (noise - combined_latents).float())
loss.backward()
optimizer.step()

torch.cuda.empty_cache()
print(f"  Forward+backward OK, loss={loss.item():.4f}")
print(f"  Peak VRAM after step: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")

print("\n=== ALL CHECKS PASSED ===")
print(f"Stage 2 ready to launch!")
