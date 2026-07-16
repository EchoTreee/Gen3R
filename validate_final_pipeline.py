#!/usr/bin/env python3
"""Validate the trained pipeline: part_feat reconstruction quality (memory-efficient)."""
import os, sys, gc
import torch, numpy as np
from einops import rearrange

os.chdir('/mnt/project/qiyuheng/Gen3R/.worktrees/gen3r-baseline-worktree')
sys.path.insert(0, os.getcwd())

device = 'cuda'; dtype = torch.bfloat16

print("=== 1/3 Loading frozen models (minimal VRAM) ===")
torch.cuda.reset_peak_memory_stats()
from gen3r.models.iggt.models.iggt import IGGT
from gen3r.models import AutoencoderKLWan, GeometryAdapter
from omegaconf import OmegaConf

config = OmegaConf.load('gen3r/config/gen3r.yaml')
WAN_PATH = '/workspace/projects/Gen3R/checkpoints'
IGGT_PATH = '/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth'
GEO_PATH = 'output/geo_adapter_iggt/ckpt_diffusers/checkpoint-1830'

iggt = IGGT.from_pretrained(IGGT_PATH).eval().to(device, dtype=dtype)
print(f"  IGGT loaded. VRAM: {torch.cuda.memory_allocated()/1e9:.1f}GB")

geo_adapter = GeometryAdapter.from_pretrained(GEO_PATH, additional_kwargs={
    'latent_channels': 16, 'hidden_dim': 128, 'input_dim': 10240, 'output_dim': 10240,
    'resample_scale': 10, 'temporal_compression_ratio': 4, 'spatial_compression_ratio': 8,
}).eval().to(device, dtype=dtype)
print(f"  GeoAdapter loaded. VRAM: {torch.cuda.memory_allocated()/1e9:.1f}GB")

wan_vae = AutoencoderKLWan.from_pretrained(os.path.join(WAN_PATH, 'wan_vae'),
    additional_kwargs=OmegaConf.to_container(config['vae_kwargs'])).eval().to(device, dtype=dtype)
print(f"  VAE loaded. VRAM: {torch.cuda.memory_allocated()/1e9:.1f}GB")

print("\n=== 2/3 Loading test data ===")
from gen3r.utils.data_utils import load_prompts, select_prompts, load_cameras, load_extracted_videos
from gen3r.utils.data_utils import create_dataset_config, preprocess_cameras, preprocess_extracted_video_with_resize_crop

class FakeArgs:
    train_data_dir = '/workspace/projects/Gen3R/datasets'
    video_sample_n_frames = 49
    video_sample_size = 560
    video_sample_stride = 2
    validate_video_sample_stride = 2

fake_args = FakeArgs()
dataset_configs, dataset_names, dataset_weights = create_dataset_config(fake_args)

all_prompts = load_prompts(os.path.join(fake_args.train_data_dir, 'test_captions_paths.txt'))
all_cameras = load_cameras(os.path.join(fake_args.train_data_dir, 'test_cameras_paths.txt'))
all_videos = load_extracted_videos(os.path.join(fake_args.train_data_dir, 'test_videos_dirs.txt'))

validation_prompts, selected_indices = select_prompts(all_prompts, dataset_names, dataset_weights, num_selections=3)
validation_cameras = [all_cameras[i] for i in selected_indices]
validation_videos = [all_videos[i] for i in selected_indices]

print(f"  Test data: {len(validation_prompts)} samples")

from train_dit_iggt import batch_encode_latents_iggt, decode_iggt_tokens
from gen3r.utils.common_utils import convert_to_full_token_list
from gen3r.utils.seg_utils import part_feat_cosine_similarity

print("\n=== 3/3 GeoAdapter reconstruction quality (part_feat_cos_sim) ===")
all_cos_sims = []
for i in range(len(validation_prompts)):
    try:
        Ks, c2ws, frame_paths = preprocess_cameras(
            validation_cameras[i], fake_args.video_sample_n_frames,
            fake_args.video_sample_size, fake_args.video_sample_size, interval=2, fix_start_frame=0)
        frames, invalid_indices, n_first, n_last = preprocess_extracted_video_with_resize_crop(
            validation_videos[i], fake_args.video_sample_size, fake_args.video_sample_size, frame_paths)
        frames = (frames / 255.).clamp(0, 1)

        if frames.shape[0] < 2:
            print(f"  Sample {i}: not enough frames ({frames.shape[0]}), skip")
            continue

        with torch.no_grad():
            with torch.autocast('cuda', dtype=dtype):
                pv = frames.unsqueeze(0).to(device)
                combined_latents, iggt_latents_s, wan_latents_s = batch_encode_latents_iggt(
                    pv, iggt, geo_adapter, wan_vae)

                # Reconstruct from GeoAdapter latents
                adapted_latents = combined_latents[..., combined_latents.shape[-1] // 2:]
                decoded_latents = geo_adapter.decode(adapted_latents).sample
                aggregated_token_list, fake_frames_list = convert_to_full_token_list(
                    rearrange(decoded_latents, 'b c f h w -> b f h w c'),
                    iggt.aggregator.patch_size)
                _, _, _, _, recon_part_feat = decode_iggt_tokens(
                    iggt, aggregated_token_list, fake_frames_list)
                if isinstance(recon_part_feat, tuple):
                    recon_part_feat = recon_part_feat[0]

                # GT from raw IGGT tokens (before GeoAdapter encode/decode)
                gt_token_list, gt_frames_list = convert_to_full_token_list(
                    rearrange(iggt_latents_s, 'b c f h w -> b f h w c'),
                    iggt.aggregator.patch_size)
                _, _, _, _, gt_part_feat = decode_iggt_tokens(iggt, gt_token_list, gt_frames_list)
                if isinstance(gt_part_feat, tuple):
                    gt_part_feat = gt_part_feat[0]

                cos_sim = part_feat_cosine_similarity(recon_part_feat, gt_part_feat).item()
                all_cos_sims.append(cos_sim)

                status = "PASS" if cos_sim > 0.85 else ("MARGINAL" if cos_sim > 0.70 else "FAIL")
                print(f"  Sample {i}: part_feat_cos_sim = {cos_sim:.4f} [{status}]")
                print(f"    VRAM peak: {torch.cuda.max_memory_allocated()/1e9:.1f}GB")

        gc.collect()
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"  Sample {i}: ERROR - {e}")
        import traceback
        traceback.print_exc()

if all_cos_sims:
    avg = np.mean(all_cos_sims)
    result = "PASS (> 0.85)" if avg > 0.85 else ("MARGINAL (> 0.70)" if avg > 0.70 else "FAIL (< 0.70)")
    print(f"\n{'='*60}")
    print(f"AVERAGE part_feat_cos_sim = {avg:.4f} — {result}")
    print(f"{'='*60}")
else:
    print("\nNo valid samples, reconstruction check failed!")

print(f"\nPeak VRAM: {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
