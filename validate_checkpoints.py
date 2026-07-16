#!/usr/bin/env python3
"""Manual validation of saved checkpoints — runs GeoAdapter reconstruction quality check."""
import os, sys, gc, math
import torch
import numpy as np
from einops import rearrange

os.chdir('/mnt/project/qiyuheng/Gen3R/.worktrees/gen3r-baseline-worktree')
sys.path.insert(0, os.getcwd())

from omegaconf import OmegaConf
torch.backends.cuda.matmul.allow_tf32 = True

device = 'cuda'
dtype = torch.bfloat16
WAN_PATH = '/workspace/projects/Gen3R/checkpoints'
IGGT_PATH = '/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth'
GEO_PATH = 'output/geo_adapter_iggt/ckpt_diffusers/checkpoint-1830'
OUTPUT_DIR = 'output/dit_iggt'

print("Loading frozen models...")
from gen3r.models import WanT5EncoderModel, CLIPModel, AutoencoderKLWan, GeometryAdapter
from gen3r.models.iggt.models.iggt import IGGT
from transformers import AutoTokenizer

config = OmegaConf.load('gen3r/config/gen3r.yaml')

tokenizer = AutoTokenizer.from_pretrained(os.path.join(WAN_PATH, 'tokenizer'))
text_encoder = WanT5EncoderModel.from_pretrained(
    os.path.join(WAN_PATH, 'text_encoder'),
    additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']),
    low_cpu_mem_usage=True).eval().to(device, dtype=dtype)

wan_vae = AutoencoderKLWan.from_pretrained(
    os.path.join(WAN_PATH, 'wan_vae'),
    additional_kwargs=OmegaConf.to_container(config['vae_kwargs'])).eval().to(device, dtype=dtype)

iggt = IGGT.from_pretrained(IGGT_PATH).eval().to(device, dtype=dtype)

geo_adapter = GeometryAdapter.from_pretrained(GEO_PATH, additional_kwargs={
    'latent_channels': 16, 'hidden_dim': 128, 'input_dim': 10240, 'output_dim': 10240,
    'resample_scale': 10, 'temporal_compression_ratio': 4, 'spatial_compression_ratio': 8,
}).eval().to(device, dtype=dtype)

print(f"  All frozen models loaded. VRAM: {torch.cuda.max_memory_allocated()/1e9:.1f} GB")

# Load test data
from gen3r.utils.data_utils import load_prompts, select_prompts, load_cameras, load_extracted_videos, create_dataset_config
from gen3r.utils.data_utils import preprocess_cameras, preprocess_extracted_video_with_resize_crop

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

validation_prompts, selected_indices = select_prompts(all_prompts, dataset_names, dataset_weights, num_selections=2)
validation_cameras = [all_cameras[i] for i in selected_indices]
validation_videos = [all_videos[i] for i in selected_indices]

print(f"  Test data: {len(validation_prompts)} samples")

# Import training utilities
from train_dit_iggt import batch_encode_latents_iggt, decode_iggt_tokens
from gen3r.utils.common_utils import convert_to_full_token_list
from gen3r.utils.seg_utils import part_feat_cosine_similarity

# Find all checkpoints
ckpt_dir = os.path.join(OUTPUT_DIR, 'checkpoints')
checkpoints = sorted([d for d in os.listdir(ckpt_dir) if d.startswith('checkpoint-') and d != 'checkpoint-last'],
                     key=lambda x: int(x.split('-')[1]))
print(f"\nFound {len(checkpoints)} checkpoints: {', '.join(checkpoints)}")

# Validate each checkpoint
for ckpt_name in checkpoints:
    ckpt_step = int(ckpt_name.split('-')[1])
    ckpt_path = os.path.join(ckpt_dir, ckpt_name, 'transformer')

    if not os.path.exists(os.path.join(ckpt_path, 'diffusion_pytorch_model.safetensors')):
        print(f"\n[{ckpt_name}] SKIP — no safetensors found")
        continue

    print(f"\n{'='*60}")
    print(f"[{ckpt_name}] Step {ckpt_step}")
    print(f"{'='*60}")

    try:
        from gen3r.models.videoxfun_wan.wan_transformer3d import WanTransformer3DModel
        transformer = WanTransformer3DModel.from_pretrained(ckpt_path, torch_dtype=torch.float32).to(device, dtype=dtype)
        transformer.eval()
        print(f"  Transformer loaded ({sum(p.numel() for p in transformer.parameters())/1e9:.1f}B params)")

        all_cos_sims = []
        for i in range(len(validation_prompts)):
            prompt_i = validation_prompts[i]
            cams_i = validation_cameras[i]
            video_i = validation_videos[i]

            # Preprocess
            Ks, c2ws, frame_paths = preprocess_cameras(
                cams_i, fake_args.video_sample_n_frames,
                fake_args.video_sample_size, fake_args.video_sample_size,
                interval=2, fix_start_frame=0)
            frames, invalid_indices, n_first, n_last = preprocess_extracted_video_with_resize_crop(
                video_i, fake_args.video_sample_size, fake_args.video_sample_size, frame_paths)
            frames = (frames / 255.).clamp(0, 1)

            if frames.shape[0] < 2:
                print(f"  Sample {i}: not enough frames ({frames.shape[0]})")
                continue

            # Encode with IGGT + GeoAdapter
            with torch.no_grad():
                with torch.autocast('cuda', dtype=dtype):
                    pv = frames.unsqueeze(0).to(device)
                    combined_latents, iggt_latents_s, wan_latents_s = batch_encode_latents_iggt(
                        pv, iggt, geo_adapter, wan_vae)

                    # GeoAdapter reconstruction check
                    adapted_latents = combined_latents[..., combined_latents.shape[-1] // 2:]
                    decoded_latents = geo_adapter.decode(adapted_latents).sample
                    aggregated_token_list, fake_frames_list = convert_to_full_token_list(
                        rearrange(decoded_latents, 'b c f h w -> b f h w c'),
                        iggt.aggregator.patch_size)
                    _, _, _, _, recon_part_feat = decode_iggt_tokens(
                        iggt, aggregated_token_list, fake_frames_list)

                    # GT part_feat
                    gt_token_list, gt_frames_list = convert_to_full_token_list(
                        rearrange(iggt_latents_s, 'b c f h w -> b f h w c'),
                        iggt.aggregator.patch_size)
                    _, _, _, _, gt_part_feat = decode_iggt_tokens(iggt, gt_token_list, gt_frames_list)

                    # Compute cosine similarity
                    cos_sim = part_feat_cosine_similarity(recon_part_feat, gt_part_feat).item()
                    all_cos_sims.append(cos_sim)
                    print(f"  Sample {i}: part_feat_cos_sim = {cos_sim:.4f}")

        if all_cos_sims:
            avg_cos = np.mean(all_cos_sims)
            print(f"  >>> AVERAGE part_feat_cos_sim = {avg_cos:.4f}")
            if avg_cos > 0.85:
                print(f"  >>> PASS (soft threshold 0.85)")
            elif avg_cos > 0.70:
                print(f"  >>> MARGINAL (hard threshold 0.70)")
            else:
                print(f"  >>> FAIL (below 0.70)")

        del transformer
        gc.collect()
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"  ERROR: {e}")
        import traceback
        traceback.print_exc()

print(f"\n{'='*60}")
print("Validation complete!")
