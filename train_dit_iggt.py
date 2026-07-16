"""
Stage 2: DiT (WanTransformer3D) training with IGGT + IGGT-pretrained GeometryAdapter.

Uses IGGT as the frozen geometry backbone. The GeoAdapter compresses IGGT tokens
to latent space, and the WanTransformer3D denoises concatenated [wan_latents, geo_latents].

Mandatory decode validation checks part_feat quality at checkpoint intervals.

Usage:
    python train_dit_iggt.py \
        --pretrained_wan_name_or_path /path/to/wan \
        --iggt_path /path/to/iggt_checkpoint.pth \
        --geo_adapter_path /path/to/geo_adapter_iggt \
        --config_path gen3r/config/gen3r.yaml \
        --train_data_dir /path/to/data \
        --output_dir ./output_iggt \
        --lambda_part_dit 0.0
"""

import argparse
import gc
import logging
import math
import os
import random
import shutil
import sys
import time
import warnings

import accelerate
import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import torchvision.transforms.functional as TF
import transformers
from accelerate import Accelerator, DeepSpeedPlugin, DistributedType, init_empty_weights
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed, gather_object, DummyOptim, DummyScheduler
from omegaconf import OmegaConf
from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    EMAModel, compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3,
)
from diffusers.utils import check_min_version, deprecate, is_wandb_available
from einops import rearrange
from packaging import version
from pathlib import Path
from safetensors.torch import load_file
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from transformers.utils import ContextManagers

import datasets

current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)),
                 os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from gen3r.data import BalancedDatasetWithResizeCrop
from gen3r.models import (
    WanT5EncoderModel, CLIPModel, WanTransformer3DModel,
    AutoencoderKLWan, GeometryAdapter,
)
from gen3r.models.iggt.models.iggt import IGGT
from gen3r.models.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from gen3r.models.vggt.utils.geometry import unproject_depth_map_to_point_map
from gen3r.pipeline import Gen3RPipeline, retrieve_timesteps
from gen3r.utils.common_utils import (
    save_videos_grid, string_to_filename, colorize_depth_map,
    downsample_and_save_pointcloud, convert_to_full_token_list,
)
from gen3r.utils.data_utils import (
    load_prompts, select_prompts, load_cameras, load_extracted_videos,
    preprocess_cameras, preprocess_extracted_video_with_resize_crop,
    compute_rays, create_dataset_config, create_dataset_config_from_roots,
)
from gen3r.utils.discrete_sampler import DiscreteSampling
from gen3r.utils.loss_utils import compute_camera_loss, compute_depth_loss, compute_point_loss
from gen3r.utils.seg_utils import part_feat_cosine_similarity, part_feat_to_pca_rgb

check_min_version("0.18.0.dev0")
logger = get_logger(__name__, log_level="INFO")
if is_wandb_available():
    import wandb


def filter_kwargs(cls, kwargs):
    import inspect
    sig = inspect.signature(cls.__init__)
    valid_params = set(sig.parameters.keys()) - {'self', 'cls'}
    return {k: v for k, v in kwargs.items() if k in valid_params}


def linear_decay(initial_value, final_value, total_steps, current_step):
    if current_step >= total_steps:
        return final_value
    current_step = max(0, current_step)
    step_size = (final_value - initial_value) / total_steps
    return initial_value + step_size * current_step


def load_partial_state_dict(model, state_dict):
    for k, v in state_dict.items():
        if k.startswith('model.'):
            k = k[6:]
            if k.startswith('main_'):
                k = k[5:]
            try:
                model.state_dict()[k].data.copy_(v)
            except Exception as e:
                print(f"Skipping {k} for {e}.")


def batch_encode_latents_iggt(pixel_values, iggt, geo_adapter, wan_vae):
    """Encode frames to combined latents using IGGT aggregator."""
    intermediate_layer_idx = iggt.depth_head.intermediate_layer_idx

    aggregated_token_list, ps_idx = iggt.aggregator(pixel_values)
    h = int(math.sqrt(aggregated_token_list[0].shape[-2] - ps_idx))
    w = int(math.sqrt(aggregated_token_list[0].shape[-2] - ps_idx))

    cam_tokens = aggregated_token_list[-1][:, :, :1]
    cam_tokens = cam_tokens.unsqueeze(2).repeat(1, 1, h, w, 1)

    iggt_tokens_list = [
        rearrange(aggregated_token_list[i][:, :, ps_idx:], 'b f (h w) c -> b f h w c', h=h, w=w).contiguous()
        for i in intermediate_layer_idx
    ]
    iggt_tokens_list.append(cam_tokens)
    iggt_latents = rearrange(torch.cat(iggt_tokens_list, dim=-1), 'b f h w c -> b c f h w')

    adapted_iggt_latents = geo_adapter.encode(iggt_latents).latent_dist.sample()

    pixel_values_norm = rearrange((pixel_values * 2 - 1).clamp(-1, 1), 'b f c h w -> b c f h w')
    wan_latents = wan_vae.encode(pixel_values_norm).latent_dist.sample()

    combined_latents = torch.cat([wan_latents, adapted_iggt_latents], dim=-1)
    return combined_latents, iggt_latents, wan_latents


def batch_encode_control_latents_iggt(pixel_values, iggt, geo_adapter, wan_vae, clip_image_encoder, accelerator):
    B, F = pixel_values.shape[:2]
    control_images = torch.zeros_like(pixel_values)
    mode_prob = random.random()
    if mode_prob < 1 / 3:
        control_index = [0]
    elif mode_prob > 2 / 3:
        control_index = [0, -1]
    else:
        control_index = list(range(F))
    control_images[:, control_index] = pixel_values[:, control_index]

    control_latents = batch_encode_latents_iggt(control_images, iggt, geo_adapter, wan_vae)[0]

    h, w = control_latents.shape[-2:]
    masks = torch.zeros(B, F, h, w).to(accelerator.device, control_latents.dtype)
    masks[:, control_index, :, :w // 2] = 1
    masks[:, control_index, :, w // 2:] = 0
    masks = torch.cat([torch.repeat_interleave(masks[:, :1], repeats=4, dim=1), masks[:, 1:]], dim=1)
    masks = masks.view(B, (F + 3) // 4, 4, h, w).contiguous().transpose(1, 2)
    control_latents = torch.cat([control_latents, masks], dim=1)

    clip_context = []
    for index in control_index[:1]:
        clip_image = Image.fromarray(
            (control_images[:, index].squeeze() * 255).permute(1, 2, 0).float().cpu().numpy().astype(np.uint8))
        clip_image = TF.to_tensor(clip_image).sub_(0.5).div_(0.5).to(accelerator.device, control_latents.dtype)
        clip_context.append(clip_image_encoder([clip_image[:, None, :, :]]))
    clip_context = torch.cat(clip_context)
    return control_latents, clip_context


def decode_iggt_tokens(iggt, aggregated_token_list, fake_frames, colorize_depth=True, require_unproject=True):
    """Decode IGGT tokens through all heads including PartHead."""
    pose_enc = iggt.camera_head(aggregated_token_list)[-1]
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, fake_frames.shape[-2:])
    depth_maps, _ = iggt.depth_head(aggregated_token_list, fake_frames, 5)
    point_maps, _, point_feat = iggt.point_head(aggregated_token_list, fake_frames, 5)
    # PartHead returns (preds, conf); use preds as the feature tensor.
    output, _ = iggt.part_adaptor(aggregated_token_list, images=fake_frames, patch_start_idx=5)
    part_feat, _ = iggt.part_head(list(output.values()), point_feature=point_feat, images=fake_frames, patch_start_idx=5)

    if require_unproject:
        point_map_by_unprojection = torch.from_numpy(unproject_depth_map_to_point_map(
            depth_maps.squeeze(0), extrinsic.squeeze(0), intrinsic.squeeze(0))).unsqueeze(0)
    else:
        point_map_by_unprojection = None
    if colorize_depth:
        depth_maps = colorize_depth_map(depth_maps[0])[None, ...]
    return pose_enc, depth_maps, point_maps, point_map_by_unprojection, part_feat


def get_noise_pred(transformer3d, noisy_latent, plucker_embeds, t, prompt_embeds,
                   seq_len=None, control_latents=None, clip_context=None):
    return transformer3d(
        x=noisy_latent, context=prompt_embeds, t=t.expand(noisy_latent.shape[0]),
        seq_len=seq_len, y=control_latents, y_camera=plucker_embeds,
        full_ref=None, clip_fea=clip_context,
    )


def prepare_validation_data(args, dataset_names, dataset_weights, num_selections, dataset_configs=None):
    """Aggregate validation samples from dataset subdirectories under the official root.

    Collects test metadata (videos, cameras, captions) from each valid dataset
    subdirectory that has test_* metadata files, then selects num_selections
    samples weighted by dataset_weights.

    Falls back gracefully: if dataset subdirectories have no test metadata,
    tries the root-level test_*.txt files for backward compatibility.
    """
    all_videos = []
    all_cameras = []
    all_prompts = []
    sample_dataset_indices = []

    root = Path(args.train_data_dir) if args.train_data_dir is not None else None
    found_any = False

    for ds_idx, ds_name in enumerate(dataset_names):
        if dataset_configs is not None:
            ds_root = Path(dataset_configs[ds_idx]['data_root'])
        else:
            ds_root = root / ds_name
        test_videos_path = ds_root / 'test_videos_dirs.txt'
        test_cameras_path = ds_root / 'test_cameras_paths.txt'
        test_captions_path = ds_root / 'test_captions_paths.txt'

        if not (test_videos_path.is_file() and test_cameras_path.is_file() and test_captions_path.is_file()):
            logger.info(f"Validation: skipping {ds_name} — missing test metadata files")
            continue

        ds_videos = load_extracted_videos(test_videos_path, data_root=ds_root)
        ds_cameras = load_cameras(test_cameras_path, data_root=ds_root)
        ds_prompts = load_prompts(test_captions_path, data_root=ds_root)

        min_len = min(len(ds_videos), len(ds_cameras), len(ds_prompts))
        if min_len == 0:
            logger.info(f"Validation: skipping {ds_name} — empty test metadata")
            continue

        all_videos.extend(ds_videos[:min_len])
        all_cameras.extend(ds_cameras[:min_len])
        all_prompts.extend(ds_prompts[:min_len])
        sample_dataset_indices.extend([ds_idx] * min_len)
        found_any = True
        logger.info(f"Validation: {ds_name} -> {min_len} test samples")

    if not found_any and root is not None:
        # Backward compatibility: try root-level test_*.txt files
        root_test_captions = root / 'test_captions_paths.txt'
        root_test_cameras = root / 'test_cameras_paths.txt'
        root_test_videos = root / 'test_videos_dirs.txt'

        if root_test_captions.is_file() and root_test_cameras.is_file() and root_test_videos.is_file():
            logger.info("Validation: using root-level test metadata (legacy path)")
            all_prompts = load_prompts(root_test_captions)
            all_cameras = load_cameras(root_test_cameras)
            all_videos = load_extracted_videos(root_test_videos)
            found_any = True

    if not found_any:
        data_source = args.dataset_roots if getattr(args, 'dataset_roots', None) else args.train_data_dir
        raise FileNotFoundError(
            f"No validation data found under {data_source}. "
            f"Expected test_videos_dirs.txt, test_cameras_paths.txt, test_captions_paths.txt "
            f"in dataset subdirectories or at the root level."
        )

    # Select samples weighted by dataset distribution
    if len(all_videos) <= num_selections:
        selected_indices = list(range(len(all_videos)))
    else:
        weights = [dataset_weights[idx] if idx < len(dataset_weights) else 1.0
                   for idx in sample_dataset_indices]
        total_weight = sum(weights)
        probs = [w / total_weight for w in weights]
        rng = np.random.RandomState(args.seed if args.seed is not None else 42)
        selected_indices = rng.choice(len(all_videos), size=num_selections, replace=False, p=probs).tolist()

    validation_prompts = [all_prompts[i] for i in selected_indices]
    validation_cameras = [all_cameras[i] for i in selected_indices]
    validation_videos = [all_videos[i] for i in selected_indices]

    logger.info(f"Validation: selected {len(selected_indices)} samples from {len(all_videos)} total")
    return validation_prompts, validation_cameras, validation_videos, selected_indices


def log_validation_iggt(
    args, config, iggt, geo_adapter, wan_vae, text_encoder, tokenizer,
    transformer3d_or_path, clip_image_encoder, accelerator, weight_dtype, global_step,
    num_validations=None, dataset_names=None, dataset_weights=None, dataset_configs=None,
    part_feat_soft_threshold=0.85, part_feat_hard_threshold=0.70,
):
    """Run validation including mandatory part_feat decode check."""
    try:
        logger.info("Running validation (IGGT)... ")
        scheduler = FlowMatchEulerDiscreteScheduler(
            **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config['scheduler_kwargs'])))
        if isinstance(transformer3d_or_path, str):
            transformer3d = WanTransformer3DModel.from_pretrained(transformer3d_or_path)
        else:
            transformer3d = transformer3d_or_path

        pipeline = Gen3RPipeline(
            iggt=accelerator.unwrap_model(iggt).to(weight_dtype),
            geo_adapter=accelerator.unwrap_model(geo_adapter).to(weight_dtype),
            wan_vae=accelerator.unwrap_model(wan_vae).to(weight_dtype),
            text_encoder=accelerator.unwrap_model(text_encoder),
            tokenizer=tokenizer,
            transformer=accelerator.unwrap_model(transformer3d) if not isinstance(transformer3d_or_path, str) else transformer3d,
            scheduler=scheduler,
            clip_image_encoder=clip_image_encoder,
        )
        pipeline = pipeline.to(accelerator.device, dtype=weight_dtype)

        generator = None if args.seed is None else torch.Generator(device=accelerator.device).manual_seed(args.seed)

        validation_prompts, validation_cameras, validation_videos, selected_indices = prepare_validation_data(
            args, dataset_names, dataset_weights,
            num_selections=max(accelerator.num_processes // 2, 1) if num_validations is None else num_validations,
            dataset_configs=dataset_configs)
        if num_validations is None:
            num_validations = len(validation_prompts)

        all_artifacts = []
        for i in range(num_validations):
            if i % accelerator.num_processes != accelerator.process_index:
                continue

            with torch.no_grad():
                with torch.autocast('cuda', dtype=weight_dtype):
                    interval = args.validate_video_sample_stride
                    Ks, c2ws, frame_paths = preprocess_cameras(
                        validation_cameras[i], args.video_sample_n_frames,
                        args.video_sample_size, args.video_sample_size,
                        interval=interval, fix_start_frame=0)
                    frames, invalid_indices, num_first_repeats, num_last_repeats = \
                        preprocess_extracted_video_with_resize_crop(
                            validation_videos[i], args.video_sample_size, args.video_sample_size, frame_paths)
                    frames = (frames / 255.).clamp(0, 1)
                    if len(invalid_indices) > 0:
                        c2ws = [c2ws[i] for i in range(len(c2ws)) if i not in invalid_indices]
                        Ks = [Ks[i] for i in range(len(Ks)) if i not in invalid_indices]
                        if num_first_repeats > 0:
                            c2ws = [c2ws[0]] * num_first_repeats + c2ws
                            Ks = [Ks[0]] * num_first_repeats + Ks
                        if num_last_repeats > 0:
                            c2ws = c2ws + [c2ws[-1]] * num_last_repeats
                            Ks = Ks + [Ks[-1]] * num_last_repeats
                        c2ws = torch.stack(c2ws)
                        Ks = torch.stack(Ks)

                    rays_o, rays_d = compute_rays(c2ws.to(accelerator.device), Ks.to(accelerator.device),
                                                  h=args.video_sample_size, w=args.video_sample_size, device=accelerator.device)
                    o_cross_d = torch.cross(rays_o, rays_d, dim=1)
                    plucker_embeddings = torch.cat([o_cross_d, rays_d], dim=1)

                    drop_camera_prob = random.random()
                    if drop_camera_prob < 0.5:
                        plucker_embeddings = torch.zeros_like(plucker_embeddings).to(accelerator.device)
                        camera_str = 'wo_camera'
                    else:
                        camera_str = 'w_camera'

                    if i % 3 == 0:
                        control_images = frames[None, [0]].float()
                        control_str = '1view'
                    elif i % 3 == 1:
                        control_images = frames[None, [0, -1]].float()
                        control_str = '2view'
                    else:
                        control_images = frames[None, :].float()
                        control_str = 'allview'

                    sample = pipeline(
                        prompt=validation_prompts[i],
                        control_cameras=plucker_embeddings[None, ...],
                        control_images=control_images,
                        num_frames=args.video_sample_n_frames,
                        negative_prompt="bad detailed",
                        height=args.video_sample_size, width=args.video_sample_size,
                        generator=generator, guidance_scale=5, return_dict=True, min_max_depth_mask=True,
                    )
                    artifacts = {
                        'rgbs': sample.rgbs, 'depth_maps': sample.depth_maps,
                        'pcds': sample.pcds, 'point_masks': sample.point_masks,
                        'cameras': sample.cameras,
                    }
                    if sample.part_feat is not None:
                        artifacts['part_feat'] = sample.part_feat[0] if isinstance(sample.part_feat, tuple) else sample.part_feat

                    videos = []
                    for key, value in artifacts.items():
                        if key == "rgbs" and value is not None:
                            rgb = rearrange(value, "b f h w c -> b c f h w").float().cpu()
                            videos.append(rgb)
                        elif key == "depth_maps":
                            depth = colorize_depth_map(value[0])[None, ...]
                            depth = rearrange(depth, "b f h w c -> b c f h w").cpu()
                            videos.append(depth)
                        elif key == "pcds":
                            if not args.skip_point_cloud_val:
                                filename = f"pcds_gen_id_{selected_indices[i]}_{string_to_filename(validation_prompts[i])[:50]}.ply"
                                filename = os.path.join(args.output_dir, "validations", f"sample-{global_step}",
                                                        f'rank_{accelerator.process_index}_{camera_str}_{control_str}', filename)
                                os.makedirs(os.path.dirname(filename), exist_ok=True)
                                downsample_and_save_pointcloud(filename, value[0], artifacts['rgbs'][0])
                        elif key == "part_feat" and value is not None:
                            # PCA visualization of part_feat
                            try:
                                pca_rgb = part_feat_to_pca_rgb(value)
                                for fi in range(min(pca_rgb.shape[1], 4)):
                                    img = Image.fromarray((pca_rgb[0, fi].transpose(1, 2, 0) * 255).astype(np.uint8))
                                    filename = f"part_feat_pca_id_{selected_indices[i]}_f{fi}.png"
                                    filename = os.path.join(args.output_dir, "validations", f"sample-{global_step}",
                                                            f'rank_{accelerator.process_index}_{camera_str}_{control_str}', filename)
                                    os.makedirs(os.path.dirname(filename), exist_ok=True)
                                    img.save(filename)
                            except Exception as e:
                                logger.warning(f"part_feat PCA visualization failed: {e}")

                    if len(videos) > 0:
                        combined_latents, iggt_latents, wan_latents = batch_encode_latents_iggt(
                            frames.unsqueeze(0).to(accelerator.device), iggt, geo_adapter, wan_vae)
                        adapted_iggt_latents = combined_latents[..., combined_latents.shape[-1] // 2:]

                        # Reconstructed pseudo gt from geometry adapter
                        decoded_iggt_latents = geo_adapter.decode(adapted_iggt_latents).sample
                        aggregated_token_list, fake_frames = convert_to_full_token_list(
                            rearrange(decoded_iggt_latents, 'b c f h w -> b f h w c'),
                            iggt.aggregator.patch_size)
                        _, recon_depth, _, recon_pcd, recon_part_feat = decode_iggt_tokens(
                            iggt, aggregated_token_list, fake_frames)

                        # Mandatory part_feat decode validation
                        # Get ground-truth part_feat from original IGGT tokens
                        gt_aggregated_token_list, gt_frames = convert_to_full_token_list(
                            rearrange(iggt_latents, 'b c f h w -> b f h w c'),
                            iggt.aggregator.patch_size)
                        _, _, _, _, gt_part_feat = decode_iggt_tokens(iggt, gt_aggregated_token_list, gt_frames)

                        B, S, C, H, W = recon_part_feat.shape
                        assert C == 8, f"Expected 8 part_feat channels, got {C}"
                        assert not torch.isnan(recon_part_feat).any(), "NaN in decoded part_feat"
                        assert not torch.isinf(recon_part_feat).any(), "Inf in decoded part_feat"
                        assert recon_part_feat.var() > 0, "Decoded part_feat has zero variance (collapsed)"

                        cos_sim_val = part_feat_cosine_similarity(recon_part_feat, gt_part_feat).item()
                        logger.info(f"[Validation] step={global_step} part_feat_cos_sim={cos_sim_val:.4f}")

                        if cos_sim_val < part_feat_soft_threshold:
                            logger.warning(f"part_feat cos_sim {cos_sim_val:.4f} < soft threshold {part_feat_soft_threshold}")
                        if cos_sim_val < part_feat_hard_threshold:
                            logger.error(f"part_feat cos_sim {cos_sim_val:.4f} < hard threshold {part_feat_hard_threshold} — OVERFIT FAILED")

                        accelerator.log({"val/part_feat_cos_sim": cos_sim_val}, step=global_step)

                        reconstructed_rgbs = wan_vae.decode(wan_latents).sample
                        reconstructed_rgbs = rearrange((reconstructed_rgbs / 2 + 0.5).clamp(0, 1), 'b c f h w -> b f h w c')

                        if not args.skip_point_cloud_val:
                            filename = f"pcds_recon_id_{selected_indices[i]}_{string_to_filename(validation_prompts[i])[:50]}.ply"
                            filename_pcd = os.path.join(args.output_dir, "validations", f"sample-{global_step}",
                                                        f'rank_{accelerator.process_index}_{camera_str}_{control_str}', filename)
                            os.makedirs(os.path.dirname(filename_pcd), exist_ok=True)
                            downsample_and_save_pointcloud(filename_pcd, recon_pcd, reconstructed_rgbs, filter_outliers=False)

                        # Pseudo gt from IGGT
                        _, depth_maps, _, point_map_by_unprojection, _ = decode_iggt_tokens(
                            iggt, gt_aggregated_token_list, gt_frames)
                        if not args.skip_point_cloud_val:
                            filename = f"pcds_iggt_id_{selected_indices[i]}_{string_to_filename(validation_prompts[i])[:50]}.ply"
                            filename_pcd = os.path.join(args.output_dir, "validations", f"sample-{global_step}",
                                                        f'rank_{accelerator.process_index}_{camera_str}_{control_str}', filename)
                            os.makedirs(os.path.dirname(filename_pcd), exist_ok=True)
                            downsample_and_save_pointcloud(filename_pcd, point_map_by_unprojection,
                                                           rearrange(frames, 'f c h w-> (f h w) c'), filter_outliers=False)

                        iggt_video = torch.cat([frames[None].permute(0, 2, 1, 3, 4), depth_maps.permute(0, 4, 1, 2, 3).cpu()], dim=-1)
                        reconstructed_video = torch.cat([reconstructed_rgbs.permute(0, 4, 1, 2, 3).cpu(), recon_depth.permute(0, 4, 1, 2, 3).cpu()], dim=-1)
                        gt_video = torch.cat([frames[None].permute(0, 2, 1, 3, 4), torch.ones_like(frames[None]).permute(0, 2, 1, 3, 4)], dim=-1)
                        videos = torch.cat(
                            [torch.cat([gt_video, iggt_video], dim=-1).cpu(),
                             torch.cat([reconstructed_video, torch.cat(videos, dim=-1)], dim=-1).cpu()], dim=-2)

                        filename = f"video_id_{selected_indices[i]}_{string_to_filename(validation_prompts[i])[:50]}.mp4"
                        filename_video = os.path.join(args.output_dir, "validations", f"sample-{global_step}",
                                                      f'rank_{accelerator.process_index}_{camera_str}_{control_str}', filename)
                        os.makedirs(os.path.dirname(filename_video), exist_ok=True)
                        save_videos_grid(videos, filename_video, rescale=False)
                        value = wandb.Video(filename_video, caption=f"id: {selected_indices[i]}, {camera_str}, {control_str}")
                        all_artifacts.append(value)

        if accelerator.is_main_process and is_wandb_available() and getattr(wandb, 'run', None) is not None and len(all_artifacts) > 0:
            wandb.log({"media/validations": all_artifacts}, step=global_step)

        del pipeline
        gc.collect()
        torch.cuda.empty_cache()
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        import traceback
        traceback.print_exc()


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 2: DiT training with IGGT backbone.")
    parser.add_argument("--input_perturbation", type=float, default=0, help="Input perturbation scale.")
    parser.add_argument("--pretrained_wan_name_or_path", type=str, default=None, required=True)
    parser.add_argument("--iggt_path", type=str, default=None, required=True, help="Path to IGGT checkpoint.")
    parser.add_argument("--geo_adapter_path", type=str, default=None, required=True, help="Path to IGGT-pretrained GeoAdapter.")
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--train_data_dir", type=str, default=None)
    parser.add_argument("--dataset_roots", type=str, default=None,
                        help="Comma-separated NAME=PATH pairs for explicit Stage 2 datasets.")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="sd-model-finetuned")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use_came", action="store_true")
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument("--max_train_steps", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--scale_lr", action="store_true", default=False)
    parser.add_argument("--lr_scheduler", type=str, default="constant")
    parser.add_argument("--lr_warmup_steps", type=int, default=500)
    parser.add_argument("--use_8bit_adam", action="store_true")
    parser.add_argument("--allow_tf32", action="store_true")
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--non_ema_revision", type=str, default=None)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2)
    parser.add_argument("--adam_epsilon", type=float, default=1e-08)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--logging_dir", type=str, default="logs")
    parser.add_argument("--report_model_info", action="store_true")
    parser.add_argument("--mixed_precision", type=str, default=None, choices=["no", "fp16", "bf16"])
    parser.add_argument("--report_to", type=str, default="tensorboard")
    parser.add_argument("--local_rank", type=int, default=-1)
    parser.add_argument("--checkpoints_total_limit", type=int, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--checkpointing_and_validation_steps", type=int, default=2000)
    parser.add_argument("--tracker_project_name", type=str, default="gen3r_dit_iggt")
    parser.add_argument("--uniform_sampling", action="store_true")
    parser.add_argument("--train_sampling_steps", type=int, default=1000)
    parser.add_argument("--video_sample_size", type=int, default=512)
    parser.add_argument("--video_sample_stride", type=int, default=4)
    parser.add_argument("--video_sample_n_frames", type=int, default=17)
    parser.add_argument("--validate_video_sample_stride", type=int, default=1)
    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--transformer_path", type=str, default=None)
    parser.add_argument("--trainable_modules", nargs='+', help='List of trainable modules')
    parser.add_argument("--trainable_modules_low_learning_rate", nargs='+', default=[])
    parser.add_argument("--tokenizer_max_length", type=int, default=512)
    parser.add_argument("--abnormal_norm_clip_start", type=int, default=2000)
    parser.add_argument("--initial_grad_norm_ratio", type=int, default=2)
    parser.add_argument("--weighting_scheme", type=str, default="none",
                        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"])
    parser.add_argument("--logit_mean", type=float, default=0.0)
    parser.add_argument("--logit_std", type=float, default=1.0)
    parser.add_argument("--mode_scale", type=float, default=1.29)
    parser.add_argument("--sanity_check", action="store_true")
    parser.add_argument("--skip_point_cloud_val", action="store_true", default=False,
                        help="Skip Open3D PLY point-cloud writes during validation.")
    parser.add_argument("--skip_epoch_end_validation", action="store_true", default=False,
                        help="Skip duplicate end-of-epoch validation when checkpoint validation already ran.")
    parser.add_argument("--skip_final_pipeline_save", action="store_true", default=False,
                        help="Skip final full pipeline save; checkpoints are still saved.")
    parser.add_argument("--validate_only", action="store_true", default=False,
                        help="Run IGGT validation/inference once and exit without optimizer updates.")
    parser.add_argument("--validate_only_num_samples", type=int, default=2,
                        help="Number of validation samples to run when --validate_only is set.")
    # IGGT-specific args
    parser.add_argument("--lambda_part_dit", type=float, default=0.0,
                        help="Weight for part_feat consistency loss in DiT training (0 = off).")
    parser.add_argument("--part_feat_soft_threshold", type=float, default=0.85,
                        help="Soft threshold for part_feat cosine similarity validation.")
    parser.add_argument("--part_feat_hard_threshold", type=float, default=0.70,
                        help="Hard threshold for part_feat cosine similarity (OVERFIT FAILED below this).")

    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank
    if args.non_ema_revision is None:
        args.non_ema_revision = args.revision
    return args


def main():
    args = parse_args()
    print(f"Output directory: {args.output_dir}")
    logging_dir = os.path.join(args.output_dir, args.logging_dir)
    os.environ["WANDB_DIR"] = str(logging_dir)
    os.environ["WANDB_CACHE_DIR"] = str(logging_dir)

    config = OmegaConf.load(args.config_path)
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    use_deepspeed = os.environ.get("ACCELERATE_USE_DEEPSPEED", "false").lower() in ("1", "true", "yes")

    if use_deepspeed:
        hf_ds_config = {
            'bf16': {'enabled': True},
            "optimizer": {"type": "AdamW", "params": {"lr": "auto", "weight_decay": "auto"}},
            "scheduler": {"type": "WarmupCosineLR", "params": {"warmup_num_steps": "auto", "warmup_type": "linear", "total_num_steps": "auto"}},
            'train_micro_batch_size_per_gpu': args.train_batch_size,
            'gradient_accumulation_steps': args.gradient_accumulation_steps,
            'gradient_clipping': 0.,
            'zero_optimization': {'stage': 2, 'overlap_comm': True, 'contiguous_gradients': True,
                                  'offload_optimizer': {'device': 'cpu', 'pin_memory': True}},
        }
        deepspeed_plugin = DeepSpeedPlugin(hf_ds_config=hf_ds_config)
    else:
        deepspeed_plugin = None

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        deepspeed_plugin=deepspeed_plugin,
    )

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
                        datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO)
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed)
        torch_rng = torch.Generator(accelerator.device).manual_seed(args.seed + accelerator.process_index)
    else:
        torch_rng = None

    if accelerator.is_main_process and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    noise_scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config['scheduler_kwargs'])))
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(args.pretrained_wan_name_or_path, config['text_encoder_kwargs'].get('tokenizer_subpath', 'tokenizer')))

    def deepspeed_zero_init_disabled_context_manager():
        deepspeed_plugin_ctx = AcceleratorState().deepspeed_plugin if accelerate.state.is_initialized() else None
        if deepspeed_plugin_ctx is None:
            return []
        return [deepspeed_plugin_ctx.zero3_init_context_manager(enable=False)]

    with ContextManagers(deepspeed_zero_init_disabled_context_manager()), torch.device('cpu'):
        text_encoder = WanT5EncoderModel.from_pretrained(
            os.path.join(args.pretrained_wan_name_or_path, config['text_encoder_kwargs'].get('text_encoder_subpath', 'text_encoder')),
            additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']), low_cpu_mem_usage=True).eval().cpu()

        wan_vae = AutoencoderKLWan.from_pretrained(
            os.path.join(args.pretrained_wan_name_or_path, config['vae_kwargs'].get('vae_subpath', 'vae')),
            additional_kwargs=OmegaConf.to_container(config['vae_kwargs'])).eval().cpu()

        iggt = IGGT.from_pretrained(args.iggt_path).cpu().eval()

        geo_adapter = GeometryAdapter.from_pretrained(args.geo_adapter_path, additional_kwargs={
            "latent_channels": 16, "hidden_dim": 128, "input_dim": 10240, "output_dim": 10240,
            "resample_scale": 10, "temporal_compression_ratio": 4, "spatial_compression_ratio": 8,
        }).cpu().eval()

    transformer3d = WanTransformer3DModel.from_pretrained(
        os.path.join(args.pretrained_wan_name_or_path, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
        transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
        torch_dtype=torch.float32 if weight_dtype != torch.bfloat16 else weight_dtype).cpu()
    clip_image_encoder = CLIPModel.from_pretrained(
        os.path.join(args.pretrained_wan_name_or_path, config['image_encoder_kwargs'].get('image_encoder_subpath', 'image_encoder'))).eval().cpu()

    # Freeze all except transformer3d
    text_encoder.requires_grad_(False)
    wan_vae.requires_grad_(False)
    iggt.requires_grad_(False)
    geo_adapter.requires_grad_(False)
    transformer3d.requires_grad_(False)
    clip_image_encoder.requires_grad_(False)

    if args.transformer_path is not None:
        print(f"Loading transformer weights from: {args.transformer_path}")
        if args.transformer_path.endswith("safetensors"):
            state_dict = load_file(args.transformer_path)
        else:
            state_dict = torch.load(args.transformer_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
        m, u = transformer3d.load_state_dict(state_dict, strict=False)
        assert len(u) == 0

    transformer3d.train()
    for name, param in transformer3d.named_parameters():
        for trainable_module_name in args.trainable_modules + args.trainable_modules_low_learning_rate:
            if trainable_module_name in name:
                param.requires_grad = True
                break

    if args.use_ema:
        ema_transformer3d = WanTransformer3DModel.from_pretrained(
            os.path.join(args.pretrained_wan_name_or_path, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
            transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
            torch_dtype=torch.float32 if weight_dtype != torch.bfloat16 else weight_dtype).cpu()
        ema_transformer3d = EMAModel(ema_transformer3d.parameters(), model_cls=WanTransformer3DModel, model_config=ema_transformer3d.config)

    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                if args.use_ema:
                    ema_transformer3d.save_pretrained(os.path.join(output_dir, "transformer_ema"))
                models[0].save_pretrained(os.path.join(output_dir, "transformer"))
                if weights:
                    weights.pop()

        def load_model_hook(models, input_dir):
            if args.use_ema:
                ema_path = os.path.join(input_dir, "transformer_ema")
                _, ema_kwargs = WanTransformer3DModel.load_config(ema_path, return_unused_kwargs=True)
                load_model = WanTransformer3DModel.from_pretrained(
                    input_dir, subfolder="transformer_ema",
                    torch_dtype=torch.float32 if weight_dtype != torch.bfloat16 else weight_dtype)
                load_model = EMAModel(load_model.parameters(), model_cls=WanTransformer3DModel, model_config=load_model.config)
                load_model.load_state_dict(ema_kwargs)
                ema_transformer3d.load_state_dict(load_model.state_dict())
                ema_transformer3d.to(accelerator.device)
                del load_model

            if not accelerator.distributed_type == DistributedType.DEEPSPEED:
                while len(models) > 0:
                    model = models.pop()
                    if isinstance(accelerator.unwrap_model(model), type(accelerator.unwrap_model(transformer3d))):
                        model = accelerator.unwrap_model(model)
            else:
                with init_empty_weights():
                    model = WanTransformer3DModel.from_pretrained(
                        os.path.join(args.pretrained_wan_name_or_path, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
                        transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']))
                init_under_meta = True

            load_model = WanTransformer3DModel.from_pretrained(
                input_dir, subfolder="transformer",
                torch_dtype=torch.float32 if weight_dtype != torch.bfloat16 else weight_dtype)
            model.register_to_config(**load_model.config)
            model.load_state_dict(load_model.state_dict(), assign=locals().get('init_under_meta', False))
            del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    if args.gradient_checkpointing:
        transformer3d.enable_gradient_checkpointing()
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
    if args.scale_lr:
        args.learning_rate = args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes

    if args.use_8bit_adam:
        import bitsandbytes as bnb
        optimizer_cls = bnb.optim.AdamW8bit
    elif args.use_came:
        from came_pytorch import CAME
        optimizer_cls = CAME
    elif use_deepspeed:
        optimizer_cls = DummyOptim
    else:
        optimizer_cls = torch.optim.AdamW

    trainable_params = list(filter(lambda p: p.requires_grad, transformer3d.parameters()))
    trainable_params_optim = [{'params': [], 'lr': args.learning_rate}, {'params': [], 'lr': args.learning_rate / 2}]
    in_already = []
    for name, param in transformer3d.named_parameters():
        if name in in_already:
            continue
        high_lr_flag = False
        for trainable_module_name in args.trainable_modules:
            if trainable_module_name in name:
                in_already.append(name)
                high_lr_flag = True
                trainable_params_optim[0]['params'].append(param)
                break
        if high_lr_flag:
            continue
        for trainable_module_name in args.trainable_modules_low_learning_rate:
            if trainable_module_name in name:
                in_already.append(name)
                trainable_params_optim[1]['params'].append(param)
                break

    if args.use_came:
        optimizer = optimizer_cls(trainable_params_optim, lr=args.learning_rate,
                                  betas=(0.9, 0.999, 0.9999), eps=(1e-30, 1e-16))
    else:
        optimizer = optimizer_cls(trainable_params_optim, lr=args.learning_rate,
                                  betas=(args.adam_beta1, args.adam_beta2),
                                  weight_decay=args.adam_weight_decay, eps=args.adam_epsilon)

    if args.dataset_roots:
        dataset_configs, dataset_names, dataset_weights = create_dataset_config_from_roots(args.dataset_roots)
    else:
        dataset_configs, dataset_names, dataset_weights = create_dataset_config(args)
    train_dataset = BalancedDatasetWithResizeCrop(
        dataset_configs=dataset_configs, max_num_frames=args.video_sample_n_frames,
        height=args.video_sample_size, width=args.video_sample_size,
        max_interval=args.video_sample_stride, dataset_weights=dataset_weights)

    def worker_init_fn(_seed):
        _seed = _seed * 256
        def _worker_init_fn(worker_id):
            np.random.seed(_seed + worker_id)
            random.seed(_seed + worker_id)
        return _worker_init_fn

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.train_batch_size, shuffle=True,
        num_workers=args.dataloader_num_workers, pin_memory=True,
        persistent_workers=args.dataloader_num_workers > 0,
        worker_init_fn=worker_init_fn(np.random.randint(0, 1000000)))

    if use_deepspeed:
        lr_scheduler = DummyScheduler(optimizer, warmup_num_steps=args.lr_warmup_steps, total_num_steps=args.max_train_steps)
    else:
        lr_scheduler = get_scheduler(args.lr_scheduler, optimizer=optimizer,
                                     num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
                                     num_training_steps=args.max_train_steps * accelerator.num_processes)

    transformer3d, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer3d, optimizer, train_dataloader, lr_scheduler)

    # Move frozen models to device
    text_encoder = text_encoder.to(accelerator.device, dtype=weight_dtype)
    wan_vae = wan_vae.to(accelerator.device, dtype=weight_dtype)
    iggt = iggt.to(accelerator.device, dtype=weight_dtype)
    geo_adapter = geo_adapter.to(accelerator.device, dtype=weight_dtype)
    clip_image_encoder = clip_image_encoder.to(accelerator.device, dtype=weight_dtype)

    if args.use_ema:
        ema_transformer3d.to(accelerator.device, dtype=weight_dtype)

    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    if accelerator.is_main_process:
        accelerator.init_trackers(args.tracker_project_name)
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num Epochs = {args.num_train_epochs}")
        logger.info(f"  Total train batch size = {args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {args.max_train_steps}")

    global_step = 0
    first_epoch = 0

    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            dirs = os.listdir(os.path.join(args.output_dir, "checkpoints"))
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None
        if path is None:
            accelerator.print(f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run.")
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, "checkpoints", path))
            global_step = int(path.split("-")[1])
            first_epoch = global_step // num_update_steps_per_epoch

    if args.validate_only:
        if args.use_ema:
            ema_transformer3d.store(transformer3d.parameters())
            ema_transformer3d.copy_to(transformer3d.parameters())
        log_validation_iggt(
            args, config, iggt, geo_adapter, wan_vae, text_encoder, tokenizer,
            transformer3d, clip_image_encoder, accelerator, weight_dtype, global_step,
            num_validations=args.validate_only_num_samples,
            dataset_names=dataset_names, dataset_weights=dataset_weights,
            dataset_configs=dataset_configs,
            part_feat_soft_threshold=args.part_feat_soft_threshold,
            part_feat_hard_threshold=args.part_feat_hard_threshold)
        if args.use_ema:
            ema_transformer3d.restore(transformer3d.parameters())
        accelerator.end_training()
        return

    progress_bar = tqdm(range(global_step, args.max_train_steps), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")

    idx_sampling = DiscreteSampling(args.train_sampling_steps, uniform_sampling=args.uniform_sampling)

    for epoch in range(first_epoch, args.num_train_epochs):
        avg_loss = 0.0

        for step, batch in enumerate(train_dataloader):
            if epoch == first_epoch and step == 0 and accelerator.is_main_process and args.sanity_check:
                pixel_values, texts = batch['pixel_values'][:1].cpu(), batch['text'][:1]
                pixel_values_v = rearrange(pixel_values, "b f c h w -> b c f h w")
                os.makedirs(os.path.join(args.output_dir, "sanity_check"), exist_ok=True)
                for idx, (pixel_value, text) in enumerate(zip(pixel_values_v, texts)):
                    save_videos_grid(pixel_value[None, ...], f"{args.output_dir}/sanity_check/data_loader_check.gif", rescale=False)

            with accelerator.accumulate(transformer3d):
                pixel_values = batch["pixel_values"].to(weight_dtype)
                bsz, num_frames, _, height, width = pixel_values.size()

                with torch.no_grad():
                    combined_latents_list, iggt_latents_list, control_latents_list, clip_context_list = [], [], [], []
                    for i in range(pixel_values.size()[0]):
                        combined_latents, iggt_latents, _ = batch_encode_latents_iggt(
                            pixel_values[i].unsqueeze(0), iggt, geo_adapter, wan_vae)
                        control_latents, clip_context = batch_encode_control_latents_iggt(
                            pixel_values[i].unsqueeze(0), iggt, geo_adapter, wan_vae, clip_image_encoder, accelerator)
                        combined_latents_list.append(combined_latents)
                        iggt_latents_list.append(iggt_latents)
                        control_latents_list.append(control_latents)
                        clip_context_list.append(clip_context)
                    combined_latents = torch.cat(combined_latents_list, dim=0)
                    iggt_latents = torch.cat(iggt_latents_list, dim=0)
                    control_latents = torch.cat(control_latents_list, dim=0)
                    clip_context = torch.cat(clip_context_list, dim=0)

                prompt_embeddings = []
                with torch.no_grad():
                    for i in range(len(batch['text'])):
                        if random.random() < 0.2:
                            batch['text'][i] = ""
                        prompt_ids = tokenizer(batch['text'][i], padding="max_length", max_length=args.tokenizer_max_length,
                                               truncation=True, add_special_tokens=True, return_tensors="pt")
                        text_input_ids = prompt_ids.input_ids
                        prompt_attention_mask = prompt_ids.attention_mask
                        seq_lens = prompt_attention_mask.gt(0).sum(dim=1).long()
                        prompt_embeds = text_encoder(
                            text_input_ids.to(accelerator.device), attention_mask=prompt_attention_mask.to(accelerator.device))[0]
                        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
                        prompt_embeds = torch.stack(
                            [torch.cat([u, u.new_zeros(args.tokenizer_max_length - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0)
                        prompt_embeddings.append(prompt_embeds)
                    prompt_embeds = torch.cat(prompt_embeddings, dim=0)

                plucker_embeds = []
                for i in range(len(batch['c2ws'])):
                    rays_o, rays_d = compute_rays(batch['c2ws'][i].to(accelerator.device), batch['Ks'][i].to(accelerator.device),
                                                  h=args.video_sample_size, w=args.video_sample_size, device=accelerator.device)
                    o_cross_d = torch.cross(rays_o, rays_d, dim=1)
                    plucker_embed = torch.cat([o_cross_d, rays_d], dim=1).to(combined_latents.dtype)
                    plucker_embeds.append(plucker_embed)
                plucker_embeds = torch.stack(plucker_embeds, dim=0)
                plucker_embeds = rearrange(plucker_embeds, 'b f c h w -> b c f h w')
                plucker_embeds = torch.cat(
                    [torch.repeat_interleave(plucker_embeds[:, :, 0:1], repeats=4, dim=2), plucker_embeds[:, :, 1:]], dim=2
                ).transpose(1, 2).contiguous()
                plucker_embeds = plucker_embeds.view(bsz, (num_frames + 3) // 4, 4, plucker_embeds.shape[2], height, width)
                plucker_embeds = plucker_embeds.transpose(2, 3).contiguous()
                plucker_embeds = plucker_embeds.view(bsz, (num_frames + 3) // 4, plucker_embeds.shape[2] * 4, height, width)
                plucker_embeds = plucker_embeds.transpose(1, 2)
                plucker_embeds = torch.cat([plucker_embeds, plucker_embeds], dim=-1)
                if random.random() < 0.5:
                    plucker_embeds = torch.zeros_like(plucker_embeds)

                # Sanity check
                if epoch == first_epoch and step == 0 and accelerator.is_main_process and args.sanity_check:
                    with torch.no_grad():
                        sanity_check_path = os.path.join(args.output_dir, "sanity_check")
                        os.makedirs(sanity_check_path, exist_ok=True)
                        aggregated_token_list, frames = convert_to_full_token_list(
                            rearrange(iggt_latents[:1], 'b c f h w -> b f h w c'), iggt.aggregator.patch_size)
                        _, depth_map, _, _, _ = decode_iggt_tokens(iggt, aggregated_token_list, frames)
                        adapted_iggt_latents = combined_latents[:1].chunk(2, dim=-1)[1].detach().clone()
                        decoded_iggt_latents = geo_adapter.decode(adapted_iggt_latents).sample
                        aggregated_token_list, frames = convert_to_full_token_list(
                            rearrange(decoded_iggt_latents, 'b c f h w -> b f h w c'), iggt.aggregator.patch_size)
                        _, reconstructed_depth_map, _, _, _ = decode_iggt_tokens(iggt, aggregated_token_list, frames)
                        wan_latents = combined_latents[:1].chunk(2, dim=-1)[0].detach().clone()
                        reconstructed_rgb = wan_vae.decode(wan_latents).sample
                        reconstructed_rgb = rearrange((reconstructed_rgb / 2 + 0.5).clamp(0, 1), 'b c f h w -> b f h w c')
                        video = torch.cat([pixel_values[:1].permute(0, 1, 3, 4, 2), depth_map, reconstructed_rgb, reconstructed_depth_map], dim=-2).cpu()
                        save_videos_grid(rearrange(video, "b f h w c -> b c f h w"), os.path.join(sanity_check_path, "iggt_geo_adapter.mp4"), rescale=False)
                        del aggregated_token_list, frames
                        torch.cuda.empty_cache()

                if ((epoch == first_epoch and step == 0)) and args.sanity_check:
                    if args.use_ema:
                        ema_transformer3d.store(transformer3d.parameters())
                        ema_transformer3d.copy_to(transformer3d.parameters())
                    log_validation_iggt(
                        args, config, iggt, geo_adapter, wan_vae, text_encoder, tokenizer,
                        transformer3d, clip_image_encoder, accelerator, weight_dtype, global_step,
                        num_validations=2, dataset_names=dataset_names, dataset_weights=dataset_weights,
                        dataset_configs=dataset_configs,
                        part_feat_soft_threshold=args.part_feat_soft_threshold,
                        part_feat_hard_threshold=args.part_feat_hard_threshold)
                    if args.use_ema:
                        ema_transformer3d.restore(transformer3d.parameters())

                _, latent_channel, latent_num_frames, latent_height, latent_width = combined_latents.size()
                noise = torch.randn(combined_latents.size(), device=combined_latents.device, generator=torch_rng, dtype=weight_dtype)

                target_shape = (latent_channel, latent_num_frames, latent_width, latent_height)
                seq_len = math.ceil((target_shape[2] * target_shape[3]) /
                                    (accelerator.unwrap_model(transformer3d).config.patch_size[1] *
                                     accelerator.unwrap_model(transformer3d).config.patch_size[2]) * target_shape[1])

                def get_sigmas(timesteps, scheduler, n_dim=4, dtype=torch.float32):
                    sigmas = scheduler.sigmas.to(device=accelerator.device, dtype=dtype)
                    schedule_timesteps = scheduler.timesteps.to(accelerator.device)
                    timesteps = timesteps.to(accelerator.device)
                    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
                    sigma = sigmas[step_indices].flatten()
                    while len(sigma.shape) < n_dim:
                        sigma = sigma.unsqueeze(-1)
                    return sigma

                if not args.uniform_sampling:
                    u = compute_density_for_timestep_sampling(
                        weighting_scheme=args.weighting_scheme, batch_size=bsz,
                        logit_mean=args.logit_mean, logit_std=args.logit_std, mode_scale=args.mode_scale)
                    indices = (u * noise_scheduler.config.num_train_timesteps).long()
                else:
                    indices = idx_sampling(bsz, generator=torch_rng, device=accelerator.device).long().cpu()
                timesteps = noise_scheduler.timesteps[indices].to(device=accelerator.device)

                sigmas = get_sigmas(timesteps, noise_scheduler, n_dim=combined_latents.ndim, dtype=combined_latents.dtype)
                noisy_latents = (1.0 - sigmas) * combined_latents + sigmas * noise
                target = noise - combined_latents

                with torch.cuda.amp.autocast(dtype=weight_dtype):
                    noise_pred = get_noise_pred(transformer3d, noisy_latents, plucker_embeds, timesteps,
                                                prompt_embeds, seq_len, control_latents, clip_context)

                def custom_mse_loss(noise_pred, target, weighting=None, threshold=50):
                    noise_pred = noise_pred.float()
                    target = target.float()
                    diff = noise_pred - target
                    mse_loss = F.mse_loss(noise_pred, target, reduction='none')
                    mask = (diff.abs() <= threshold).float()
                    masked_loss = mse_loss * mask
                    if weighting is not None:
                        masked_loss = masked_loss * weighting
                    return masked_loss.mean()

                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
                diff_loss = custom_mse_loss(noise_pred.float().contiguous(), target.float().contiguous(), weighting.float().contiguous())
                loss = diff_loss.mean()

                # Optional part_feat consistency loss in DiT training
                if args.lambda_part_dit > 0:
                    with torch.no_grad():
                        gt_agg, gt_fr = convert_to_full_token_list(
                            rearrange(iggt_latents, 'b c f h w -> b f h w c'), iggt.aggregator.patch_size)
                        _, _, _, _, part_feat_gt = decode_iggt_tokens(iggt, gt_agg, gt_fr)
                    # Decode denoised geo latents through GeoAdapter → IGGT heads
                    denoised_geo = noisy_latents.chunk(2, dim=-1)[1]  # take geo half
                    decoded = geo_adapter.decode(denoised_geo).sample
                    recon_agg, recon_fr = convert_to_full_token_list(
                        rearrange(decoded, 'b c f h w -> b f h w c'), iggt.aggregator.patch_size)
                    _, _, _, _, part_feat_pred = decode_iggt_tokens(iggt, recon_agg, recon_fr)
                    loss_part_dit = 1.0 - part_feat_cosine_similarity(part_feat_pred, part_feat_gt)
                    loss = loss + args.lambda_part_dit * loss_part_dit
                    accelerator.log({"train/part_feat_loss_dit": loss_part_dit.item()}, step=global_step)

                avg_loss += accelerator.reduce(loss, reduction="mean").item() / args.gradient_accumulation_steps

                if use_deepspeed:
                    max_grad_norm = linear_decay(args.max_grad_norm * args.initial_grad_norm_ratio, args.max_grad_norm,
                                                 args.abnormal_norm_clip_start, global_step)
                    if accelerator.sync_gradients:
                        accelerator.deepspeed_engine_wrapped.engine._config.gradient_clipping = max_grad_norm
                        accelerator.deepspeed_engine_wrapped.engine.optimizer.clip_grad = max_grad_norm
                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    if not use_deepspeed and args.report_model_info and accelerator.is_main_process:
                        max_grad_norm = linear_decay(args.max_grad_norm * args.initial_grad_norm_ratio, args.max_grad_norm,
                                                     args.abnormal_norm_clip_start, global_step)
                        accelerator.clip_grad_norm_(trainable_params, max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                if args.use_ema:
                    ema_transformer3d.step(transformer3d.parameters())
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"loss": avg_loss, "lr": lr_scheduler.get_last_lr()[0]}, step=global_step)
                avg_loss = 0.0

                if global_step % args.checkpointing_and_validation_steps == 0:
                    if accelerator.is_main_process:
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(os.path.join(args.output_dir, "checkpoints"))
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                for removing_checkpoint in checkpoints[0:num_to_remove]:
                                    shutil.rmtree(os.path.join(args.output_dir, "checkpoints", removing_checkpoint))
                    try:
                        save_path = os.path.join(args.output_dir, 'checkpoints', f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")
                    except Exception as e:
                        logger.error(f"Error saving state: {e}")

                    if args.use_ema:
                        ema_transformer3d.store(transformer3d.parameters())
                        ema_transformer3d.copy_to(transformer3d.parameters())
                    log_validation_iggt(
                        args, config, iggt, geo_adapter, wan_vae, text_encoder, tokenizer,
                        transformer3d, clip_image_encoder, accelerator, weight_dtype, global_step,
                        dataset_names=dataset_names, dataset_weights=dataset_weights,
                        dataset_configs=dataset_configs,
                        part_feat_soft_threshold=args.part_feat_soft_threshold,
                        part_feat_hard_threshold=args.part_feat_hard_threshold)
                    if args.use_ema:
                        ema_transformer3d.restore(transformer3d.parameters())

            logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

        # End of epoch validation
        try:
            save_path = os.path.join(args.output_dir, 'checkpoints', f"checkpoint-{global_step}")
            accelerator.save_state(save_path)
            logger.info(f"Saved state to {save_path}")
        except Exception as e:
            logger.error(f"Error saving state: {e}")

        if not args.skip_epoch_end_validation:
            if args.use_ema:
                ema_transformer3d.store(transformer3d.parameters())
                ema_transformer3d.copy_to(transformer3d.parameters())
            log_validation_iggt(
                args, config, iggt, geo_adapter, wan_vae, text_encoder, tokenizer,
                transformer3d, clip_image_encoder, accelerator, weight_dtype, global_step,
                dataset_names=dataset_names, dataset_weights=dataset_weights,
                dataset_configs=dataset_configs,
                part_feat_soft_threshold=args.part_feat_soft_threshold,
                part_feat_hard_threshold=args.part_feat_hard_threshold)
            if args.use_ema:
                ema_transformer3d.restore(transformer3d.parameters())

    # Save final pipeline
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        try:
            save_path = os.path.join(args.output_dir, 'checkpoints', f"checkpoint-last")
            accelerator.save_state(save_path)
            logger.info(f"Saved state to {save_path}")
        except Exception as e:
            logger.error(f"Error saving state: {e}")

        if not args.skip_final_pipeline_save:
            transformer3d_final = WanTransformer3DModel.from_pretrained(os.path.join(save_path, "transformer"))
            pipeline = Gen3RPipeline(
                iggt=accelerator.unwrap_model(iggt).to(weight_dtype),
                geo_adapter=accelerator.unwrap_model(geo_adapter).to(weight_dtype),
                wan_vae=accelerator.unwrap_model(wan_vae).to(weight_dtype),
                text_encoder=accelerator.unwrap_model(text_encoder),
                tokenizer=tokenizer,
                transformer=transformer3d_final,
                scheduler=noise_scheduler,
                clip_image_encoder=clip_image_encoder,
            )
            pipeline.save_pretrained(os.path.join(args.output_dir, "pipelines", 'pipeline-last'))
            logger.info(f"Saved pipeline to {os.path.join(args.output_dir, 'pipelines', 'pipeline-last')}")

    accelerator.end_training()


if __name__ == "__main__":
    main()
