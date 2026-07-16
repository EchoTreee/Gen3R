#!/bin/bash

export PATH=/workspace/miniconda3/envs/gen3r/bin:$PATH
export TOKENIZERS_PARALLELISM=false
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export NCCL_DEBUG=ERROR
export CUDA_HOME=/workspace/miniconda3/envs/gen3r
export LD_LIBRARY_PATH=/workspace/miniconda3/envs/gen3r/lib:$LD_LIBRARY_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /workspace/projects/Gen3R/.worktrees/gen3r-baseline-worktree

/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
    --dataset_path /workspace/projects/Gen3R/datasets/InsScene-15K/InsScene-15K/train_videos_dirs.txt \
    --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
    --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
    --video_sample_size 560 \
    --video_sample_stride 4 \
    --video_sample_n_frames 9 \
    --train_batch_size 1 \
    --accumulate_grad_batches 8 \
    --dataloader_num_workers 2 \
    --num_train_epochs 10 \
    --learning_rate 1e-5 \
    --seed 42 \
    --output_dir ./output/geo_adapter_iggt \
    --report_to tensorboard \
    --lambda_part 0.05 \
    --resume_from output/geo_adapter_iggt/lightning_logs/version_7/checkpoints/epoch=5-step=1098.ckpt \
    2>&1 | tee /workspace/tmp/training_stage1.log

echo "Training finished or interrupted."
