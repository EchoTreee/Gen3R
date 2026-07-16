# Stage1 LoRA 49f 1epoch Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run a rigorous Stage 1 GeometryAdapter training using the latest verified feasible method, with standard-ish 1 epoch scheduling, wandb loss logging, periodic validation, intermediate static visual artifacts, and time-cost records.

**Architecture:** Use the official Gen3R GeometryAdapter as the frozen base and train only attention LoRA adapters with 49-frame inputs. Keep geometry losses on all 49 frames and use stochastic part supervision to fit on the single 94GB GPU. Let the existing Lightning validation loop run at `val_check_interval=0.2`, producing roughly five validation/checkpoint intervals during one epoch. For Stage 1, skip MP4 validation videos and keep PNG-style feature/depth/part artifacts plus scalar metrics.

**Tech Stack:** Bash, PyTorch Lightning, wandb offline logging, existing `train_geo_adapter_iggt.py`, existing `visualize_stage1_adapter_vs_iggt.py`.

---

### Task 1: Create Main Training Script

**Files:**
- Create: `experiments/iggt-integration-verify/run_stage1_lora_attention_49f_stochastic_part_1epoch_wandb.sh`

- [ ] **Step 1: Write the script**

Create a bash script that runs:

```bash
/workspace/miniconda3/envs/gen3r/bin/python -u train_geo_adapter_iggt.py \
  --dataset_roots "DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv,RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K" \
  --iggt_path /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth \
  --wan_vae_path /workspace/projects/Gen3R/checkpoints/wan_vae \
  --video_sample_size 560 --video_sample_stride 4 --video_sample_n_frames 49 \
  --train_batch_size 1 --accumulate_grad_batches 8 --dataloader_num_workers 2 \
  --num_train_epochs 1 --max_train_steps 9403 --learning_rate 1e-4 --seed 42 \
  --checkpoint_path /workspace/projects/Gen3R/checkpoints/geo_adapter \
  --output_dir output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_1epoch_wandb \
  --report_to wandb \
  --limit_val_batches 1 \
  --lambda_part 1.0 --enable_part_head_val --frames_chunk_size 1 --part_loss_chunks_per_step 1 \
  --skip_point_cloud_val \
  --geo_adapter_lora --geo_adapter_lora_rank 8 --geo_adapter_lora_alpha 16 \
  --geo_adapter_lora_dropout 0.0 --geo_adapter_lora_targets attention
```

The script must export:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
WANDB_MODE=offline
WANDB_PROJECT=gen3r-stage1
WANDB_NAME=stage1_lora_attention_49f_stochastic_part_1epoch
WANDB_DIR=output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_1epoch_wandb/wandb
```

- [ ] **Step 2: Include audit logging**

The script must write:

```text
experiments/iggt-integration-verify/logs/stage1_lora_attention_49f_stochastic_part_1epoch_wandb.log
experiments/iggt-integration-verify/metrics/stage1_lora_attention_49f_stochastic_part_1epoch_start.json
```

The start JSON must record `started_utc`, output path, max steps, expected validation cadence, dataset roots, LoRA targets, and wandb mode.

- [ ] **Step 3: Run syntax check**

Run:

```bash
bash -n experiments/iggt-integration-verify/run_stage1_lora_attention_49f_stochastic_part_1epoch_wandb.sh
```

Expected: exit code 0.

### Task 2: Create Monitor Script

**Files:**
- Create: `experiments/iggt-integration-verify/monitor_stage1_lora_attention_49f_1epoch.sh`

- [ ] **Step 1: Write the script**

Create a bash script that prints:

```text
UTC time
training PID if present
nvidia-smi summary
last 80 lines of training log
checkpoint directories under output/.../ckpt_diffusers
validation artifact count under output/.../validations
wandb offline run directories
```

- [ ] **Step 2: Run syntax check**

Run:

```bash
bash -n experiments/iggt-integration-verify/monitor_stage1_lora_attention_49f_1epoch.sh
```

Expected: exit code 0.

### Task 3: Launch Training

**Files:**
- Runtime output: `output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_1epoch_wandb/`
- Runtime log: `experiments/iggt-integration-verify/logs/stage1_lora_attention_49f_stochastic_part_1epoch_wandb.log`

- [ ] **Step 1: Confirm GPU is free**

Run:

```bash
nvidia-smi
```

Expected: no large training process is using the GPU.

- [ ] **Step 2: Launch detached training**

Run:

```bash
nohup bash experiments/iggt-integration-verify/run_stage1_lora_attention_49f_stochastic_part_1epoch_wandb.sh \
  > experiments/iggt-integration-verify/logs/stage1_lora_attention_49f_stochastic_part_1epoch_wandb.launcher.log 2>&1 &
echo $! > experiments/iggt-integration-verify/logs/stage1_lora_attention_49f_stochastic_part_1epoch_wandb.pid
```

- [ ] **Step 3: Verify startup**

Run:

```bash
bash experiments/iggt-integration-verify/monitor_stage1_lora_attention_49f_1epoch.sh
```

Expected: PID exists, GPU memory rises during training, log shows model loading or training progress.

### Task 4: Evidence Review During Training

**Files:**
- Read: `experiments/iggt-integration-verify/logs/stage1_lora_attention_49f_stochastic_part_1epoch_wandb.log`
- Read: `output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_1epoch_wandb/validations/`
- Read: `output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_1epoch_wandb/ckpt_diffusers/`

- [ ] **Step 1: At each validation checkpoint, record evidence**

Use monitor output to record:

```text
checkpoint step
validation loss values from log/wandb
artifact count
wall-clock time since start
GPU memory from nvidia-smi during nearby training
```

- [ ] **Step 2: After checkpoints are produced, run dedicated panel visualization if needed**

Use:

```bash
/workspace/miniconda3/envs/gen3r/bin/python -u experiments/iggt-integration-verify/visualize_stage1_adapter_vs_iggt.py \
  --adapter_path /workspace/projects/Gen3R/checkpoints/geo_adapter \
  --geo_adapter_lora \
  --geo_adapter_lora_path output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_1epoch_wandb/ckpt_diffusers/checkpoint-STEP \
  --geo_adapter_lora_rank 8 --geo_adapter_lora_alpha 16 --geo_adapter_lora_dropout 0.0 \
  --geo_adapter_lora_targets attention \
  --video_sample_n_frames 49 --video_sample_stride 4 --video_sample_size 560 \
  --frames_chunk_size 1 --frame_indices 0,24,48 \
  --output_dir experiments/iggt-integration-verify/artifacts/stage1_lora_attention_49f_1epoch_checkpoint_STEP \
  --metrics_path experiments/iggt-integration-verify/metrics/stage1_lora_attention_49f_1epoch_checkpoint_STEP_visualization_metrics.json
```

Replace `STEP` with the checkpoint number.

### Task 5: Final Report

**Files:**
- Create: `experiments/iggt-integration-verify/stage1_lora_attention_49f_1epoch_report.md`

- [ ] **Step 1: Summarize final training evidence**

Report:

```text
total runtime
steps completed
validation checkpoints
best validation step
loss trend
part cosine trend
visualization paths
wandb offline directory
checkpoint paths
```

- [ ] **Step 2: Decide next action**

Choose one:

```text
ACCEPT_STAGE1_FOR_STAGE2
NEEDS_MORE_STAGE1_STEPS
NEEDS_TARGETED_LORA_ABLATION
NEEDS_FIX
```

Base the decision on validation metrics and visual panels, not just training loss.
