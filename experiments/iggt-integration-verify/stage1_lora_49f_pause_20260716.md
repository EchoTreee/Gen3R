# Stage 1 LoRA 49F Pause Record - 2026-07-16

## Decision

Pause the current Stage 1 GeometryAdapter LoRA training because the observed
loss curve and fixed-sample validation artifacts suggest the attention-LoRA
setting is close to a low-improvement plateau.

## Last Safe Resume Point

Use this checkpoint to resume later:

```text
output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_10epoch_wandb/ckpt_diffusers/checkpoint-18806
```

The current relaunch run also contains:

```text
output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_resume_from18806_wandb/ckpt_diffusers/checkpoint-0
```

That checkpoint was created at validation start after loading `checkpoint-18806`
as `--geo_adapter_lora_path`, so it is equivalent to the safe resume point for
practical continuation.

## Interrupted Relaunch Run

Relaunch script:

```text
experiments/iggt-integration-verify/run_stage1_lora_attention_49f_stochastic_part_resume_from18806_wandb.sh
```

Relaunch output:

```text
output/geo_adapter_iggt_official_base_lora_attention_49f_stochastic_part_resume_from18806_wandb
```

Relaunch log:

```text
experiments/iggt-integration-verify/logs/stage1_lora_attention_49f_stochastic_part_resume_from18806_wandb.relaunch.log
```

Observed progress before pause:

```text
Epoch 0: about 5782 / 75220 micro-batches
gradient accumulation: 8
approx optimizer steps after relaunch: 722
```

This partial progress was not safely checkpointed. The training script saves
LoRA checkpoints at `on_validation_epoch_start`, and the next validation would
have occurred at about `0.2 epoch` / `15044` micro-batches. Since that was still
far away, the reliable resume point remains `checkpoint-18806` / relaunch
`checkpoint-0`.

## Training Setting

```text
official Gen3R GeometryAdapter base:
  /workspace/projects/Gen3R/checkpoints/geo_adapter

IGGT checkpoint:
  /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth

datasets:
  DL3DV=/mnt/project/qiyuheng/Gen3R/datasets/processed/dl3dv
  RealEstate10K=/mnt/project/qiyuheng/Gen3R/datasets/RealEstate10K

frames:
  49

resolution:
  560

stride:
  4

batch:
  train_batch_size=1
  accumulate_grad_batches=8

LoRA:
  --geo_adapter_lora
  --geo_adapter_lora_rank 8
  --geo_adapter_lora_alpha 16
  --geo_adapter_lora_targets attention

part supervision:
  --lambda_part 1.0
  --part_loss_chunks_per_step 1
  --enable_part_head_val

validation:
  val_check_interval=0.2
  limit_val_batches=1
  --skip_validation_videos
  --skip_point_cloud_val
```
