# Stage 2 Official-Standard IGGT Plan

## Objective

Align Stage 2 DiT training with the official Gen3R Stage 2 launcher as closely as possible while keeping the IGGT adapter and PartHead supervision path.

## Official Stage 2 Settings To Match

From official `train_dit.sh`:

- 49 frames
- 560 resolution
- stride 2
- train batch size 4
- gradient accumulation 2
- effective batch 8
- 7 epochs
- DeepSpeed enabled in the official launcher, but disabled for the first local single-GPU preflight to reduce configuration variables.
- bf16
- gradient checkpointing enabled
- learning rate 1e-5
- checkpoint + validation every 50 optimizer steps
- `trainable_modules "."` (effectively full transformer training)

## IGGT-Specific Differences Kept

- Use `train_dit_iggt.py` rather than official `train_dit.py`.
- Use IGGT checkpoint: `/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth`.
- Use Stage 1 IGGT adapter checkpoint:
  `output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_8000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors`.
- Use explicit DL3DV + RealEstate10K dataset roots.
- Keep `lambda_part_dit=0.1` for semantic consistency.

## Scripts

1. `run_stage2_official_standard_preflight.sh`
   - 20 optimizer steps
   - official-like shape: 49f, stride=2, batch=4, grad_acc=2, trainable_modules `.`, no DeepSpeed for the first local single-GPU check
   - checkpoint/validation at step 20
   - must pass before any long run

2. `run_stage2_official_standard_full.sh`
   - 7 epochs encoded as 65,821 max steps for the current 75,220-sample dataset and effective batch 8
   - checkpoint/validation every 50 steps
   - run only after preflight passes

## Stop / Fallback Rules

- If no-DeepSpeed preflight OOMs from optimizer/gradient state, retry with DeepSpeed ZeRO/offload before reducing the training target.
- If preflight OOMs at batch=4, retry with batch=1 and grad_acc=8 while keeping effective batch 8.
- If full transformer training OOMs, retry with partial modules: `cross_attn ffn head.head`.
- If validation fails, do not continue full run until validation artifacts and metrics are fixed.


## Preflight Result Update: batch=4 no-DeepSpeed

`run_stage2_official_standard_preflight.sh` failed before the first optimizer step. Validation itself completed for 2 samples with part_feat cosine values 0.8562 and 0.8788, but the first training micro-batch OOMed in `decode_iggt_tokens -> part_head -> cross_attention_1` while computing `lambda_part_dit` semantic supervision.

Because the OOM occurs in PartHead activation/feature computation, not optimizer state, DeepSpeed is unlikely to be the first fix for this exact failure. The next fallback keeps official 49f, stride=2, effective batch=8, full transformer training, and `lambda_part_dit=0.1`, but changes micro-batch from `batch=4, grad_acc=2` to `batch=1, grad_acc=8`.

Fallback script:

- `run_stage2_official_standard_preflight_b1ga8.sh`

## Preflight Result Update: batch=1 grad_acc=8 no-DeepSpeed

`run_stage2_official_standard_preflight_b1ga8_rerun.sh` passed end to end.

Settings preserved from the official-standard target:

- 49 frames
- 560 resolution
- stride 2
- effective batch 8
- full transformer training via `trainable_modules "."`
- bf16
- gradient checkpointing
- `lambda_part_dit=0.1`
- Stage 1 adapter checkpoint:
  `output/geo_adapter_iggt_21f_parthead_dl3dv_re10k_8000/ckpt_diffusers/checkpoint-2000/geo_adapter.safetensors`

Local feasibility changes:

- micro-batch changed from official `train_batch_size=4, gradient_accumulation_steps=2` to `train_batch_size=1, gradient_accumulation_steps=8`
- DeepSpeed remains disabled for this single-GPU preflight

Evidence:

- log: `experiments/iggt-integration-verify/logs/stage2_official_standard_preflight_b1ga8_rerun.log`
- output: `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun`
- exit status: `0`
- runtime: `1:07:17` for 20 optimizer steps
- training progress reached `20/20`
- final logged `step_loss=0.0802`
- validation at step 20 completed with `part_feat_cos_sim=0.8561`
- checkpoints saved:
  - `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-20`
  - `output/dit_iggt_stage2_official_standard_preflight_b1ga8_rerun/checkpoints/checkpoint-last`

Decision implication:

- The official micro-batch shape `batch=4, grad_acc=2` is not feasible on this card with current IGGT PartHead semantic supervision.
- The `batch=1, grad_acc=8` fallback is feasible and preserves the official effective batch size.
- Use `batch=1, grad_acc=8` as the current Stage 2 long-run candidate unless the PartHead activation path is optimized or DeepSpeed is reintroduced for a separate comparison.
