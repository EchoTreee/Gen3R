# Stage 1 Memory Profile: Official Gen3R vs IGGT Adapter

## Official source checked

- Repository: https://github.com/EchoTreee/Gen3R
- HEAD checked: `1df25b63a8de618a0568924dc2e6dfb43e925039`
- Official Stage 1 script: `/tmp/official_gen3r/train_geo_adapter_pl.py`
- Official launcher: `/tmp/official_gen3r/train_geo_adapter_pl.sh`

Official launcher uses:

```bash
--use_deepspeed
--video_sample_size 560
--video_sample_stride 2
--video_sample_n_frames 49
--train_batch_size 1
--accumulate_grad_batches 8
--num_train_epochs 10
```

## Important implementation difference

Official Stage 1 uses `VGGT`:

```python
self.vggt = VGGT.from_pretrained(args.vggt_path)
self.aggregator = self.vggt.aggregator
self.depth_head = self.vggt.depth_head
self.point_head = self.vggt.point_head
self.camera_head = self.vggt.camera_head
```

Current IGGT Stage 1 uses `IGGT`:

```python
self.iggt = IGGT.from_pretrained(args.iggt_path)
self.aggregator = self.iggt.aggregator
self.depth_head = self.iggt.depth_head
self.point_head = self.iggt.point_head  # use_point_feat=True, returns 3-tuple
self.part_adaptor = self.iggt.part_adaptor
self.part_head = self.iggt.part_head
```

This means `lambda_part=0` does not fully reproduce the official Stage 1 path. In the current IGGT script, reconstructed `point_head` still returns `reconstructed_point_feat` even when PartHead loss is disabled:

```python
reconstructed_point_map, _, reconstructed_point_feat = self.point_head(...)
```

The IGGT DPT head stores chunk feature maps when `use_point_feat=True`:

```python
all_out2.append(chunk_out2)
all_out3.append(chunk_out3)
all_out4.append(chunk_out4)
```

Official VGGT Stage 1 point head does not return these PartHead feature maps.

## One-batch memory profile

All measurements below are from one bf16 autocast training batch on the current single RTX PRO 6000 Blackwell GPU, `video_sample_size=560`, batch=1, grad accumulation irrelevant for a single micro-step.

| Case | Result | Peak allocated | Main failure / peak location |
|---|---:|---:|---|
| 21f, `lambda_part=0`, no PartHead validation | PASS | 51.63 GB | `reconstructed_geometry_heads` / before backward |
| 25f, `lambda_part=0`, no PartHead validation | PASS | 59.86 GB | `reconstructed_geometry_heads` / before backward |
| 49f, `lambda_part=0`, no PartHead validation | OOM | 93.31 GB before failure | reconstructed IGGT `point_head`, DPT upsample |
| 21f, `lambda_part=0.5`, PartHead enabled | PASS | 85.65 GB | `after_part_head_pred` |
| 25f, `lambda_part=0.5`, PartHead enabled | OOM | 94.02 GB before failure | `part_head.window_self_atten` |

## Interpretation

The 49f OOM is not caused solely by PartHead. The current IGGT adapter path already OOMs at 49f with `lambda_part=0`.

The main reason is that the current IGGT path is not equivalent to official VGGT Stage 1:

1. It uses IGGT heads rather than VGGT heads.
2. The IGGT point head is configured with `use_point_feat=True` and returns/stores multi-scale point features.
3. Those point features are computed even when `lambda_part=0`, because the training code always unpacks `reconstructed_point_feat`.
4. PartHead then adds a separate large memory increase: 21f rises from 51.63 GB to 85.65 GB.

So the accurate statement is:

- Official Gen3R Stage 1 49f can run because it is VGGT-based and does not carry IGGT PartHead feature outputs.
- Current IGGT Stage 1 without PartHead is already heavier and fails at 49f in the reconstructed point head.
- Enabling PartHead adds roughly 34 GB peak memory at 21f, which explains why 25f + PartHead OOMs.

## Recommended next technical check

To test whether 49f can run without semantic supervision in the IGGT script, add an ablation where `point_head` does not return point features when `lambda_part <= 0` and `enable_part_head_val=False`. If IGGT supports toggling `use_point_feat`, this should be the first ablation. If not, instantiate or call a no-feature point head path for geometry-only Stage 1.
