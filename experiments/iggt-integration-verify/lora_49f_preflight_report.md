# 49f Stage1 LoRA Preflight Report

## Settings

Both runs use the official Gen3R GeometryAdapter checkpoint as the frozen base:

```text
/workspace/projects/Gen3R/checkpoints/geo_adapter
```

Common training settings:

| Item | Value |
|---|---|
| Frames | 49 |
| Stride | 4 |
| Batch size | 1 |
| Gradient accumulation | 8 |
| Dataset roots | DL3DV + RealEstate10K |
| Part supervision | stochastic part, 1 frame chunk per micro-step |
| `lambda_part` | 1.0 |
| Optimizer steps | 20 |
| Micro-batches | 160 |

## LoRA Variants

| Variant | Targets | Wrapped modules | Trainable params | Runtime |
|---|---|---:|---:|---:|
| Attention LoRA | `attention` | 4 | 12.3K | previous 20-step preflight passed |
| Bottleneck LoRA | `bottleneck` | 4 | 33.2K | 20m30s, passed |

The new bottleneck target wraps:

```text
model.encoder.head.2
model.conv1
model.conv2
model.decoder.conv1
```

## Visualization Metrics

Same RealEstate10K test sample, 49 frames, panels saved for frames 0/24/48.

| Variant | Depth MAE ↓ | Point L2 ↓ | Part cosine ↑ | Confidence MAE ↓ |
|---|---:|---:|---:|---:|
| Attention LoRA | 0.005961 | 0.012354 | 0.889547 | 2.577004 |
| Bottleneck LoRA | 0.064172 | 0.112830 | 0.848964 | 3.482216 |

## Artifacts

Attention panels:

```text
experiments/iggt-integration-verify/artifacts/stage1_adapter_vs_iggt_lora_attention_49f_preflight/
```

Bottleneck panels:

```text
experiments/iggt-integration-verify/artifacts/stage1_adapter_vs_iggt_lora_bottleneck_49f_preflight/
```

Side-by-side comparison panels:

```text
experiments/iggt-integration-verify/artifacts/stage1_adapter_vs_iggt_lora_attention_vs_bottleneck_49f_preflight/
```

Metrics:

```text
experiments/iggt-integration-verify/metrics/stage1_lora_attention_vs_bottleneck_49f_preflight_comparison.json
```

## Interpretation

Bottleneck-only LoRA is technically feasible at 49 frames with stochastic part supervision, but the 20-step visual metrics are worse than attention LoRA. This suggests that replacing attention LoRA with bottleneck-only is not a good mainline choice.

The more useful next targeted setting is:

```text
attention,bottleneck
```

That keeps the stable attention adaptation path while adding low-rank capacity around the latent compression interface.
