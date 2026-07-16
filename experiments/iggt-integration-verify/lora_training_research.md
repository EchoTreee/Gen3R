# LoRA Training Research Notes for IGGT -> Gen3R GeometryAdapter

## Motivation

The current Stage 1 adapter behaves like a VAE-style geometry token autoencoder:

```text
IGGT selected tokens -> GeometryAdapter encoder -> latent bottleneck -> GeometryAdapter decoder -> frozen IGGT heads/losses
```

Pure attention LoRA is a reasonable low-cost baseline, but it may be too weak when the mismatch is in local geometry compression, temporal compression, or decoder reconstruction. Full Conv3D LoRA has more capacity but already OOMs in the 49-frame full-part setting. The useful search space is therefore targeted LoRA rather than `attention` vs `all_conv3d`.

## Related LoRA Patterns

| Pattern | Evidence | Relevance to this project |
|---|---|---|
| Classic LoRA | Hu et al. introduce low-rank trainable updates while freezing pretrained weights. | Supports freezing official Gen3R GeometryAdapter and training only small adaptation branches. |
| Diffusion attention LoRA | Diffusers documents LoRA fine-tuning for Stable Diffusion attention processors. | Good baseline: low VRAM, mature, easy to explain. |
| LoCon / convolution LoRA | LoCon extends LoRA-style adaptation into convolution layers. | GeometryAdapter is conv-heavy; local geometry may need conv-path adaptation. |
| LyCORIS | Provides LoRA/LoCon/LoHa/LoKr style PEFT variants for image diffusion. | Community practice moved beyond attention-only when image detail/style capacity was insufficient. |
| Block-wise LoRA | Block-wise allocation argues that adaptation capacity need not be applied uniformly to all layers. | Supports targeted LoRA around bottleneck and selected reconstruction blocks. |
| Conv-LoRA for SAM | Vision foundation model adaptation using convolutional LoRA. | Supports convolutional/local spatial adaptation for dense prediction settings. |

Sources:

- LoRA: https://arxiv.org/abs/2106.09685
- Hugging Face Diffusers LoRA: https://huggingface.co/blog/lora
- LoCon: https://github.com/KohakuBlueleaf/LoCon
- LyCORIS: https://github.com/KohakuBlueleaf/LyCORIS
- Block-wise LoRA: https://arxiv.org/abs/2403.07500
- Conv-LoRA: https://openreview.net/forum?id=ezscMer8L0

## Candidate Settings

| Name | LoRA targets | Expected capacity | Expected VRAM | Status |
|---|---|---:|---:|---|
| Attention LoRA | `attention` | Low | Low | 49f stochastic part passed |
| All Conv LoRA | `attention,all_conv3d` or `all_conv3d` | High | High | 49f full part OOMs earlier |
| IO LoRA | `io` | Medium | Medium | Implemented, but includes high-res decoder head |
| Bottleneck LoRA | `bottleneck` | Medium-low | Lower than all conv | Added for 49f stochastic-part preflight |
| Targeted LoRA | `attention,bottleneck` | Medium | Medium | Natural next ablation after bottleneck-only |

## Bottleneck Target Definition

The new `bottleneck` target intentionally avoids high-resolution decoder output layers:

```text
model.encoder.head.2
model.conv1
model.conv2
model.decoder.conv1
```

These modules sit around the compressed latent space:

```text
encoder output -> conv1(mu/logvar) -> sampled latent -> conv2 -> decoder input
```

This tests whether a small low-rank residual near the latent manifold can adapt official Gen3R GeometryAdapter to IGGT tokens without the activation cost of all-conv LoRA.

## Evaluation Plan

1. Run `49f + official base + bottleneck LoRA + stochastic part` for 20 optimizer steps.
2. Compare against the existing `49f + official base + attention LoRA + stochastic part` preflight.
3. Produce the same visualization panels:
   - RGB
   - IGGT vs adapter depth
   - IGGT vs adapter point norm
   - IGGT vs adapter part PCA
   - part cosine
   - confidence maps
4. If bottleneck-only is stable but weak, test `attention,bottleneck` as the next targeted LoRA setting.
