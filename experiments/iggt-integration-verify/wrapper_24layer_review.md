# Review: 4-layer adapter tokens wrapped as 24-layer IGGT token list

## Verdict

No blocking issue found for the current setting `[4, 11, 17, 23]`.

The adapter still trains only 4 selected IGGT layers plus one camera token chunk. The 24-element list is an interface compatibility wrapper for IGGT heads.

## Evidence

Current adapter input creation in `train_geo_adapter_iggt.py`:

- IGGT aggregator returns full token list.
- Training selects only `self.intermediate_layer_idx`.
- The selected 4 image-token chunks plus camera-token chunk are concatenated into 10240 channels.

Current reconstructed wrapper in `gen3r/utils/common_utils.py`:

- `convert_to_full_token_list()` returns a 24-element list.
- Layers in `[4, 11, 17, 23]` contain reconstructed patch tokens.
- Other layers point to a shared zero placeholder.

Static head review:

- `gen3r/models/iggt/dpt_head.py` reads only `self.intermediate_layer_idx`.
- `gen3r/models/iggt/adaptor.py::GeoProjector` reads only `self.intermediate_layer_idx`.
- `gen3r/models/iggt/adaptor.py::SamProjector` reads only `self.intermediate_layer_idx`.
- `gen3r/models/vggt/heads/camera_head.py` reads `aggregated_tokens_list[-1]`, which is layer 23 in the current 24-list.
- `gen3r/models/iggt/part_head.py` consumes SamProjector feature maps, not the 24-layer token list directly.

Lightweight dummy verification:

- wrapper length: 24
- selected layer patch-token mapping: PASS for 4, 11, 17, 23
- unused layers share one placeholder: PASS
- final layer camera token matches expected camera chunk: PASS

## Non-blocking concerns

1. `train_geo_adapter_iggt.py::_build_gt_token_list()` has a dead branch:

```python
elif i == self.intermediate_layer_idx[-1]:
```

It is unreachable because the preceding `if i in self.intermediate_layer_idx` already catches the last selected layer. This is not currently harmful, but it should be cleaned up later.

2. The wrapper assumes the final camera-readable layer is index 23, because `CameraHead` reads `aggregated_tokens_list[-1]`. This is fine for current `[4, 11, 17, 23]`, but if `intermediate_layer_idx` is changed later and no longer includes 23, camera supervision would silently read a zero placeholder.

3. Non-last selected layers also receive repeated camera/register tokens. Current depth/point/Sam heads slice from `patch_start_idx`, so these camera/register tokens are ignored. This is not currently harmful, but it differs slightly from the official VGGT helper style, where only the last selected layer carries camera tokens.

## Recommendation

Keep the 24-list wrapper. It is not the cause of the current OOM.

If hardening is desired, add an assertion near trainer initialization:

```python
assert self.intermediate_layer_idx[-1] == 23
```

or make the camera layer explicit rather than relying on `aggregated_tokens_list[-1]`.
