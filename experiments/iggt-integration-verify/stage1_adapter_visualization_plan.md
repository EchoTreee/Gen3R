# Stage 1 Adapter Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for inline execution. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate visual panels comparing frozen IGGT head outputs from original IGGT tokens against Stage 1 adapter reconstructed tokens.

**Architecture:** Keep all new code under `experiments/iggt-integration-verify/`. Put reusable visualization math in a small helper module, then build a script that loads the selected Stage 1 adapter, runs one or two fixed validation samples, and writes PNG panels plus JSON metrics.

**Tech Stack:** Python, PyTorch, NumPy, sklearn PCA, PIL/imageio, existing Gen3R/IGGT modules.

---

### Task 1: Visualization Helpers

**Files:**
- Create: `experiments/iggt-integration-verify/stage1_adapter_viz_utils.py`
- Create: `experiments/iggt-integration-verify/test_stage1_adapter_viz_utils.py`

- [ ] Write tests for joint PCA normalization, cosine similarity maps, and panel image assembly.
- [ ] Implement helper functions without importing heavy model code.
- [ ] Verify with `python -m unittest experiments/iggt-integration-verify/test_stage1_adapter_viz_utils.py`.

### Task 2: Adapter-vs-IGGT Script

**Files:**
- Create: `experiments/iggt-integration-verify/visualize_stage1_adapter_vs_iggt.py`

- [ ] Load `IGGTGeometryAdapterTrainer` with the selected `geo_adapter.safetensors`.
- [ ] Build a fixed RealEstate10K validation dataloader using existing dataset utilities.
- [ ] For each sample, run original IGGT tokens and adapter reconstructed tokens through the same frozen camera/depth/point/part heads.
- [ ] Generate one panel per selected frame with input RGB, depth comparison, point norm comparison, part PCA comparison, and confidence comparison.
- [ ] Write `stage1_adapter_vs_iggt_metrics.json`.

### Task 3: Run and Record Evidence

**Files:**
- Update: `experiments/iggt-integration-verify/ds_report.md`

- [ ] Run a one-sample visualization command.
- [ ] Confirm PNG panels and metrics JSON exist and are non-empty.
- [ ] Update the report and regenerate the review pack.
