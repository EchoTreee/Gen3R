# 方案：在 Gen3R 中用 IGGT 替换 VGGT 以实现语义 3D 重建

## 背景

Gen3R 通过 flow-matching 扩散管线将稀疏多视图图像转换为稠密新视图（RGB、深度图、点云图、相机参数）。它使用冻结的 VGGT 模型提供几何 token，这些 token 经过 GeometryAdapter（3D VAE）压缩后与 WanVAE 的 RGB latent 沿宽度拼接，再由 WanTransformer3D（DiT）处理。当前管线输出几何信息，但不包含语义/实例分割。

IGGT 是 VGGT 的扩展，增加了 **SamProjector**（token → 多尺度特征图）和 **PartHead**（输出 8 维逐像素实例特征 `part_feat`），这些特征可通过聚类转化为分割掩码。IGGT 使用与 VGGT 相同的 Aggregator 主干网络。

**目标**：在 Gen3R 管线中用 IGGT 替换 VGGT，使生成的稠密视图包含逐像素实例特征（`part_feat`），从而支持 3DGS 语义场重建。

## 关键架构洞察

在 Gen3R 中，几何 token 的流程为：`Aggregator → tokens → GeometryAdapter.encode → latents → Diffusion → GeometryAdapter.decode → 重建 tokens → Heads`。PartHead 和 SamProjector 需要基于**重建后的 token**（VAE 解码后）运行，而非原始 aggregator token。由于 GeometryAdapter 经过训练可以忠实重建 VGGT token，重建后的 token 应携带足够的信息供 PartHead 生成有意义的实例特征。

### 修改后的数据流：
```
输入图像 [B, F, 3, H, W]
  │
  ├─→ IGGT.aggregator() → tokens（与 VGGT 相同）
  │     └─→ GeometryAdapter.encode → geo_latents [B,16,f,70,70]
  │
  ├─→ WanVAE.encode() → rgb_latents [B,16,f,70,70]
  │
  └─→ 拼接 [B,16,f,70,140] → Diffusion → 去噪结果 → 拆分
        │
        ├─→ WanVAE.decode → RGB [B,F,H,W,3]
        │
        └─→ GeometryAdapter.decode → 重建的 tokens
              │
              ├─→ CameraHead → 相机位姿
              ├─→ DepthHead → 深度图
              ├─→ PointHead (use_point_feat=True) → 点云图 + point_feat (out2,out3,out4)
              ├─→ SamProjector(tokens, 生成的RGB) → 特征图 {res1,res2,res3,res4}
              └─→ PartHead(特征图, point_feat) → part_feat [B,F,8,H,W]
                    └─→ 聚类后处理 → 分割掩码
```

## 实施步骤

### 步骤 1：为 Gen3R 创建 IGGT 模型封装

**新建文件：**
- `gen3r/models/iggt/__init__.py`
- `gen3r/models/iggt/models/__init__.py`
- `gen3r/models/iggt/models/iggt.py` — IGGT 类，继承 Gen3R 的 VGGT 或独立实现，添加 SamProjector + PartHead
- `gen3r/models/iggt/heads/__init__.py`
- `gen3r/models/iggt/heads/part_head.py` — 从 IGGT_official 适配
- `gen3r/models/iggt/heads/adaptor.py` — SamProjector + Projects，从 IGGT_official 适配
- `gen3r/models/iggt/heads/dpt_head.py` — 扩展 DPTHead，支持 `use_point_feat`（或修改现有实现）

关键设计决策：
- 复用 `gen3r/models/vggt/` 中现有的 Aggregator、CameraHead、DepthHead
- 从 `IGGT_official/iggt/heads/` 复制 PartHead 和 SamProjector（移除 detectron2 和 sam2 依赖）
- 修改 PointHead（DPTHead）以支持 `use_point_feat=True`，使其在返回预测结果的同时返回中间融合特征 `(out2, out3, out4)`
- IGGT 封装从 `/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth` 加载权重

### 步骤 2：修改 `gen3r/models/__init__.py`

在现有 VGGT 导入旁添加 IGGT 导入。

### 步骤 3：修改 `gen3r/pipeline/pipeline_gen3r.py`

**`decode_latents()` 方法**（第 438-465 行）：
- 通过 `convert_to_token_list()` 重建 token 并运行现有 heads 后：
  a. 使用 `use_point_feat=True` 运行 IGGT 的 PointHead 以获取 `point_feat` 中间特征
  b. 在重建 token + 生成的 RGB 上运行 IGGT 的 SamProjector 以获取特征图
  c. 使用特征图 + point_feat 运行 PartHead 以获取 `part_feat`
- 将 `part_feat` 添加到结果字典中

**`from_pretrained()` 方法**（第 230-252 行）：
- 支持加载 IGGT 替代 VGGT（通过新参数或配置切换）

**`__init__()` 方法**：
- 将 `iggt` 作为可选组件添加，与 `vggt` 并列
- 保持与纯 VGGT 模式的向后兼容

### 步骤 4：修改 `gen3r/utils/common_utils.py`

**`convert_to_token_list()` 函数**（第 116-131 行）：
- 更新以返回与 SamProjector 兼容的格式（需要按正确索引 [4,11,17,23] 访问各层）
- 可能需要新增函数 `convert_to_full_token_list()`，创建 24 元素列表，在正确位置放置重建的各层

### 步骤 5：创建分割后处理工具

**新建文件：`gen3r/utils/seg_utils.py`**：
- `normalize_part_features(part_feat)` — L2 归一化
- `apply_pca_colormap(part_feat)` — PCA 可视化（来自 IGGT misc.py）
- `cluster_features_to_masks(part_feat, eps, min_samples, min_cluster_size)` — HDBSCAN 聚类
- `knn_smooth_features(world_points, part_feat, k=20)` — 3D KNN 平滑（需要 torch_geometric，或使用 faiss 实现）

### 步骤 6：更新训练代码

**`train_dit.py`**：
- 将 VGGT 加载替换为 IGGT 加载（第 1038-1054 行）
- IGGT aggregator 保持冻结（与 VGGT 相同）
- 扩散训练目标无需更改（分割仅来自 PartHead 推理）
- **可选**：如果需要为 IGGT token 重新训练 GeometryAdapter，更新 `train_geo_adapter_pl.py`

**`gen3r/config/gen3r.yaml`**：
- 无需更改（latent 维度相同）

### 步骤 7：更新推理脚本

**`infer.py`**：
- 添加 `--use_iggt` 标志以在 VGGT 和 IGGT 之间切换
- 将 `part_feat` 与其他输出一起保存为 `.pt` 张量
- 可选地运行聚类并保存可视化结果

### 步骤 8：端到端验证

## 需修改的文件

| 文件 | 操作 | 目的 |
|---|---|---|
| `gen3r/models/__init__.py` | 编辑 | 添加 IGGT 导入 |
| `gen3r/models/iggt/__init__.py` | 新建 | IGGT 子包 |
| `gen3r/models/iggt/models/__init__.py` | 新建 | 模型导入 |
| `gen3r/models/iggt/models/iggt.py` | 新建 | IGGT 模型封装 |
| `gen3r/models/iggt/heads/__init__.py` | 新建 | Head 导入 |
| `gen3r/models/iggt/heads/part_head.py` | 新建 | PartHead（从 IGGT_official 适配） |
| `gen3r/models/iggt/heads/adaptor.py` | 新建 | SamProjector + Projects（从 IGGT_official 适配） |
| `gen3r/models/vggt/heads/dpt_head.py` | 编辑 | 添加 `use_point_feat` 支持 |
| `gen3r/pipeline/pipeline_gen3r.py` | 编辑 | 加载 IGGT，解码 part_feat，添加到输出 |
| `gen3r/utils/common_utils.py` | 编辑 | 更新 convert_to_token_list 以兼容 SamProjector |
| `gen3r/utils/seg_utils.py` | 新建 | 分割后处理工具 |
| `train_dit.py` | 编辑 | 将 VGGT 替换为 IGGT |
| `infer.py` | 编辑 | 添加分割输出和 IGGT 标志 |

## 关键风险与缓解措施

1. **IGGT 的 aggregator 权重可能与 VGGT 不同**：IGGT 权重可能对 aggregator 进行了微调，导致（在 VGGT token 上训练的）GeometryAdapter 的重建质量下降。
   - *缓解*：首先测试重建质量。如有下降，使用 `train_geo_adapter_pl.py` 在 IGGT token 上微调 GeometryAdapter。

2. **SamProjector 依赖 SAM2 的 `PositionEmbeddingSine`**：需要重新实现或移除 SAM2 依赖。
   - *缓解*：`PositionEmbeddingSine` 是简单的正弦位置编码——本地重新实现或直接移除（IGGT 默认使用 `pos_embed=False`）。

3. **PartHead 与 point_feat 的交叉注意力需要中间特征**：Gen3R 的 VGGT DPTHead 目前不支持 `use_point_feat=True`。
   - *缓解*：为 DPTHead 添加 `use_point_feat` 支持，使 `scratch_forward` 返回 `(out_final, (out2, out3, out4))`。

4. **显存开销**：PartHead + SamProjector 增加约 200M 参数。
   - *缓解*：在使用前将其保持在 CPU 上，或采用顺序处理。

5. **HDBSCAN 依赖**：IGGT demo 使用 `cuml` 或 `hdbscan` 进行聚类。
   - *缓解*：将聚类设为可选。提供轻量替代方案（如 sklearn 的 HDBSCAN，或简单的基于阈值的聚类）。

## 验证方案

1. 加载 IGGT 权重，验证在相同输入下其深度/点云/相机输出与 VGGT 一致
2. 使用 IGGT 运行 `infer_geo_adapter.py`，验证 GeometryAdapter 的重建质量
3. 使用 `infer.py` 运行完整推理，验证 `part_feat` 的形状为 `[B, F, 8, H, W]`
4. 对 `part_feat` 应用聚类，验证分割掩码在视觉上连贯
5. 与独立的 IGGT demo（`IGGT_official/demo.py`）对比，确保 part_feat 质量一致
