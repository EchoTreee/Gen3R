# CLAUDE.md — gen3r-baseline-worktree

## 工作分支目标

**在 Gen3R 中用 IGGT 替换 VGGT，使生成的稠密新视图包含逐像素实例分割特征（`part_feat`），从而支持 3DGS 语义场重建。**

主分支（main）：原始 Gen3R，使用 VGGT 提供 geometry token。
本分支（feat/gen3r-baseline-worktree）：将 VGGT 替换为 IGGT，新增 SamProjector + PartHead 输出分割特征。

## 项目结构速览

```
Gen3R/                            # 主仓库根目录（原始路径 /workspace/projects/Gen3R）
├── gen3r/
│   ├── config/gen3r.yaml         # 模型配置（in_dim=36, out_dim=16）
│   ├── data/dataset.py           # 多数据集加载
│   ├── models/
│   │   ├── __init__.py           # 模型导入入口
│   │   ├── vggt/                 # 原始 VGGT（Aggregator + CameraHead + DepthHead + PointHead）
│   │   │   ├── models/vggt.py    # VGGT 类
│   │   │   ├── models/aggregator.py  # 24层交替注意力 Aggregator
│   │   │   └── heads/            # CameraHead, DPTHead
│   │   ├── geometry_adapter/     # 3D VAE，将VGGT token压缩到 latent
│   │   └── videoxfun_wan/        # Wan2.1 DiT backbone + VAE + Text/Image Encoder
│   ├── pipeline/
│   │   └── pipeline_gen3r.py     # 主推理管线 Gen3RPipeline
│   └── utils/
│       ├── common_utils.py       # convert_to_token_list 等工具函数
│       ├── data_utils.py         # 数据预处理、相机参数
│       └── loss_utils.py         # 损失函数
├── IGGT_official/                # IGGT 参考实现
│   ├── iggt/models/vggt.py       # IGGT 类（含 SamProjector + PartHead）
│   ├── iggt/heads/part_head.py   # PartHead：输出 8 维实例特征
│   ├── iggt/heads/adaptor.py     # SamProjector + GeoProjector
│   ├── iggt/heads/dpt_head.py    # 扩展的 DPTHead（use_point_feat=True）
│   ├── iggt/heads/block.py       # MemEffCrossAttention 等
│   ├── iggt/heads/window_sa.py   # SwinSA, SwinCA 窗口注意力
│   ├── iggt/heads/head_act.py    # 激活函数
│   └── demo.py                   # IGGT 推理 demo
├── checkpoints/                  # Gen3R 预训练权重
├── checkpoints_iggt_full/        # IGGT 权重
│   ├── official/iggt_checkpoint.pth   # 完整 IGGT checkpoint (4.9GB)
│   └── cache/                    # 缓存的预处理特征
├── train_dit.py                  # DiT 训练主脚本
├── train_geo_adapter_pl.py       # Geometry Adapter Stage1 训练
├── infer.py                      # 推理脚本
└── infer_geo_adapter.py          # Geometry Adapter 独立推理
```

## Gen3R 核心架构

### 数据流（训练时）

```
Images [B,F,3,H,W]
  ├─→ VGGT.aggregator() → 24层 tokens [B,F,P,2C]
  │     └─→ 取 4 中间层 [4,11,17,23] + camera token
  │         → reshape → [B,10240,F,40,40]
  │         → GeometryAdapter.encode() → geo_latents [B,16,f,70,70]
  │
  ├─→ WanVAE.encode() → rgb_latents [B,16,f,70,70]
  │
  └─→ CONCAT dim=-1 → [B,16,f,70,140]
        → +noise (Flow Matching)
        → WanTransformer3D (32 blocks, 2048-dim, 16 heads)
            + T5 text embedding + CLIP context + Plücker camera rays
        → noise_pred [B,16,f,70,140]
```

### 数据流（推理时 decode_latents）

```
Denoised [B,16,f,70,140]
  → chunk → wan_latents [B,16,f,70,70]  +  geo_latents [B,16,f,70,70]
      ├─→ WanVAE.decode() → RGB [B,F,H,W,3]
      └─→ GeometryAdapter.decode() → [B,10240,F,40,40]
            → convert_to_token_list() → 4层 reconstructed tokens
              ├─→ CameraHead → pose → extrinsic/intrinsic
              ├─→ DepthHead → depth_maps
              └─→ PointHead → point_maps → unproject → pcds
```

### 关键维度常量

| 符号 | 值 | 含义 |
|------|-----|------|
| `H, W` | 560 | 输入图像分辨率 |
| `F` | 49 | 视频帧数 |
| `f` | 13 | 时间压缩后帧数 (temporal_ratio=4) |
| `h, w` | 40 | VGGT patch grid (560/14) |
| `embed_dim` | 1024 | DINOv2 ViT-L 嵌入维度 |
| `2*embed_dim` | 2048 | Aggregator 输出（frame+global concat） |
| `latent_dim` | 16 | VAE latent 通道数 |
| `vggt_latent_dim` | 10240 | 5 × 2048（4层+1 camera token） |

## IGGT 与 VGGT 的关键差异

| 方面 | VGGT (Gen3R) | IGGT |
|------|-------------|------|
| PointHead | `use_point_feat=False` | `use_point_feat=True`（返回中间特征 out2,out3,out4） |
| SamProjector | 无 | 将 token 投影为 4 尺度特征图 {res1,res2,res3,res4} |
| PartHead | 无 | 输出 8 维逐像素实例特征 `part_feat [B,S,8,H,W]` |
| 输出 | depth, point, camera | 同上 + part_feat |

### IGGT 中 PartHead 的输入依赖

```
SamProjector(tokens, images) → {res1, res2, res3, res4}  # 4 尺度特征图
PointHead(tokens, images) → (pts3d, conf, (out2, out3, out4))  # 中间融合特征
PartHead({res1-4}, point_feat=(out2,out3,out4), images) → part_feat [B,S,8,H,W]
```

PartHead 内部在 refinenet4 和 refinenet3 阶段与 point_feat 做 cross-attention（MemEffCrossAttention），在 refinenet2 阶段做 window cross-attention（SwinCA）。

## 实施计划

### 步骤 1：创建 `gen3r/models/iggt/` 包

需要从 `IGGT_official/iggt/heads/` 适配以下文件，移除 detectron2 和 sam2 依赖：

**新建文件：**
- `gen3r/models/iggt/__init__.py`
- `gen3r/models/iggt/models/__init__.py`
- `gen3r/models/iggt/models/iggt.py` — IGGT 类封装
- `gen3r/models/iggt/heads/__init__.py`
- `gen3r/models/iggt/heads/part_head.py` — 从 IGGT_official 适配
- `gen3r/models/iggt/heads/adaptor.py` — SamProjector + Projects（移除 detectron2 ShapeSpec、SAM2 PositionEmbeddingSine）
- `gen3r/models/iggt/heads/block.py` — MemEffCrossAttention 等（来自 IGGT_official）
- `gen3r/models/iggt/heads/window_sa.py` — SwinSA, SwinCA（来自 IGGT_official）
- `gen3r/models/iggt/heads/head_act.py` — 激活函数
- `gen3r/models/iggt/heads/utils.py` — create_uv_grid, position_grid_to_embed
- `gen3r/models/iggt/heads/dpt_head.py` — 扩展 DPTHead（use_point_feat=True）

**适配要点：**
- `adaptor.py` 中 `from detectron2.layers import ShapeSpec` — 移除，`output_shape()` 方法可改用普通 dict
- `adaptor.py` 中 `from sam2.modeling.position_encoding import PositionEmbeddingSine` — 用本地正弦位置编码替换或移除（IGGT 默认 pos_embed=False）
- `window_sa.py` 中 `from basicsr.archs.arch_util import to_2tuple, trunc_normal_` — 改用本地实现
- `block.py` 中 `from apex.normalization import FusedRMSNorm` — 回退用 PyTorch 实现

### 步骤 2：修改现有 DPTHead 添加 use_point_feat

文件：`gen3r/models/vggt/heads/dpt_head.py`

- 添加 `use_point_feat` 构造参数
- `scratch_forward()` 返回 `(out_final, (out2, out3, out4))`
- `_forward_impl()` 在 `use_point_feat=True` 时返回 `(preds, conf, out_layer_feat)`
- `forward()` 支持 chunk 处理和特征返回

### 步骤 3：更新 convert_to_token_list

文件：`gen3r/utils/common_utils.py`

新增函数 `convert_to_full_token_list()`：将 4 层重建 token 放入 24 元素列表的正确索引位置 `[4, 11, 17, 23]`，使 SamProjector 能按索引访问。

### 步骤 4：修改 pipeline_gen3r.py

文件：`gen3r/pipeline/pipeline_gen3r.py`

- `__init__()`：添加 `iggt` 可选组件
- `from_pretrained()`：支持加载 IGGT checkpoint
- `decode_latents()`：调用 SamProjector → PartHead 的完整流程，返回 `part_feat`

### 步骤 5：创建分割后处理工具

文件：`gen3r/utils/seg_utils.py`

- L2 归一化
- PCA 可视化
- HDBSCAN 聚类（可选依赖）
- 3D KNN 平滑（可选依赖 torch_geometric）

### 步骤 6：更新训练和推理脚本

- `train_dit.py`：VGGT → IGGT
- `infer.py`：添加 `--use_iggt`，输出 `part_feat`

## IGGT 权重路径

- 完整模型：`/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth` (4.9GB)
- 缓存特征：`/workspace/projects/Gen3R/checkpoints_iggt_full/cache/`

## 风险

1. **IGGT aggregator 可能被微调** → GeometryAdapter 重建质量下降 → 需微调 adapter
2. **PartHead + SamProjector 显存开销** → 可先放 CPU，用时再移 GPU
3. **HDBSCAN / torch_geometric 依赖** → 聚类设为可选后处理步骤

## 相关论文

- Gen3R: `/workspace/projects/Gen3R/论文/Gen3R.pdf`
- IGGT: `/workspace/projects/Gen3R/IGGT_official/论文/IGGT.pdf`

## 常用命令

```bash
# 检查 GPU
nvidia-smi

# 运行 IGGT demo
cd /workspace/projects/Gen3R/IGGT_official && python demo.py

# 运行 Gen3R 推理（主仓库）
cd /workspace/projects/Gen3R && python infer.py ...

# 运行 Geometry Adapter 推理
cd /workspace/projects/Gen3R && python infer_geo_adapter.py ...
```
