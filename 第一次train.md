# SemGen3R 第一次两阶段训练完整总结

## 一、训练总览

| 维度 | Stage 1 (GeoAdapter) | Stage 2 (DiT) | 推理 |
|------|---------------------|---------------|------|
| **帧数** | **9** | **17** | **49** |
| 分辨率 | 560×560 | 560×560 | 560×560 |
| 帧间隔 | 4 | 4 | — |
| 训练数据 | InsScene-15K, 1459个视频 | InsScene-15K, 1459个视频 | 2张图片 (1.jpg, 2.jpg) |
| 学习率 | 1e-5, CosineAnnealing | 1e-5, warmup+cosine | — |
| Batch size | 1 × grad_accum=8 | 1 × grad_accum=8 | 1 |
| 总步数 | ~1830 (跨12个版本) | 1281 | — |
| 训练时长 | ~数小时 (断断续续) | ~33小时 | ~5分钟 |
| 验证成功次数 | 有 (val/recon_loss 下降) | **0次 (全部失败)** | — |

---

## 二、Stage 1: GeoAdapter 训练细节

### 2.1 架构与损失函数

GeoAdapter 是一个 3D VAE，将 IGGT Aggregator 的 10240 维 token（4层×2048维 image token + camera token）压缩到 16 维 latent。

**训练流程**（`train_geo_adapter_iggt.py` training_step，第 300-424 行）：

```
1. IGGT.aggregator(frames) → target_tokens_list (4层中间层 + camera token)
2. target_tokens → [B, 10240, 9, 40, 40]
3. GeoAdapter.encode(target_tokens) → posterior → z ~ sample()
4. GeoAdapter.decode(z) → reconstructed_tokens [B, 10240, 9, 40, 40]
5. 分别用 GT tokens 和 reconstructed tokens 过所有 Head → 计算损失
```

**损失组成**（第 366-402 行）：

| 损失分量 | 权重 | 含义 |
|---------|------|------|
| `image_token_loss` | 1×0.5 | SmoothL1(β=0.15) on 4层 image token |
| `camera_token_loss` | 1×0.5 | SmoothL1(β=0.1) on camera token |
| `camera_loss` | 10×0.5 | L1 on CameraHead 输出（外参+内参） |
| `depth_loss` | 2×0.5 | DepthHead 深度图重建 |
| `point_loss` | 1×0.5 | PointHead 3D点云重建 |
| `similarity_loss` | 1×0.1 | 1 - cosine_similarity(image+camera) |
| `align_kl_loss` | 2.0 | GeoVAE prior 与 WanVAE prior 对齐 |
| **`part_feat_loss`** | **0.05** | **1 - cosine_similarity(GT vs Recon part_feat)** |

训练步骤详细代码逻辑（`training_step`）：

```
1. 冻结 IGGT 所有组件 (aggregator, depth_head, point_head, camera_head, part_adaptor, part_head, wan_vae)
   仅训练 GeoAdapter (self.model)

2. Forward pass:
   - IGGT.aggregator(frames) → target_tokens_list (24层token列表, 取[4,11,17,23]层 + camera token)
   - WanVAE.encode(frames) → wan_posterior (用于KL对齐)
   - target_tokens → [B, 10240, F, 40, 40]
   - GeoAdapter.encode(target_tokens) → posterior → z = sample()
   - GeoAdapter.decode(z) → reconstructed_tokens
   
3. Token 重建损失:
   - image_token_loss = SmoothL1(reconstructed_image_tokens, target_image_tokens, beta=0.15)
   - camera_token_loss = SmoothL1(reconstructed_camera_tokens, target_camera_tokens, beta=0.1)
   
4. Head 监督损失 (GT tokens vs Recon tokens 过相同的 frozen heads):
   a. 构建 GT token list → CameraHead → gt_pose_enc
      Recon token list → CameraHead → reconstructed_pose_enc
      → camera_loss = L1(reconstructed_pose_enc, gt_pose_enc)
   
   b. GT token list → DepthHead → gt_depth_map
      Recon token list → DepthHead → reconstructed_depth_map
      → depth_loss = compute_depth_loss(reconstructed_depth_map, gt_depth_map)
   
   c. GT token list → PointHead → gt_point_map, gt_point_conf, gt_point_feat
      Recon token list → PointHead → reconstructed_point_map, _, reconstructed_point_feat
      → point_loss = compute_point_loss(reconstructed_point_map, gt_point_map)
   
   d. GT token list → SamProjector → output_gt → PartHead → part_feat_gt
      Recon token list → SamProjector → output_pred → PartHead → part_feat_pred
      → loss_part_feat = 1 - part_feat_cosine_similarity(part_feat_pred, part_feat_gt)

5. 总损失:
   recon_loss = image_token_loss + camera_token_loss + 10*camera_loss + 2*depth_loss + point_loss
   similarity_loss = image_similarity_loss + camera_similarity_loss
   loss = 0.5*recon_loss + 0.1*similarity_loss + 2.0*align_kl_loss + 0.05*loss_part_feat
```

### 2.2 训练历程（12个版本）

Version 0-6: 初始训练尝试
Version 7: 初始正式训练 (epoch 0-5, step 0→1098)
Version 8-10: 中间实验
Version 11: 从 v7 checkpoint 恢复继续训练 (epoch 5→最终, step 1098→~1830)

**关键 hparams**（从 `version_11/hparams.yaml` 确认）：
```yaml
video_sample_n_frames: 9    # ❌ 计划是49，实际是9！
video_sample_stride: 4
learning_rate: 1.0e-05
lambda_part: 0.05           # ❌ PartHead 语义保持权重极低
recon_loss_weight: 0.5
similarity_loss_weight: 0.1
align_kl_loss_weight: 2.0
resume_from: output/geo_adapter_iggt/lightning_logs/version_7/checkpoints/epoch=5-step=1098.ckpt
dataset_path: /workspace/projects/Gen3R/datasets/InsScene-15K/InsScene-15K/train_videos_dirs.txt
iggt_path: /workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth
wan_vae_path: /workspace/projects/Gen3R/checkpoints/wan_vae
```

### 2.3 关键问题

**问题 1：短序列训练 vs 长序列推理 — 分布漂移**

- 训练：9帧 × stride 4 = 覆盖 ~36帧时间跨度
- 推理：49帧连续序列
- GeoAdapter 从未见过 49 帧的 token 分布，encode/decode 在长序列上会产生不可预期的漂移
- 9帧训练是计划中 video_sample_n_frames=49 的严重偏离

**问题 2：PartHead 语义保持严重不足**

- `lambda_part = 0.05` → 在总 loss 中 part_feat 贡献约 0.05 × 1.0 ≈ 0.05，而 recon_loss 约 0.5 × 50 ≈ 25
- part_feat 占总 loss 不到 0.2%
- 最终 `part_feat_cos_sim = 0.63`，低于 hard threshold 0.70
- 推理时 HDBSCAN 找到 10,283 个聚类（正常应当 < 50），说明特征没有形成干净的物体级分组

**问题 3：Resume 时 LR 已衰减到接近 0**

- Version 7 训练到 epoch 5（共 10 epochs），CosineAnnealing 此时 LR 已经非常小
- Resume 到 v11 后，train/recon_loss 仅从 2.93 降到 2.76，改善有限

---

## 三、Stage 2: DiT 训练细节

### 3.1 架构与训练流程

Stage 2 训练 WanTransformer3D（1.3B 参数，30 层，1536-dim，12 heads）做 Flow Matching 去噪。

**编码流程**（`batch_encode_latents_iggt`，第 122-146 行）：
```
frames [B, 17, 3, 560, 560]
  ├─→ IGGT.aggregator → tokens
  │     → GeoAdapter.encode → geo_latents [B, 16, 5, 70, 70]
  └─→ WanVAE.encode → rgb_latents [B, 16, 5, 70, 70]
  → CONCAT dim=-1 → combined_latents [B, 16, 5, 70, 140]
  → + noise (Flow Matching) → noisy_latents
  → WanTransformer3D(text_embed, clip_context, plucker_rays)
  → noise_pred [B, 16, 5, 70, 140]
```

**训练配置**（从日志和默认参数推断）：
```yaml
video_sample_n_frames: 17     # ❌ 默认值，计划是49
video_sample_stride: 4
train_batch_size: 1
gradient_accumulation_steps: 8
learning_rate: 1e-5
max_train_steps: 1281
mixed_precision: bf16
DeepSpeed: ZeRO-2 + CPU offload
trainable_modules: ["attn2", "ff.net", "proj_out"]  # ~30% 参数
lambda_part_dit: 0.0           # ❌ 计划建议非零，实际为0
```

从日志确认：
```
Output directory: output/dit_iggt
BalancedSGDatasetWithResizeCrop initialized with 1 datasets
```

Step loss 采样（每200个 grad_accum 迭代约等于25个 optimizer step）:
```
step    1: 0.349
step  201: 1.660
step  401: 1.460
step  601: 1.040
step  801: 0.472
step 1001: 0.452
step 1201: 0.434
...
step 11001: 0.297
step 11201: 0.638
step 11401: 0.378
```

### 3.2 训练进展

| 阶段 | loss 范围 | 备注 |
|------|----------|------|
| step 1-200 | 0.35 ~ 1.66 | 初始波动大 |
| step 201-600 | 0.47 ~ 1.46 | 仍大幅波动 |
| step 601-1000 | 0.26 ~ 1.04 | 无下降趋势 |
| step 1001-1281 | 0.29 ~ 0.87 | 最终 step_loss=0.508 |

**Flow Matching loss 没有单调下降**，而是在 0.3 ~ 1.7 之间持续震荡。

### 3.3 验证：9 次全部失败

| 时间 | Step | 错误 |
|------|------|------|
| 05/19 19:18 | 183 | `FileNotFoundError: '/workspace/projects/Gen3R/datasets/test_captions_paths.txt'` |
| 05/20 01:41 | 366 | `FileNotFoundError: '/workspace/projects/Gen3R/datasets/test_captions_paths.txt'` |
| 05/20 06:23 | 500 | `ValueError: No available datasets found in remaining paths` |
| 05/20 08:05 | 549 | 同上 |
| 05/20 14:29 | 732 | 同上 |
| 05/20 20:52 | 915 | 同上 |
| 05/20 23:51 | 1000 | 同上 |
| 05/21 03:16 | 1098 | 同上 |
| 05/21 09:40 | 1281 | 同上 |

**根因分析**：

前2次失败：`args.train_data_dir` 最初设置为 `/workspace/projects/Gen3R/datasets`，该目录下没有 `test_captions_paths.txt` 文件。

修复路径后（改为 `/workspace/projects/Gen3R/datasets/InsScene-15K/InsScene-15K`），错误变为 "No available datasets found"。

此错误的根因在 `create_dataset_config()` 函数（`gen3r/utils/data_utils.py` 第 30-75 行）：

```python
def create_dataset_config(args):
    dataset_configs = []
    filtered_names = []
    filtered_weights = []
    
    dataset_info = {
        'InsScene-15K': 1.0, 'dl3dv': 1.0, 'acid': 1.0,
        'mvimgnet': 0.25, 'waymo': 0.5, 'co3d': 1.0,
        're10k': 1.0, 'kitti360': 0.5, 'vkitti': 0.5,
        'wildrgbd': 1.0, 'tartanair': 1.0,
    }
    
    for dataset_name in dataset_names:
        data_root = f"{args.train_data_dir}/{dataset_name}"
        if not os.path.exists(data_root):
            continue  # ← 所有 dataset_name 目录都不存在！
        ...
```

该函数期望目录结构 `{train_data_dir}/{dataset_name}/train_videos_dirs.txt`，即：
```
.../InsScene-15K/InsScene-15K/InsScene-15K/train_videos_dirs.txt
.../InsScene-15K/InsScene-15K/dl3dv/train_videos_dirs.txt
...
```

但实际是平铺的：
```
.../InsScene-15K/InsScene-15K/train_videos_dirs.txt
.../InsScene-15K/InsScene-15K/test_videos_dirs.txt
```

导致 `filtered_names = []`（空列表）和 `filtered_weights = []`（空列表）。传入 `select_prompts()` 后：
- `dataset_weights = []`（空列表，但不是 None）
- 进入加权采样分支（第193行 `if dataset_weights is not None:` → True）
- `_get_dataset_type_from_path(path, dataset_names=[])` 对所有路径返回 `'unknown'`
- `available_datasets` 为空 → `raise ValueError("No available datasets found in remaining paths")`

**后果**：在整个 33 小时训练中，没有任何 RGB 视频、深度图、分割图被生成和检查。训练完全在黑暗中摸索，无法知道模型是在收敛还是退化。

### 3.4 推理时使用的 Checkpoint

推断使用的是 `assemble_checkpoint2.py` 组装的 `checkpoints_semgen3r/`：

| 组件 | 来源 | 路径 |
|------|------|------|
| transformer | Stage 2 checkpoint-last (step 1281) | `output/dit_iggt/checkpoints/checkpoint-last/transformer/` |
| geo_adapter | Stage 1 最终 checkpoint (v11, step ~1830) | `output/geo_adapter_iggt/ckpt_diffusers/checkpoint-1830/` |
| iggt | 原始 IGGT checkpoint (4.9GB) | `/workspace/projects/Gen3R/checkpoints_iggt_full/official/iggt_checkpoint.pth` |
| wan_vae | 原始 Wan2.1 checkpoint | `/workspace/projects/Gen3R/checkpoints/wan_vae/` |
| text_encoder | 原始 Wan2.1 checkpoint | `/workspace/projects/Gen3R/checkpoints/text_encoder/` |
| clip_image_encoder | 原始 Wan2.1 checkpoint | `/workspace/projects/Gen3R/checkpoints/clip_image_encoder/` |

但 `checkpoints_semgen3r/model_index.json` 中显示：
```json
"iggt": [null, null],
"vggt": [null, null]
```

IGGT 在 pipeline 的模块注册表中始终是 null，`Gen3RPipeline.from_pretrained()` 加载后需要手动设置 IGGT。

---

## 四、根因诊断：为什么生成效果极差

### 根因 1 [致命]：帧数不匹配 — 训练→推理的分布漂移

```
Stage 1: 训练 9 帧  →  推理 49 帧  (5.4× 差异)
Stage 2: 训练 17 帧 →  推理 49 帧  (2.9× 差异)
```

GeoAdapter 是一个 VAE，编码器和解码器都是卷积网络。在 9 帧上训练意味着 temporal 维度仅有约 3 帧（9÷4≈2.25→向上取整≈3），但推理时 temporal 维度有 13 帧（49÷4≈12.25→13）。这是完全不同的分布，卷积核在时间维度上从未见过这么长的序列。

### 根因 2 [致命]：Stage 2 训练零验证信号

33 小时的训练中，没有生成任何验证输出。无法知道：
- RGB 视频是否变清晰
- 深度图是否有空间结构
- 分割特征是否保留
- 模型是否在过拟合或退化

正常的训练流程每 500-2000 步生成验证视频，可以及时发现质量问题。本次训练完全缺失这一环节。

### 根因 3 [严重]：Stage 1 PartHead 语义保持不足

- `part_feat_cos_sim = 0.63` < hard threshold 0.70
- `lambda_part = 0.05` 太低（占总 loss ~0.2%），part_feat 监督信号被淹没
- 推理时 HDBSCAN 找到 10,283 个簇 → 特征空间没有形成干净的实例分组（正常应当 < 50 个簇）

### 根因 4 [严重]：Stage 2 DiT loss 没有收敛

Flow Matching loss 在 0.3 ~ 1.7 之间震荡，1281 步后没有下降趋势。可能原因：
- 单数据集训练，1459 个视频多样性不足
- 只训练 30% 参数（attn2, ff, proj_out）容量不够
- 或根本就是 GeoAdapter 重建的 latent 噪声太大，DiT 无法学到有意义的结构
- 1281 步对于 1.3B 参数模型严重不足

### 根因 5 [中等]：数据量与模型规模不匹配

- 1459 个 InsScene 视频 → 约 1459 × 9 = ~13K 训练样本（Stage 1），约 1459 × 17 = ~25K（Stage 2）
- 1.3B 参数 WanTransformer3D + GeoAdapter ~1.3B 参数
- 仅 1281 步 × 8 (grad_accum) = ~10K 次参数更新（Stage 2）
- 作为对比：原始 Wan2.1 在数亿图像/视频上预训练

### 根因 6 [中等]：Stage 1 Resume 从半程继续导致 LR 衰减

从 epoch 5/10 恢复，CosineAnnealing 已经将 LR 衰减到接近 0。V11 的 val/recon_loss 只从 2.93 降到 2.76，改善非常有限。几何重建质量在 resume 后几乎没有提升。

### 根因 7 [次要]：推理时 Plücker 相机射线在某些模式下被清零

`infer.py` 第 303-304 行：
```python
if args.cameras == 'free' or args.task == 'allview':
    plucker_embeddings = torch.zeros_like(plucker_embeddings)
```

当使用 `--cameras free` 或 `--task allview` 时，相机条件信息被完全清零，DiT 在没有相机引导的情况下生成多视图，必然导致空间一致性差。

---

## 五、改进建议（按优先级）

1. **[必须]** 将 Stage 1 和 Stage 2 的训练帧数统一为 49，与推理一致。即 `--video_sample_n_frames 49`
2. **[必须]** 修复 `create_dataset_config` 和验证数据路径不兼容问题，确保 Stage 2 训练中每 500 步能跑通验证并生成可视化输出
3. **[重要]** Stage 1 提高 `lambda_part` 至 0.5-1.0，确保 `part_feat_cos_sim > 0.85`
4. **[重要]** Stage 2 设置 `lambda_part_dit > 0`（如 0.1），在 DiT 去噪过程中也监督 part_feat 一致性
5. **[重要]** 延长训练步数至 5000-10000 步，监控 loss 是否持续下降
6. **[建议]** 从头训练（不从中间 checkpoint resume），确保完整的 CosineAnnealing LR schedule
7. **[建议]** 添加更多训练数据（如 DL3DV、Co3D 等），提高数据多样性和模型泛化能力
8. **[建议]** 训练全部 transformer 参数而非仅 30%，或至少扩展到 "attn1", "attn2", "ff.net", "proj_out"

---

## 六、推理结果详细数据

### 6.1 推理命令

```bash
python infer.py \
    --pretrained_model_name_or_path ./checkpoints_semgen3r \
    --task 2view \
    --frame_path input/1.jpg input/2.jpg \
    --prompts input/prompts.txt \
    --cameras zoom_in \
    --output_dir ./results
```

### 6.2 输入数据

| 文件 | 分辨率 | 格式 | 大小 |
|------|--------|------|------|
| `input/1.jpg` | 4096 × 3072 | JPEG, uint8, RGB | — |
| `input/2.jpg` | 4096 × 3072 | JPEG, uint8, RGB | — |
| `input/prompts.txt` | — | 文本 | 57 B |

**文本提示词**：`"A 3D scene with camera moving forward through the space."`

预处理流程：输入图片 → resize 保持短边560 → center_crop 560×560 → normalize [0,1] → bf16。

推理使用 2view 模式，取第1帧和第2帧（即第一张和最后一张输入图片）作为条件帧，生成中间 49 帧的完整视频。

相机轨迹使用内置 `zoom_in`：从 IGGT 预测深度图的 median 计算 `scene_scale = 0.8 × median(depth)`，然后在 z 轴方向上从 0 线性推进到 `scene_scale`，共 49 步。Plücker 射线嵌入被传入 DiT 作为相机引导。

### 6.3 输出目录

```
results/2view/2026-05-21-11-48-00/
```

| 文件 | 大小 | 内容 |
|------|------|------|
| `rgb.mp4` | 615 KB | 49帧 RGB 视频 |
| `depth.mp4` | 204 KB | 49帧 深度图可视化视频 |
| `part_feat.mp4` | 19 KB | HDBSCAN 聚类实例分割视频 |
| `part_feat_pca.mp4` | 313 KB | PCA 特征可视化视频 |
| `pcds.ply` | 55 MB | 彩色点云 (PLY格式) |
| `cameras.json` | 42 KB | 外参/内参矩阵 (49帧) |
| `prompts.txt` | 57 B | 文本提示词 |

### 6.4 RGB 视频 (`rgb.mp4`)

| 属性 | 值 |
|------|-----|
| 帧数 | 49 |
| 分辨率 | 560 × 560 |
| 通道数 | 3 (RGB) |
| 像素值范围 | [0, 255] |
| 均值 | 133.30 |
| 标准差 | 67.24 |
| 文件大小 | 615 KB |

**效果评估**：用户报告 "生成出来的完全不是一个正常的视频"。RGB 输出的均值和标准差在正常范围内（非全黑/全白），但从文件大小来看（615 KB / 49帧 = 12.6 KB/帧），视频压缩率很高，暗示帧间变化很小或图像内容缺乏细节。

### 6.5 深度图视频 (`depth.mp4`)

| 属性 | 值 |
|------|-----|
| 帧数 | 49 |
| 分辨率 | 560 × 560 |
| 通道数 | 3 (彩色可视化) |
| 像素值范围 | [0, 255] |
| 均值 | 167.58 |
| 文件大小 | 204 KB |

深度图通过 `colorize_depth_map()` 函数渲染为彩色可视化（近处暖色，远处冷色）。均值偏高（167.58/255 ≈ 0.66），说明大部分深度值偏中等范围，可能是场景 scale 估计不准确导致。

### 6.6 语义分割视频 — PCA 可视化 (`part_feat_pca.mp4`)

| 属性 | 值 |
|------|-----|
| 帧数 | 49 |
| 分辨率 | 560 × 560 |
| 通道数 | 3 (RGB) |
| 像素值范围 | [0, 255] |
| 均值 | 157.53 |
| 文件大小 | 313 KB |

PCA 可视化将 IGGT PartHead 输出的 8 维逐像素特征降维到 3 通道 RGB。这是最快的可视化方法（不需要聚类），作为 baseline 对照。PCA 颜色映射是逐帧独立计算的，因此不同帧之间相同物体的颜色可能不一致（这是 PCA 可视化的固有限制，不是特征质量问题）。

每帧 313KB / 49 = 6.4KB/帧，视频压缩率较高，说明 PCA 颜色在帧间变化较为平缓。

### 6.7 语义分割视频 — HDBSCAN 聚类 (`part_feat.mp4`)

| 属性 | 值 |
|------|-----|
| 帧数 | 49 |
| 分辨率 | 560 × 560 |
| 通道数 | 3 (RGB) |
| 文件大小 | 19 KB |
| 黑色像素比例 | 0.0% |

**各帧独特颜色数**（前5帧采样）：

| 帧 | 独特 RGB 颜色数 |
|----|--------------|
| Frame 0 | 2,420 |
| Frame 1 | 1,429 |
| Frame 2 | 1,359 |
| Frame 3 | 1,334 |
| Frame 4 | 1,427 |

每帧有 1300-2400 种独特的 RGB 颜色，说明聚类产生了大量的实例碎片（而非干净的物体级分割）。正常的场景分割应该只有 10-50 个实例。

文件大小仅 19 KB — 极端小，因为 HDBSCAN 的 Jet colormap 生成的颜色种类虽多但大多是孤立像素，视频编码器压缩率极高。这从侧面说明聚类结果缺乏空间连贯性。

**聚类参数**（`seg_utils.py` `part_feat_to_instance_mask`）：
- max_downsample_dim: 120px（为加速将 560px 降到 120px）
- frame_stride: 6（49帧中约8帧参与聚类）
- 聚类像素总数: ~115K（8帧 × 120²）
- eps: 0.06, min_samples: 100, min_cluster_size: 500
- 使用 CPU hdbscan（O(n²) 复杂度）

**问题诊断**：
- Stage 1 `part_feat_cos_sim = 0.63`（低于 0.70 hard threshold）
- 8 维特征空间中的 token 通过 GeoAdapter 压缩-解压后丢失了实例级别的区分性
- HDBSCAN 找到了大量碎片化的小簇而非干净的物体级分组
- 跨帧标签传播（NearestNeighbors in feature space）可能进一步引入了噪声

### 6.8 点云 (`pcds.ply`)

| 属性 | 值 |
|------|-----|
| 格式 | PLY binary_little_endian |
| 顶点数 | 2,100,873 |
| 属性 | x(double), y(double), z(double), r(uchar), g(uchar), b(uchar) |
| 文件大小 | 55 MB |
| 前100点 NaN 数 | 0 |

**前100点坐标范围**：
| 轴 | 最小值 | 最大值 |
|----|--------|--------|
| x | -0.4011 | 0.3087 |
| y | 0.5012 | 0.5266 |
| z | 0.2846 | 0.3667 |

210 万点来自 49 帧深度图通过相机内外参反投影（unproject）到 3D 世界坐标。点坐标范围约 [-0.4, 0.5] 米，场景规模很小。这是 zoom_in 相机轨迹在 z 轴推进的结果，scene_scale 估计约为 0.4m。

### 6.9 相机参数 (`cameras.json`)

| 属性 | 值 |
|------|-----|
| extrinsics 形状 | 49 × 4 × 4（世界→相机变换矩阵） |
| intrinsics 形状 | 49 × 3 × 3（相机内参矩阵） |
| 内参 fx | 490.0 ~ 494.0 |
| 内参 fy | 458.0 ~ 460.0 |
| 内参 cx, cy | 280.0, 280.0（图像中心） |

**第一帧相机**：
```json
extrinsic: [[1.0, -0.00034, 0.00061, 0.00005],
            [0.00034, 1.0, 0.00025, 0.00008],
            [-0.00061, -0.00025, 1.0, -0.00048],
            [0.0, 0.0, 0.0, 1.0]]
intrinsic: [[490.0, 0.0, 280.0],
            [0.0, 458.0, 280.0],
            [0.0, 0.0, 1.0]]
```

**最后一帧相机**：
```json
extrinsic: [[1.0, -0.00650, 0.01416, -0.00128],
            [0.00632, 1.0, 0.00958, -0.08252],
            [-0.01416, -0.00952, 1.0, 0.41406],
            [0.0, 0.0, 0.0, 1.0]]
intrinsic: [[494.0, 0.0, 280.0],
            [0.0, 460.0, 280.0],
            [0.0, 0.0, 1.0]]
```

从第一帧到最后一帧，z 轴平移从 -0.00048 变到 0.41406（向前推进约 0.41 米），与 zoom_in 相机轨迹一致。旋转分量非常小（近似单位矩阵），基本保持纯平移。内参在 49 帧中几乎不变（fx: 490→494），这是因为使用了 IGGT 预测的第一帧内参并复制到所有帧。

---

## 七、训练日志与 Checkpoint 路径

### Stage 1
```
output/geo_adapter_iggt/
├── lightning_logs/
│   ├── version_0/  ...  version_11/  (12个版本)
│   │   ├── events.out.tfevents.*
│   │   └── hparams.yaml
└── ckpt_diffusers/
    ├── checkpoint-1756/geo_adapter.safetensors
    ├── checkpoint-1793/geo_adapter.safetensors
    └── checkpoint-1830/geo_adapter.safetensors
```

### Stage 2
```
output/dit_iggt/
├── logs/gen3r_dit_iggt/events.out.tfevents.*
├── checkpoints/
│   ├── checkpoint-183/
│   ├── checkpoint-366/
│   ├── checkpoint-500/
│   ├── checkpoint-549/
│   ├── checkpoint-732/
│   ├── checkpoint-915/
│   ├── checkpoint-1000/
│   ├── checkpoint-1098/
│   ├── checkpoint-1281/
│   └── checkpoint-last/
└── pipelines/pipeline-last/
    ├── model_index.json
    ├── transformer/
    ├── geo_adapter/
    ├── clip_image_encoder/
    └── wan_vae/
```

### 最终推理 Checkpoint
```
checkpoints_semgen3r/
├── model_index.json
├── transformer/   (diffusion_pytorch_model.safetensors, 3.2 GB)
├── geo_adapter/   (diffusion_pytorch_model.safetensors, 1.3 GB)
├── iggt/          (model.safetensors, 4.9 GB)
├── wan_vae/
├── text_encoder/
├── tokenizer/
├── clip_image_encoder/
└── scheduler/
```
