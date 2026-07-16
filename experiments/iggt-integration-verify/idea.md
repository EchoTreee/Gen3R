# Idea: iggt-integration-verify

## 当前结论

IGGT 接入已经基本完成，并且已经跑过一次 SemGen3R 两阶段训练。本实验不再以“是否能接入 IGGT”作为核心问题，而是以第一次训练效果很差为起点，分析失败原因并设计第二轮更可验证的训练实验。

参考文件：`第一次train.md`。

## 总目标

在已经支持 IGGT 的基础上，改进 SemGen3R 的两阶段训练流程，使模型在推理阶段能生成更正常的 RGB 视频、深度结果、点云，以及具有更好实例/部件一致性的 `part_feat` 可视化结果。

## 第一次训练摘要

第一次训练已经完成：

- Stage 1 GeoAdapter 使用 IGGT token 训练，实际训练帧数为 9 帧，stride 为 4。
- Stage 2 DiT 使用 IGGT + GeoAdapter 训练，实际训练帧数为 17 帧，stride 为 4。
- 推理使用 49 帧，分辨率 560x560。
- Stage 1 有 recon loss 下降，但 `part_feat_cos_sim` 约为 0.63，低于 0.70 hard threshold。
- Stage 2 训练约 33 小时，验证 9 次全部失败，没有生成有效验证视频。
- 最终推理可以产出 RGB、depth、part_feat、part_feat_pca、point cloud 和 camera 文件，但用户观察到 RGB 视频“不正常”，HDBSCAN 分割产生大量碎片簇。

## 失败诊断

第一次训练的主要问题不是 IGGT 是否可用，而是训练配置、验证链路和语义保持目标不够可靠。

### 致命问题 1：训练帧数与推理帧数严重不一致

第一次训练中：

- Stage 1：训练 9 帧，推理 49 帧。
- Stage 2：训练 17 帧，推理 49 帧。

这会导致 GeoAdapter 和 DiT 在推理时面对训练中没见过的长序列 token/latent 分布。特别是 GeoAdapter 是时空卷积 VAE，短序列训练到长序列推理的 temporal 维度差异很大，容易造成分布漂移。

### 致命问题 2：Stage 2 验证链路完全失败

Stage 2 训练期间 9 次验证全部失败，主要与验证数据路径和 `create_dataset_config()` 对目录结构的假设不匹配有关。结果是 33 小时训练没有任何有效 RGB/depth/part_feat 可视化反馈，无法判断模型是在收敛、退化还是过拟合。

### 严重问题 3：Stage 1 对 `part_feat` 的保持不足

第一次训练中 `lambda_part = 0.05`，`part_feat` 监督在总 loss 中占比极低，最终 `part_feat_cos_sim` 约为 0.63。推理时 HDBSCAN 产生上千到上万个碎片簇，说明 GeoAdapter 重建后的特征没有保留干净的实例级结构。

### 严重问题 4：Stage 2 loss 波动且训练步数不足

Stage 2 Flow Matching loss 在约 0.3 到 1.7 之间震荡，1281 step 后没有明确下降趋势。可能原因包括：GeoAdapter latent 质量不足、训练步数太少、只训练部分 transformer 参数、数据多样性不足，或缺少有效验证信号导致无法及时调整。

### 中等问题 5：从中间 checkpoint resume 导致 LR 太低

Stage 1 从 version 7 的中后段 checkpoint 恢复，CosineAnnealing LR 已接近很低区间，继续训练改善有限。第二轮如果要验证配置改动，应该优先从头训练或重置合理的 LR schedule。

## 第二轮实验方向

第二轮实验应优先做“可验证的训练修复”，而不是直接追求最终生成质量。

建议优先级如下：

1. 修复 Stage 2 验证数据路径和验证生成流程，确保训练中能周期性产出 RGB、depth、part_feat 或 part_feat_pca 可视化。
2. 将 Stage 1 和 Stage 2 的训练帧数向推理帧数对齐，优先尝试 `video_sample_n_frames=49`。
3. 提高 Stage 1 的 `lambda_part`，例如从 0.05 提高到 0.5 或 1.0，目标是显著提升 `part_feat_cos_sim`。
4. 避免从 LR 已衰减的中间 checkpoint 恢复；第二轮关键配置验证应从头训练，或显式重置 optimizer/scheduler。
5. 延长 Stage 2 训练并保留中间 checkpoint，但每轮都必须有有效验证输出作为早停或调整依据。

## 当前阶段建议范围

为了让后续 `task.md` 足够窄，当前 idea 建议先拆成一个第二轮准备实验：

> 修复验证链路，并用 49 帧设置跑 Stage 1/Stage 2 的短程 sanity training，确认 loss、shape、显存、验证输出和 `part_feat` 指标都可观测。

本轮不建议直接做完整 5000 到 10000 step 的长训。先确保验证路径可靠，否则长训仍然可能重复第一次训练的盲训问题。

## 成功标准

当前阶段的成功标准应包括：

- Stage 2 validation 不再因为 `test_captions_paths.txt` 或 `No available datasets found` 失败。
- 使用 49 帧配置时，Stage 1 至少能完成短程训练并记录 recon loss、KL loss、`part_feat_loss` 和 `part_feat_cos_sim`。
- 使用 49 帧配置时，Stage 2 至少能完成短程训练并成功触发一次验证生成。
- 验证输出目录中实际生成 RGB、depth、part_feat_pca，必要时再生成 HDBSCAN `part_feat`。
- 默认 VGGT 或已有 IGGT 推理/训练入口不被破坏。
- 所有改动范围清晰，能通过 `expctl.py collect` 检查。

## 暂不纳入当前阶段

- 不直接做完整 Stage 1 收敛训练。
- 不直接做完整 Stage 2 5000 到 10000 step 长训。
- 不重写数据集实现或评估指标，只允许修复验证路径和配置适配问题。
- 不改 baseline checkpoint。
- 不把 HDBSCAN 聚类质量作为唯一验收标准；优先使用 `part_feat_cos_sim` 和 PCA 可视化做早期判断。

## 后续阶段

如果当前阶段通过，可以继续拆出：

1. **Stage 1 49-frame full train**：从头训练 GeoAdapter，重点观察 recon loss 和 `part_feat_cos_sim` 是否稳定提升。
2. **Stage 2 verified full train**：在验证链路已修复的前提下延长 DiT 训练，并周期性保存 RGB/depth/part_feat 可视化。
3. **part_feat inference and clustering**：在更好的 checkpoint 上评估 PCA 可视化、HDBSCAN 聚类稳定性、实例碎片数量和跨帧一致性。
4. **data and trainable modules ablation**：比较单数据集 vs 多数据集、部分 transformer 参数训练 vs 更大范围参数训练。
