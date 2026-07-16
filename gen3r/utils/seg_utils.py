"""Post-processing utilities for IGGT part_feat (per-pixel instance segmentation features)."""

import numpy as np
import torch
from sklearn.decomposition import PCA


def part_feat_l2_normalize(part_feat: torch.Tensor) -> torch.Tensor:
    """L2-normalize part_feat along the channel dimension.

    Args:
        part_feat: [B, S, C, H, W] where C=8 for IGGT PartHead output.

    Returns:
        L2-normalized tensor of same shape.
    """
    return torch.nn.functional.normalize(part_feat.float(), p=2, dim=-3)


def part_feat_to_pca_rgb(part_feat: torch.Tensor) -> np.ndarray:
    """Reduce part_feat channels to 3-channel RGB via PCA for visualization.

    Args:
        part_feat: [B, S, C, H, W] or [S, C, H, W].

    Returns:
        np.ndarray of shape [B, S, 3, H, W] or [S, 3, H, W], values in [0, 1].
    """
    squeeze_batch = part_feat.ndim == 4
    if squeeze_batch:
        part_feat = part_feat.unsqueeze(0)

    B, S, C, H, W = part_feat.shape
    device = part_feat.device
    part_feat_np = part_feat.detach().cpu().float().numpy()

    pca = PCA(n_components=3)
    rgb_list = []
    for b in range(B):
        frames = []
        for s in range(S):
            feat = part_feat_np[b, s].reshape(C, -1).T  # [H*W, C]
            valid_mask = ~np.isnan(feat).any(axis=1)
            if valid_mask.sum() < 3:
                frames.append(np.zeros((3, H, W), dtype=np.float32))
                continue
            reduced = np.zeros((H * W, 3), dtype=np.float32)
            reduced[valid_mask] = pca.fit_transform(feat[valid_mask])
            reduced = reduced.reshape(H, W, 3).transpose(2, 0, 1)
            # Normalize to [0, 1]
            vmin, vmax = reduced.min(), reduced.max()
            if vmax - vmin > 1e-8:
                reduced = (reduced - vmin) / (vmax - vmin)
            frames.append(reduced)
        rgb_list.append(np.stack(frames, axis=0))
    result = np.stack(rgb_list, axis=0)  # [B, S, 3, H, W]
    if squeeze_batch:
        result = result[0]
    return result


def knn_avg_features_spatial(
    world_points: torch.Tensor,
    part_feat: torch.Tensor,
    k: int = 20,
) -> torch.Tensor:
    """Smooth part_feat by averaging with k nearest neighbors in 3D world space.

    Uses torch_geometric.nn.knn_graph if available, otherwise falls back to
    2D Gaussian smoothing (no extra deps required).

    Args:
        world_points: [B, S, H, W, 3] or [S, H, W, 3].
        part_feat: [B, S, C, H, W] or [S, C, H, W] (C=8).
        k: Number of nearest neighbors.

    Returns:
        Smoothed part_feat of same shape as input.
    """
    squeeze_batch = world_points.ndim == 4
    if squeeze_batch:
        world_points = world_points.unsqueeze(0)
        part_feat = part_feat.unsqueeze(0)

    B, S, C, H, W = part_feat.shape

    # Try torch_geometric KNN (IGGT official approach)
    try:
        from torch_geometric.nn import knn_graph
        import torch_scatter

        smoothed = []
        for b in range(B):
            frames = []
            for s in range(S):
                pts = world_points[b, s].reshape(-1, 3)  # [H*W, 3]
                feats = part_feat[b, s].reshape(C, -1).T  # [H*W, C]
                valid = ~torch.isnan(pts).any(dim=1)
                pts_valid = pts[valid].contiguous()
                feats_valid = feats[valid].contiguous()

                # Build KNN graph in 3D world space
                edge_index = knn_graph(pts_valid, k=k, loop=True)
                # Scatter-mean features along edges
                row, col = edge_index
                feats_avg = torch_scatter.scatter_mean(feats_valid[col], row, dim=0,
                                                       dim_size=pts_valid.shape[0])

                # Put back valid positions
                result = torch.zeros_like(feats)
                result[valid] = feats_avg
                result = result.T.reshape(C, H, W)
                frames.append(result)
            smoothed.append(torch.stack(frames, dim=0))
        result = torch.stack(smoothed, dim=0)
        if squeeze_batch:
            result = result[0]
        return result

    except ImportError:
        pass

    # Fallback: 2D Gaussian smoothing (no extra dependencies)
    from torch.nn.functional import conv2d

    kernel_size = max(3, min(k // 4, 9) | 1)  # odd, 3–9
    sigma = kernel_size / 4.0
    xs = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    gauss = torch.exp(-0.5 * (xs / sigma) ** 2)
    gauss_2d = gauss[:, None] * gauss[None, :]
    kernel = (gauss_2d / gauss_2d.sum())[None, None].repeat(C, 1, 1, 1)

    # Reshape [B,S,C,H,W] → [B*S, C, H, W], use groups=C for per-channel conv
    flat = part_feat.reshape(B * S, C, H, W).float()
    smooth = conv2d(flat, kernel.to(flat.device), padding=kernel_size // 2, groups=C)
    result = smooth.reshape(B, S, C, H, W).to(part_feat.dtype)
    if squeeze_batch:
        result = result[0]
    return result


def part_feat_to_instance_mask(
    part_feat: torch.Tensor,
    world_points: torch.Tensor = None,
    eps: float = 0.06,
    min_samples: int = 100,
    min_cluster_size: int = 500,
    knn_k: int = 20,
) -> np.ndarray:
    """Cluster part_feat into instance masks via HDBSCAN (IGGT official pipeline).

    Pipeline:
      1. L2-normalize along channel dim
      2. 3D KNN spatial smoothing (if world_points provided)
      3. Downsample for speed (min side to 280px)
      4. Merge all frames → HDBSCAN (cross-view consistent IDs)
      5. Reassign noise points via 1-NN in feature space
      6. Jet colormap (consistent color per cluster across frames)

    Prefers cuml HDBSCAN (GPU), falls back to hdbscan (CPU).

    Args:
        part_feat: [B, S, C, H, W] or [S, C, H, W] (C=8).
        world_points: [B, S, H, W, 3] or None for spatial smoothing.
        eps: HDBSCAN cluster_selection_epsilon.
        min_samples: HDBSCAN min_samples.
        min_cluster_size: HDBSCAN min_cluster_size.
        knn_k: K for spatial KNN smoothing.

    Returns:
        np.ndarray [B, S, 3, H, W] or [S, 3, H, W], dtype uint8.
    """
    squeeze_batch = part_feat.ndim == 4
    if squeeze_batch:
        part_feat = part_feat.unsqueeze(0)
        if world_points is not None:
            world_points = world_points.unsqueeze(0)

    B, S, C, H, W = part_feat.shape

    # Step 1: L2 normalize
    part_feat = torch.nn.functional.normalize(part_feat.float(), p=2, dim=2)

    # Step 2: 3D KNN spatial smoothing
    if world_points is not None:
        part_feat = knn_avg_features_spatial(world_points, part_feat, k=knn_k)

    # Step 3: Downsample for speed (HDBSCAN is O(n²))
    max_dim = 120  # reduced from 280 for CPU HDBSCAN feasibility
    if H > max_dim or W > max_dim:
        scale = max_dim / max(H, W)
        H_low, W_low = int(H * scale), int(W * scale)
        from torch.nn.functional import interpolate
        part_feat_low = interpolate(
            part_feat.reshape(B * S, C, H, W),
            size=(H_low, W_low), mode='bilinear', align_corners=False,
        ).reshape(B, S, C, H_low, W_low)
    else:
        H_low, W_low = H, W
        part_feat_low = part_feat

    # Step 3b: Subsample frames for clustering (HDBSCAN on all 49 frames is too slow)
    frame_stride = max(1, S // 8)  # cluster on ~8 frames
    cluster_frame_indices = list(range(0, S, frame_stride))
    part_feat_cluster = part_feat_low[:, cluster_frame_indices]  # [B, S_sub, C, H_low, W_low]

    part_feat_np = part_feat_cluster.detach().cpu().float().numpy()
    part_feat_full_np = part_feat.detach().cpu().float().numpy()

    # Step 4: Merge sampled frames → HDBSCAN
    all_pixels = part_feat_np.reshape(-1, C)  # [B*S_sub*H_low*W_low, C]

    # Prefer GPU-accelerated cuML HDBSCAN
    try:
        from cuml.cluster.hdbscan import HDBSCAN as cuHDBSCAN
        clusterer = cuHDBSCAN(
            cluster_selection_epsilon=eps,
            min_samples=min_samples,
            min_cluster_size=min_cluster_size,
            allow_single_cluster=False,
        )
        labels_low = clusterer.fit_predict(all_pixels)
    except ImportError:
        try:
            import hdbscan
            clusterer = hdbscan.HDBSCAN(
                cluster_selection_epsilon=eps,
                min_samples=min_samples,
                min_cluster_size=min_cluster_size,
                allow_single_cluster=False,
                metric='euclidean',
            )
            labels_low = clusterer.fit_predict(all_pixels)
        except ImportError:
            raise ImportError(
                "Neither cuml nor hdbscan is installed. "
                "Install with: pip install hdbscan (CPU) or pip install cuml (GPU)"
            )

    # Step 5: Propagate labels from cluster frames → all frames → full resolution
    labels_cluster = labels_low.reshape(B, len(cluster_frame_indices), H_low * W_low)
    from sklearn.neighbors import NearestNeighbors

    # Build feature banks from cluster frames (low-res)
    part_feat_cluster_np = part_feat_cluster.detach().cpu().float().numpy()  # [B, S_sub, C, H_low, W_low]
    part_feat_low_all_np = part_feat_low.detach().cpu().float().numpy()  # [B, S, C, H_low, W_low]
    part_feat_full_np = part_feat.detach().cpu().float().numpy()  # [B, S, C, H, W]

    labels_low_all = np.zeros((B, S, H_low * W_low), dtype=labels_cluster.dtype)
    for b in range(B):
        # Fit NN on cluster frames' low-res features
        cluster_feats = part_feat_cluster_np[b].reshape(-1, C)  # [S_sub*H_low*W_low, C]
        cluster_labels_flat = labels_cluster[b].reshape(-1)  # [S_sub*H_low*W_low]
        nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
        nn.fit(cluster_feats)
        for s in range(S):
            frame_feat = part_feat_low_all_np[b, s].reshape(-1, C)  # [H_low*W_low, C]
            indices = nn.kneighbors(frame_feat, return_distance=False)
            labels_low_all[b, s] = cluster_labels_flat[indices[:, 0]]

    labels_final = np.zeros((B, S, H * W), dtype=labels_low_all.dtype)
    for b in range(B):
        for s in range(S):
            low_labels = labels_low_all[b, s]
            low_feat = part_feat_low_all_np[b, s].reshape(-1, C)
            full_feat = part_feat_full_np[b, s].reshape(-1, C)

            # NN: low-res labels → full-res pixels
            nn = NearestNeighbors(n_neighbors=1, metric='euclidean')
            nn.fit(low_feat)
            indices = nn.kneighbors(full_feat, return_distance=False)
            full_labels = low_labels[indices[:, 0]]

            # Reassign noise (-1) to nearest valid neighbor
            noise_mask = full_labels == -1
            if noise_mask.any() and (full_labels >= 0).any():
                valid_feat = full_feat[full_labels >= 0]
                valid_labels = full_labels[full_labels >= 0]
                nn_noise = NearestNeighbors(n_neighbors=1, metric='euclidean')
                nn_noise.fit(valid_feat)
                noise_indices = nn_noise.kneighbors(
                    full_feat[noise_mask], return_distance=False)
                full_labels[noise_mask] = valid_labels[noise_indices[:, 0]]
            labels_final[b, s] = full_labels

    labels_final = labels_final.reshape(B, S, H, W)

    # Step 6: Jet colormap (consistent across frames)
    unique_labels = np.unique(labels_final)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    # Build jet-like colormap
    if n_clusters > 0:
        from matplotlib import cm
        cmap = cm.get_cmap('jet', n_clusters)
    else:
        cmap = None

    masks_all = np.zeros((B, S, 3, H, W), dtype=np.uint8)
    # Map cluster IDs to 0..n_clusters-1 for colormap indexing
    sorted_labels = sorted([l for l in unique_labels if l >= 0])
    label_to_idx = {l: i for i, l in enumerate(sorted_labels)}

    for b in range(B):
        for s in range(S):
            frame_labels = labels_final[b, s]
            rgb = np.zeros((H, W, 3), dtype=np.uint8)
            if cmap is not None:
                for label in sorted_labels:
                    mask = frame_labels == label
                    if mask.any():
                        color = (np.array(cmap(label_to_idx[label])[:3]) * 255).astype(np.uint8)
                        rgb[mask] = color
            # Noise pixels (if any left) stay black
            masks_all[b, s] = rgb.transpose(2, 0, 1)

    if squeeze_batch:
        masks_all = masks_all[0]
    return masks_all


def part_feat_cosine_similarity(
    part_feat_pred: torch.Tensor,
    part_feat_gt: torch.Tensor,
) -> torch.Tensor:
    """Compute cosine similarity between predicted and ground-truth part_feat.

    Normalizes along channel dim (dim=-3), then computes element-wise cosine
    similarity averaged over all spatial and batch dims.

    Args:
        part_feat_pred: [B, S, C, H, W].
        part_feat_gt: [B, S, C, H, W].

    Returns:
        Scalar tensor with mean cosine similarity.
    """
    pred_norm = torch.nn.functional.normalize(part_feat_pred.float(), p=2, dim=-3)
    gt_norm = torch.nn.functional.normalize(part_feat_gt.float(), p=2, dim=-3)
    cos_sim = (pred_norm * gt_norm).sum(dim=-3)  # [B, S, H, W]
    return cos_sim.mean()
