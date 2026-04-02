"""Lens 3: 3D shape plausibility analysis."""
import numpy as np
from scipy import ndimage
from collections import defaultdict


def stack_to_3d(slice_predictions: dict, organ_id: int) -> np.ndarray:
    """
    Stack 2D predictions into a 3D binary volume for a single organ.

    Args:
        slice_predictions: dict mapping slice_idx -> segmentation array (H, W)
        organ_id: target organ class

    Returns:
        volume: 3D binary array (D, H, W)
    """
    sorted_indices = sorted(slice_predictions.keys())
    if not sorted_indices:
        return np.zeros((0, 256, 256), dtype=bool)

    depth = sorted_indices[-1] - sorted_indices[0] + 1
    volume = np.zeros((depth, 256, 256), dtype=bool)

    for idx in sorted_indices:
        d = idx - sorted_indices[0]
        volume[d] = slice_predictions[idx] == organ_id

    return volume


def compute_shape_metrics(volume: np.ndarray) -> dict:
    """
    Compute shape metrics for a 3D organ volume.

    Returns dict with: surface_smoothness, compactness, connected_components,
                       volume, centroid_position, presence_span
    """
    if volume.sum() == 0:
        return {
            'surface_smoothness': 0.0,
            'compactness': 0.0,
            'connected_components': 0,
            'volume': 0,
            'centroid_position': (0, 0, 0),
            'presence_span': (0, 0),
        }

    voxel_count = int(volume.sum())

    # Connected components
    labeled, num_components = ndimage.label(volume)

    # Centroid
    coords = np.argwhere(volume)
    centroid = tuple(float(c) for c in coords.mean(axis=0))

    # Presence span (first and last slice with organ)
    slice_presence = volume.any(axis=(1, 2))
    present_slices = np.where(slice_presence)[0]
    if len(present_slices) > 0:
        presence_span = (int(present_slices[0]), int(present_slices[-1]))
        norm_span = (presence_span[1] - presence_span[0] + 1) / volume.shape[0]
    else:
        presence_span = (0, 0)
        norm_span = 0.0

    # Surface area approximation (count boundary voxels)
    eroded = ndimage.binary_erosion(volume)
    surface_voxels = volume.astype(int) - eroded.astype(int)
    surface_area = max(surface_voxels.sum(), 1)

    # Compactness: (36 * pi * V^2) / A^3
    compactness = (36 * np.pi * voxel_count**2) / (surface_area**3 + 1e-10)

    # Surface smoothness (variance of local normal estimates, simplified)
    # Use gradient magnitude variance as proxy
    if voxel_count > 10:
        gx = ndimage.sobel(volume.astype(float), axis=0)
        gy = ndimage.sobel(volume.astype(float), axis=1)
        gz = ndimage.sobel(volume.astype(float), axis=2)
        grad_mag = np.sqrt(gx**2 + gy**2 + gz**2)
        surface_mask = grad_mag > 0
        if surface_mask.sum() > 0:
            smoothness = float(grad_mag[surface_mask].var())
        else:
            smoothness = 0.0
    else:
        smoothness = 0.0

    return {
        'surface_smoothness': smoothness,
        'compactness': float(compactness),
        'connected_components': int(num_components),
        'volume': voxel_count,
        'centroid_position': centroid,
        'presence_span': presence_span,
        'norm_presence_span': float(norm_span),
    }


def compute_plausibility_score(metrics: dict, reference_stats: dict) -> dict:
    """
    Compute z-scores for each metric relative to training reference.

    Args:
        metrics: shape metrics for a test organ
        reference_stats: dict with 'mean' and 'std' per metric from training

    Returns:
        dict with z_scores per metric and combined plausibility score
    """
    z_scores = {}
    scalar_metrics = ['surface_smoothness', 'compactness', 'connected_components', 'volume', 'norm_presence_span']

    for metric_name in scalar_metrics:
        if metric_name in metrics and metric_name in reference_stats:
            ref = reference_stats[metric_name]
            mean = ref.get('mean', 0)
            std = ref.get('std', 1)
            if std > 0:
                z = abs(metrics[metric_name] - mean) / std
            else:
                z = 0.0
            z_scores[metric_name] = float(z)

    if z_scores:
        combined = float(np.mean(list(z_scores.values())))
    else:
        combined = 0.0

    return {
        'z_scores': z_scores,
        'plausibility_score': combined,
    }
