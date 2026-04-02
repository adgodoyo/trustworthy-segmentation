"""Lens 1: Evidential uncertainty extraction and analysis."""
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.stats import pointbiserialr


def compute_boundary_mask(organ_mask: np.ndarray, width: int = 3) -> np.ndarray:
    """Compute boundary region of an organ mask."""
    struct = np.ones((width, width))
    dilated = binary_dilation(organ_mask, structure=struct)
    eroded = binary_erosion(organ_mask, structure=struct)
    return dilated & ~eroded


def per_organ_uncertainty(segmentation, label, epistemic, aleatoric, num_classes=8):
    """
    Compute per-organ uncertainty statistics.

    Returns dict mapping organ_id -> stats dict.
    """
    results = {}

    for organ_id in range(1, num_classes):
        gt_mask = label == organ_id
        pred_mask = segmentation == organ_id

        if gt_mask.sum() == 0:
            continue

        stats = {}

        # Mean uncertainty within GT organ mask
        stats['mean_epistemic'] = float(epistemic[gt_mask].mean())
        stats['mean_aleatoric'] = float(aleatoric[gt_mask].mean())

        # Boundary uncertainty
        boundary = compute_boundary_mask(gt_mask)
        if boundary.sum() > 0:
            stats['boundary_epistemic'] = float(epistemic[boundary].mean())
            stats['boundary_aleatoric'] = float(aleatoric[boundary].mean())
        else:
            stats['boundary_epistemic'] = 0.0
            stats['boundary_aleatoric'] = 0.0

        # Uncertainty-error correlation
        correct = (segmentation == label).astype(float)
        if gt_mask.sum() > 10:
            try:
                corr_ep, _ = pointbiserialr(correct[gt_mask], epistemic[gt_mask])
                stats['epistemic_error_corr'] = float(corr_ep) if not np.isnan(corr_ep) else 0.0
            except Exception:
                stats['epistemic_error_corr'] = 0.0
        else:
            stats['epistemic_error_corr'] = 0.0

        stats['gt_area'] = int(gt_mask.sum())
        stats['pred_area'] = int(pred_mask.sum())

        results[organ_id] = stats

    return results


def compute_calibration(probs, labels, num_bins=15, num_classes=8):
    """
    Compute reliability diagram data and ECE.

    Args:
        probs: (C, H, W) predicted probabilities
        labels: (H, W) ground truth
        num_bins: number of calibration bins

    Returns:
        dict with bin data and ECE
    """
    # Flatten
    pred_class = probs.argmax(axis=0).flatten()
    max_prob = probs.max(axis=0).flatten()
    labels_flat = labels.flatten()

    correct = (pred_class == labels_flat).astype(float)

    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_accs = []
    bin_confs = []
    bin_counts = []

    ece = 0.0
    total = len(max_prob)

    for i in range(num_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (max_prob >= lo) & (max_prob < hi)
        count = in_bin.sum()

        if count > 0:
            acc = correct[in_bin].mean()
            conf = max_prob[in_bin].mean()
            bin_accs.append(float(acc))
            bin_confs.append(float(conf))
            bin_counts.append(int(count))
            ece += (count / total) * abs(acc - conf)
        else:
            bin_accs.append(0.0)
            bin_confs.append(float((lo + hi) / 2))
            bin_counts.append(0)

    # Per-class ECE
    class_ece = {}
    for c in range(num_classes):
        c_mask = labels_flat == c
        if c_mask.sum() == 0:
            continue
        c_probs = probs[c].flatten()[c_mask]
        c_correct = (pred_class[c_mask] == c).astype(float)

        c_ece = 0.0
        c_total = c_mask.sum()
        for i in range(num_bins):
            lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
            in_bin = (c_probs >= lo) & (c_probs < hi)
            count = in_bin.sum()
            if count > 0:
                acc = c_correct[in_bin].mean()
                conf = c_probs[in_bin].mean()
                c_ece += (count / c_total) * abs(acc - conf)
        class_ece[c] = float(c_ece)

    return {
        'ece': float(ece),
        'class_ece': class_ece,
        'bin_accuracies': bin_accs,
        'bin_confidences': bin_confs,
        'bin_counts': bin_counts,
    }
