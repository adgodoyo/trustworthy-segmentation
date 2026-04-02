"""Segmentation metrics: Dice, ECE, calibration."""
import numpy as np
import torch


def dice_coefficient(pred, gt, num_classes=8):
    """
    Compute per-class Dice coefficient.

    Args:
        pred: (H, W) predicted segmentation (integer labels)
        gt: (H, W) ground truth segmentation
        num_classes: number of classes

    Returns:
        dict mapping class_id -> Dice score
    """
    dice = {}
    for c in range(num_classes):
        pred_c = pred == c
        gt_c = gt == c

        intersection = (pred_c & gt_c).sum()
        union = pred_c.sum() + gt_c.sum()

        if union == 0:
            dice[c] = 1.0 if gt_c.sum() == 0 else 0.0
        else:
            dice[c] = float(2.0 * intersection / union)

    return dice


def mean_dice(dice_dict, exclude_background=True):
    """Compute mean Dice, optionally excluding background."""
    classes = [c for c in dice_dict if (c > 0 or not exclude_background)]
    if not classes:
        return 0.0
    return float(np.mean([dice_dict[c] for c in classes]))


def compute_ece(probs, labels, num_bins=15):
    """
    Compute Expected Calibration Error.

    Args:
        probs: (C, H, W) or (B, C, H, W) predicted probabilities
        labels: (H, W) or (B, H, W) ground truth
        num_bins: number of calibration bins

    Returns:
        float: ECE value
    """
    if probs.ndim == 4:
        probs = probs.reshape(probs.shape[0] * probs.shape[1], -1)
        labels = labels.flatten()

    if isinstance(probs, torch.Tensor):
        probs = probs.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()

    pred_class = probs.argmax(axis=0).flatten() if probs.ndim > 1 else probs.argmax(axis=0)
    max_prob = probs.max(axis=0).flatten() if probs.ndim > 1 else probs.max(axis=0)
    labels_flat = labels.flatten()

    correct = (pred_class == labels_flat).astype(float)

    ece = 0.0
    total = len(max_prob)

    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    for i in range(num_bins):
        in_bin = (max_prob >= bin_boundaries[i]) & (max_prob < bin_boundaries[i + 1])
        count = in_bin.sum()
        if count > 0:
            acc = correct[in_bin].mean()
            conf = max_prob[in_bin].mean()
            ece += (count / total) * abs(acc - conf)

    return float(ece)
