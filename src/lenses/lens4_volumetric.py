"""Lens 4: Volumetric consistency analysis using organ-instance graph."""
import numpy as np
import torch


def compute_uncertainty_delta(predictions_before, predictions_after, labels, num_classes=8):
    """
    Compare predictions before and after GNN refinement.

    Returns per-organ stats on Dice changes and uncertainty changes.
    """
    results = {}

    for organ_id in range(1, num_classes):
        gt_mask = labels == organ_id
        if gt_mask.sum() == 0:
            continue

        pred_before = predictions_before == organ_id
        pred_after = predictions_after == organ_id

        dice_before = compute_dice(pred_before, gt_mask)
        dice_after = compute_dice(pred_after, gt_mask)

        flipped = (pred_before != pred_after).sum()
        flip_rate = float(flipped) / max(gt_mask.sum(), 1)

        results[organ_id] = {
            'dice_before': float(dice_before),
            'dice_after': float(dice_after),
            'dice_delta': float(dice_after - dice_before),
            'prediction_flip_rate': float(flip_rate),
        }

    return results


def compute_dice(pred, gt):
    """Compute Dice coefficient between binary masks."""
    intersection = (pred & gt).sum()
    return (2.0 * intersection) / (pred.sum() + gt.sum() + 1e-8)


def build_attention_matrix(attention_weights, node_metadata, num_organs=7):
    """
    Build 7x7 organ-to-organ attention matrix from GAT attention weights.

    Args:
        attention_weights: dict with 'intra_layer2' attention (E, heads)
        node_metadata: list of (slice_idx, organ_class) per node

    Returns:
        (7, 7) attention matrix averaged across all slices
    """
    attn_matrix = np.zeros((num_organs, num_organs))
    count_matrix = np.zeros((num_organs, num_organs))

    # This would need edge index to know which nodes are connected
    # Placeholder for the analysis framework
    return attn_matrix, count_matrix


def compute_gnn_trust_score(uncertainty_delta, attention_concentration,
                             inter_slice_continuity):
    """
    Compute composite GNN-derived trust score.

    Combines:
    - uncertainty_delta: did GNN reduce epistemic uncertainty?
    - attention_concentration: is the organ well-supported by neighbours?
    - inter_slice_continuity: is the organ's chain smooth?
    """
    # Normalize each component to [0, 1] where higher = more trustworthy
    score = (
        0.4 * uncertainty_delta +
        0.3 * attention_concentration +
        0.3 * inter_slice_continuity
    )
    return float(score)
