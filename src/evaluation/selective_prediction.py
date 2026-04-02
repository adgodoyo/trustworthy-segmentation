"""Selective prediction: risk-coverage curves."""
import numpy as np


def risk_coverage_curve(trust_scores, dice_scores, num_steps=20):
    """
    Compute risk-coverage curve.

    Args:
        trust_scores: (N,) trust scores (higher = more trusted, kept first)
        dice_scores: (N,) per-prediction Dice scores
        num_steps: number of coverage levels

    Returns:
        coverages: list of coverage fractions
        mean_dices: list of mean Dice at each coverage level
    """
    # Sort by trust score (descending - keep most trusted first)
    order = np.argsort(-trust_scores)
    sorted_dice = dice_scores[order]

    n = len(sorted_dice)
    coverages = []
    mean_dices = []

    for step in range(num_steps + 1):
        coverage = 1.0 - step / num_steps * 0.5  # 100% down to 50%
        k = max(1, int(coverage * n))
        kept = sorted_dice[:k]

        coverages.append(float(coverage))
        mean_dices.append(float(kept.mean()))

    return coverages, mean_dices


def coverage_at_threshold(trust_scores, dice_scores, dice_threshold=0.8):
    """
    Find maximum coverage where mean Dice >= threshold.

    Returns float coverage fraction.
    """
    order = np.argsort(-trust_scores)
    sorted_dice = dice_scores[order]
    n = len(sorted_dice)

    best_coverage = 0.0
    for k in range(n, 0, -1):
        if sorted_dice[:k].mean() >= dice_threshold:
            best_coverage = k / n
            break

    return float(best_coverage)
