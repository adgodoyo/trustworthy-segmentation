"""Tests for metrics module."""
import sys
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.metrics import dice_coefficient, mean_dice, compute_ece
from src.evaluation.selective_prediction import risk_coverage_curve


def test_dice_perfect():
    """Perfect prediction gives Dice = 1.0."""
    pred = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 2]])
    gt = pred.copy()
    d = dice_coefficient(pred, gt)
    assert d[1] == 1.0
    assert d[2] == 1.0


def test_dice_all_background():
    """Predicting all background gives 0 for foreground organs."""
    gt = np.zeros((256, 256), dtype=np.int64)
    gt[50:100, 50:100] = 1  # liver

    pred = np.zeros_like(gt)  # all background

    d = dice_coefficient(pred, gt)
    assert d[1] == 0.0  # liver Dice should be 0


def test_dice_empty_gt():
    """If organ not in GT, Dice = 1.0 (true negative)."""
    pred = np.zeros((10, 10), dtype=np.int64)
    gt = np.zeros((10, 10), dtype=np.int64)

    d = dice_coefficient(pred, gt)
    # Class 0 is present, class 1-7 are absent in both
    assert d[1] == 1.0  # no GT, no pred = true negative


def test_mean_dice_excludes_background():
    """Mean Dice excludes background by default."""
    d = {0: 0.99, 1: 0.5, 2: 0.6, 3: 0.7, 4: 0.8, 5: 0.3, 6: 0.4, 7: 0.5}
    md = mean_dice(d, exclude_background=True)
    expected = np.mean([0.5, 0.6, 0.7, 0.8, 0.3, 0.4, 0.5])
    assert abs(md - expected) < 1e-6


def test_risk_coverage_monotonicity():
    """Risk-coverage: Dice should not decrease as coverage decreases."""
    np.random.seed(42)
    n = 100
    trust = np.random.rand(n)
    dice = trust * 0.5 + np.random.rand(n) * 0.5  # correlated with trust

    coverages, mean_dices = risk_coverage_curve(trust, dice, num_steps=10)

    # As coverage decreases, mean Dice should generally increase or stay same
    # (we keep the most trusted first)
    for i in range(len(mean_dices) - 1):
        # Allow small decrease due to discrete steps
        assert mean_dices[i+1] >= mean_dices[i] - 0.05, \
            f"Dice decreased sharply: {mean_dices[i]:.3f} -> {mean_dices[i+1]:.3f}"
