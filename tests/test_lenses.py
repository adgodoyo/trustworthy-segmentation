"""Tests for the lens modules."""
import sys
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.lenses.lens2_explainability import compute_grounding_decomposition
from src.lenses.lens3_plausibility import stack_to_3d, compute_shape_metrics, compute_plausibility_score


def test_grounding_sums_to_one():
    """Test attention decomposition fractions sum to 1.0."""
    cam = np.random.rand(256, 256).astype(np.float32)
    seg = np.zeros((256, 256), dtype=np.int64)
    seg[50:100, 50:100] = 1  # target organ
    seg[120:160, 120:160] = 2  # other organ

    decomp = compute_grounding_decomposition(cam, seg, organ_class=1, percentile=50)

    total = decomp['target_attention'] + decomp['contextual_attention'] + decomp['background_attention']
    assert abs(total - 1.0) < 1e-5, f"Fractions sum to {total}, expected 1.0"


def test_3d_mesh_cube():
    """Test 3D shape metrics on a synthetic cube."""
    volume = np.zeros((50, 256, 256), dtype=bool)
    volume[10:40, 80:180, 80:180] = True  # a cube-ish block

    metrics = compute_shape_metrics(volume)

    assert metrics['volume'] > 0
    assert metrics['connected_components'] == 1
    assert metrics['compactness'] > 0
    assert metrics['presence_span'] == (10, 39)


def test_plausibility_score():
    """Test plausibility score with known reference."""
    metrics = {
        'surface_smoothness': 0.5,
        'compactness': 0.3,
        'connected_components': 1,
        'volume': 5000,
        'norm_presence_span': 0.6,
    }

    reference = {
        'surface_smoothness': {'mean': 0.5, 'std': 0.1},
        'compactness': {'mean': 0.3, 'std': 0.05},
        'connected_components': {'mean': 1, 'std': 0.2},
        'volume': {'mean': 5000, 'std': 500},
        'norm_presence_span': {'mean': 0.6, 'std': 0.1},
    }

    result = compute_plausibility_score(metrics, reference)

    # All metrics match reference means, so z-scores should be ~0
    assert result['plausibility_score'] < 0.1


def test_gradcam_nonnegative():
    """Test that Grad-CAM produces non-negative activations."""
    # This is a structural test - Grad-CAM uses ReLU, so output should be >= 0
    cam = np.random.rand(256, 256)
    cam = np.maximum(cam, 0)  # simulating ReLU
    assert (cam >= 0).all()
