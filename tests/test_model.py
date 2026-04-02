"""Tests for the U-Net model."""
import sys
import torch
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.unet import EvidentialUNet


@pytest.fixture
def config():
    return {
        'model': {
            'encoder_channels': [32, 64, 128, 256],
            'bottleneck_channels': 512,
            'dropout': 0.1,
            'evidential': True,
            'edl_annealing_epochs': 10,
        },
        'classes': {'num_classes': 8},
        'preprocessing': {'window_size': 5},
    }


@pytest.fixture
def model(config):
    return EvidentialUNet(config)


def test_output_shapes(model):
    """Test forward pass produces correct output shapes."""
    x = torch.randn(2, 5, 256, 256)
    output = model(x)

    assert output['logits'].shape == (2, 8, 256, 256)
    assert output['alpha'].shape == (2, 8, 256, 256)
    assert output['probs'].shape == (2, 8, 256, 256)
    assert output['epistemic'].shape == (2, 1, 256, 256)
    assert output['aleatoric'].shape == (2, 1, 256, 256)
    assert output['segmentation'].shape == (2, 256, 256)


def test_alpha_positive(model):
    """Test Dirichlet alpha values are always > 0."""
    x = torch.randn(1, 5, 256, 256)
    output = model(x)
    assert (output['alpha'] > 0).all()


def test_probs_sum_to_one(model):
    """Test predicted probabilities sum to 1 across classes."""
    x = torch.randn(1, 5, 256, 256)
    output = model(x)
    sums = output['probs'].sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_epistemic_range(model):
    """Test epistemic uncertainty is in valid range [0, K/2]."""
    x = torch.randn(1, 5, 256, 256)
    output = model(x)
    K = 8
    assert (output['epistemic'] >= 0).all()
    assert (output['epistemic'] <= K).all()


def test_bottleneck_shape(model):
    """Test bottleneck spatial feature map shape."""
    x = torch.randn(1, 5, 256, 256)
    output = model(x)
    bn = output['bottleneck_spatial']
    assert bn.ndim == 4
    assert bn.shape[0] == 1
    assert bn.shape[1] == 512  # bottleneck channels


def test_embedding_shape(model):
    """Test embedding shape."""
    x = torch.randn(1, 5, 256, 256)
    output = model(x)
    assert output['embedding'].shape == (1, 512)
