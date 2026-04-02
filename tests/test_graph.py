"""Tests for the organ-instance graph."""
import sys
import numpy as np
import torch
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.organ_graph import build_organ_graph, OrganGAT


@pytest.fixture
def synthetic_patient():
    """Create synthetic predictions for 10 slices with 3 organs each."""
    predictions = []
    images = []

    for i in range(10):
        seg = np.zeros((256, 256), dtype=np.int64)
        seg[50:100, 50:100] = 1   # liver
        seg[120:160, 120:160] = 2  # right kidney
        seg[120:160, 50:100] = 4   # spleen

        probs = np.zeros((8, 256, 256), dtype=np.float32)
        for c in range(8):
            probs[c] = (seg == c).astype(np.float32) * 0.9 + 0.01

        predictions.append({
            'segmentation': seg,
            'probs': probs,
            'epistemic': np.ones((1, 256, 256), dtype=np.float32) * 0.1,
            'aleatoric': np.ones((1, 256, 256), dtype=np.float32) * 0.2,
        })
        images.append(np.random.rand(256, 256).astype(np.float32))

    return predictions, images


@pytest.fixture
def gnn_config():
    return {
        'gnn': {
            'graph_stride': 1,
            'min_organ_area': 10,
            'organ_embedding_dim': 64,
            'hidden_dim': 32,
            'num_heads': 2,
        },
        'classes': {'num_classes': 8},
    }


def test_graph_construction(synthetic_patient, gnn_config):
    """Test graph building on synthetic data."""
    predictions, images = synthetic_patient

    nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
        predictions, [None]*10, images, gnn_config['gnn'])

    # 10 slices x 3 organs = 30 nodes
    assert nodes.size(0) == 30, f"Expected 30 nodes, got {nodes.size(0)}"
    assert len(metadata) == 30


def test_intra_edges_within_slice(synthetic_patient, gnn_config):
    """Test intra-slice edges only connect organs within same slice."""
    predictions, images = synthetic_patient

    nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
        predictions, [None]*10, images, gnn_config['gnn'])

    # Check each intra edge connects organs in same slice
    for e in range(intra_ei.size(1)):
        src, dst = intra_ei[0, e].item(), intra_ei[1, e].item()
        assert metadata[src][0] == metadata[dst][0], \
            f"Intra-edge connects different slices: {metadata[src]} and {metadata[dst]}"


def test_inter_edges_same_organ(synthetic_patient, gnn_config):
    """Test inter-slice edges only connect same organ class."""
    predictions, images = synthetic_patient

    nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
        predictions, [None]*10, images, gnn_config['gnn'])

    for e in range(inter_ei.size(1)):
        src, dst = inter_ei[0, e].item(), inter_ei[1, e].item()
        assert metadata[src][1] == metadata[dst][1], \
            f"Inter-edge connects different organs: {metadata[src]} and {metadata[dst]}"


def test_edge_feature_dims(synthetic_patient, gnn_config):
    """Test edge features have correct dimensions."""
    predictions, images = synthetic_patient

    nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
        predictions, [None]*10, images, gnn_config['gnn'])

    if intra_ef.size(0) > 0:
        assert intra_ef.size(1) == 3, f"Intra edge features should be 3, got {intra_ef.size(1)}"
    if inter_ef.size(0) > 0:
        assert inter_ef.size(1) == 4, f"Inter edge features should be 4, got {inter_ef.size(1)}"


def test_gat_forward(synthetic_patient, gnn_config):
    """Test GAT forward pass."""
    predictions, images = synthetic_patient

    nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
        predictions, [None]*10, images, gnn_config['gnn'])

    model = OrganGAT(gnn_config, node_feature_dim=nodes.size(1))
    corrections, attn_dict = model(nodes, intra_ei, intra_ef, inter_ei, inter_ef)

    assert corrections.shape == (30, 8)
    assert 'intra_layer1' in attn_dict


def test_single_organ_slice():
    """Test patient where one organ appears in only 1 slice."""
    predictions = []
    images = []

    for i in range(5):
        seg = np.zeros((256, 256), dtype=np.int64)
        seg[50:100, 50:100] = 1  # liver always
        if i == 2:
            seg[150:180, 150:180] = 6  # gallbladder only in slice 2

        probs = np.zeros((8, 256, 256), dtype=np.float32)
        for c in range(8):
            probs[c] = (seg == c).astype(np.float32) * 0.9 + 0.01

        predictions.append({
            'segmentation': seg,
            'probs': probs,
            'epistemic': np.ones((1, 256, 256), dtype=np.float32) * 0.1,
            'aleatoric': np.ones((1, 256, 256), dtype=np.float32) * 0.2,
        })
        images.append(np.random.rand(256, 256).astype(np.float32))

    cfg = {'graph_stride': 1, 'min_organ_area': 10, 'organ_embedding_dim': 64}

    nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
        predictions, [None]*5, images, cfg)

    # Gallbladder node exists but has no inter-slice edges
    gb_nodes = [i for i, (s, o) in enumerate(metadata) if o == 6]
    assert len(gb_nodes) == 1  # only in one slice

    # Check no inter-slice edges for gallbladder
    for e in range(inter_ei.size(1)):
        src, dst = inter_ei[0, e].item(), inter_ei[1, e].item()
        assert src not in gb_nodes or metadata[dst][1] != 6 or metadata[src][0] == metadata[dst][0]
