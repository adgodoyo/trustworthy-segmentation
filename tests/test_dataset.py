"""Tests for the dataset module."""
import sys
import json
import tempfile
import numpy as np
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset import AbdominalDataset
from src.data.preprocessing import clean_labels


@pytest.fixture
def sample_data(tmp_path):
    """Create sample npz files and manifest."""
    npz_dir = tmp_path / "ct_256" / "train" / "npz"
    npz_dir.mkdir(parents=True)

    manifest = []
    for i in range(10):
        img = np.random.rand(256, 256).astype(np.float64)
        lbl = np.zeros((256, 256), dtype=np.uint8)
        lbl[50:100, 50:100] = 1  # liver
        lbl[120:160, 120:160] = 2  # right kidney
        if i > 3:
            lbl[30:35, 30:35] = 6  # gallbladder

        path = npz_dir / f"ct_1001_slice_{80+i:03d}.npz"
        np.savez(path, image=img, label=lbl)

        manifest.append({
            'path': str(path),
            'subject_id': 'ct_1001',
            'slice_num': 80 + i,
            'modality': 'ct_256',
            'split': 'train',
        })

    manifest_path = tmp_path / "manifest.json"
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f)

    return manifest_path, manifest


@pytest.fixture
def config():
    return {
        'preprocessing': {'window_size': 5, 'stride': 3},
        'training': {
            'augmentation': {
                'horizontal_flip': True,
                'vertical_flip': True,
                'rotation_degrees': 0,
                'brightness_jitter': 0.05,
                'contrast_jitter': 0.05,
                'gaussian_noise_std': 0.01,
            }
        }
    }


def test_25d_loading(sample_data, config):
    """Test that 2.5D loading produces 5-channel tensors."""
    manifest_path, _ = sample_data
    dataset = AbdominalDataset(str(manifest_path), config, augment=False, stride=1)

    images, labels, meta = dataset[3]
    assert images.shape == (5, 256, 256), f"Expected (5, 256, 256), got {images.shape}"
    assert labels.shape == (256, 256)


def test_boundary_reflection(sample_data, config):
    """Test that boundary slices use reflection padding."""
    manifest_path, _ = sample_data
    dataset = AbdominalDataset(str(manifest_path), config, augment=False, stride=1)

    # First slice - should use reflection
    images, _, _ = dataset[0]
    assert images.shape == (5, 256, 256)

    # Last slice
    images, _, _ = dataset[len(dataset) - 1]
    assert images.shape == (5, 256, 256)


def test_stride_subsampling(sample_data, config):
    """Test stride subsampling reduces dataset size."""
    manifest_path, _ = sample_data

    ds_full = AbdominalDataset(str(manifest_path), config, augment=False, stride=1)
    ds_stride3 = AbdominalDataset(str(manifest_path), config, augment=False, stride=3)

    assert len(ds_stride3) < len(ds_full)


def test_label_cleaning():
    """Test that tiny annotations are removed."""
    label = np.zeros((256, 256), dtype=np.uint8)
    label[0:2, 0:2] = 3  # 4 pixels - below threshold
    label[100:150, 100:150] = 1  # large region

    cleaned, removed = clean_labels(label, threshold=10)

    assert 3 in removed
    assert (cleaned == 3).sum() == 0
    assert (cleaned == 1).sum() == 50 * 50


def test_augmentation_preserves_labels(sample_data, config):
    """Test augmentations don't create invalid label values."""
    manifest_path, _ = sample_data
    dataset = AbdominalDataset(str(manifest_path), config, augment=True, stride=1)

    for i in range(min(5, len(dataset))):
        _, labels, _ = dataset[i]
        unique = set(labels.numpy().flatten())
        assert unique.issubset(set(range(8))), f"Invalid labels: {unique}"


def test_flip(sample_data, config):
    """Test horizontal flip."""
    manifest_path, _ = sample_data

    ds_noflip = AbdominalDataset(str(manifest_path), config, augment=False, stride=1, flip_horizontal=False)
    ds_flip = AbdominalDataset(str(manifest_path), config, augment=False, stride=1, flip_horizontal=True)

    img_noflip, _, _ = ds_noflip[0]
    img_flip, _, _ = ds_flip[0]

    # They should be different (flipped)
    assert not np.allclose(img_noflip.numpy(), img_flip.numpy())
