"""Data preprocessing: orientation checks, label cleaning, split verification."""
import json
import numpy as np
from pathlib import Path
from collections import defaultdict


def scan_npz_files(data_root: str, modality: str, split: str) -> list:
    """Scan and validate all .npz files for a modality/split."""
    npz_dir = Path(data_root) / modality / split / 'npz'
    if not npz_dir.exists():
        raise FileNotFoundError(f"Directory not found: {npz_dir}")

    files = sorted([f for f in npz_dir.glob('*.npz')])
    entries = []

    for f in files:
        name = f.stem
        parts = name.split('_')
        # e.g., ct_1001_slice_080
        subject_id = f"{parts[0]}_{parts[1]}"
        slice_num = int(parts[-1])
        entries.append({
            'path': str(f),
            'subject_id': subject_id,
            'slice_num': slice_num,
            'modality': modality,
            'split': split,
        })

    return entries


def verify_npz(path: str) -> dict:
    """Verify a single .npz file has correct contents."""
    data = np.load(path)
    result = {'path': path, 'valid': True, 'errors': []}

    if 'image' not in data:
        result['valid'] = False
        result['errors'].append('missing image key')
    if 'label' not in data:
        result['valid'] = False
        result['errors'].append('missing label key')

    if result['valid']:
        img = data['image']
        lbl = data['label']

        if img.shape != (256, 256):
            result['valid'] = False
            result['errors'].append(f'image shape {img.shape} != (256,256)')
        if lbl.shape != (256, 256):
            result['valid'] = False
            result['errors'].append(f'label shape {lbl.shape} != (256,256)')

        unique_labels = set(np.unique(lbl))
        if not unique_labels.issubset(set(range(8))):
            result['valid'] = False
            result['errors'].append(f'invalid label values: {unique_labels - set(range(8))}')

        result['dtype_image'] = str(img.dtype)
        result['dtype_label'] = str(lbl.dtype)
        result['intensity_min'] = float(img.min())
        result['intensity_max'] = float(img.max())
        result['intensity_mean'] = float(img.mean())

    return result


def compute_organ_centroids(data_root: str, modality: str, split: str = 'train') -> dict:
    """Compute mean centroid X position per organ for orientation checking."""
    entries = scan_npz_files(data_root, modality, split)

    organ_x_positions = defaultdict(list)

    for entry in entries:
        data = np.load(entry['path'])
        label = data['label']

        for organ_id in range(1, 8):
            mask = label == organ_id
            if mask.sum() > 0:
                ys, xs = np.where(mask)
                organ_x_positions[organ_id].append(float(xs.mean()))

    centroids = {}
    for organ_id, positions in organ_x_positions.items():
        centroids[organ_id] = {
            'mean_x': float(np.mean(positions)),
            'std_x': float(np.std(positions)),
            'n_slices': len(positions)
        }

    return centroids


def clean_labels(label: np.ndarray, threshold: int = 10) -> tuple:
    """Remove organ annotations smaller than threshold pixels."""
    cleaned = label.copy()
    removed = {}

    for organ_id in range(1, 8):
        mask = cleaned == organ_id
        area = mask.sum()
        if 0 < area < threshold:
            cleaned[mask] = 0
            removed[organ_id] = int(area)

    return cleaned, removed


def compute_class_weights(data_root: str, manifest: list) -> np.ndarray:
    """Compute median frequency balancing weights from training data."""
    class_pixel_counts = np.zeros(8, dtype=np.int64)

    for entry in manifest:
        data = np.load(entry['path'])
        label = data['label']
        for c in range(8):
            class_pixel_counts[c] += (label == c).sum()

    total_pixels = class_pixel_counts.sum()
    class_frequencies = class_pixel_counts / total_pixels
    median_freq = np.median(class_frequencies[class_frequencies > 0])

    weights = np.zeros(8, dtype=np.float32)
    for c in range(8):
        if class_frequencies[c] > 0:
            weights[c] = median_freq / class_frequencies[c]
        else:
            weights[c] = 0.0

    return weights
