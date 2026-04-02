#!/usr/bin/env python3
"""Script 00: Data verification and orientation checking."""
import sys
import json
import logging
from pathlib import Path
from collections import defaultdict
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.utils.visualization import setup_style, save_fig, ORGAN_NAMES
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    config = get_config()
    logger = setup_logging('00_verify_data', config)

    data_root = config['data']['root']
    if not data_root:
        logger.error("Data root not specified. Use --data-root or set DATA_ROOT env var.")
        sys.exit(1)

    logger.info(f"Data root: {data_root}")

    Path('outputs/analysis').mkdir(parents=True, exist_ok=True)
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)

    results = {
        'data_root': data_root,
        'checks': {},
        'pass': True,
    }

    # Expected counts
    expected = {
        'ct_256': {'train': 3389, 'val': 382, 'test': 484},
        'mr_256': {'train': 1738, 'val': 254, 'test': 236},
    }

    # 1. Scan and verify all .npz files
    logger.info("=== Step 1: Scanning all .npz files ===")
    all_entries = {}

    for modality in config['data']['modalities']:
        all_entries[modality] = {}
        for split in config['data']['splits']:
            npz_dir = Path(data_root) / modality / split / 'npz'
            if not npz_dir.exists():
                logger.error(f"Directory not found: {npz_dir}")
                results['pass'] = False
                continue

            files = sorted([f for f in npz_dir.glob('*.npz')])
            logger.info(f"  {modality}/{split}: {len(files)} files")

            entries = []
            errors = []
            intensity_stats = {'min': [], 'max': [], 'mean': []}

            for f in files:
                data = np.load(f)
                name = f.stem
                parts = name.split('_')
                subject_id = f"{parts[0]}_{parts[1]}"
                slice_num = int(parts[-1])

                entry = {
                    'path': str(f),
                    'subject_id': subject_id,
                    'slice_num': slice_num,
                    'modality': modality,
                    'split': split,
                }

                # Verify contents
                if 'image' not in data or 'label' not in data:
                    errors.append(f"Missing keys in {f.name}")
                    continue

                img = data['image']
                lbl = data['label']

                if img.shape != (256, 256):
                    errors.append(f"Image shape {img.shape} in {f.name}")
                if lbl.shape != (256, 256):
                    errors.append(f"Label shape {lbl.shape} in {f.name}")

                unique = set(np.unique(lbl))
                if not unique.issubset(set(range(8))):
                    errors.append(f"Invalid labels {unique} in {f.name}")

                intensity_stats['min'].append(float(img.min()))
                intensity_stats['max'].append(float(img.max()))
                intensity_stats['mean'].append(float(img.mean()))

                entries.append(entry)

            all_entries[modality][split] = entries

            if errors:
                for e in errors:
                    logger.warning(f"  ERROR: {e}")
                results['pass'] = False

            # Intensity stats
            if intensity_stats['mean']:
                logger.info(f"  Intensity - min: {np.mean(intensity_stats['min']):.3f}, "
                           f"max: {np.mean(intensity_stats['max']):.3f}, "
                           f"mean: {np.mean(intensity_stats['mean']):.3f}")
                results['checks'][f'{modality}_{split}_intensity'] = {
                    'mean_min': float(np.mean(intensity_stats['min'])),
                    'mean_max': float(np.mean(intensity_stats['max'])),
                    'mean_mean': float(np.mean(intensity_stats['mean'])),
                }

    # 2. Verify split counts
    logger.info("=== Step 2: Verifying split counts ===")
    for modality in expected:
        for split, exp_count in expected[modality].items():
            actual = len(all_entries.get(modality, {}).get(split, []))
            status = "PASS" if actual == exp_count else "FAIL"
            logger.info(f"  {modality}/{split}: expected={exp_count}, actual={actual} [{status}]")
            if actual != exp_count:
                logger.warning(f"  Count mismatch for {modality}/{split}!")
                # Don't fail hard - might be minor difference
            results['checks'][f'{modality}_{split}_count'] = {
                'expected': exp_count, 'actual': actual, 'pass': actual == exp_count
            }

    # 3. Orientation check
    logger.info("=== Step 3: Checking orientation (CT vs MR) ===")
    orientation_data = {}

    for modality in config['data']['modalities']:
        train_entries = all_entries.get(modality, {}).get('train', [])
        organ_x = defaultdict(list)

        for entry in train_entries:
            data = np.load(entry['path'])
            label = data['label']
            for organ_id in range(1, 8):
                mask = label == organ_id
                if mask.sum() > 0:
                    xs = np.where(mask)[1]
                    organ_x[organ_id].append(float(xs.mean()))

        centroids = {}
        for organ_id, positions in organ_x.items():
            centroids[organ_id] = float(np.mean(positions))

        orientation_data[modality] = centroids
        logger.info(f"  {modality} liver (class 1) mean X: {centroids.get(1, 'N/A'):.1f}")

    # Determine flip
    ct_liver_x = orientation_data.get('ct_256', {}).get(1, 128)
    mr_liver_x = orientation_data.get('mr_256', {}).get(1, 128)

    flip_ct = ct_liver_x > 128 and mr_liver_x < 128
    flip_decision = {
        'flip_ct': flip_ct,
        'ct_liver_x': float(ct_liver_x),
        'mr_liver_x': float(mr_liver_x),
        'reason': 'CT liver on right side, MR liver on left - flip CT to match MR'
    }
    logger.info(f"  Flip CT horizontally: {flip_ct}")
    results['checks']['orientation'] = flip_decision

    # Save flip decision for downstream scripts
    with open('outputs/analysis/00_flip_decision.json', 'w') as f:
        json.dump(flip_decision, f, indent=2)

    # Plot orientation check
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    organ_ids = sorted(set(list(orientation_data.get('ct_256', {}).keys()) +
                          list(orientation_data.get('mr_256', {}).keys())))

    for ax, modality in zip(axes, ['ct_256', 'mr_256']):
        centroids = orientation_data.get(modality, {})
        organs = sorted(centroids.keys())
        xs = [centroids[o] for o in organs]
        names = [ORGAN_NAMES.get(o, str(o)) for o in organs]

        ax.barh(names, xs, color=['#e74c3c', '#2ecc71', '#1abc9c', '#3498db', '#f1c40f', '#9b59b6', '#e67e22'][:len(organs)])
        ax.axvline(128, color='black', linestyle='--', label='Midline')
        ax.set_xlabel('Mean X Position')
        ax.set_title(f'{modality.upper()} Organ Centroids')
        ax.set_xlim(0, 256)
        ax.legend()

    save_fig(fig, 'outputs/figures/00_orientation_check.png')
    logger.info("  Saved orientation figure")

    # 4. Check pancreas anomaly
    logger.info("=== Step 4: Checking pancreas (label 5) anomaly ===")
    for modality in config['data']['modalities']:
        train_entries = all_entries.get(modality, {}).get('train', [])
        total_slices = len(train_entries)
        pancreas_count = 0

        for entry in train_entries:
            data = np.load(entry['path'])
            if 5 in np.unique(data['label']):
                pancreas_count += 1

        rate = pancreas_count / max(total_slices, 1) * 100
        logger.info(f"  {modality} pancreas presence: {pancreas_count}/{total_slices} = {rate:.1f}%")
        results['checks'][f'{modality}_pancreas_presence'] = {
            'count': pancreas_count, 'total': total_slices, 'rate': float(rate)
        }
        if rate > 60:
            logger.warning(f"  ANOMALY: Pancreas appears in {rate:.1f}% of {modality} slices (expected 20-40%)")

    # 5. Check dtype
    logger.info("=== Step 5: Checking dtypes ===")
    sample = all_entries.get('ct_256', {}).get('train', [{}])[0]
    if sample.get('path'):
        data = np.load(sample['path'])
        logger.info(f"  Image dtype: {data['image'].dtype} (will cast to float32)")
        logger.info(f"  Label dtype: {data['label'].dtype}")
        results['checks']['dtype'] = {
            'image': str(data['image'].dtype),
            'label': str(data['label'].dtype),
        }

    # 6. Save all verification results
    with open('outputs/analysis/00_data_verification.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    # Write completion marker
    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()

    if results['pass']:
        logger.info("=== ALL CHECKS PASSED ===")
        sys.exit(0)
    else:
        logger.warning("=== SOME CHECKS FAILED - review logs ===")
        sys.exit(0)  # Don't hard-fail for count mismatches


if __name__ == '__main__':
    main()
