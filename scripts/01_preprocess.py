#!/usr/bin/env python3
"""Script 01: Preprocessing - label cleaning, class weights, training statistics, manifests."""
import sys
import json
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.data.preprocessing import scan_npz_files, clean_labels, compute_class_weights


def main():
    config = get_config()
    logger = setup_logging('01_preprocess', config)

    data_root = config['data']['root']
    if not data_root:
        logger.error("Data root not specified.")
        sys.exit(1)

    threshold = config.get('preprocessing', {}).get('label_noise_threshold', 10)

    Path('outputs/analysis/01_manifests').mkdir(parents=True, exist_ok=True)

    # 1. Build manifests and clean labels
    logger.info("=== Step 1: Building manifests and cleaning labels ===")
    cleaning_report = defaultdict(lambda: defaultdict(int))
    all_manifests = {}

    for modality in config['data']['modalities']:
        for split in config['data']['splits']:
            entries = scan_npz_files(data_root, modality, split)
            logger.info(f"  {modality}/{split}: {len(entries)} slices")

            # Clean labels (only report, don't modify files)
            if split == 'train':
                for entry in entries:
                    data = np.load(entry['path'])
                    label = data['label']
                    _, removed = clean_labels(label, threshold)
                    for organ_id, count in removed.items():
                        cleaning_report[modality][organ_id] += 1

            manifest_path = f'outputs/analysis/01_manifests/{modality}_{split}.json'
            with open(manifest_path, 'w') as f:
                json.dump(entries, f, indent=2)
            all_manifests[f'{modality}_{split}'] = entries

    # Report cleaning
    total_cleaned = 0
    for modality, organs in cleaning_report.items():
        for organ_id, count in organs.items():
            logger.info(f"  {modality} organ {organ_id}: {count} slices with tiny annotations (<{threshold}px)")
            total_cleaned += count
    logger.info(f"  Total slices with cleaned labels: {total_cleaned}")

    with open('outputs/analysis/01_label_cleaning_report.json', 'w') as f:
        json.dump(dict(cleaning_report), f, indent=2, default=int)

    # 2. Compute class weights
    logger.info("=== Step 2: Computing class weights ===")
    for modality in config['data']['modalities']:
        train_manifest = all_manifests.get(f'{modality}_train', [])
        if not train_manifest:
            continue

        weights = compute_class_weights(data_root, train_manifest)
        logger.info(f"  {modality} class weights: {weights}")

        torch.save(torch.tensor(weights), f'outputs/analysis/01_class_weights_{modality}.pt')

    # 3. Compute training statistics
    logger.info("=== Step 3: Computing training statistics ===")
    for modality in config['data']['modalities']:
        train_manifest = all_manifests.get(f'{modality}_train', [])
        if not train_manifest:
            continue

        # Per-organ spatial heatmaps, area distributions, centroid distributions
        organ_heatmaps = np.zeros((8, 256, 256), dtype=np.float64)
        organ_areas = defaultdict(list)
        organ_centroids = defaultdict(list)
        cooccurrence = np.zeros((7, 7), dtype=np.int64)  # 7 organs (no background)

        for entry in train_manifest:
            data = np.load(entry['path'])
            label = data['label']

            # Apply label cleaning
            label, _ = clean_labels(label, threshold)

            present_organs = []
            for organ_id in range(1, 8):
                mask = label == organ_id
                area = mask.sum()
                if area > 0:
                    organ_heatmaps[organ_id] += mask.astype(np.float64)
                    organ_areas[organ_id].append(int(area))
                    ys, xs = np.where(mask)
                    organ_centroids[organ_id].append((float(xs.mean()), float(ys.mean())))
                    present_organs.append(organ_id)

            # Co-occurrence
            for i, a in enumerate(present_organs):
                for b in present_organs:
                    if a != b:
                        cooccurrence[a - 1, b - 1] += 1

        # Normalize heatmaps
        for organ_id in range(1, 8):
            count = organ_heatmaps[organ_id].max()
            if count > 0:
                organ_heatmaps[organ_id] /= count

        # Normalize co-occurrence to probabilities
        cooccurrence_norm = np.zeros_like(cooccurrence, dtype=np.float64)
        for i in range(7):
            row_sum = cooccurrence[i].sum()
            if row_sum > 0:
                cooccurrence_norm[i] = cooccurrence[i] / row_sum

        stats = {
            'organ_heatmaps': organ_heatmaps,
            'organ_areas': dict(organ_areas),
            'organ_centroids': dict(organ_centroids),
            'cooccurrence': cooccurrence_norm,
        }

        torch.save(stats, f'outputs/analysis/01_training_statistics_{modality}.pt')
        logger.info(f"  {modality} training statistics saved")

        # Log summary
        for organ_id in range(1, 8):
            areas = organ_areas.get(organ_id, [])
            if areas:
                logger.info(f"  {modality} organ {organ_id}: present in {len(areas)} slices, "
                           f"area mean={np.mean(areas):.0f}, std={np.std(areas):.0f}")

    # Write completion marker
    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()

    logger.info("=== Preprocessing complete ===")


if __name__ == '__main__':
    main()
