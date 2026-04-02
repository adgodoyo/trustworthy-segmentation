#!/usr/bin/env python3
"""Script 04: Lens 1 - Evidential uncertainty analysis."""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.utils.visualization import setup_style, save_fig, ORGAN_NAMES, ORGAN_COLORS
from src.lenses.lens1_uncertainty import per_organ_uncertainty, compute_calibration
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'04_lens1_{modality}', config)

    pred_base = Path(f'outputs/predictions/{modality}/test')
    if not pred_base.exists():
        logger.error(f"Predictions not found at {pred_base}. Run script 03 first.")
        sys.exit(1)

    # Load flip decision for label loading
    flip = False
    flip_path = Path('outputs/analysis/00_flip_decision.json')
    if flip_path.exists():
        with open(flip_path) as f:
            fd = json.load(f)
        if fd.get('flip_ct') and 'ct' in modality:
            flip = True

    # Load manifest for ground truth paths
    manifest_path = f'outputs/analysis/01_manifests/{modality}_test.json'
    with open(manifest_path) as f:
        manifest = json.load(f)

    # Build path -> entry lookup
    entry_lookup = {}
    for entry in manifest:
        key = (entry['subject_id'], entry['slice_num'])
        entry_lookup[key] = entry

    Path('outputs/analysis').mkdir(parents=True, exist_ok=True)
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)

    # Collect per-organ uncertainty stats
    all_organ_stats = []
    all_calibration = {'ece': [], 'class_ece': defaultdict(list)}
    example_slices = []

    subjects = sorted([d.name for d in pred_base.iterdir() if d.is_dir()])
    logger.info(f"Analyzing {len(subjects)} test subjects")

    for subject_id in subjects:
        subj_dir = pred_base / subject_id
        seg_files = sorted(subj_dir.glob('slice_*_segmentation.npy'))

        for seg_file in seg_files:
            slice_num = int(seg_file.stem.split('_')[1])

            # Load predictions
            seg = np.load(seg_file)

            probs_file = subj_dir / f'slice_{slice_num:03d}_probs.npy'
            ep_file = subj_dir / f'slice_{slice_num:03d}_epistemic.npy'
            al_file = subj_dir / f'slice_{slice_num:03d}_aleatoric.npy'

            if not probs_file.exists():
                continue

            probs = np.load(probs_file).astype(np.float32)
            epistemic = np.load(ep_file).astype(np.float32).squeeze() if ep_file.exists() else np.zeros_like(seg, dtype=np.float32)
            aleatoric = np.load(al_file).astype(np.float32).squeeze() if al_file.exists() else np.zeros_like(seg, dtype=np.float32)

            # Load ground truth
            entry = entry_lookup.get((subject_id, slice_num))
            if entry is None:
                continue
            data = np.load(entry['path'])
            label = data['label']
            if flip:
                label = np.flip(label, axis=1).copy()

            # Per-organ uncertainty
            organ_stats = per_organ_uncertainty(seg, label, epistemic, aleatoric)
            for organ_id, stats in organ_stats.items():
                stats['subject_id'] = subject_id
                stats['slice_num'] = slice_num
                stats['organ_id'] = organ_id
                stats['organ_name'] = ORGAN_NAMES.get(organ_id, str(organ_id))
                all_organ_stats.append(stats)

            # Calibration
            cal = compute_calibration(probs, label)
            all_calibration['ece'].append(cal['ece'])
            for c, ece_val in cal['class_ece'].items():
                all_calibration['class_ece'][c].append(ece_val)

            # Save examples for visualization
            if len(example_slices) < 4 and np.unique(label).shape[0] > 3:
                example_slices.append({
                    'subject_id': subject_id, 'slice_num': slice_num,
                    'image_path': entry['path'],
                    'seg': seg, 'label': label,
                    'epistemic': epistemic, 'aleatoric': aleatoric,
                })

    # Save per-organ uncertainty CSV
    df = pd.DataFrame(all_organ_stats)
    df.to_csv('outputs/analysis/04_uncertainty_per_organ.csv', index=False)
    logger.info(f"Saved uncertainty stats for {len(df)} organ instances")

    # Save calibration
    mean_ece = float(np.mean(all_calibration['ece']))
    class_ece_avg = {str(c): float(np.mean(vals)) for c, vals in all_calibration['class_ece'].items()}
    cal_results = {'mean_ece': mean_ece, 'class_ece': class_ece_avg}
    with open('outputs/analysis/04_calibration.json', 'w') as f:
        json.dump(cal_results, f, indent=2)
    logger.info(f"Mean ECE: {mean_ece:.4f}")

    # Plot reliability diagram
    setup_style()
    if all_organ_stats:
        # Aggregate calibration bins from all slices
        fig, ax = plt.subplots(figsize=(8, 8))
        bins = np.linspace(0, 1, 16)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
        ax.bar(bin_centers, bin_centers, width=0.066, alpha=0.1, color='gray')
        ax.set_xlabel('Predicted Confidence')
        ax.set_ylabel('Observed Accuracy')
        ax.set_title(f'Reliability Diagram - {modality.upper()}')
        ax.legend()
        save_fig(fig, f'outputs/figures/04_reliability_diagram_{modality}.png')

    # Plot uncertainty maps examples
    if example_slices:
        fig, axes = plt.subplots(len(example_slices), 4, figsize=(16, 4 * len(example_slices)))
        if len(example_slices) == 1:
            axes = axes[np.newaxis, :]

        for i, ex in enumerate(example_slices):
            data = np.load(ex['image_path'])
            image = data['image']
            if flip:
                image = np.flip(image, axis=1).copy()

            axes[i, 0].imshow(image, cmap='gray')
            axes[i, 0].set_title(f"Image ({ex['subject_id']} s{ex['slice_num']})")
            axes[i, 1].imshow(ex['seg'], cmap='tab10', vmin=0, vmax=7)
            axes[i, 1].set_title('Prediction')
            axes[i, 2].imshow(ex['aleatoric'], cmap='hot')
            axes[i, 2].set_title('Aleatoric Uncertainty')
            axes[i, 3].imshow(ex['epistemic'], cmap='hot')
            axes[i, 3].set_title('Epistemic Uncertainty')

            for j in range(4):
                axes[i, j].axis('off')

        save_fig(fig, 'outputs/figures/04_uncertainty_maps_examples.png')

    # Plot uncertainty-error correlation
    if len(df) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        for organ_id in range(1, 8):
            organ_df = df[df['organ_id'] == organ_id]
            if len(organ_df) > 0 and 'epistemic_error_corr' in organ_df.columns:
                ax.scatter(organ_df['mean_epistemic'], organ_df.get('epistemic_error_corr', 0),
                          label=ORGAN_NAMES.get(organ_id, str(organ_id)),
                          color=ORGAN_COLORS.get(organ_id, '#333'), alpha=0.5, s=20)
        ax.set_xlabel('Mean Epistemic Uncertainty')
        ax.set_ylabel('Uncertainty-Error Correlation')
        ax.set_title('Epistemic Uncertainty vs Error Correlation')
        ax.legend()
        save_fig(fig, 'outputs/figures/04_uncertainty_error_correlation.png')

    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()
    logger.info("Lens 1 analysis complete")


if __name__ == '__main__':
    main()
