#!/usr/bin/env python3
"""Script 06: Lens 3 - 3D shape plausibility analysis."""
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
from src.lenses.lens3_plausibility import stack_to_3d, compute_shape_metrics, compute_plausibility_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_subject_predictions(pred_dir):
    """Load all slice predictions for a subject, return dict mapping slice_idx -> segmentation."""
    preds = {}
    for f in sorted(pred_dir.glob('slice_*_segmentation.npy')):
        slice_num = int(f.stem.split('_')[1])
        preds[slice_num] = np.load(f)
    return preds


def load_subject_gt(manifest_entries, flip=False):
    """Load ground truth for all slices of a subject."""
    gt = {}
    for entry in manifest_entries:
        data = np.load(entry['path'])
        label = data['label']
        if flip:
            label = np.flip(label, axis=1).copy()
        gt[entry['slice_num']] = label
    return gt


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'06_lens3_{modality}', config)

    Path('outputs/analysis').mkdir(parents=True, exist_ok=True)
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)

    # Load flip decision
    flip = False
    flip_path = Path('outputs/analysis/00_flip_decision.json')
    if flip_path.exists():
        with open(flip_path) as f:
            fd = json.load(f)
        if fd.get('flip_ct') and 'ct' in modality:
            flip = True

    # 1. Build reference distributions from training ground truth
    logger.info("=== Building reference distributions from training GT ===")
    train_manifest_path = f'outputs/analysis/01_manifests/{modality}_train.json'
    with open(train_manifest_path) as f:
        train_manifest = json.load(f)

    # Group by subject
    train_subjects = defaultdict(list)
    for entry in train_manifest:
        train_subjects[entry['subject_id']].append(entry)

    reference_metrics = defaultdict(lambda: defaultdict(list))

    for subject_id, entries in train_subjects.items():
        gt = load_subject_gt(entries, flip)

        for organ_id in range(1, 8):
            volume = stack_to_3d(gt, organ_id)
            if volume.sum() == 0:
                continue
            metrics = compute_shape_metrics(volume)

            for key, val in metrics.items():
                if isinstance(val, (int, float)):
                    reference_metrics[organ_id][key].append(val)

    # Compute reference stats (mean, std)
    reference_stats = {}
    for organ_id in range(1, 8):
        reference_stats[organ_id] = {}
        for metric_name, values in reference_metrics[organ_id].items():
            reference_stats[organ_id][metric_name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
            }

    # Save reference
    with open('outputs/analysis/06_reference_shape_distributions.json', 'w') as f:
        json.dump({str(k): v for k, v in reference_stats.items()}, f, indent=2)
    logger.info("Reference shape distributions saved")

    # 2. Compute shape metrics on test predictions
    logger.info("=== Computing test prediction shape metrics ===")
    pred_base = Path(f'outputs/predictions/{modality}/test')
    test_manifest_path = f'outputs/analysis/01_manifests/{modality}_test.json'
    with open(test_manifest_path) as f:
        test_manifest = json.load(f)

    test_subjects = defaultdict(list)
    for entry in test_manifest:
        test_subjects[entry['subject_id']].append(entry)

    all_test_metrics = []
    all_plausibility = []

    for subject_id in sorted(test_subjects.keys()):
        pred_dir = pred_base / subject_id
        if not pred_dir.exists():
            continue

        preds = load_subject_predictions(pred_dir)
        gt = load_subject_gt(test_subjects[subject_id], flip)

        for organ_id in range(1, 8):
            # Predicted volume
            pred_volume = stack_to_3d(preds, organ_id)
            if pred_volume.sum() == 0:
                continue

            pred_metrics = compute_shape_metrics(pred_volume)
            pred_metrics['subject_id'] = subject_id
            pred_metrics['organ_id'] = organ_id
            pred_metrics['organ_name'] = ORGAN_NAMES.get(organ_id, str(organ_id))
            pred_metrics['source'] = 'prediction'

            # GT volume for Dice
            gt_volume = stack_to_3d(gt, organ_id)
            intersection = (pred_volume & gt_volume).sum()
            dice_3d = (2 * intersection) / (pred_volume.sum() + gt_volume.sum() + 1e-8)
            pred_metrics['dice_3d'] = float(dice_3d)

            all_test_metrics.append(pred_metrics)

            # Plausibility score
            if organ_id in reference_stats:
                plaus = compute_plausibility_score(pred_metrics, reference_stats[organ_id])
                plaus['subject_id'] = subject_id
                plaus['organ_id'] = organ_id
                plaus['organ_name'] = ORGAN_NAMES.get(organ_id, str(organ_id))
                plaus['dice_3d'] = float(dice_3d)
                all_plausibility.append(plaus)

        logger.info(f"  {subject_id}: processed")

    # Save test metrics
    df_metrics = pd.DataFrame(all_test_metrics)
    df_metrics.to_csv('outputs/analysis/06_test_shape_metrics.csv', index=False)

    # Save plausibility scores
    plaus_rows = []
    for p in all_plausibility:
        row = {'subject_id': p['subject_id'], 'organ_id': p['organ_id'],
               'organ_name': p['organ_name'], 'plausibility_score': p['plausibility_score'],
               'dice_3d': p['dice_3d']}
        row.update(p.get('z_scores', {}))
        plaus_rows.append(row)
    df_plaus = pd.DataFrame(plaus_rows)
    df_plaus.to_csv('outputs/analysis/06_plausibility_scores.csv', index=False)
    logger.info(f"Saved plausibility scores for {len(df_plaus)} organ instances")

    # 3. Pancreas anomaly detection on training GT
    logger.info("=== Pancreas anomaly detection ===")
    pancreas_spans = []
    for subject_id, entries in train_subjects.items():
        gt = load_subject_gt(entries, flip)
        volume = stack_to_3d(gt, 5)  # Pancreas = 5
        if volume.sum() > 0:
            metrics = compute_shape_metrics(volume)
            pancreas_spans.append({
                'subject_id': subject_id,
                'norm_span': metrics['norm_presence_span'],
                'volume': metrics['volume'],
                'span': metrics['presence_span'],
            })

    if pancreas_spans:
        spans = [p['norm_span'] for p in pancreas_spans]
        logger.info(f"  Pancreas presence span: mean={np.mean(spans):.2f}, max={np.max(spans):.2f}")

    # Plots
    setup_style()

    # Plausibility vs Dice
    if len(df_plaus) > 0:
        fig, ax = plt.subplots(figsize=(8, 6))
        for organ_id in sorted(df_plaus['organ_id'].unique()):
            odf = df_plaus[df_plaus['organ_id'] == organ_id]
            ax.scatter(odf['plausibility_score'], odf['dice_3d'],
                      label=ORGAN_NAMES.get(organ_id, str(organ_id)),
                      color=ORGAN_COLORS.get(organ_id, '#333'), alpha=0.6, s=40)
        ax.set_xlabel('Plausibility Score (lower = more plausible)')
        ax.set_ylabel('3D Dice')
        ax.set_title('Shape Plausibility vs Segmentation Quality')
        ax.legend()
        save_fig(fig, 'outputs/figures/06_plausibility_vs_dice.png')

    # Pancreas anomaly
    if pancreas_spans:
        fig, ax = plt.subplots(figsize=(10, 6))
        all_spans_by_organ = {}
        for organ_id in range(1, 8):
            organ_spans = []
            for subject_id, entries in train_subjects.items():
                gt = load_subject_gt(entries, flip)
                vol = stack_to_3d(gt, organ_id)
                if vol.sum() > 0:
                    m = compute_shape_metrics(vol)
                    organ_spans.append(m['norm_presence_span'])
            if organ_spans:
                all_spans_by_organ[organ_id] = organ_spans

        positions = []
        data_to_plot = []
        labels_plot = []
        for organ_id in sorted(all_spans_by_organ.keys()):
            positions.append(organ_id)
            data_to_plot.append(all_spans_by_organ[organ_id])
            labels_plot.append(ORGAN_NAMES.get(organ_id, str(organ_id)))

        bp = ax.boxplot(data_to_plot, positions=positions, labels=labels_plot, patch_artist=True)
        for i, organ_id in enumerate(sorted(all_spans_by_organ.keys())):
            bp['boxes'][i].set_facecolor(ORGAN_COLORS.get(organ_id, '#ccc'))
        ax.set_ylabel('Normalised Presence Span')
        ax.set_title('Organ Presence Span in Training GT (Pancreas Anomaly)')
        ax.tick_params(axis='x', rotation=45)
        save_fig(fig, 'outputs/figures/06_pancreas_anomaly.png')

    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()
    logger.info("Lens 3 analysis complete")


if __name__ == '__main__':
    main()
