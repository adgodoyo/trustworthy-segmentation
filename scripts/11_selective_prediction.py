#!/usr/bin/env python3
"""Script 11: Selective prediction - risk-coverage curves."""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.utils.visualization import setup_style, save_fig
from src.evaluation.selective_prediction import risk_coverage_curve, coverage_at_threshold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'11_selective_{modality}', config)

    Path('outputs/analysis').mkdir(parents=True, exist_ok=True)
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)
    Path('outputs/tables').mkdir(parents=True, exist_ok=True)

    # Load lens scores
    df1 = pd.read_csv('outputs/analysis/04_uncertainty_per_organ.csv') if Path('outputs/analysis/04_uncertainty_per_organ.csv').exists() else pd.DataFrame()
    df2 = pd.read_csv('outputs/analysis/05_grounding_per_organ.csv') if Path('outputs/analysis/05_grounding_per_organ.csv').exists() else pd.DataFrame()

    if len(df1) == 0 or len(df2) == 0:
        logger.error("Lens data not found. Run scripts 04-05 first.")
        sys.exit(1)

    # Use slice-level data from lens 2 which has Dice
    # Merge lens 1 scores
    merged = df2.merge(
        df1[['subject_id', 'slice_num', 'organ_id', 'mean_epistemic', 'mean_aleatoric']],
        on=['subject_id', 'slice_num', 'organ_id'],
        how='inner'
    )

    if len(merged) == 0:
        logger.warning("No merged data. Using lens 2 data only.")
        merged = df2.copy()
        merged['mean_epistemic'] = 0.5

    dice_scores = merged['dice'].values

    # Define trust scoring strategies (higher = more trusted)
    strategies = {}

    # Lens 1: lower epistemic = more trusted, so negate
    strategies['Lens 1 (Uncertainty)'] = -merged['mean_epistemic'].values

    # Lens 2: lower background attention = more trusted
    strategies['Lens 2 (Explainability)'] = -merged['background_attention'].values

    # Combined: simple average of negated scores
    strategies['Combined'] = -(
        0.5 * merged['mean_epistemic'].values / (merged['mean_epistemic'].max() + 1e-8) +
        0.5 * merged['background_attention'].values / (merged['background_attention'].max() + 1e-8)
    )

    # Any lens flags
    ep_thresh = np.median(merged['mean_epistemic'].values)
    bg_thresh = np.median(merged['background_attention'].values)
    any_flags = -((merged['mean_epistemic'].values > ep_thresh).astype(float) +
                  (merged['background_attention'].values > bg_thresh).astype(float))
    strategies['Any Lens Flags'] = any_flags

    sp_cfg = config.get('selective_prediction', {})
    num_steps = sp_cfg.get('coverage_steps', 20)
    dice_thresholds = sp_cfg.get('dice_thresholds', [0.7, 0.75, 0.8, 0.85, 0.9])

    # Compute risk-coverage curves
    all_curves = {}
    for name, scores in strategies.items():
        coverages, mean_dices = risk_coverage_curve(scores, dice_scores, num_steps)
        all_curves[name] = {'coverages': coverages, 'mean_dices': mean_dices}

    # Save
    curve_rows = []
    for name, curve in all_curves.items():
        for cov, md in zip(curve['coverages'], curve['mean_dices']):
            curve_rows.append({'strategy': name, 'coverage': cov, 'mean_dice': md})
    df_curves = pd.DataFrame(curve_rows)
    df_curves.to_csv('outputs/analysis/11_risk_coverage.csv', index=False)

    # Coverage at thresholds table
    threshold_rows = []
    for name, scores in strategies.items():
        row = {'strategy': name}
        for thresh in dice_thresholds:
            cov = coverage_at_threshold(scores, dice_scores, thresh)
            row[f'coverage_at_dice_{thresh}'] = cov
        threshold_rows.append(row)

    # Add no-filtering baseline
    baseline_row = {'strategy': 'No filtering'}
    for thresh in dice_thresholds:
        baseline_row[f'coverage_at_dice_{thresh}'] = 1.0 if dice_scores.mean() >= thresh else 0.0
    threshold_rows.insert(0, baseline_row)

    df_thresh = pd.DataFrame(threshold_rows)
    df_thresh.to_csv('outputs/tables/11_coverage_at_thresholds.csv', index=False)

    logger.info("Coverage at thresholds:")
    logger.info(f"\n{df_thresh.to_string()}")

    # Plot risk-coverage curves
    setup_style()
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#e67e22']

    for i, (name, curve) in enumerate(all_curves.items()):
        ax.plot(curve['coverages'], curve['mean_dices'], 'o-',
                label=name, color=colors[i % len(colors)], linewidth=2)

    ax.set_xlabel('Coverage (fraction of predictions retained)')
    ax.set_ylabel('Mean Dice Score')
    ax.set_title('Risk-Coverage Curves: Selective Prediction Strategies')
    ax.legend(loc='lower left')
    ax.set_xlim(0.45, 1.05)
    ax.grid(True, alpha=0.3)

    # Add horizontal lines for Dice thresholds
    for thresh in [0.7, 0.8, 0.9]:
        ax.axhline(thresh, color='gray', linestyle=':', alpha=0.3)
        ax.text(0.46, thresh + 0.005, f'Dice={thresh}', fontsize=8, color='gray')

    save_fig(fig, 'outputs/figures/11_risk_coverage_curves.png')

    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()
    logger.info("Selective prediction analysis complete")


if __name__ == '__main__':
    main()
