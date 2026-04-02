#!/usr/bin/env python3
"""Script 09: Multi-lens disagreement analysis."""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.utils.visualization import setup_style, save_fig, ORGAN_NAMES
from src.evaluation.disagreement import binarize_at_median, build_disagreement_matrix, compute_auroc_per_lens
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'09_disagreement_{modality}', config)

    Path('outputs/analysis').mkdir(parents=True, exist_ok=True)
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)
    Path('outputs/tables').mkdir(parents=True, exist_ok=True)

    # Load lens data
    lens1_path = 'outputs/analysis/04_uncertainty_per_organ.csv'
    lens2_path = 'outputs/analysis/05_grounding_per_organ.csv'
    lens3_path = 'outputs/analysis/06_plausibility_scores.csv'
    lens4_path = 'outputs/analysis/08_before_after_dice.csv'

    required = [lens1_path, lens2_path, lens3_path]
    missing = [f for f in required if not Path(f).exists()]
    if missing:
        logger.error(f"Missing lens data: {missing}")
        sys.exit(1)

    df1 = pd.read_csv(lens1_path)
    df2 = pd.read_csv(lens2_path)
    df3 = pd.read_csv(lens3_path)
    df4 = pd.read_csv(lens4_path) if Path(lens4_path).exists() else None

    logger.info(f"Lens 1: {len(df1)} entries, Lens 2: {len(df2)} entries, Lens 3: {len(df3)} entries")

    # Merge on (subject_id, organ_id) - using slice-level for lens 1 and 2, subject-level for lens 3
    # For lens 3 (3D), merge at organ-per-subject level
    # Aggregate lens 1 and 2 to organ-per-subject level
    df1_agg = df1.groupby(['subject_id', 'organ_id']).agg({
        'mean_epistemic': 'mean',
        'mean_aleatoric': 'mean',
    }).reset_index()

    df2_agg = df2.groupby(['subject_id', 'organ_id']).agg({
        'background_attention': 'mean',
        'dice': 'mean',
    }).reset_index()

    # Merge
    merged = df1_agg.merge(df2_agg, on=['subject_id', 'organ_id'], how='inner')
    merged = merged.merge(df3[['subject_id', 'organ_id', 'plausibility_score', 'dice_3d']],
                          on=['subject_id', 'organ_id'], how='inner')

    if df4 is not None and len(df4) > 0:
        df4_agg = df4.groupby(['subject_id', 'organ_id']).agg({
            'correction_magnitude': 'mean',
            'dice_before': 'mean',
        }).reset_index()
        merged = merged.merge(df4_agg, on=['subject_id', 'organ_id'], how='left')

    logger.info(f"Merged dataset: {len(merged)} organ-subject pairs")

    if len(merged) == 0:
        logger.warning("No data to analyze after merging. Exiting.")
        marker = Path(logger.log_dir) / 'COMPLETED'
        marker.touch()
        return

    # Use dice from lens 2 (slice-level average) as the quality metric
    dice_scores = merged['dice'].values

    # Trust signals (higher = less trustworthy for lens 1, 2, 3)
    trust_signals = np.column_stack([
        merged['mean_epistemic'].values,
        merged['background_attention'].values,
        merged['plausibility_score'].values,
        merged.get('correction_magnitude', pd.Series(np.zeros(len(merged)))).fillna(0).values,
    ])

    # Binarize at median
    binary_trust = np.column_stack([
        binarize_at_median(trust_signals[:, i]) for i in range(3)
    ])

    # Build disagreement matrix (2^3 = 8 cells)
    cells = build_disagreement_matrix(binary_trust, dice_scores, num_lenses=3)

    # Save disagreement matrix
    cell_rows = []
    for key, stats in cells.items():
        cell_rows.append({
            'lens1_trustworthy': key[0],
            'lens2_trustworthy': key[1],
            'lens3_trustworthy': key[2],
            'count': stats['count'],
            'mean_dice': stats['mean_dice'],
            'std_dice': stats['std_dice'],
        })
    df_cells = pd.DataFrame(cell_rows)
    df_cells.to_csv('outputs/analysis/09_disagreement_matrix.csv', index=False)

    # Identify dangerous cells (most lenses say trustworthy, one disagrees, low Dice)
    for key, stats in cells.items():
        n_trust = sum(key)
        if n_trust >= 2 and stats['count'] > 0 and stats['mean_dice'] < np.median(dice_scores):
            logger.info(f"  DANGEROUS CELL {key}: {stats['count']} cases, mean Dice={stats['mean_dice']:.3f}")

    # AUROC per lens
    aurocs = compute_auroc_per_lens(trust_signals, dice_scores, dice_threshold=0.7)
    with open('outputs/analysis/09_auroc_per_lens.json', 'w') as f:
        json.dump(aurocs, f, indent=2)

    for lens_name, auroc in aurocs.items():
        logger.info(f"  AUROC ({lens_name}): {auroc:.3f}")

    # Per-organ best lens table
    organ_lens_table = []
    for organ_id in sorted(merged['organ_id'].unique()):
        odf = merged[merged['organ_id'] == organ_id]
        if len(odf) < 3:
            continue

        organ_dice = odf['dice'].values
        organ_signals = np.column_stack([
            odf['mean_epistemic'].values,
            odf['background_attention'].values,
            odf['plausibility_score'].values,
            odf.get('correction_magnitude', pd.Series(np.zeros(len(odf)))).fillna(0).values,
        ])

        organ_aurocs = compute_auroc_per_lens(organ_signals, organ_dice, dice_threshold=0.7)

        # Find best single lens
        single_lens = {k: v for k, v in organ_aurocs.items() if k != 'combined'}
        best_lens = max(single_lens, key=single_lens.get)

        organ_lens_table.append({
            'organ': ORGAN_NAMES.get(organ_id, str(organ_id)),
            'best_single_lens': best_lens,
            'best_auroc': single_lens[best_lens],
            'combined_auroc': organ_aurocs.get('combined', 0.5),
        })

    df_lens_table = pd.DataFrame(organ_lens_table)
    df_lens_table.to_csv('outputs/tables/09_per_organ_best_lens.csv', index=False)

    # Plots
    setup_style()

    # Disagreement heatmap
    if len(df_cells) > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        matrix_data = np.zeros((2, 4))
        labels_matrix = np.empty((2, 4), dtype=object)

        for _, row in df_cells.iterrows():
            key = (int(row['lens1_trustworthy']), int(row['lens2_trustworthy']), int(row['lens3_trustworthy']))
            col = key[1] * 2 + key[2]
            r = key[0]
            matrix_data[r, col] = row['mean_dice']
            labels_matrix[r, col] = f"n={int(row['count'])}\nDice={row['mean_dice']:.2f}"

        sns.heatmap(matrix_data, annot=labels_matrix, fmt='', cmap='RdYlGn', vmin=0, vmax=1,
                   ax=ax, xticklabels=['L2=0,L3=0', 'L2=0,L3=1', 'L2=1,L3=0', 'L2=1,L3=1'],
                   yticklabels=['L1=Untrust', 'L1=Trust'])
        ax.set_title('Disagreement Matrix (Mean Dice by Trust Pattern)')
        save_fig(fig, 'outputs/figures/09_disagreement_heatmap.png')

    # AUROC comparison bar chart
    if aurocs:
        fig, ax = plt.subplots(figsize=(8, 5))
        names = list(aurocs.keys())
        values = list(aurocs.values())
        colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6', '#e74c3c'][:len(names)]
        ax.bar(names, values, color=colors)
        ax.axhline(0.5, color='gray', linestyle='--', label='Random')
        ax.set_ylabel('AUROC')
        ax.set_title('Trust Lens AUROC for Predicting Poor Segmentation (Dice < 0.7)')
        ax.set_ylim(0, 1)
        plt.xticks(rotation=30, ha='right')
        save_fig(fig, 'outputs/figures/09_auroc_comparison.png')

    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()
    logger.info("Disagreement analysis complete")


if __name__ == '__main__':
    main()
