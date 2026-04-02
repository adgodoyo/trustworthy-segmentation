#!/usr/bin/env python3
"""Script 13: Enhanced publication figures — all lenses with deep analysis."""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from src.utils.visualization import ORGAN_NAMES, ORGAN_COLORS, save_fig

# Consistent style
plt.rcParams.update({
    'figure.dpi': 150, 'font.size': 11, 'axes.titlesize': 13,
    'axes.labelsize': 12, 'figure.facecolor': 'white',
})
sns.set_style('whitegrid')

BASE = Path('outputs')
FIG = BASE / 'figures'
ANA = BASE / 'analysis'
FIG.mkdir(parents=True, exist_ok=True)

organ_colors_list = [ORGAN_COLORS[i] for i in range(1, 8)]
organ_names_list = [ORGAN_NAMES[i] for i in range(1, 8)]


# ═══════════════════════════════════════════════════════════════
# LENS 1: ENHANCED UNCERTAINTY FIGURES
# ═══════════════════════════════════════════════════════════════

def fig_reliability_diagram_proper():
    """Proper reliability diagram with actual calibration bars."""
    df = pd.read_csv(ANA / '04_uncertainty_per_organ.csv')
    # Load raw probs and labels to build bins
    pred_base = Path('outputs/predictions/ct_256/test')
    flip_path = ANA / '00_flip_decision.json'
    flip = False
    if flip_path.exists():
        with open(flip_path) as f:
            fd = json.load(f)
        flip = fd.get('flip_ct', False)

    manifest_path = ANA / '01_manifests/ct_256_test.json'
    with open(manifest_path) as f:
        manifest = json.load(f)
    entry_lookup = {(e['subject_id'], e['slice_num']): e for e in manifest}

    num_bins = 15
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_accs = np.zeros(num_bins)
    bin_confs = np.zeros(num_bins)
    bin_counts = np.zeros(num_bins)

    subjects = sorted([d.name for d in pred_base.iterdir() if d.is_dir()])
    for subject_id in subjects:
        subj_dir = pred_base / subject_id
        for probs_f in sorted(subj_dir.glob('slice_*_probs.npy')):
            slice_num = int(probs_f.stem.split('_')[1])
            entry = entry_lookup.get((subject_id, slice_num))
            if entry is None:
                continue
            probs = np.load(probs_f).astype(np.float32)
            data = np.load(entry['path'])
            label = data['label']
            if flip:
                label = np.flip(label, axis=1).copy()

            pred_class = probs.argmax(axis=0).flatten()
            max_prob = probs.max(axis=0).flatten()
            correct = (pred_class == label.flatten()).astype(float)

            for i in range(num_bins):
                lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
                in_bin = (max_prob >= lo) & (max_prob < hi)
                count = in_bin.sum()
                if count > 0:
                    bin_accs[i] += correct[in_bin].sum()
                    bin_confs[i] += max_prob[in_bin].sum()
                    bin_counts[i] += count

    mask = bin_counts > 0
    bin_accs[mask] /= bin_counts[mask]
    bin_confs[mask] /= bin_counts[mask]

    fig, ax = plt.subplots(figsize=(8, 8))
    bin_width = 1.0 / num_bins
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2

    # Gap bars (error)
    ax.bar(bin_centers[mask], bin_accs[mask], width=bin_width * 0.8,
           color='#3498db', edgecolor='black', alpha=0.7, label='Observed accuracy')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Perfect calibration')

    # ECE annotation
    ece = 0.0
    total = bin_counts.sum()
    for i in range(num_bins):
        if bin_counts[i] > 0:
            ece += (bin_counts[i] / total) * abs(bin_accs[i] - bin_confs[i])

    ax.text(0.05, 0.92, f'ECE = {ece:.4f}', transform=ax.transAxes, fontsize=14,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    ax.set_xlabel('Predicted Confidence')
    ax.set_ylabel('Observed Accuracy')
    ax.set_title('Reliability Diagram — CT Test Set')
    ax.legend(loc='lower right')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    save_fig(fig, str(FIG / '13_reliability_diagram_proper.png'))
    print("  [OK] Reliability diagram")


def fig_uncertainty_per_organ_boxplot():
    """Per-organ epistemic and aleatoric uncertainty box plots."""
    df = pd.read_csv(ANA / '04_uncertainty_per_organ.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    for ax, col, title in [(ax1, 'mean_epistemic', 'Epistemic Uncertainty'),
                            (ax2, 'mean_aleatoric', 'Aleatoric Uncertainty')]:
        data_list = []
        labels = []
        colors = []
        for oid in range(1, 8):
            odf = df[df['organ_id'] == oid]
            if len(odf) > 0:
                data_list.append(odf[col].values)
                labels.append(ORGAN_NAMES[oid])
                colors.append(ORGAN_COLORS[oid])

        bp = ax.boxplot(data_list, labels=labels, patch_artist=True, showfliers=True,
                        flierprops=dict(marker='o', markersize=3, alpha=0.5))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(title)
        ax.set_ylabel('Uncertainty')
        ax.tick_params(axis='x', rotation=45)

    fig.suptitle('Per-Organ Uncertainty Distributions (Test Set)', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '13_uncertainty_per_organ_boxplot.png'))
    print("  [OK] Uncertainty per organ boxplot")


def fig_boundary_vs_interior_uncertainty():
    """Compare boundary vs interior uncertainty per organ."""
    df = pd.read_csv(ANA / '04_uncertainty_per_organ.csv')

    fig, ax = plt.subplots(figsize=(10, 6))
    organs = list(range(1, 8))
    x = np.arange(len(organs))
    width = 0.35

    interior_ep = [df[df['organ_id'] == o]['mean_epistemic'].mean() for o in organs]
    boundary_ep = [df[df['organ_id'] == o]['boundary_epistemic'].mean() for o in organs]

    bars1 = ax.bar(x - width/2, interior_ep, width, label='Interior',
                   color=[ORGAN_COLORS[o] for o in organs], alpha=0.6, edgecolor='black')
    bars2 = ax.bar(x + width/2, boundary_ep, width, label='Boundary',
                   color=[ORGAN_COLORS[o] for o in organs], alpha=1.0, edgecolor='black')

    ax.set_xticks(x)
    ax.set_xticklabels([ORGAN_NAMES[o] for o in organs], rotation=45, ha='right')
    ax.set_ylabel('Mean Epistemic Uncertainty')
    ax.set_title('Boundary vs Interior Epistemic Uncertainty')
    ax.legend()
    save_fig(fig, str(FIG / '13_boundary_vs_interior_uncertainty.png'))
    print("  [OK] Boundary vs interior uncertainty")


# ═══════════════════════════════════════════════════════════════
# LENS 2: ENHANCED EXPLAINABILITY FIGURES
# ═══════════════════════════════════════════════════════════════

def fig_attention_decomposition_stacked():
    """Stacked bar showing target/context/background per organ."""
    df = pd.read_csv(ANA / '05_grounding_per_organ.csv')

    fig, ax = plt.subplots(figsize=(12, 7))
    organs = sorted(df['organ_id'].unique())
    names = [ORGAN_NAMES.get(o, str(o)) for o in organs]

    target = [df[df['organ_id'] == o]['target_attention'].mean() for o in organs]
    context = [df[df['organ_id'] == o]['contextual_attention'].mean() for o in organs]
    bg = [df[df['organ_id'] == o]['background_attention'].mean() for o in organs]

    x = np.arange(len(organs))
    ax.bar(x, target, label='Target (organ itself)', color='#27ae60')
    ax.bar(x, context, bottom=target, label='Contextual (other organs)', color='#2980b9')
    ax.bar(x, bg, bottom=[t+c for t,c in zip(target, context)],
           label='Background', color='#e74c3c', alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right')
    ax.set_ylabel('Attention Fraction')
    ax.set_title('Grad-CAM Attention Decomposition (Stacked)')
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1.05)

    # Add percentage labels on the background portion
    for i, (t, c, b) in enumerate(zip(target, context, bg)):
        ax.text(i, t + c + b/2, f'{b:.0%}', ha='center', va='center', fontsize=9, fontweight='bold')

    save_fig(fig, str(FIG / '13_attention_decomposition_stacked.png'))
    print("  [OK] Attention decomposition stacked")


def fig_background_attention_vs_dice_enhanced():
    """Background attention vs Dice with regression line."""
    df = pd.read_csv(ANA / '05_grounding_per_organ.csv')

    fig, ax = plt.subplots(figsize=(10, 7))
    for oid in sorted(df['organ_id'].unique()):
        odf = df[df['organ_id'] == oid]
        ax.scatter(odf['background_attention'], odf['dice'],
                  label=ORGAN_NAMES.get(oid, str(oid)),
                  color=ORGAN_COLORS.get(oid, '#333'), alpha=0.4, s=20)

    # Overall regression
    from scipy.stats import pearsonr
    valid = df.dropna(subset=['background_attention', 'dice'])
    if len(valid) > 5:
        r, p = pearsonr(valid['background_attention'], valid['dice'])
        z = np.polyfit(valid['background_attention'], valid['dice'], 1)
        poly = np.poly1d(z)
        xfit = np.linspace(valid['background_attention'].min(), valid['background_attention'].max(), 100)
        ax.plot(xfit, poly(xfit), 'k--', linewidth=2, alpha=0.7)
        ax.text(0.05, 0.05, f'Pearson r = {r:.3f}\np = {p:.2e}',
                transform=ax.transAxes, fontsize=12,
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    ax.set_xlabel('Background Attention Fraction')
    ax.set_ylabel('Dice Score')
    ax.set_title('Background Attention vs Segmentation Quality')
    ax.legend(fontsize=9, loc='upper right')
    save_fig(fig, str(FIG / '13_background_attention_vs_dice.png'))
    print("  [OK] Background attention vs Dice enhanced")


# ═══════════════════════════════════════════════════════════════
# LENS 3: ENHANCED PLAUSIBILITY FIGURES
# ═══════════════════════════════════════════════════════════════

def fig_shape_metric_violins():
    """Violin plots: training reference vs test predictions per organ per metric."""
    ref_path = ANA / '06_reference_shape_distributions.json'
    test_path = ANA / '06_test_shape_metrics.csv'

    with open(ref_path) as f:
        ref = json.load(f)
    df_test = pd.read_csv(test_path)

    metrics = ['surface_smoothness', 'compactness', 'connected_components', 'volume', 'norm_presence_span']
    metric_titles = ['Surface Smoothness', 'Compactness', 'Connected Components', 'Volume', 'Presence Span']

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 7))

    for ax, metric, title in zip(axes, metrics, metric_titles):
        positions = []
        data_ref = []
        data_test = []
        labels = []

        for oid in range(1, 8):
            oid_str = str(oid)
            if oid_str in ref and metric in ref[oid_str]:
                mean = ref[oid_str][metric]['mean']
                std = ref[oid_str][metric]['std']
                # Generate synthetic reference distribution from mean/std
                samples = np.random.normal(mean, max(std, 1e-6), 50)
                data_ref.append(samples)

                # Test points
                test_vals = df_test[df_test['organ_id'] == oid]
                if metric in test_vals.columns:
                    data_test.append(test_vals[metric].values)
                else:
                    data_test.append([])

                positions.append(oid)
                labels.append(ORGAN_NAMES[oid][:4])

        if data_ref:
            vp = ax.violinplot(data_ref, positions=range(len(data_ref)), showmedians=True)
            for i, body in enumerate(vp['bodies']):
                body.set_facecolor(organ_colors_list[positions[i]-1])
                body.set_alpha(0.4)

            # Overlay test points
            for i, pts in enumerate(data_test):
                if len(pts) > 0:
                    ax.scatter([i] * len(pts), pts, color=organ_colors_list[positions[i]-1],
                              s=80, zorder=5, edgecolors='black', linewidth=1.5, marker='D')

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
        ax.set_title(title, fontsize=11)

    fig.suptitle('Shape Metric Distributions: Training Reference (violin) vs Test Predictions (diamonds)',
                 fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '13_shape_metric_violins.png'))
    print("  [OK] Shape metric violins")


def fig_pancreas_anomaly_enhanced():
    """Enhanced pancreas anomaly with clear outlier indication."""
    plaus = pd.read_csv(ANA / '06_plausibility_scores.csv')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Panel 1: Plausibility score by organ (both patients)
    organs = sorted(plaus['organ_id'].unique())
    for oid in organs:
        odf = plaus[plaus['organ_id'] == oid]
        ax1.scatter([oid] * len(odf), odf['plausibility_score'],
                   s=120, color=ORGAN_COLORS.get(oid, '#333'),
                   edgecolors='black', zorder=5, linewidth=1.5)
        for _, row in odf.iterrows():
            ax1.annotate(row['subject_id'].split('_')[1],
                        (oid, row['plausibility_score']),
                        textcoords="offset points", xytext=(10, 0), fontsize=8)

    ax1.axhline(1.5, color='red', linestyle='--', alpha=0.5, label='Implausibility threshold')
    ax1.set_xticks(organs)
    ax1.set_xticklabels([ORGAN_NAMES[o] for o in organs], rotation=45, ha='right')
    ax1.set_ylabel('Plausibility Score (lower = more plausible)')
    ax1.set_title('Per-Organ Plausibility Scores')
    ax1.legend()

    # Panel 2: Plausibility vs Dice with annotations
    for oid in organs:
        odf = plaus[plaus['organ_id'] == oid]
        ax2.scatter(odf['plausibility_score'], odf['dice_3d'],
                   s=120, color=ORGAN_COLORS.get(oid, '#333'),
                   edgecolors='black', zorder=5, linewidth=1.5,
                   label=ORGAN_NAMES.get(oid, str(oid)))

    # Regression line
    valid = plaus.dropna(subset=['plausibility_score', 'dice_3d'])
    if len(valid) > 3:
        from scipy.stats import pearsonr
        r, p = pearsonr(valid['plausibility_score'], valid['dice_3d'])
        z = np.polyfit(valid['plausibility_score'], valid['dice_3d'], 1)
        xfit = np.linspace(valid['plausibility_score'].min(), valid['plausibility_score'].max(), 100)
        ax2.plot(xfit, np.poly1d(z)(xfit), 'k--', linewidth=2, alpha=0.7)
        ax2.text(0.65, 0.95, f'r = {r:.3f}\np = {p:.4f}', transform=ax2.transAxes,
                fontsize=12, va='top', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    ax2.set_xlabel('Plausibility Score (lower = more plausible)')
    ax2.set_ylabel('3D Dice')
    ax2.set_title('Shape Plausibility vs Segmentation Quality')
    ax2.legend(fontsize=8, loc='lower left')

    fig.suptitle('Lens 3: 3D Shape Plausibility Analysis', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '13_plausibility_enhanced.png'))
    print("  [OK] Plausibility enhanced")


# ═══════════════════════════════════════════════════════════════
# LENS 4: DEEP GRAPH ANALYSIS FIGURES
# ═══════════════════════════════════════════════════════════════

def fig_attention_heatmap_with_cooccurrence():
    """Side-by-side: learned attention vs co-occurrence matrix."""
    attn_df = pd.read_csv(ANA / '08_organ_attention_matrix.csv', index_col=0)

    # Load co-occurrence
    import torch
    stats = torch.load(ANA / '01_training_statistics_ct_256.pt', weights_only=False)
    cooc = stats.get('cooccurrence', np.eye(7))
    if isinstance(cooc, np.ndarray):
        cooc_df = pd.DataFrame(cooc, index=organ_names_list, columns=organ_names_list)
    else:
        cooc_df = pd.DataFrame(np.eye(7), index=organ_names_list, columns=organ_names_list)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 7))

    # Panel 1: Co-occurrence
    sns.heatmap(cooc_df, annot=True, fmt='.2f', cmap='Blues', ax=ax1, vmin=0, vmax=0.3,
                square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
    ax1.set_title('Training Co-occurrence\n(Anatomical Prior)', fontsize=12)

    # Panel 2: Learned attention
    sns.heatmap(attn_df, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax2, vmin=0,
                square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
    ax2.set_title('Learned GAT Attention\n(Data-Driven)', fontsize=12)

    # Panel 3: Scatter comparison
    attn_vals = attn_df.values[np.triu_indices(7, k=1)]
    cooc_vals = cooc_df.values[np.triu_indices(7, k=1)]

    ax3.scatter(cooc_vals, attn_vals, s=80, alpha=0.7, color='#2980b9', edgecolors='black')

    # Label interesting pairs
    pair_names = []
    for i in range(7):
        for j in range(i+1, 7):
            pair_names.append(f"{organ_names_list[i][:3]}-{organ_names_list[j][:3]}")

    for k, (cx, ay, name) in enumerate(zip(cooc_vals, attn_vals, pair_names)):
        if ay > 0.4 or ay < 0.17 or cx > 0.22:
            ax3.annotate(name, (cx, ay), textcoords="offset points",
                        xytext=(5, 5), fontsize=7, alpha=0.8)

    from scipy.stats import pearsonr
    r, p = pearsonr(cooc_vals, attn_vals)
    z = np.polyfit(cooc_vals, attn_vals, 1)
    xfit = np.linspace(cooc_vals.min(), cooc_vals.max(), 100)
    ax3.plot(xfit, np.poly1d(z)(xfit), 'r--', linewidth=2)
    ax3.text(0.05, 0.92, f'Pearson r = {r:.3f}\np = {p:.3f}',
            transform=ax3.transAxes, fontsize=12,
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax3.set_xlabel('Training Co-occurrence')
    ax3.set_ylabel('Learned Attention Weight')
    ax3.set_title('Correlation: Anatomy vs Learned', fontsize=12)

    fig.suptitle('Lens 4: Organ-to-Organ Attention Analysis', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '13_attention_cooccurrence_comparison.png'))
    print("  [OK] Attention vs co-occurrence comparison")


def fig_boundary_attention_transition():
    """Attention transition at organ appearance boundaries."""
    ba_df = pd.read_csv(ANA / '08_before_after_dice.csv')

    # For each organ in each patient, track dice_before along slice axis
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for idx, oid in enumerate(range(1, 8)):
        ax = axes[idx]
        for subject_id in ba_df['subject_id'].unique():
            odf = ba_df[(ba_df['organ_id'] == oid) & (ba_df['subject_id'] == subject_id)]
            if len(odf) < 3:
                continue
            odf = odf.sort_values('slice_idx')
            slices = odf['slice_idx'].values
            norm_pos = (slices - slices.min()) / max(slices.max() - slices.min(), 1)

            ax.plot(norm_pos, odf['dice_before'].values, '-o', markersize=3,
                   label=subject_id.split('_')[1], alpha=0.7)
            ax.plot(norm_pos, odf['correction_magnitude'].values / 3.0, '--',
                   alpha=0.4, linewidth=1)

        ax.set_title(ORGAN_NAMES[oid], color=ORGAN_COLORS[oid], fontweight='bold')
        ax.set_xlabel('Normalised Slice Position')
        ax.set_ylabel('Dice (solid) / Correction (dashed)')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7)

    axes[7].set_visible(False)
    fig.suptitle('Lens 4: Per-Organ Segmentation Quality & GNN Correction Along Slice Axis',
                 fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '13_boundary_attention_transition.png'))
    print("  [OK] Boundary attention transition")


def fig_leave_one_organ_out():
    """Simulated leave-one-organ-out analysis from attention weights."""
    attn_df = pd.read_csv(ANA / '08_organ_attention_matrix.csv', index_col=0)

    # The attention a removed organ receives approximates its influence
    # Sum of attention TO each organ = how much others rely on it
    influence = attn_df.sum(axis=0).values  # sum of column = attention FROM others

    fig, ax = plt.subplots(figsize=(10, 7))
    x = np.arange(7)
    bars = ax.bar(x, influence, color=organ_colors_list, edgecolor='black', alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(organ_names_list, rotation=45, ha='right')
    ax.set_ylabel('Total Attention Received\n(proxy for relational influence)')
    ax.set_title('Leave-One-Organ-Out: Predicted Impact of Organ Removal')

    # Annotate
    for i, v in enumerate(influence):
        ax.text(i, v + 0.02, f'{v:.2f}', ha='center', fontsize=10, fontweight='bold')

    save_fig(fig, str(FIG / '13_leave_one_organ_out.png'))
    print("  [OK] Leave-one-organ-out")


def fig_dice_before_by_organ():
    """Per-organ Dice distribution from GNN analysis (before refinement)."""
    ba_df = pd.read_csv(ANA / '08_before_after_dice.csv')

    fig, ax = plt.subplots(figsize=(12, 7))
    data_list = []
    labels = []
    colors = []
    for oid in range(1, 8):
        odf = ba_df[ba_df['organ_id'] == oid]
        if len(odf) > 0:
            data_list.append(odf['dice_before'].values)
            labels.append(ORGAN_NAMES[oid])
            colors.append(ORGAN_COLORS[oid])

    bp = ax.boxplot(data_list, labels=labels, patch_artist=True, showfliers=True,
                    flierprops=dict(marker='o', markersize=4, alpha=0.5))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.axhline(0.7, color='red', linestyle='--', alpha=0.5, label='Clinical threshold (0.70)')
    ax.set_ylabel('Dice Score')
    ax.set_title('Per-Organ Slice-Level Dice Distributions (Test Set)')
    ax.legend()
    ax.tick_params(axis='x', rotation=45)
    save_fig(fig, str(FIG / '13_dice_by_organ_boxplot.png'))
    print("  [OK] Dice by organ boxplot")


def fig_correction_vs_dice():
    """GNN correction magnitude vs pre-correction Dice."""
    ba_df = pd.read_csv(ANA / '08_before_after_dice.csv')

    fig, ax = plt.subplots(figsize=(10, 7))
    for oid in range(1, 8):
        odf = ba_df[ba_df['organ_id'] == oid]
        if len(odf) > 0:
            ax.scatter(odf['dice_before'], odf['correction_magnitude'],
                      color=ORGAN_COLORS[oid], alpha=0.5, s=20,
                      label=ORGAN_NAMES[oid])

    ax.set_xlabel('Dice Before GNN')
    ax.set_ylabel('GNN Correction Magnitude')
    ax.set_title('GNN Correction vs Pre-Correction Quality')
    ax.legend(fontsize=8)

    # Correlation
    valid = ba_df.dropna()
    if len(valid) > 5:
        from scipy.stats import pearsonr
        r, p = pearsonr(valid['dice_before'], valid['correction_magnitude'])
        ax.text(0.05, 0.95, f'r = {r:.3f}, p = {p:.2e}', transform=ax.transAxes,
                fontsize=11, va='top', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    save_fig(fig, str(FIG / '13_correction_vs_dice.png'))
    print("  [OK] Correction vs Dice")


# ═══════════════════════════════════════════════════════════════
# CROSS-LENS FIGURES
# ═══════════════════════════════════════════════════════════════

def fig_disagreement_enhanced():
    """Enhanced disagreement heatmap with clearer layout."""
    dis = pd.read_csv(ANA / '09_disagreement_matrix.csv')

    fig, ax = plt.subplots(figsize=(10, 8))

    # Build a cleaner matrix
    cell_data = {}
    for _, row in dis.iterrows():
        key = (int(row['lens1_trustworthy']), int(row['lens2_trustworthy']), int(row['lens3_trustworthy']))
        cell_data[key] = (row['count'], row['mean_dice'], row['std_dice'])

    # Plot as grouped bars
    categories = []
    counts = []
    dices = []
    stds = []
    colors_bar = []

    for l1 in [0, 1]:
        for l2 in [0, 1]:
            for l3 in [0, 1]:
                key = (l1, l2, l3)
                c, d, s = cell_data.get(key, (0, 0, 0))
                trust_str = f"L1={'T' if l1 else 'U'} L2={'T' if l2 else 'U'} L3={'T' if l3 else 'U'}"
                categories.append(trust_str)
                counts.append(c)
                dices.append(d)
                stds.append(s)
                n_trust = l1 + l2 + l3
                if n_trust == 3:
                    colors_bar.append('#27ae60')
                elif n_trust == 0:
                    colors_bar.append('#e74c3c')
                elif n_trust >= 2:
                    colors_bar.append('#f39c12')
                else:
                    colors_bar.append('#e67e22')

    x = np.arange(len(categories))
    bars = ax.bar(x, dices, color=colors_bar, edgecolor='black', alpha=0.8)
    ax.errorbar(x, dices, yerr=stds, fmt='none', color='black', capsize=5)

    # Annotate with counts
    for i, (c, d) in enumerate(zip(counts, dices)):
        if c > 0:
            ax.text(i, d + stds[i] + 0.02, f'n={c}\n{d:.2f}', ha='center', fontsize=9, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Mean Dice Score')
    ax.set_title('Multi-Lens Disagreement Analysis\n(T=Trustworthy, U=Untrustworthy)')
    ax.set_ylim(0, 1.1)
    ax.axhline(0.7, color='gray', linestyle=':', alpha=0.5)

    save_fig(fig, str(FIG / '13_disagreement_enhanced.png'))
    print("  [OK] Disagreement enhanced")


def fig_auroc_enhanced():
    """Enhanced AUROC comparison with confidence context."""
    with open(ANA / '09_auroc_per_lens.json') as f:
        aurocs = json.load(f)

    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(aurocs.keys())
    values = list(aurocs.values())

    colors_map = {
        'uncertainty': '#3498db', 'explainability': '#2ecc71',
        'plausibility': '#e67e22', 'volumetric': '#9b59b6', 'combined': '#e74c3c'
    }
    colors = [colors_map.get(n, '#333') for n in names]

    bars = ax.barh(names, values, color=colors, edgecolor='black', alpha=0.8, height=0.6)
    ax.axvline(0.5, color='gray', linestyle='--', linewidth=1.5, label='Random baseline')

    for i, (name, val) in enumerate(zip(names, values)):
        ax.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=12, fontweight='bold')

    ax.set_xlabel('AUROC', fontsize=13)
    ax.set_title('Trust Lens AUROC for Predicting Poor Segmentation (Dice < 0.7)', fontsize=13)
    ax.set_xlim(0, 1.1)
    ax.legend(fontsize=10)

    save_fig(fig, str(FIG / '13_auroc_enhanced.png'))
    print("  [OK] AUROC enhanced")


def fig_shift_spectrum_enhanced():
    """Multi-panel distribution shift with all details."""
    df = pd.read_csv(ANA / '10_shift_results.csv')

    color_map = {
        'gaussian_noise': '#3498db', 'gaussian_blur': '#e67e22',
        'brightness': '#2ecc71', 'contrast': '#e74c3c'
    }

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    clean = df[df['corruption'] == 'clean'].iloc[0]

    for corruption in ['gaussian_noise', 'gaussian_blur', 'brightness', 'contrast']:
        cdf = df[df['corruption'] == corruption].sort_values('severity')
        color = color_map[corruption]
        label = corruption.replace('_', ' ').title()

        axes[0].plot(cdf['severity'], cdf['mean_dice'], 'o-', color=color,
                    label=label, linewidth=2, markersize=8)
        axes[1].plot(cdf['severity'], cdf['mean_epistemic'], 'o-', color=color,
                    label=label, linewidth=2, markersize=8)

    # Cross-modality point
    cross = df[df['corruption'].str.contains('cross_modality')]
    if len(cross) > 0:
        axes[0].scatter([6], [cross.iloc[0]['mean_dice']], s=200, marker='*',
                       color='black', zorder=10, label='Cross-modality (MR)')
        axes[1].scatter([6], [cross.iloc[0]['mean_epistemic']], s=200, marker='*',
                       color='black', zorder=10, label='Cross-modality (MR)')

    axes[0].axhline(clean['mean_dice'], color='black', linestyle='--', alpha=0.5, label='Clean baseline')
    axes[0].set_ylabel('Mean Dice Score', fontsize=12)
    axes[0].set_title('Segmentation Quality Under Distribution Shift', fontsize=13)
    axes[0].legend(fontsize=9)
    axes[0].set_ylim(0.25, 0.95)

    axes[1].axhline(clean['mean_epistemic'], color='black', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Corruption Severity (6 = Cross-modality)', fontsize=12)
    axes[1].set_ylabel('Mean Epistemic Uncertainty', fontsize=12)
    axes[1].set_title('Uncertainty Response to Distribution Shift', fontsize=13)
    axes[1].legend(fontsize=9)

    save_fig(fig, str(FIG / '13_shift_spectrum_enhanced.png'))
    print("  [OK] Shift spectrum enhanced")


def fig_risk_coverage_enhanced():
    """Enhanced risk-coverage curves with threshold annotations."""
    df = pd.read_csv(ANA / '11_risk_coverage.csv')

    fig, ax = plt.subplots(figsize=(12, 8))

    color_map = {
        'Lens 1 (Uncertainty)': '#3498db',
        'Lens 2 (Explainability)': '#2ecc71',
        'Combined': '#e74c3c',
        'Any Lens Flags': '#9b59b6',
    }

    for strategy in df['strategy'].unique():
        sdf = df[df['strategy'] == strategy].sort_values('coverage', ascending=False)
        color = color_map.get(strategy, '#333')
        ax.plot(sdf['coverage'], sdf['mean_dice'], 'o-', label=strategy,
               color=color, linewidth=2, markersize=5)

    # Threshold lines
    for thresh, alpha in [(0.85, 0.4), (0.90, 0.3)]:
        ax.axhline(thresh, color='gray', linestyle=':', alpha=alpha)
        ax.text(0.46, thresh + 0.003, f'Dice={thresh}', fontsize=9, color='gray')

    ax.set_xlabel('Coverage (fraction retained)', fontsize=12)
    ax.set_ylabel('Mean Dice Score', fontsize=12)
    ax.set_title('Risk-Coverage Curves: Selective Prediction Strategies', fontsize=13)
    ax.legend(fontsize=10, loc='lower left')
    ax.set_xlim(0.48, 1.02)
    ax.set_ylim(0.78, 0.93)
    ax.grid(True, alpha=0.3)

    save_fig(fig, str(FIG / '13_risk_coverage_enhanced.png'))
    print("  [OK] Risk-coverage enhanced")


def fig_graph_topology():
    """Graph topology statistics."""
    topo = pd.read_csv(ANA / '08_graph_topology_stats.csv')

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    subjects = topo['subject_id'].values
    x = np.arange(len(subjects))

    axes[0].bar(x, topo['num_nodes'], color='#3498db', edgecolor='black')
    axes[0].set_title('Number of Nodes')
    axes[0].set_ylabel('Count')

    axes[1].bar(x, topo['num_intra_edges'], color='#2ecc71', edgecolor='black', label='Intra-slice')
    axes[1].bar(x, topo['num_inter_edges'], bottom=topo['num_intra_edges'],
               color='#e67e22', edgecolor='black', label='Inter-slice')
    axes[1].set_title('Edge Counts')
    axes[1].legend()

    axes[2].bar(x, topo['density'], color='#9b59b6', edgecolor='black')
    axes[2].set_title('Graph Density')

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([s.replace('ct_', '') for s in subjects])
        ax.set_xlabel('Patient')

    fig.suptitle('Lens 4: Graph Topology per Test Patient', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '13_graph_topology.png'))
    print("  [OK] Graph topology")


def fig_comprehensive_overview():
    """Grand overview figure combining key findings from all lenses."""
    fig = plt.figure(figsize=(24, 18))
    gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.3)

    # --- Panel 1: Per-organ Dice ---
    ax1 = fig.add_subplot(gs[0, 0])
    pred_base = Path('outputs/predictions/ct_256/test')
    all_dice = defaultdict(list)
    for subj_dir in pred_base.iterdir():
        mf = subj_dir / 'metrics.json'
        if not mf.exists():
            continue
        with open(mf) as f:
            metrics = json.load(f)
        for m in metrics:
            for c_str, v in m['dice_per_class'].items():
                all_dice[int(c_str)].append(v)

    organs = list(range(1, 8))
    means = [np.mean(all_dice.get(o, [0])) for o in organs]
    ax1.bar(range(7), means, color=organ_colors_list, edgecolor='black')
    ax1.set_xticks(range(7))
    ax1.set_xticklabels([ORGAN_NAMES[o][:4] for o in organs], fontsize=8, rotation=45)
    ax1.set_ylabel('Dice')
    ax1.set_title('Baseline Per-Organ Dice')
    ax1.set_ylim(0, 1)

    # --- Panel 2: Uncertainty per organ ---
    ax2 = fig.add_subplot(gs[0, 1])
    udf = pd.read_csv(ANA / '04_uncertainty_per_organ.csv')
    ep_means = [udf[udf['organ_id']==o]['mean_epistemic'].mean() for o in organs]
    al_means = [udf[udf['organ_id']==o]['mean_aleatoric'].mean() for o in organs]
    x = np.arange(7)
    ax2.bar(x - 0.2, ep_means, 0.35, label='Epistemic', color='#3498db')
    ax2.bar(x + 0.2, al_means, 0.35, label='Aleatoric', color='#e74c3c')
    ax2.set_xticks(x)
    ax2.set_xticklabels([ORGAN_NAMES[o][:4] for o in organs], fontsize=8, rotation=45)
    ax2.set_title('Lens 1: Uncertainty')
    ax2.legend(fontsize=7)

    # --- Panel 3: Attention decomposition ---
    ax3 = fig.add_subplot(gs[0, 2])
    gdf = pd.read_csv(ANA / '05_grounding_per_organ.csv')
    target = [gdf[gdf['organ_id']==o]['target_attention'].mean() for o in organs]
    context = [gdf[gdf['organ_id']==o]['contextual_attention'].mean() for o in organs]
    bg = [gdf[gdf['organ_id']==o]['background_attention'].mean() for o in organs]
    ax3.bar(range(7), target, color='#27ae60', label='Target')
    ax3.bar(range(7), context, bottom=target, color='#2980b9', label='Context')
    ax3.bar(range(7), bg, bottom=[t+c for t,c in zip(target,context)], color='#e74c3c', label='Background')
    ax3.set_xticks(range(7))
    ax3.set_xticklabels([ORGAN_NAMES[o][:4] for o in organs], fontsize=8, rotation=45)
    ax3.set_title('Lens 2: Grad-CAM Grounding')
    ax3.legend(fontsize=6)

    # --- Panel 4: AUROC ---
    ax4 = fig.add_subplot(gs[0, 3])
    with open(ANA / '09_auroc_per_lens.json') as f:
        aurocs = json.load(f)
    names = list(aurocs.keys())
    vals = list(aurocs.values())
    colors_a = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6', '#e74c3c']
    ax4.barh(names, vals, color=colors_a[:len(names)])
    ax4.axvline(0.5, color='gray', linestyle='--')
    ax4.set_title('AUROC per Lens')
    ax4.set_xlim(0, 1.1)

    # --- Panel 5: Plausibility vs Dice ---
    ax5 = fig.add_subplot(gs[1, 0])
    plaus = pd.read_csv(ANA / '06_plausibility_scores.csv')
    for oid in plaus['organ_id'].unique():
        odf = plaus[plaus['organ_id']==oid]
        ax5.scatter(odf['plausibility_score'], odf['dice_3d'],
                   color=ORGAN_COLORS.get(oid, '#333'), s=60, label=ORGAN_NAMES.get(oid))
    ax5.set_xlabel('Plausibility')
    ax5.set_ylabel('3D Dice')
    ax5.set_title('Lens 3: Plausibility')
    ax5.legend(fontsize=5, ncol=2)

    # --- Panel 6: Organ attention heatmap ---
    ax6 = fig.add_subplot(gs[1, 1])
    attn_df = pd.read_csv(ANA / '08_organ_attention_matrix.csv', index_col=0)
    sns.heatmap(attn_df, cmap='YlOrRd', ax=ax6, annot=True, fmt='.2f',
                square=True, cbar=False, annot_kws={'size': 7})
    ax6.set_title('Lens 4: Attention Matrix')

    # --- Panel 7: Distribution shift ---
    ax7 = fig.add_subplot(gs[1, 2])
    sdf = pd.read_csv(ANA / '10_shift_results.csv')
    for corr in ['gaussian_noise', 'gaussian_blur', 'brightness', 'contrast']:
        cdf = sdf[sdf['corruption']==corr].sort_values('severity')
        ax7.plot(cdf['severity'], cdf['mean_dice'], 'o-', label=corr.replace('_',' '), linewidth=1.5)
    ax7.set_xlabel('Severity')
    ax7.set_ylabel('Dice')
    ax7.set_title('Distribution Shift')
    ax7.legend(fontsize=6)

    # --- Panel 8: Risk-coverage ---
    ax8 = fig.add_subplot(gs[1, 3])
    rcdf = pd.read_csv(ANA / '11_risk_coverage.csv')
    for strat in rcdf['strategy'].unique():
        sdata = rcdf[rcdf['strategy']==strat].sort_values('coverage', ascending=False)
        ax8.plot(sdata['coverage'], sdata['mean_dice'], '-', label=strat, linewidth=1.5)
    ax8.set_xlabel('Coverage')
    ax8.set_ylabel('Mean Dice')
    ax8.set_title('Selective Prediction')
    ax8.legend(fontsize=6)

    # --- Panel 9: Disagreement ---
    ax9 = fig.add_subplot(gs[2, 0:2])
    dis = pd.read_csv(ANA / '09_disagreement_matrix.csv')
    cats = []
    dice_vals = []
    count_vals = []
    clrs = []
    for _, row in dis.iterrows():
        l1, l2, l3 = int(row['lens1_trustworthy']), int(row['lens2_trustworthy']), int(row['lens3_trustworthy'])
        cats.append(f"{'T' if l1 else 'U'}{'T' if l2 else 'U'}{'T' if l3 else 'U'}")
        dice_vals.append(row['mean_dice'])
        count_vals.append(row['count'])
        n = l1+l2+l3
        clrs.append('#27ae60' if n==3 else '#e74c3c' if n==0 else '#f39c12')
    ax9.bar(range(len(cats)), dice_vals, color=clrs, edgecolor='black')
    for i, (c, d) in enumerate(zip(count_vals, dice_vals)):
        if c > 0:
            ax9.text(i, d+0.02, f'n={int(c)}', ha='center', fontsize=9)
    ax9.set_xticks(range(len(cats)))
    ax9.set_xticklabels(cats, fontsize=9)
    ax9.set_title('Disagreement Matrix (L1=Unc, L2=Exp, L3=Plaus)')
    ax9.set_ylabel('Mean Dice')

    # --- Panel 10: Cross-modality ---
    ax10 = fig.add_subplot(gs[2, 2:4])
    clean_dice = sdf[sdf['corruption']=='clean']['mean_dice'].values[0]
    cross = sdf[sdf['corruption'].str.contains('cross_modality')]
    cross_dice = cross['mean_dice'].values[0] if len(cross) > 0 else 0
    ax10.bar(['Clean CT', 'Cross-modality\n(CT→MR)'], [clean_dice, cross_dice],
            color=['#27ae60', '#e74c3c'], edgecolor='black')
    ax10.set_ylabel('Mean Dice')
    ax10.set_title('Cross-Modality Generalization')
    ax10.set_ylim(0, 1)
    for i, v in enumerate([clean_dice, cross_dice]):
        ax10.text(i, v+0.02, f'{v:.3f}', ha='center', fontsize=13, fontweight='bold')

    fig.suptitle('Trustworthy Multi-Organ Segmentation: Four-Lens Framework — Complete Results',
                 fontsize=16, y=0.99, fontweight='bold')
    save_fig(fig, str(FIG / '13_comprehensive_overview.png'))
    print("  [OK] Comprehensive overview")


if __name__ == '__main__':
    print("=== Generating enhanced figures ===")
    fig_reliability_diagram_proper()
    fig_uncertainty_per_organ_boxplot()
    fig_boundary_vs_interior_uncertainty()
    fig_attention_decomposition_stacked()
    fig_background_attention_vs_dice_enhanced()
    fig_shape_metric_violins()
    fig_pancreas_anomaly_enhanced()
    fig_attention_heatmap_with_cooccurrence()
    fig_boundary_attention_transition()
    fig_leave_one_organ_out()
    fig_dice_before_by_organ()
    fig_correction_vs_dice()
    fig_disagreement_enhanced()
    fig_auroc_enhanced()
    fig_shift_spectrum_enhanced()
    fig_risk_coverage_enhanced()
    fig_graph_topology()
    fig_comprehensive_overview()

    print(f"\n=== All enhanced figures saved to {FIG} ===")
    figs = sorted(FIG.glob('13_*.png'))
    print(f"Total new figures: {len(figs)}")
    for f in figs:
        print(f"  {f.name}")
