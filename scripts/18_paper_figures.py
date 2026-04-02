#!/usr/bin/env python3
"""Script 18: Publication-quality figures for the LLNCS paper."""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from src.utils.visualization import ORGAN_NAMES, ORGAN_COLORS

sns.set_style('whitegrid')
plt.rcParams.update({
    'figure.dpi': 300, 'font.size': 8, 'axes.titlesize': 9,
    'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
    'ytick.labelsize': 7, 'font.family': 'serif',
})

ANA = Path('outputs/analysis')
FIG = Path('outputs/figures')

organ_names_list = [ORGAN_NAMES[i] for i in range(1, 8)]


def fig_shift_spectrum():
    """Two-panel: Dice dropping + epistemic dropping. LLNCS text-width."""
    df = pd.read_csv(ANA / '10_shift_results.csv')
    clean = df[df['corruption'] == 'clean'].iloc[0]

    color_map = {
        'gaussian_noise': '#2980b9', 'gaussian_blur': '#e67e22',
        'brightness': '#27ae60', 'contrast': '#c0392b',
    }
    label_map = {
        'gaussian_noise': 'Gaussian noise', 'gaussian_blur': 'Gaussian blur',
        'brightness': 'Brightness', 'contrast': 'Contrast',
    }

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.8, 3.6), sharex=True,
                                    gridspec_kw={'hspace': 0.12})

    for corruption in ['gaussian_noise', 'gaussian_blur', 'brightness', 'contrast']:
        cdf = df[df['corruption'] == corruption].sort_values('severity')
        c = color_map[corruption]
        lab = label_map[corruption]
        ax1.plot(cdf['severity'], cdf['mean_dice'], 'o-', color=c,
                label=lab, linewidth=1.3, markersize=4)
        ax2.plot(cdf['severity'], cdf['mean_epistemic'], 'o-', color=c,
                label=lab, linewidth=1.3, markersize=4)

    # Cross-modality point
    cross = df[df['corruption'].str.contains('cross_modality')]
    if len(cross) > 0:
        ax1.scatter([5.8], [cross.iloc[0]['mean_dice']], s=60, marker='*',
                   color='black', zorder=10)
        ax1.annotate('CT$\\to$MR', (5.8, cross.iloc[0]['mean_dice']),
                    textcoords="offset points", xytext=(-18, 6), fontsize=6.5)
        ax2.scatter([5.8], [cross.iloc[0]['mean_epistemic']], s=60, marker='*',
                   color='black', zorder=10)

    # Clean baselines
    ax1.axhline(clean['mean_dice'], color='grey', linestyle=':', alpha=0.6, linewidth=0.8)
    ax2.axhline(clean['mean_epistemic'], color='grey', linestyle=':', alpha=0.6, linewidth=0.8)

    ax1.set_ylabel('Mean Dice')
    ax1.set_ylim(0.25, 0.92)
    ax1.legend(loc='lower left', ncol=2, framealpha=0.9, columnspacing=0.8)
    ax1.set_title('(a) Segmentation quality degrades under corruption', fontsize=8, loc='left')

    ax2.set_ylabel('Epistemic uncertainty')
    ax2.set_xlabel('Corruption severity')
    ax2.set_title('(b) Epistemic uncertainty paradoxically \\textit{decreases}', fontsize=8, loc='left',
                  usetex=False)
    # Manual title without usetex issue
    ax2.set_title('(b) Epistemic uncertainty paradoxically decreases', fontsize=8, loc='left')
    ax2.set_xlim(0.5, 6.2)
    ax2.set_xticks([1, 2, 3, 4, 5])

    # Annotate the key insight
    ax2.annotate('', xy=(5, 0.0195), xytext=(5, 0.026),
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
    ax2.text(5.15, 0.0225, 'should\nrise', fontsize=6, color='red', ha='left', style='italic')

    fig.tight_layout()
    fig.savefig(str(FIG / 'paper_fig_shift.pdf'), bbox_inches='tight')
    fig.savefig(str(FIG / 'paper_fig_shift.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print('[OK] paper_fig_shift')


def fig_attention_matrices():
    """Side-by-side: co-occurrence vs learned attention. LLNCS text-width."""
    # Learned attention
    attn_df = pd.read_csv(ANA / '08_organ_attention_matrix.csv', index_col=0)

    # Co-occurrence from training stats
    stats = torch.load(ANA / '01_training_statistics_ct_256.pt', weights_only=False)
    cooc = stats.get('cooccurrence', np.eye(7))
    cooc_df = pd.DataFrame(cooc, index=organ_names_list, columns=organ_names_list)

    # Short labels
    short = ['Liv', 'R.Kid', 'L.Kid', 'Spl', 'Pan', 'Gal', 'Sto']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.8, 2.4))

    # Co-occurrence
    sns.heatmap(cooc_df.values, annot=True, fmt='.2f', cmap='Blues', ax=ax1,
                vmin=0, vmax=0.28, square=True, linewidths=0.3,
                cbar=False, annot_kws={'size': 5.5},
                xticklabels=short, yticklabels=short)
    ax1.set_title('(a) Training co-occurrence', fontsize=8, loc='left')

    # Learned attention
    sns.heatmap(attn_df.values, annot=True, fmt='.2f', cmap='YlOrRd', ax=ax2,
                vmin=0, vmax=0.65, square=True, linewidths=0.3,
                cbar=False, annot_kws={'size': 5.5},
                xticklabels=short, yticklabels=short)
    ax2.set_title('(b) Learned GAT attention', fontsize=8, loc='left')

    # Add correlation annotation on the right panel
    attn_vals = attn_df.values[np.triu_indices(7, k=1)]
    cooc_vals = cooc_df.values[np.triu_indices(7, k=1)]
    from scipy.stats import pearsonr
    r, p = pearsonr(cooc_vals, attn_vals)
    ax2.text(0.98, 0.02, f'$r = {r:.2f}$\n$p = {p:.3f}$',
            transform=ax2.transAxes, fontsize=6.5, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.85, edgecolor='grey'))

    fig.tight_layout(w_pad=1.5)
    fig.savefig(str(FIG / 'paper_fig_attention.pdf'), bbox_inches='tight')
    fig.savefig(str(FIG / 'paper_fig_attention.png'), bbox_inches='tight', dpi=300)
    plt.close(fig)
    print('[OK] paper_fig_attention')


if __name__ == '__main__':
    fig_shift_spectrum()
    fig_attention_matrices()
    print('Done.')
