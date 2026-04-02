#!/usr/bin/env python3
"""Script 12: Generate all publication-quality figures."""
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.utils.visualization import setup_style, save_fig, ORGAN_NAMES, ORGAN_COLORS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def figure_training_curves(modality, logger):
    """Plot training curves from log files."""
    log_dirs = sorted(Path('logs').glob(f'*_train_{modality}'))
    if not log_dirs:
        logger.warning("No training logs found")
        return

    # Find the most recent training log
    log_dir = log_dirs[-1]
    jsonl_file = log_dir / 'run.jsonl'
    if not jsonl_file.exists():
        return

    epochs = []
    train_losses = []
    val_dices = []

    with open(jsonl_file) as f:
        for line in f:
            try:
                entry = json.loads(line)
                if 'metrics' in entry:
                    m = entry['metrics']
                    if 'val_dice_mean' in m:
                        epochs.append(m.get('epoch', len(epochs)))
                        val_dices.append(m['val_dice_mean'])
                        train_losses.append(m.get('train_loss', 0))
            except json.JSONDecodeError:
                continue

    if not epochs:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs, train_losses, 'b-', linewidth=1.5)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title('Training Loss')

    ax2.plot(epochs, val_dices, 'g-', linewidth=1.5)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Validation Dice')
    ax2.set_title('Validation Dice Score')

    save_fig(fig, f'outputs/figures/12_training_curves_{modality}.png')
    logger.info("  Training curves saved")


def figure_per_organ_dice(modality, logger):
    """Bar chart of per-organ Dice scores."""
    pred_base = Path(f'outputs/predictions/{modality}/test')
    if not pred_base.exists():
        return

    all_dice = []
    for subj_dir in pred_base.iterdir():
        metrics_file = subj_dir / 'metrics.json'
        if not metrics_file.exists():
            continue
        with open(metrics_file) as f:
            metrics = json.load(f)
        for m in metrics:
            all_dice.append(m['dice_per_class'])

    if not all_dice:
        return

    mean_per_class = {}
    std_per_class = {}
    for c in range(8):
        vals = [d.get(str(c), 0) for d in all_dice]
        mean_per_class[c] = np.mean(vals)
        std_per_class[c] = np.std(vals)

    fig, ax = plt.subplots(figsize=(10, 6))
    organs = list(range(1, 8))  # skip background
    names = [ORGAN_NAMES[o] for o in organs]
    means = [mean_per_class[o] for o in organs]
    stds = [std_per_class[o] for o in organs]
    colors = [ORGAN_COLORS[o] for o in organs]

    ax.bar(names, means, yerr=stds, color=colors, edgecolor='black', capsize=5)
    ax.set_ylabel('Dice Score')
    ax.set_title(f'Per-Organ Dice Scores ({modality.upper()})')
    ax.set_ylim(0, 1)
    plt.xticks(rotation=45, ha='right')

    save_fig(fig, f'outputs/figures/12_per_organ_dice_{modality}.png')
    logger.info("  Per-organ Dice figure saved")


def figure_summary_dashboard(modality, logger):
    """Create a summary dashboard combining key results."""
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(f'Trustworthy Segmentation: Four-Lens Analysis ({modality.upper()})',
                 fontsize=16, y=0.98)

    # Load available data
    try:
        df_uncertainty = pd.read_csv('outputs/analysis/04_uncertainty_per_organ.csv')
    except Exception:
        df_uncertainty = pd.DataFrame()

    try:
        df_grounding = pd.read_csv('outputs/analysis/05_grounding_per_organ.csv')
    except Exception:
        df_grounding = pd.DataFrame()

    try:
        aurocs = json.load(open('outputs/analysis/09_auroc_per_lens.json'))
    except Exception:
        aurocs = {}

    # Panel 1: Uncertainty by organ
    ax1 = fig.add_subplot(2, 3, 1)
    if len(df_uncertainty) > 0:
        for organ_id in range(1, 8):
            odf = df_uncertainty[df_uncertainty['organ_id'] == organ_id]
            if len(odf) > 0:
                ax1.scatter(odf['mean_aleatoric'], odf['mean_epistemic'],
                          label=ORGAN_NAMES.get(organ_id, str(organ_id)),
                          color=ORGAN_COLORS.get(organ_id, '#333'), alpha=0.3, s=10)
        ax1.set_xlabel('Aleatoric')
        ax1.set_ylabel('Epistemic')
        ax1.set_title('Lens 1: Uncertainty')
        ax1.legend(fontsize=6)

    # Panel 2: Attention decomposition
    ax2 = fig.add_subplot(2, 3, 2)
    if len(df_grounding) > 0:
        organs = sorted(df_grounding['organ_id'].unique())
        target = [df_grounding[df_grounding['organ_id'] == o]['target_attention'].mean() for o in organs]
        context = [df_grounding[df_grounding['organ_id'] == o]['contextual_attention'].mean() for o in organs]
        bg = [df_grounding[df_grounding['organ_id'] == o]['background_attention'].mean() for o in organs]

        x = np.arange(len(organs))
        ax2.bar(x, target, label='Target', color='#2ecc71')
        ax2.bar(x, context, bottom=target, label='Context', color='#3498db')
        ax2.bar(x, bg, bottom=[t+c for t,c in zip(target, context)], label='Background', color='#e74c3c')
        ax2.set_xticks(x)
        ax2.set_xticklabels([ORGAN_NAMES.get(o, str(o))[:4] for o in organs], fontsize=8)
        ax2.set_title('Lens 2: Attention')
        ax2.legend(fontsize=6)

    # Panel 3: AUROC comparison
    ax3 = fig.add_subplot(2, 3, 3)
    if aurocs:
        names = list(aurocs.keys())
        values = list(aurocs.values())
        colors = ['#3498db', '#2ecc71', '#e67e22', '#9b59b6', '#e74c3c'][:len(names)]
        ax3.barh(names, values, color=colors)
        ax3.axvline(0.5, color='gray', linestyle='--')
        ax3.set_xlabel('AUROC')
        ax3.set_title('Trust Lens AUROC')

    # Panels 4-6: placeholder for plausibility, shift, risk-coverage
    for i, title in enumerate(['Lens 3: Plausibility', 'Distribution Shift', 'Risk-Coverage'], 4):
        ax = fig.add_subplot(2, 3, i)
        ax.set_title(title)
        ax.text(0.5, 0.5, 'See individual figures', transform=ax.transAxes,
                ha='center', va='center', fontsize=10, color='gray')

    save_fig(fig, f'outputs/figures/12_summary_dashboard_{modality}.png')
    logger.info("  Summary dashboard saved")


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'12_figures_{modality}', config)

    setup_style()

    logger.info("=== Generating publication figures ===")

    figure_training_curves(modality, logger)
    figure_per_organ_dice(modality, logger)
    figure_summary_dashboard(modality, logger)

    # List all figures
    fig_dir = Path('outputs/figures')
    if fig_dir.exists():
        figs = sorted(fig_dir.glob('*.png'))
        logger.info(f"Total figures: {len(figs)}")
        for f in figs:
            logger.info(f"  {f.name}")

    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()
    logger.info("Figure generation complete")


if __name__ == '__main__':
    main()
