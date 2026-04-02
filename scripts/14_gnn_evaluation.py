#!/usr/bin/env python3
"""Script 14: Proper GNN evaluation — compute actual dice_after by applying GNN corrections."""
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.utils.reproducibility import set_seed
from src.utils.visualization import setup_style, save_fig, ORGAN_NAMES, ORGAN_COLORS
from src.models.organ_graph import build_organ_graph, OrganGAT
from src.evaluation.metrics import dice_coefficient, mean_dice

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
plt.rcParams.update({'figure.dpi': 150, 'font.size': 11})


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'14_gnn_eval_{modality}', config)
    set_seed(42)

    gnn_cfg = config.get('gnn', {})
    FIG = Path('outputs/figures')
    ANA = Path('outputs/analysis')

    # Load GNN
    ckpt_dir = Path(f'checkpoints/{modality}_organ_gat')
    gnn_ckpt = torch.load(ckpt_dir / 'best_gnn.pt', weights_only=False)
    node_dim = gnn_ckpt['node_feature_dim']
    model = OrganGAT(config, node_feature_dim=node_dim)
    model.load_state_dict(gnn_ckpt['model_state_dict'])
    model.eval()

    # Load co-occurrence
    stats = torch.load(ANA / f'01_training_statistics_{modality}.pt', weights_only=False)
    cooccurrence = stats.get('cooccurrence', np.eye(7))

    # Load flip decision
    flip = False
    if (ANA / '00_flip_decision.json').exists():
        with open(ANA / '00_flip_decision.json') as f:
            fd = json.load(f)
        flip = fd.get('flip_ct', False) and 'ct' in modality

    # Load test manifest
    with open(ANA / f'01_manifests/{modality}_test.json') as f:
        test_manifest = json.load(f)

    test_subjects = defaultdict(list)
    for e in test_manifest:
        test_subjects[e['subject_id']].append(e)

    pred_base = Path(f'outputs/predictions/{modality}/test')

    all_results = []

    for subject_id in sorted(test_subjects.keys()):
        pred_dir = pred_base / subject_id
        if not pred_dir.exists():
            continue

        entry_lookup = {e['slice_num']: e for e in test_subjects[subject_id]}

        # Load all predictions
        predictions = []
        bottleneck_maps = []
        images = []
        labels_list = []
        slice_nums = []

        seg_files = sorted(pred_dir.glob('slice_*_segmentation.npy'))
        for seg_file in seg_files:
            sn = int(seg_file.stem.split('_')[1])
            slice_nums.append(sn)
            seg = np.load(seg_file)

            probs_f = pred_dir / f'slice_{sn:03d}_probs.npy'
            ep_f = pred_dir / f'slice_{sn:03d}_epistemic.npy'
            al_f = pred_dir / f'slice_{sn:03d}_aleatoric.npy'
            bn_f = pred_dir / f'slice_{sn:03d}_bottleneck.npy'

            probs = np.load(probs_f).astype(np.float32) if probs_f.exists() else np.zeros((8,256,256), dtype=np.float32)
            ep = np.load(ep_f).astype(np.float32) if ep_f.exists() else np.zeros((1,256,256), dtype=np.float32)
            al = np.load(al_f).astype(np.float32) if al_f.exists() else np.zeros((1,256,256), dtype=np.float32)
            bn = np.load(bn_f).astype(np.float32) if bn_f.exists() else None

            predictions.append({
                'segmentation': seg,
                'probs': probs,
                'epistemic': ep,
                'aleatoric': al,
            })
            bottleneck_maps.append(bn)

            if sn in entry_lookup:
                data = np.load(entry_lookup[sn]['path'])
                img = data['image'].astype(np.float32)
                lbl = data['label']
                if flip:
                    img = np.flip(img, axis=1).copy()
                    lbl = np.flip(lbl, axis=1).copy()
                images.append(img)
                labels_list.append(lbl)
            else:
                images.append(np.zeros((256,256), dtype=np.float32))
                labels_list.append(np.zeros((256,256), dtype=np.int64))

        # Build graph
        nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
            predictions, bottleneck_maps, images, gnn_cfg, cooccurrence)

        if nodes.size(0) == 0:
            continue

        # Run GNN
        with torch.no_grad():
            corrections, attn_dict = model(nodes, intra_ei, intra_ef, inter_ei, inter_ef)

        # Apply corrections and compute dice_after
        graph_stride = gnn_cfg.get('graph_stride', 3)

        for node_idx, (slice_idx, organ_id) in enumerate(metadata):
            if slice_idx >= len(labels_list):
                continue

            gt = labels_list[slice_idx]
            gt_mask = gt == organ_id
            if gt_mask.sum() == 0:
                continue

            # --- DICE BEFORE (raw U-Net) ---
            seg_before = predictions[slice_idx]['segmentation']
            pred_mask_before = seg_before == organ_id
            inter_b = (pred_mask_before & gt_mask).sum()
            dice_before = float(2 * inter_b / (pred_mask_before.sum() + gt_mask.sum() + 1e-8))

            # --- DICE AFTER (GNN-refined) ---
            # The GNN outputs a per-node correction vector (8-dim).
            # We apply it as an ADDITIVE bias to the U-Net logits within
            # the organ's predicted mask, then re-argmax.
            probs_raw = predictions[slice_idx]['probs']  # (8, 256, 256)
            correction = corrections[node_idx].numpy()    # (8,)
            correction_softmax = np.exp(correction) / np.exp(correction).sum()  # softmax of correction

            # Strategy: use correction as a soft class-weight applied to probs
            # For pixels where this organ is predicted, we re-weight probs by the
            # softmaxed correction, then re-argmax the full slice.
            probs_refined = probs_raw.copy()
            organ_mask = seg_before == organ_id
            if organ_mask.sum() > 0:
                # Additive approach: add scaled correction to log-probs
                log_probs = np.log(probs_raw[:, organ_mask] + 1e-10)  # (8, n_pixels)
                # Scale correction to be small perturbation (prevent blowup)
                scale = 0.1
                corrected = log_probs + scale * correction[:, None]
                # Softmax
                exp_c = np.exp(corrected - corrected.max(axis=0, keepdims=True))
                probs_refined[:, organ_mask] = exp_c / (exp_c.sum(axis=0, keepdims=True) + 1e-10)

            seg_after = probs_refined.argmax(axis=0)
            pred_mask_after = seg_after == organ_id
            inter_a = (pred_mask_after & gt_mask).sum()
            dice_after = float(2 * inter_a / (pred_mask_after.sum() + gt_mask.sum() + 1e-8))

            # Also compute with stronger correction (scale=1.0) for comparison
            probs_strong = probs_raw.copy()
            if organ_mask.sum() > 0:
                log_probs = np.log(probs_raw[:, organ_mask] + 1e-10)
                corrected_s = log_probs + 1.0 * correction[:, None]
                exp_s = np.exp(corrected_s - corrected_s.max(axis=0, keepdims=True))
                probs_strong[:, organ_mask] = exp_s / (exp_s.sum(axis=0, keepdims=True) + 1e-10)
            seg_strong = probs_strong.argmax(axis=0)
            pred_mask_strong = seg_strong == organ_id
            inter_s = (pred_mask_strong & gt_mask).sum()
            dice_strong = float(2 * inter_s / (pred_mask_strong.sum() + gt_mask.sum() + 1e-8))

            all_results.append({
                'subject_id': subject_id,
                'slice_idx': slice_idx,
                'slice_num': slice_nums[slice_idx] if slice_idx < len(slice_nums) else -1,
                'organ_id': organ_id,
                'organ_name': ORGAN_NAMES.get(organ_id, str(organ_id)),
                'dice_before': dice_before,
                'dice_after': dice_after,
                'dice_delta': dice_after - dice_before,
                'dice_strong': dice_strong,
                'dice_delta_strong': dice_strong - dice_before,
                'correction_magnitude': float(np.abs(correction).mean()),
                'correction_organ_class': float(correction[organ_id]),
                'gt_area': int(gt_mask.sum()),
            })

        logger.info(f"  {subject_id}: {len([r for r in all_results if r['subject_id']==subject_id])} organ-slices processed")

    # Save results
    df = pd.DataFrame(all_results)
    df.to_csv(ANA / '14_gnn_before_after_full.csv', index=False)

    # ═══════════ ANALYSIS & FIGURES ═══════════

    logger.info(f"\n{'='*60}")
    logger.info(f"GNN EVALUATION RESULTS ({len(df)} organ-slice instances)")
    logger.info(f"{'='*60}")

    for label, delta_col, after_col in [
        ('Mild correction (scale=0.1)', 'dice_delta', 'dice_after'),
        ('Strong correction (scale=1.0)', 'dice_delta_strong', 'dice_strong'),
    ]:
        logger.info(f"\n--- {label} ---")
        logger.info(f"Overall Dice before: {df['dice_before'].mean():.4f} +/- {df['dice_before'].std():.4f}")
        logger.info(f"Overall Dice after:  {df[after_col].mean():.4f} +/- {df[after_col].std():.4f}")
        logger.info(f"Overall Dice delta:  {df[delta_col].mean():.4f} +/- {df[delta_col].std():.4f}")
        logger.info(f"Improved: {(df[delta_col] > 0.001).sum()} / {len(df)} ({(df[delta_col] > 0.001).mean()*100:.1f}%)")
        logger.info(f"Degraded: {(df[delta_col] < -0.001).sum()} / {len(df)} ({(df[delta_col] < -0.001).mean()*100:.1f}%)")
        logger.info(f"Unchanged: {((df[delta_col].abs() <= 0.001)).sum()} / {len(df)}")

        logger.info(f"\n  Per-organ breakdown:")
        for oid in sorted(df['organ_id'].unique()):
            odf = df[df['organ_id'] == oid]
            logger.info(f"  {ORGAN_NAMES[oid]:15s}: n={len(odf):3d}  "
                        f"before={odf['dice_before'].mean():.4f}  "
                        f"after={odf[after_col].mean():.4f}  "
                        f"delta={odf[delta_col].mean():+.4f}  "
                        f"improved={(odf[delta_col]>0.001).sum()}/{len(odf)}")

    # ═══════════ FIGURE 1: Before vs After scatter (both strategies) ═══════════
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

    for ax, after_col, delta_col, title in [
        (ax1, 'dice_after', 'dice_delta', 'Mild Correction (scale=0.1)'),
        (ax2, 'dice_strong', 'dice_delta_strong', 'Strong Correction (scale=1.0)'),
    ]:
        for oid in range(1, 8):
            odf = df[df['organ_id'] == oid]
            if len(odf) == 0:
                continue
            ax.scatter(odf['dice_before'], odf[after_col],
                      color=ORGAN_COLORS[oid], alpha=0.5, s=25,
                      label=f"{ORGAN_NAMES[oid]} (n={len(odf)})")

        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='No change')
        ax.set_xlabel('Dice Before GNN', fontsize=13)
        ax.set_ylabel('Dice After GNN', fontsize=13)
        ax.set_title(f'{title}\n(above diagonal = improved)', fontsize=13)
        ax.legend(fontsize=8, loc='lower right')
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect('equal')

        n_improved = (df[delta_col] > 0.001).sum()
        n_degraded = (df[delta_col] < -0.001).sum()
        n_unchanged = len(df) - n_improved - n_degraded
        ax.text(0.05, 0.95,
                f"Mean delta: {df[delta_col].mean():+.4f}\n"
                f"Improved: {n_improved} ({n_improved/len(df)*100:.0f}%)\n"
                f"Degraded: {n_degraded} ({n_degraded/len(df)*100:.0f}%)\n"
                f"Unchanged: {n_unchanged} ({n_unchanged/len(df)*100:.0f}%)",
                transform=ax.transAxes, fontsize=11, va='top',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    fig.suptitle('GNN Refinement: Before vs After Dice', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '14_gnn_before_vs_after_scatter.png'))

    # ═══════════ FIGURE 2: Delta histogram per organ ═══════════
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()

    for idx, oid in enumerate(range(1, 8)):
        ax = axes[idx]
        odf = df[df['organ_id'] == oid]
        if len(odf) == 0:
            continue

        deltas = odf['dice_delta'].values
        ax.hist(deltas, bins=30, color=ORGAN_COLORS[oid], edgecolor='black', alpha=0.7)
        ax.axvline(0, color='black', linewidth=2, linestyle='--')
        ax.axvline(deltas.mean(), color='red', linewidth=2, label=f'mean={deltas.mean():+.4f}')
        ax.set_title(f"{ORGAN_NAMES[oid]}\n(n={len(odf)}, {(deltas>0).sum()} improved)",
                    fontweight='bold', color=ORGAN_COLORS[oid])
        ax.set_xlabel('Dice Delta')
        ax.set_ylabel('Count')
        ax.legend(fontsize=8)

    axes[7].set_visible(False)
    fig.suptitle('GNN Dice Change Distribution per Organ', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '14_gnn_delta_histogram_per_organ.png'))

    # ═══════════ FIGURE 3: Per-organ before/after bar chart ═══════════
    fig, ax = plt.subplots(figsize=(14, 7))
    organs = list(range(1, 8))
    x = np.arange(len(organs))
    width = 0.35

    before_means = [df[df['organ_id']==o]['dice_before'].mean() for o in organs]
    after_means = [df[df['organ_id']==o]['dice_after'].mean() for o in organs]
    before_stds = [df[df['organ_id']==o]['dice_before'].std() for o in organs]
    after_stds = [df[df['organ_id']==o]['dice_after'].std() for o in organs]

    bars1 = ax.bar(x - width/2, before_means, width, yerr=before_stds,
                   label='Before GNN', color=[ORGAN_COLORS[o] for o in organs],
                   alpha=0.5, edgecolor='black', capsize=4)
    bars2 = ax.bar(x + width/2, after_means, width, yerr=after_stds,
                   label='After GNN', color=[ORGAN_COLORS[o] for o in organs],
                   alpha=1.0, edgecolor='black', capsize=4)

    # Annotate deltas
    for i, o in enumerate(organs):
        delta = after_means[i] - before_means[i]
        y_pos = max(before_means[i], after_means[i]) + max(before_stds[i], after_stds[i]) + 0.02
        color = '#27ae60' if delta > 0 else '#e74c3c'
        ax.text(i, min(y_pos, 1.05), f'{delta:+.3f}', ha='center', fontsize=10,
                fontweight='bold', color=color)

    ax.set_xticks(x)
    ax.set_xticklabels([ORGAN_NAMES[o] for o in organs], rotation=45, ha='right')
    ax.set_ylabel('Dice Score', fontsize=12)
    ax.set_title('Per-Organ Dice: Before vs After GNN Refinement', fontsize=14)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.15)

    save_fig(fig, str(FIG / '14_gnn_per_organ_before_after.png'))

    # ═══════════ FIGURE 4: Where does GNN help most? ═══════════
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Panel 1: Delta vs dice_before
    ax1.scatter(df['dice_before'], df['dice_delta'],
               c=[ORGAN_COLORS[o] for o in df['organ_id']], alpha=0.4, s=20)
    ax1.axhline(0, color='black', linewidth=1.5, linestyle='--')
    ax1.set_xlabel('Dice Before GNN', fontsize=12)
    ax1.set_ylabel('Dice Delta (After - Before)', fontsize=12)
    ax1.set_title('Where Does GNN Help Most?')

    # Bin analysis
    bins = [0, 0.3, 0.5, 0.7, 0.9, 1.01]
    bin_labels = ['0-0.3', '0.3-0.5', '0.5-0.7', '0.7-0.9', '0.9-1.0']
    bin_means = []
    bin_counts = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (df['dice_before'] >= lo) & (df['dice_before'] < hi)
        if mask.sum() > 0:
            bin_means.append(df.loc[mask, 'dice_delta'].mean())
            bin_counts.append(mask.sum())
        else:
            bin_means.append(0)
            bin_counts.append(0)

    ax1.text(0.05, 0.05,
             '\n'.join([f'{bl}: delta={bm:+.4f} (n={bc})'
                        for bl, bm, bc in zip(bin_labels, bin_means, bin_counts)]),
             transform=ax1.transAxes, fontsize=9, va='bottom',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9), family='monospace')

    # Panel 2: Delta vs organ area
    ax2.scatter(df['gt_area'], df['dice_delta'],
               c=[ORGAN_COLORS[o] for o in df['organ_id']], alpha=0.4, s=20)
    ax2.axhline(0, color='black', linewidth=1.5, linestyle='--')
    ax2.set_xlabel('Ground Truth Area (pixels)', fontsize=12)
    ax2.set_ylabel('Dice Delta (After - Before)', fontsize=12)
    ax2.set_title('GNN Impact vs Organ Size')
    ax2.set_xscale('log')

    fig.suptitle('GNN Correction Analysis: When and Where Does It Help?', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '14_gnn_help_analysis.png'))

    # ═══════════ FIGURE 5: Correction vector analysis ═══════════
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(df['correction_organ_class'], df['dice_delta'],
              c=[ORGAN_COLORS[o] for o in df['organ_id']], alpha=0.4, s=20)
    ax.axhline(0, color='black', linewidth=1.5, linestyle='--')
    ax.axvline(0, color='gray', linewidth=1, linestyle=':')
    ax.set_xlabel('GNN Correction for Target Class', fontsize=12)
    ax.set_ylabel('Dice Delta', fontsize=12)
    ax.set_title('GNN Correction Strength vs Dice Change\n(positive correction = boosting target class)')

    from scipy.stats import pearsonr
    r, p = pearsonr(df['correction_organ_class'], df['dice_delta'])
    ax.text(0.05, 0.95, f'r = {r:.3f}, p = {p:.2e}', transform=ax.transAxes,
            fontsize=12, va='top', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    # Add legend manually
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=ORGAN_COLORS[o],
                       markersize=8, label=ORGAN_NAMES[o]) for o in range(1, 8)]
    ax.legend(handles=handles, fontsize=8, loc='lower right')

    save_fig(fig, str(FIG / '14_gnn_correction_strength.png'))

    logger.info(f"\nAll GNN evaluation figures saved to {FIG}")
    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()


if __name__ == '__main__':
    main()
