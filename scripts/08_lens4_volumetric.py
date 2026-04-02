#!/usr/bin/env python3
"""Script 08: Lens 4 - Volumetric consistency analysis with GNN."""
import sys
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.utils.reproducibility import set_seed
from src.utils.visualization import setup_style, save_fig, ORGAN_NAMES, ORGAN_COLORS
from src.models.organ_graph import build_organ_graph, OrganGAT
from src.evaluation.metrics import dice_coefficient
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'08_lens4_{modality}', config)

    set_seed(42)
    gnn_cfg = config.get('gnn', {})

    Path('outputs/analysis').mkdir(parents=True, exist_ok=True)
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)

    # Load GNN model
    ckpt_dir = Path(f'checkpoints/{modality}_organ_gat')
    gnn_ckpt_path = ckpt_dir / 'best_gnn.pt'

    if not gnn_ckpt_path.exists():
        logger.error("GNN checkpoint not found. Run script 07 first.")
        sys.exit(1)

    gnn_ckpt = torch.load(gnn_ckpt_path, weights_only=False)
    node_dim = gnn_ckpt['node_feature_dim']

    model = OrganGAT(config, node_feature_dim=node_dim)
    model.load_state_dict(gnn_ckpt['model_state_dict'])
    model.eval()

    # Load cooccurrence
    stats_path = f'outputs/analysis/01_training_statistics_{modality}.pt'
    training_stats = torch.load(stats_path, weights_only=False) if Path(stats_path).exists() else {}
    cooccurrence = training_stats.get('cooccurrence', np.eye(7))

    # Load flip decision
    flip = False
    flip_path = Path('outputs/analysis/00_flip_decision.json')
    if flip_path.exists():
        with open(flip_path) as f:
            fd = json.load(f)
        if fd.get('flip_ct') and 'ct' in modality:
            flip = True

    # Load test manifest
    test_manifest_path = f'outputs/analysis/01_manifests/{modality}_test.json'
    with open(test_manifest_path) as f:
        test_manifest = json.load(f)

    test_subjects = defaultdict(list)
    for e in test_manifest:
        test_subjects[e['subject_id']].append(e)

    pred_base = Path(f'outputs/predictions/{modality}/test')

    # Analyze each test patient
    all_before_after = []
    all_attention_matrices = []
    graph_topology_stats = []

    logger.info(f"Analyzing {len(test_subjects)} test patients")

    for subject_id in sorted(test_subjects.keys()):
        pred_dir = pred_base / subject_id
        if not pred_dir.exists():
            continue

        predictions = []
        bottleneck_maps = []
        images = []
        labels = []

        entry_lookup = {e['slice_num']: e for e in test_subjects[subject_id]}
        seg_files = sorted(pred_dir.glob('slice_*_segmentation.npy'))

        for seg_file in seg_files:
            slice_num = int(seg_file.stem.split('_')[1])
            seg = np.load(seg_file)

            probs_f = pred_dir / f'slice_{slice_num:03d}_probs.npy'
            ep_f = pred_dir / f'slice_{slice_num:03d}_epistemic.npy'
            al_f = pred_dir / f'slice_{slice_num:03d}_aleatoric.npy'
            bn_f = pred_dir / f'slice_{slice_num:03d}_bottleneck.npy'

            predictions.append({
                'segmentation': seg,
                'probs': np.load(probs_f).astype(np.float32) if probs_f.exists() else np.zeros((8, 256, 256), dtype=np.float32),
                'epistemic': np.load(ep_f).astype(np.float32) if ep_f.exists() else np.zeros((1, 256, 256), dtype=np.float32),
                'aleatoric': np.load(al_f).astype(np.float32) if al_f.exists() else np.zeros((1, 256, 256), dtype=np.float32),
            })
            bottleneck_maps.append(np.load(bn_f).astype(np.float32) if bn_f.exists() else None)

            if slice_num in entry_lookup:
                data = np.load(entry_lookup[slice_num]['path'])
                lbl = data['label']
                img = data['image'].astype(np.float32)
                if flip:
                    lbl = np.flip(lbl, axis=1).copy()
                    img = np.flip(img, axis=1).copy()
                labels.append(lbl)
                images.append(img)
            else:
                labels.append(np.zeros((256, 256), dtype=np.int64))
                images.append(np.zeros((256, 256), dtype=np.float32))

        # Build graph
        nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
            predictions, bottleneck_maps, images, gnn_cfg, cooccurrence)

        if nodes.size(0) == 0:
            continue

        # Run GNN
        with torch.no_grad():
            corrections, attn_dict = model(
                nodes, intra_ei, intra_ef, inter_ei, inter_ef)

        # Graph topology stats
        n_nodes = nodes.size(0)
        n_intra = intra_ei.size(1) // 2  # undirected
        n_inter = inter_ei.size(1) // 2
        graph_topology_stats.append({
            'subject_id': subject_id,
            'num_nodes': n_nodes,
            'num_intra_edges': n_intra,
            'num_inter_edges': n_inter,
            'total_edges': n_intra + n_inter,
            'density': (n_intra + n_inter) / max(n_nodes * (n_nodes - 1) / 2, 1),
        })

        # Build attention matrix (7x7 organ-to-organ)
        attn_matrix = np.zeros((7, 7))
        attn_count = np.zeros((7, 7))

        if intra_ei.size(1) > 0 and 'intra_layer2' in attn_dict:
            intra_attn = attn_dict['intra_layer2'].mean(dim=1).numpy()  # (E,)
            for e_idx in range(0, intra_ei.size(1), 2):  # step by 2 for undirected
                src = intra_ei[0, e_idx].item()
                dst = intra_ei[1, e_idx].item()
                if src < len(metadata) and dst < len(metadata):
                    org_a = metadata[src][1] - 1  # 0-indexed
                    org_b = metadata[dst][1] - 1
                    if 0 <= org_a < 7 and 0 <= org_b < 7:
                        attn_val = intra_attn[e_idx] if e_idx < len(intra_attn) else 0
                        attn_matrix[org_a, org_b] += attn_val
                        attn_matrix[org_b, org_a] += attn_val
                        attn_count[org_a, org_b] += 1
                        attn_count[org_b, org_a] += 1

        # Normalize
        mask = attn_count > 0
        attn_matrix[mask] /= attn_count[mask]
        all_attention_matrices.append(attn_matrix)

        # Before/after analysis per organ per slice
        graph_stride = gnn_cfg.get('graph_stride', 3)
        for node_idx, (slice_idx, organ_id) in enumerate(metadata):
            if slice_idx >= len(labels):
                continue
            gt_mask = labels[slice_idx] == organ_id
            if gt_mask.sum() == 0:
                continue

            pred_mask = predictions[slice_idx]['segmentation'] == organ_id
            dice_before = float((2 * (pred_mask & gt_mask).sum()) / (pred_mask.sum() + gt_mask.sum() + 1e-8))

            # GNN correction (simplified - just record the correction magnitude)
            correction_mag = float(corrections[node_idx].abs().mean().item())

            all_before_after.append({
                'subject_id': subject_id,
                'slice_idx': slice_idx,
                'organ_id': organ_id,
                'organ_name': ORGAN_NAMES.get(organ_id, str(organ_id)),
                'dice_before': dice_before,
                'correction_magnitude': correction_mag,
            })

        logger.info(f"  {subject_id}: {n_nodes} nodes, {n_intra} intra + {n_inter} inter edges")

    # Save results
    df_ba = pd.DataFrame(all_before_after)
    df_ba.to_csv('outputs/analysis/08_before_after_dice.csv', index=False)

    # Average attention matrix
    if all_attention_matrices:
        avg_attn = np.mean(all_attention_matrices, axis=0)
        df_attn = pd.DataFrame(avg_attn,
                               index=[ORGAN_NAMES[i+1] for i in range(7)],
                               columns=[ORGAN_NAMES[i+1] for i in range(7)])
        df_attn.to_csv('outputs/analysis/08_organ_attention_matrix.csv')

    df_topo = pd.DataFrame(graph_topology_stats)
    df_topo.to_csv('outputs/analysis/08_graph_topology_stats.csv', index=False)

    # Plots
    setup_style()

    # Organ attention heatmap
    if all_attention_matrices:
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(avg_attn, cmap='YlOrRd')
        ax.set_xticks(range(7))
        ax.set_yticks(range(7))
        names = [ORGAN_NAMES[i+1] for i in range(7)]
        ax.set_xticklabels(names, rotation=45, ha='right')
        ax.set_yticklabels(names)
        ax.set_title('Learned Organ-to-Organ Attention')
        plt.colorbar(im, ax=ax)
        save_fig(fig, 'outputs/figures/08_organ_attention_heatmap.png')

    # Attention vs co-occurrence scatter
    if all_attention_matrices:
        fig, ax = plt.subplots(figsize=(8, 6))
        attn_vals = avg_attn[np.triu_indices(7, k=1)]
        cooc_vals = cooccurrence[np.triu_indices(7, k=1)] if isinstance(cooccurrence, np.ndarray) else np.zeros_like(attn_vals)
        ax.scatter(cooc_vals, attn_vals, s=40, alpha=0.7)
        ax.set_xlabel('Training Co-occurrence')
        ax.set_ylabel('Learned Attention Weight')
        ax.set_title('Learned Attention vs Anatomical Co-occurrence')
        # Add correlation
        if len(attn_vals) > 2:
            from scipy.stats import pearsonr
            r, p = pearsonr(cooc_vals, attn_vals)
            ax.text(0.05, 0.95, f'r={r:.3f}, p={p:.3f}', transform=ax.transAxes, va='top')
        save_fig(fig, 'outputs/figures/08_attention_vs_cooccurrence.png')

    # Dice improvement histogram
    if len(df_ba) > 0:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(df_ba['correction_magnitude'], bins=30, edgecolor='black', alpha=0.7)
        ax.set_xlabel('GNN Correction Magnitude')
        ax.set_ylabel('Count')
        ax.set_title('Distribution of GNN Correction Magnitudes')
        save_fig(fig, 'outputs/figures/08_dice_improvement_histogram.png')

    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()
    logger.info("Lens 4 analysis complete")


if __name__ == '__main__':
    main()
