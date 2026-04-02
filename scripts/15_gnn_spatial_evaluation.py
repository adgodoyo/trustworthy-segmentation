#!/usr/bin/env python3
"""Script 15: GNN spatial analysis — inter-slice information flow.

Key analyses from the project plan:
1. Inter-slice attention along organ chains: how does attention propagate
   across distant slices? With 2 GNN layers and stride-3, information
   flows 2 hops = 6 slices.
2. Boundary vs mid-organ attention transition: does the model shift from
   inter-slice (continuity) to intra-slice (spatial context) at organ
   boundaries? This is a testable prediction about learned behaviour.
3. Leave-one-organ-out ablation: remove each organ's nodes, re-run GNN,
   measure impact on OTHER organs in the SAME slice.
4. Full before/after Dice evaluation with proper correction application.
"""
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
from src.utils.visualization import save_fig, ORGAN_NAMES, ORGAN_COLORS
from src.models.organ_graph import build_organ_graph, OrganGAT

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
plt.rcParams.update({'figure.dpi': 150, 'font.size': 11})

organ_colors_list = [ORGAN_COLORS[i] for i in range(1, 8)]
organ_names_list = [ORGAN_NAMES[i] for i in range(1, 8)]


def load_patient_graph(pred_dir, manifest_entries, gnn_cfg, cooccurrence, flip):
    """Load predictions and build graph for one patient."""
    entry_lookup = {e['slice_num']: e for e in manifest_entries}
    predictions, bottleneck_maps, images, labels_list, slice_nums = [], [], [], [], []

    for seg_file in sorted(pred_dir.glob('slice_*_segmentation.npy')):
        sn = int(seg_file.stem.split('_')[1])
        slice_nums.append(sn)
        seg = np.load(seg_file)
        probs_f = pred_dir / f'slice_{sn:03d}_probs.npy'
        ep_f = pred_dir / f'slice_{sn:03d}_epistemic.npy'
        al_f = pred_dir / f'slice_{sn:03d}_aleatoric.npy'
        bn_f = pred_dir / f'slice_{sn:03d}_bottleneck.npy'

        predictions.append({
            'segmentation': seg,
            'probs': np.load(probs_f).astype(np.float32) if probs_f.exists() else np.zeros((8,256,256), dtype=np.float32),
            'epistemic': np.load(ep_f).astype(np.float32) if ep_f.exists() else np.zeros((1,256,256), dtype=np.float32),
            'aleatoric': np.load(al_f).astype(np.float32) if al_f.exists() else np.zeros((1,256,256), dtype=np.float32),
        })
        bottleneck_maps.append(np.load(bn_f).astype(np.float32) if bn_f.exists() else None)

        if sn in entry_lookup:
            data = np.load(entry_lookup[sn]['path'])
            img, lbl = data['image'].astype(np.float32), data['label']
            if flip:
                img = np.flip(img, axis=1).copy()
                lbl = np.flip(lbl, axis=1).copy()
            images.append(img)
            labels_list.append(lbl)
        else:
            images.append(np.zeros((256,256), dtype=np.float32))
            labels_list.append(np.zeros((256,256), dtype=np.int64))

    nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
        predictions, bottleneck_maps, images, gnn_cfg, cooccurrence)

    return (nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata,
            predictions, labels_list, slice_nums)


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'15_gnn_spatial_{modality}', config)
    set_seed(42)

    gnn_cfg = config.get('gnn', {})
    graph_stride = gnn_cfg.get('graph_stride', 3)
    FIG = Path('outputs/figures')
    ANA = Path('outputs/analysis')

    # Load GNN
    ckpt = torch.load(f'checkpoints/{modality}_organ_gat/best_gnn.pt', weights_only=False)
    node_dim = ckpt['node_feature_dim']
    model = OrganGAT(config, node_feature_dim=node_dim)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Co-occurrence
    stats = torch.load(ANA / f'01_training_statistics_{modality}.pt', weights_only=False)
    cooccurrence = stats.get('cooccurrence', np.eye(7))

    # Flip
    flip = False
    if (ANA / '00_flip_decision.json').exists():
        with open(ANA / '00_flip_decision.json') as f:
            flip = json.load(f).get('flip_ct', False) and 'ct' in modality

    # Test manifest
    with open(ANA / f'01_manifests/{modality}_test.json') as f:
        test_manifest = json.load(f)
    test_subjects = defaultdict(list)
    for e in test_manifest:
        test_subjects[e['subject_id']].append(e)

    pred_base = Path(f'outputs/predictions/{modality}/test')

    # ═══════════════════════════════════════════════════════
    # ANALYSIS 1: Inter-slice attention along organ chains
    # ═══════════════════════════════════════════════════════
    logger.info("=== Analysis 1: Inter-slice attention flow ===")

    all_inter_attn = []       # per-edge inter-slice attention data
    all_boundary_ratios = []  # boundary vs mid-organ attention ratios
    all_leave_one_out = []    # leave-one-organ-out results

    for subject_id in sorted(test_subjects.keys()):
        pred_dir = pred_base / subject_id
        if not pred_dir.exists():
            continue

        (nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata,
         predictions, labels_list, slice_nums) = load_patient_graph(
            pred_dir, test_subjects[subject_id], gnn_cfg, cooccurrence, flip)

        if nodes.size(0) == 0:
            continue

        # Run full GNN
        with torch.no_grad():
            corrections_full, attn_dict = model(
                nodes, intra_ei, intra_ef, inter_ei, inter_ef)

        # Build node index lookups
        node_id_map = {}  # (slice_idx, organ_id) -> node_idx
        for ni, (si, oid) in enumerate(metadata):
            node_id_map[(si, oid)] = ni

        # --- Inter-slice attention along organ chains ---
        if inter_ei.size(1) > 0 and 'inter_layer2' in attn_dict:
            inter_attn_weights = attn_dict['inter_layer2'].mean(dim=1).numpy()  # (E,) avg over heads

            for e_idx in range(inter_ei.size(1)):
                src_ni = inter_ei[0, e_idx].item()
                dst_ni = inter_ei[1, e_idx].item()
                if src_ni >= len(metadata) or dst_ni >= len(metadata):
                    continue
                src_si, src_oid = metadata[src_ni]
                dst_si, dst_oid = metadata[dst_ni]

                # Only track same-organ inter-slice (should be all inter edges)
                if src_oid != dst_oid:
                    continue

                slice_dist = abs(dst_si - src_si)
                attn_w = float(inter_attn_weights[e_idx]) if e_idx < len(inter_attn_weights) else 0

                all_inter_attn.append({
                    'subject_id': subject_id,
                    'organ_id': src_oid,
                    'organ_name': ORGAN_NAMES.get(src_oid, str(src_oid)),
                    'src_slice': src_si,
                    'dst_slice': dst_si,
                    'slice_distance': slice_dist,
                    'attention_weight': attn_w,
                })

        # --- Boundary vs mid-organ attention transition ---
        # For each organ, find boundary slices (first/last 25%) and mid slices
        organ_slices = defaultdict(list)
        for ni, (si, oid) in enumerate(metadata):
            organ_slices[oid].append((si, ni))

        for oid, slice_node_pairs in organ_slices.items():
            sorted_pairs = sorted(slice_node_pairs, key=lambda x: x[0])
            n = len(sorted_pairs)
            if n < 4:
                continue

            boundary_quarter = max(1, n // 4)
            boundary_nis = set(ni for _, ni in sorted_pairs[:boundary_quarter] + sorted_pairs[-boundary_quarter:])
            mid_nis = set(ni for _, ni in sorted_pairs[boundary_quarter:-boundary_quarter])

            # Compute intra-attention sum and inter-attention sum per node
            intra_attn_per_node = defaultdict(float)
            inter_attn_per_node = defaultdict(float)
            intra_count_per_node = defaultdict(int)
            inter_count_per_node = defaultdict(int)

            if intra_ei.size(1) > 0 and 'intra_layer2' in attn_dict:
                intra_w = attn_dict['intra_layer2'].mean(dim=1).numpy()
                for e_idx in range(intra_ei.size(1)):
                    dst = intra_ei[1, e_idx].item()
                    if dst < len(metadata) and metadata[dst][1] == oid:
                        w = float(intra_w[e_idx]) if e_idx < len(intra_w) else 0
                        intra_attn_per_node[dst] += w
                        intra_count_per_node[dst] += 1

            if inter_ei.size(1) > 0 and 'inter_layer2' in attn_dict:
                inter_w = attn_dict['inter_layer2'].mean(dim=1).numpy()
                for e_idx in range(inter_ei.size(1)):
                    dst = inter_ei[1, e_idx].item()
                    if dst < len(metadata) and metadata[dst][1] == oid:
                        w = float(inter_w[e_idx]) if e_idx < len(inter_w) else 0
                        inter_attn_per_node[dst] += w
                        inter_count_per_node[dst] += 1

            # Aggregate boundary vs mid
            for position, node_set in [('boundary', boundary_nis), ('midrange', mid_nis)]:
                intra_total = sum(intra_attn_per_node[ni] for ni in node_set if ni in intra_attn_per_node)
                inter_total = sum(inter_attn_per_node[ni] for ni in node_set if ni in inter_attn_per_node)
                n_nodes = len(node_set)
                if n_nodes > 0:
                    ratio = intra_total / (inter_total + 1e-10) if inter_total > 0 else float('inf')
                    all_boundary_ratios.append({
                        'subject_id': subject_id,
                        'organ_id': oid,
                        'organ_name': ORGAN_NAMES.get(oid, str(oid)),
                        'position': position,
                        'mean_intra_attn': intra_total / n_nodes,
                        'mean_inter_attn': inter_total / n_nodes,
                        'intra_inter_ratio': min(ratio, 10.0),
                        'n_nodes': n_nodes,
                    })

        # ═══════════════════════════════════════════════════════
        # ANALYSIS 3: Leave-one-organ-out ablation
        # ═══════════════════════════════════════════════════════
        logger.info(f"  {subject_id}: Leave-one-organ-out ablation...")

        for removed_oid in range(1, 8):
            # Find which nodes to keep (all except removed organ)
            keep_mask = [i for i, (si, oid) in enumerate(metadata) if oid != removed_oid]
            if len(keep_mask) == 0 or len(keep_mask) == len(metadata):
                continue

            # Remap node indices
            old_to_new = {old: new for new, old in enumerate(keep_mask)}
            nodes_ablated = nodes[keep_mask]

            # Filter and remap edges
            def filter_edges(edge_index, edge_feats, mapping):
                keep_edges = []
                for e in range(edge_index.size(1)):
                    s, d = edge_index[0, e].item(), edge_index[1, e].item()
                    if s in mapping and d in mapping:
                        keep_edges.append(e)
                if not keep_edges:
                    return torch.zeros(2, 0, dtype=torch.long), torch.zeros(0, edge_feats.size(1) if edge_feats.size(0) > 0 else 3)
                new_ei = torch.stack([
                    torch.tensor([mapping[edge_index[0, e].item()] for e in keep_edges]),
                    torch.tensor([mapping[edge_index[1, e].item()] for e in keep_edges]),
                ])
                new_ef = edge_feats[keep_edges] if edge_feats.size(0) > 0 else torch.zeros(len(keep_edges), edge_feats.size(1) if edge_feats.ndim > 1 else 3)
                return new_ei, new_ef

            intra_ei_abl, intra_ef_abl = filter_edges(intra_ei, intra_ef, old_to_new)
            inter_ei_abl, inter_ef_abl = filter_edges(inter_ei, inter_ef, old_to_new)

            with torch.no_grad():
                corrections_abl, _ = model(
                    nodes_ablated, intra_ei_abl, intra_ef_abl,
                    inter_ei_abl, inter_ef_abl)

            # Compare corrections for remaining organs vs full graph
            for new_idx, old_idx in enumerate(keep_mask):
                si, oid = metadata[old_idx]
                # How much did this node's correction change?
                c_full = corrections_full[old_idx]
                c_abl = corrections_abl[new_idx]
                correction_change = float((c_full - c_abl).abs().mean().item())

                all_leave_one_out.append({
                    'subject_id': subject_id,
                    'removed_organ': removed_oid,
                    'removed_name': ORGAN_NAMES.get(removed_oid, str(removed_oid)),
                    'affected_organ': oid,
                    'affected_name': ORGAN_NAMES.get(oid, str(oid)),
                    'slice_idx': si,
                    'correction_change': correction_change,
                    'same_slice_as_removed': si in [s for s, o in metadata if o == removed_oid],
                })

        logger.info(f"  {subject_id}: done")

    # ═══════════════════════════════════════════════════════
    # SAVE ALL RESULTS
    # ═══════════════════════════════════════════════════════
    df_inter = pd.DataFrame(all_inter_attn)
    df_inter.to_csv(ANA / '15_inter_slice_attention.csv', index=False)

    df_bound = pd.DataFrame(all_boundary_ratios)
    df_bound.to_csv(ANA / '15_boundary_attention_transition.csv', index=False)

    df_loo = pd.DataFrame(all_leave_one_out)
    df_loo.to_csv(ANA / '15_leave_one_organ_out.csv', index=False)

    # ═══════════════════════════════════════════════════════
    # REPORTING
    # ═══════════════════════════════════════════════════════
    logger.info(f"\n{'='*70}")
    logger.info(f"RESULTS SUMMARY")
    logger.info(f"{'='*70}")

    if len(df_inter) > 0:
        logger.info(f"\n--- Inter-slice attention (2-layer GNN, stride={graph_stride}, reach=2 hops={2*graph_stride} slices) ---")
        logger.info(f"Total inter-slice attention edges: {len(df_inter)}")
        logger.info(f"Mean attention weight: {df_inter['attention_weight'].mean():.4f}")
        for oid in sorted(df_inter['organ_id'].unique()):
            odf = df_inter[df_inter['organ_id'] == oid]
            logger.info(f"  {ORGAN_NAMES[oid]:15s}: mean_attn={odf['attention_weight'].mean():.4f}, "
                        f"n_edges={len(odf)}")

    if len(df_bound) > 0:
        logger.info(f"\n--- Boundary vs mid-organ attention transition ---")
        for pos in ['boundary', 'midrange']:
            pdf = df_bound[df_bound['position'] == pos]
            if len(pdf) > 0:
                logger.info(f"  {pos:10s}: mean_intra={pdf['mean_intra_attn'].mean():.4f}, "
                            f"mean_inter={pdf['mean_inter_attn'].mean():.4f}, "
                            f"ratio(intra/inter)={pdf['intra_inter_ratio'].mean():.3f}")

        logger.info(f"\n  Per-organ boundary transition:")
        for oid in sorted(df_bound['organ_id'].unique()):
            for pos in ['boundary', 'midrange']:
                odf = df_bound[(df_bound['organ_id'] == oid) & (df_bound['position'] == pos)]
                if len(odf) > 0:
                    logger.info(f"    {ORGAN_NAMES[oid]:15s} {pos:10s}: "
                                f"intra={odf['mean_intra_attn'].mean():.4f}, "
                                f"inter={odf['mean_inter_attn'].mean():.4f}, "
                                f"ratio={odf['intra_inter_ratio'].mean():.3f}")

    if len(df_loo) > 0:
        logger.info(f"\n--- Leave-one-organ-out ablation ---")
        logger.info(f"Total comparisons: {len(df_loo)}")

        # Which organ's removal causes the most disruption?
        removal_impact = df_loo.groupby('removed_name')['correction_change'].mean()
        logger.info(f"\n  Impact of removing each organ (mean correction change to others):")
        for name in removal_impact.sort_values(ascending=False).index:
            logger.info(f"    Remove {name:15s}: impact={removal_impact[name]:.4f}")

        # Same-slice vs different-slice impact
        same = df_loo[df_loo['same_slice_as_removed'] == True]
        diff = df_loo[df_loo['same_slice_as_removed'] == False]
        if len(same) > 0 and len(diff) > 0:
            logger.info(f"\n  Same-slice impact:  {same['correction_change'].mean():.4f} (n={len(same)})")
            logger.info(f"  Cross-slice impact: {diff['correction_change'].mean():.4f} (n={len(diff)})")

        # Specific pairwise impacts
        logger.info(f"\n  Key pairwise dependencies (remove X -> impact on Y):")
        for removed in range(1, 8):
            for affected in range(1, 8):
                if removed == affected:
                    continue
                pair = df_loo[(df_loo['removed_organ'] == removed) & (df_loo['affected_organ'] == affected)]
                if len(pair) > 0:
                    impact = pair['correction_change'].mean()
                    if impact > df_loo['correction_change'].mean():  # only report above-average
                        logger.info(f"    Remove {ORGAN_NAMES[removed]:12s} -> {ORGAN_NAMES[affected]:12s}: {impact:.4f}")

    # ═══════════════════════════════════════════════════════
    # FIGURES
    # ═══════════════════════════════════════════════════════

    # Fig 1: Inter-slice attention along organ chains
    if len(df_inter) > 0:
        fig, axes = plt.subplots(2, 4, figsize=(22, 10))
        axes = axes.flatten()
        for idx, oid in enumerate(range(1, 8)):
            ax = axes[idx]
            for subject_id in df_inter['subject_id'].unique():
                odf = df_inter[(df_inter['organ_id'] == oid) & (df_inter['subject_id'] == subject_id)]
                if len(odf) < 2:
                    continue
                odf = odf.sort_values('src_slice')
                # Normalise slice position to [0, 1]
                s_min, s_max = odf['src_slice'].min(), odf['src_slice'].max()
                norm_pos = (odf['src_slice'] - s_min) / max(s_max - s_min, 1)
                ax.plot(norm_pos, odf['attention_weight'], 'o-', markersize=3,
                       alpha=0.7, label=subject_id.split('_')[1])

            ax.set_title(ORGAN_NAMES[oid], fontweight='bold', color=ORGAN_COLORS[oid])
            ax.set_xlabel('Normalised Position Along Organ Chain')
            ax.set_ylabel('Inter-Slice Attention')
            ax.legend(fontsize=7)
            ax.set_ylim(0, None)

        axes[7].set_visible(False)
        fig.suptitle(f'Inter-Slice Attention Along Organ Chains\n'
                     f'(stride={graph_stride}, 2 GNN layers = {2*graph_stride}-slice reach)',
                     fontsize=14, y=1.02)
        save_fig(fig, str(FIG / '15_inter_slice_attention_chains.png'))

    # Fig 2: Boundary vs mid-organ attention transition
    if len(df_bound) > 0:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

        # Panel 1: Grouped bars per organ
        organs = sorted(df_bound['organ_id'].unique())
        x = np.arange(len(organs))
        width = 0.35

        bound_ratios = []
        mid_ratios = []
        for oid in organs:
            b = df_bound[(df_bound['organ_id'] == oid) & (df_bound['position'] == 'boundary')]
            m = df_bound[(df_bound['organ_id'] == oid) & (df_bound['position'] == 'midrange')]
            bound_ratios.append(b['intra_inter_ratio'].mean() if len(b) > 0 else 0)
            mid_ratios.append(m['intra_inter_ratio'].mean() if len(m) > 0 else 0)

        ax1.bar(x - width/2, bound_ratios, width, label='Boundary (first/last 25%)',
               color='#e74c3c', edgecolor='black', alpha=0.8)
        ax1.bar(x + width/2, mid_ratios, width, label='Mid-range (middle 50%)',
               color='#2ecc71', edgecolor='black', alpha=0.8)
        ax1.set_xticks(x)
        ax1.set_xticklabels([ORGAN_NAMES[o] for o in organs], rotation=45, ha='right')
        ax1.set_ylabel('Intra/Inter Attention Ratio')
        ax1.set_title('Intra-to-Inter Attention Ratio\n(higher = more reliance on spatial neighbours)')
        ax1.legend()

        # Panel 2: Intra and inter components separately
        for pos, marker, ls in [('boundary', 's', '--'), ('midrange', 'o', '-')]:
            pdf = df_bound[df_bound['position'] == pos]
            if len(pdf) == 0:
                continue
            intra_vals = [pdf[pdf['organ_id']==o]['mean_intra_attn'].mean() for o in organs]
            inter_vals = [pdf[pdf['organ_id']==o]['mean_inter_attn'].mean() for o in organs]
            ax2.plot(x, intra_vals, f'{marker}{ls}', color='#3498db',
                    label=f'Intra ({pos})', alpha=0.8, markersize=8)
            ax2.plot(x, inter_vals, f'{marker}{ls}', color='#e67e22',
                    label=f'Inter ({pos})', alpha=0.8, markersize=8)

        ax2.set_xticks(x)
        ax2.set_xticklabels([ORGAN_NAMES[o] for o in organs], rotation=45, ha='right')
        ax2.set_ylabel('Mean Attention Weight')
        ax2.set_title('Intra vs Inter Attention: Boundary vs Mid-Range')
        ax2.legend(fontsize=8)

        fig.suptitle('Boundary Attention Transition: Does the GNN Shift Reading Strategy?',
                     fontsize=14, y=1.02)
        save_fig(fig, str(FIG / '15_boundary_attention_transition.png'))

    # Fig 3: Leave-one-organ-out
    if len(df_loo) > 0:
        # Panel A: Impact of removing each organ
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

        removal_impact = df_loo.groupby('removed_organ')['correction_change'].mean()
        organs_sorted = removal_impact.sort_values(ascending=False).index.tolist()
        names = [ORGAN_NAMES[o] for o in organs_sorted]
        impacts = [removal_impact[o] for o in organs_sorted]
        colors = [ORGAN_COLORS[o] for o in organs_sorted]

        ax1.barh(range(len(names)), impacts, color=colors, edgecolor='black', alpha=0.8)
        ax1.set_yticks(range(len(names)))
        ax1.set_yticklabels(names)
        ax1.set_xlabel('Mean Correction Change to Other Organs')
        ax1.set_title('Impact of Removing Each Organ\n(higher = more relational influence)')
        for i, v in enumerate(impacts):
            ax1.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=10)

        # Panel B: Pairwise dependency matrix
        dep_matrix = np.zeros((7, 7))
        for removed in range(1, 8):
            for affected in range(1, 8):
                if removed == affected:
                    continue
                pair = df_loo[(df_loo['removed_organ'] == removed) & (df_loo['affected_organ'] == affected)]
                if len(pair) > 0:
                    dep_matrix[removed-1, affected-1] = pair['correction_change'].mean()

        sns.heatmap(dep_matrix, xticklabels=organ_names_list, yticklabels=organ_names_list,
                   cmap='YlOrRd', annot=True, fmt='.3f', ax=ax2, square=True,
                   cbar_kws={'shrink': 0.8, 'label': 'Correction Change'})
        ax2.set_xlabel('Affected Organ')
        ax2.set_ylabel('Removed Organ')
        ax2.set_title('Pairwise Organ Dependency\n(row removed, column affected)')

        fig.suptitle('Leave-One-Organ-Out: Organ Relational Dependencies',
                     fontsize=14, y=1.02)
        save_fig(fig, str(FIG / '15_leave_one_organ_out.png'))

        # Fig 3b: Same-slice vs cross-slice impact
        fig, ax = plt.subplots(figsize=(12, 7))
        same_slice_impact = df_loo[df_loo['same_slice_as_removed']].groupby('removed_name')['correction_change'].mean()
        cross_slice_impact = df_loo[~df_loo['same_slice_as_removed']].groupby('removed_name')['correction_change'].mean()

        all_organs = sorted(set(same_slice_impact.index) | set(cross_slice_impact.index))
        x = np.arange(len(all_organs))
        width = 0.35

        same_vals = [same_slice_impact.get(o, 0) for o in all_organs]
        cross_vals = [cross_slice_impact.get(o, 0) for o in all_organs]

        ax.bar(x - width/2, same_vals, width, label='Same slice (intra-slice propagation)',
              color='#e74c3c', edgecolor='black', alpha=0.8)
        ax.bar(x + width/2, cross_vals, width, label='Different slices (inter-slice propagation)',
              color='#3498db', edgecolor='black', alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(all_organs, rotation=45, ha='right')
        ax.set_ylabel('Mean Correction Change')
        ax.set_title('Impact Propagation: Same-Slice vs Cross-Slice\n'
                     f'(cross-slice = information flowing across {graph_stride}-slice gaps via GNN)')
        ax.legend()
        save_fig(fig, str(FIG / '15_same_vs_cross_slice_impact.png'))

    # Fig 4: Comprehensive GNN spatial summary
    fig = plt.figure(figsize=(22, 16))
    gs = plt.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

    # Panel 1: Attention matrix (from existing analysis)
    ax = fig.add_subplot(gs[0, 0])
    try:
        attn_df = pd.read_csv(ANA / '08_organ_attention_matrix.csv', index_col=0)
        sns.heatmap(attn_df, cmap='YlOrRd', annot=True, fmt='.2f', ax=ax,
                   square=True, cbar=False, annot_kws={'size': 8})
        ax.set_title('Learned Organ-to-Organ\nAttention (Intra-Slice)')
    except Exception:
        ax.text(0.5, 0.5, 'Data not available', ha='center', va='center')

    # Panel 2: Boundary transition
    ax = fig.add_subplot(gs[0, 1])
    if len(df_bound) > 0:
        organs = sorted(df_bound['organ_id'].unique())
        x = np.arange(len(organs))
        br = [df_bound[(df_bound['organ_id']==o) & (df_bound['position']=='boundary')]['intra_inter_ratio'].mean()
              for o in organs]
        mr = [df_bound[(df_bound['organ_id']==o) & (df_bound['position']=='midrange')]['intra_inter_ratio'].mean()
              for o in organs]
        ax.bar(x-0.2, br, 0.35, label='Boundary', color='#e74c3c')
        ax.bar(x+0.2, mr, 0.35, label='Mid-range', color='#2ecc71')
        ax.set_xticks(x)
        ax.set_xticklabels([ORGAN_NAMES[o][:4] for o in organs], rotation=45, fontsize=8)
        ax.set_ylabel('Intra/Inter Ratio')
        ax.set_title('Boundary Attention Shift')
        ax.legend(fontsize=8)

    # Panel 3: Leave-one-out impact
    ax = fig.add_subplot(gs[0, 2])
    if len(df_loo) > 0:
        ri = df_loo.groupby('removed_organ')['correction_change'].mean().sort_values(ascending=True)
        colors = [ORGAN_COLORS[o] for o in ri.index]
        ax.barh(range(len(ri)), ri.values, color=colors, edgecolor='black')
        ax.set_yticks(range(len(ri)))
        ax.set_yticklabels([ORGAN_NAMES[o] for o in ri.index])
        ax.set_xlabel('Impact')
        ax.set_title('Leave-One-Organ-Out Impact')

    # Panel 4: Dependency matrix
    ax = fig.add_subplot(gs[1, 0])
    if len(df_loo) > 0:
        sns.heatmap(dep_matrix, xticklabels=[n[:4] for n in organ_names_list],
                   yticklabels=[n[:4] for n in organ_names_list],
                   cmap='YlOrRd', annot=True, fmt='.3f', ax=ax, square=True,
                   cbar=False, annot_kws={'size': 7})
        ax.set_title('Pairwise Dependencies')

    # Panel 5: Same vs cross-slice
    ax = fig.add_subplot(gs[1, 1])
    if len(df_loo) > 0:
        same = df_loo[df_loo['same_slice_as_removed']]['correction_change'].mean()
        cross = df_loo[~df_loo['same_slice_as_removed']]['correction_change'].mean()
        ax.bar(['Same Slice\n(spatial)', 'Cross Slice\n(volumetric)'], [same, cross],
              color=['#e74c3c', '#3498db'], edgecolor='black')
        ax.set_ylabel('Mean Impact')
        ax.set_title(f'Information Flow Distance\n(cross-slice = {graph_stride}-slice gaps)')
        for i, v in enumerate([same, cross]):
            ax.text(i, v+0.001, f'{v:.4f}', ha='center', fontsize=11, fontweight='bold')

    # Panel 6: Co-occurrence correlation
    ax = fig.add_subplot(gs[1, 2])
    try:
        attn_vals = attn_df.values[np.triu_indices(7, k=1)]
        cooc_vals = cooccurrence[np.triu_indices(7, k=1)] if isinstance(cooccurrence, np.ndarray) else np.zeros_like(attn_vals)
        ax.scatter(cooc_vals, attn_vals, s=60, alpha=0.7, color='#2980b9', edgecolors='black')
        from scipy.stats import pearsonr
        r, p = pearsonr(cooc_vals, attn_vals)
        ax.text(0.05, 0.92, f'r={r:.3f}\np={p:.3f}', transform=ax.transAxes, fontsize=11,
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        ax.set_xlabel('Co-occurrence')
        ax.set_ylabel('Learned Attention')
        ax.set_title('Anatomy vs Learned')
    except Exception:
        pass

    fig.suptitle('Lens 4: GNN Spatial Analysis — Inter-Slice Information Flow',
                 fontsize=15, y=1.01, fontweight='bold')
    save_fig(fig, str(FIG / '15_gnn_spatial_summary.png'))

    logger.info(f"\nAll figures saved to {FIG}")
    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()


if __name__ == '__main__':
    main()
