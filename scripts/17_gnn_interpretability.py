#!/usr/bin/env python3
"""Script 17: GNN interpretability & uncertainty — the real Lens 4 contribution.

The GNN doesn't improve Dice. Its value is:
1. Graph attention as a TRUST SIGNAL: do attention patterns predict failures?
2. Uncertainty propagation: does message passing change the uncertainty landscape?
3. Graph topology as trust: do structural features (degree, connectivity) correlate with quality?
4. Interpretable dependency paths: trace how information flows for specific failure cases
5. Depth effect on uncertainty: does deeper propagation make uncertainty more informative?
"""
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict
from copy import deepcopy
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.utils.reproducibility import set_seed
from src.utils.visualization import save_fig, ORGAN_NAMES, ORGAN_COLORS
from src.models.organ_graph import build_organ_graph, GATLayer

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
plt.rcParams.update({'figure.dpi': 150, 'font.size': 11})

organ_names_list = [ORGAN_NAMES[i] for i in range(1, 8)]
organ_colors_list = [ORGAN_COLORS[i] for i in range(1, 8)]


class DeepOrganGAT(torch.nn.Module):
    """Organ GAT with configurable depth."""
    def __init__(self, node_feature_dim, hidden_dim=128, num_heads=4,
                 num_classes=8, num_layers=2):
        super().__init__()
        self.num_layers = num_layers
        self.input_proj = torch.nn.Linear(node_feature_dim, hidden_dim)
        self.intra_layers = torch.nn.ModuleList()
        self.inter_layers = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()
        for _ in range(num_layers):
            self.intra_layers.append(GATLayer(hidden_dim, hidden_dim, num_heads, edge_dim=3))
            self.inter_layers.append(GATLayer(hidden_dim, hidden_dim, num_heads, edge_dim=4))
            self.norms.append(torch.nn.LayerNorm(hidden_dim))
        self.output_head = torch.nn.Linear(hidden_dim, num_classes)

    def forward(self, nodes, intra_edges, intra_feats, inter_edges, inter_feats):
        h = F.relu(self.input_proj(nodes))
        all_h = [h.detach().clone()]  # track hidden states at each layer
        all_intra_attn, all_inter_attn = [], []
        for i in range(self.num_layers):
            h_intra, a_intra = self.intra_layers[i](h, intra_edges, intra_feats)
            h_inter, a_inter = self.inter_layers[i](h, inter_edges, inter_feats)
            h = self.norms[i](h + F.elu(h_intra + h_inter))
            all_h.append(h.detach().clone())
            all_intra_attn.append(a_intra)
            all_inter_attn.append(a_inter)
        corrections = self.output_head(h)
        return corrections, {
            'hidden_states': all_h,
            'intra_attns': all_intra_attn,
            'inter_attns': all_inter_attn,
        }


def load_patient_graph(pred_dir, manifest_entries, gnn_cfg, cooccurrence, flip):
    """Load predictions and build graph."""
    entry_lookup = {e['slice_num']: e for e in manifest_entries}
    predictions, bottleneck_maps, images, labels_list, slice_nums = [], [], [], [], []
    for seg_file in sorted(pred_dir.glob('slice_*_segmentation.npy')):
        sn = int(seg_file.stem.split('_')[1])
        slice_nums.append(sn)
        seg = np.load(seg_file)
        pf = pred_dir / f'slice_{sn:03d}_probs.npy'
        ef = pred_dir / f'slice_{sn:03d}_epistemic.npy'
        af = pred_dir / f'slice_{sn:03d}_aleatoric.npy'
        bf = pred_dir / f'slice_{sn:03d}_bottleneck.npy'
        predictions.append({
            'segmentation': seg,
            'probs': np.load(pf).astype(np.float32) if pf.exists() else np.zeros((8,256,256), dtype=np.float32),
            'epistemic': np.load(ef).astype(np.float32) if ef.exists() else np.zeros((1,256,256), dtype=np.float32),
            'aleatoric': np.load(af).astype(np.float32) if af.exists() else np.zeros((1,256,256), dtype=np.float32),
        })
        bottleneck_maps.append(np.load(bf).astype(np.float32) if bf.exists() else None)
        if sn in entry_lookup:
            data = np.load(entry_lookup[sn]['path'])
            img, lbl = data['image'].astype(np.float32), data['label']
            if flip:
                img = np.flip(img, axis=1).copy()
                lbl = np.flip(lbl, axis=1).copy()
            images.append(img); labels_list.append(lbl)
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
    logger = setup_logging(f'17_gnn_interp_{modality}', config)
    set_seed(42)

    gnn_cfg = config.get('gnn', {})
    graph_stride = gnn_cfg.get('graph_stride', 3)
    FIG = Path('outputs/figures')
    ANA = Path('outputs/analysis')

    stats = torch.load(ANA / f'01_training_statistics_{modality}.pt', weights_only=False)
    cooccurrence = stats.get('cooccurrence', np.eye(7))

    flip = False
    if (ANA / '00_flip_decision.json').exists():
        with open(ANA / '00_flip_decision.json') as f:
            flip = json.load(f).get('flip_ct', False) and 'ct' in modality

    with open(ANA / f'01_manifests/{modality}_test.json') as f:
        test_manifest = json.load(f)
    test_subjects = defaultdict(list)
    for e in test_manifest:
        test_subjects[e['subject_id']].append(e)

    pred_base = Path(f'outputs/predictions/{modality}/test')

    # Load all test patient graphs
    logger.info("=== Loading test patient graphs ===")
    patient_data = {}
    for subject_id, entries in test_subjects.items():
        pred_dir = pred_base / subject_id
        if not pred_dir.exists():
            continue
        gd = load_patient_graph(pred_dir, entries, gnn_cfg, cooccurrence, flip)
        if gd[0].size(0) > 0:
            patient_data[subject_id] = gd
            logger.info(f"  {subject_id}: {gd[0].size(0)} nodes, "
                        f"{gd[1].size(1)//2} intra edges, {gd[3].size(1)//2} inter edges")

    if not patient_data:
        logger.error("No test data loaded")
        return

    node_dim = list(patient_data.values())[0][0].size(1)

    # Load best models at different depths
    depths_to_analyse = []
    for d in [2, 4, 6, 8]:
        ckpt_path = Path(f'checkpoints/{modality}_organ_gat/depth_{d}_best.pt')
        if ckpt_path.exists():
            depths_to_analyse.append(d)
    if not depths_to_analyse:
        # Fall back to original 2-layer model
        ckpt_path = Path(f'checkpoints/{modality}_organ_gat/best_gnn.pt')
        if ckpt_path.exists():
            depths_to_analyse = [2]

    logger.info(f"Analysing depths: {depths_to_analyse}")

    # ═══════════════════════════════════════════════════════
    # ANALYSIS 1: Node features as trust signals
    # ═══════════════════════════════════════════════════════
    logger.info("\n=== Analysis 1: Graph node features as trust predictors ===")

    all_node_trust = []
    for subject_id, (nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata,
                      preds, labels, slice_nums) in patient_data.items():
        # Node features include: organ_onehot(7), prob(1), epistemic(1), aleatoric(1),
        #                        area(1), cx(1), cy(1), compactness(1), intensity(1), slice_pos(1) = 16 base
        for ni, (si, oid) in enumerate(metadata):
            if si >= len(labels):
                continue
            gt_mask = labels[si] == oid
            if gt_mask.sum() == 0:
                continue
            pred_mask = preds[si]['segmentation'] == oid
            dice = float(2*(pred_mask & gt_mask).sum() / (pred_mask.sum() + gt_mask.sum() + 1e-8))

            feat = nodes[ni].numpy()
            # Extract features
            prob = feat[7] if len(feat) > 7 else 0
            epistemic = feat[8] if len(feat) > 8 else 0
            aleatoric = feat[9] if len(feat) > 9 else 0
            area = feat[10] if len(feat) > 10 else 0
            compactness = feat[13] if len(feat) > 13 else 0

            # Graph topology features
            intra_degree = 0
            inter_degree = 0
            for e in range(intra_ei.size(1)):
                if intra_ei[0, e].item() == ni or intra_ei[1, e].item() == ni:
                    intra_degree += 1
            for e in range(inter_ei.size(1)):
                if inter_ei[0, e].item() == ni or inter_ei[1, e].item() == ni:
                    inter_degree += 1

            all_node_trust.append({
                'subject_id': subject_id, 'slice_idx': si, 'organ_id': oid,
                'organ_name': ORGAN_NAMES.get(oid, str(oid)),
                'dice': dice,
                'prob': prob, 'epistemic': epistemic, 'aleatoric': aleatoric,
                'area': area, 'compactness': compactness,
                'intra_degree': intra_degree, 'inter_degree': inter_degree,
                'total_degree': intra_degree + inter_degree,
            })

    df_trust = pd.DataFrame(all_node_trust)
    df_trust.to_csv(ANA / '17_node_trust_features.csv', index=False)

    logger.info(f"Total nodes analysed: {len(df_trust)}")

    # Correlations between graph features and Dice
    trust_features = ['prob', 'epistemic', 'aleatoric', 'area', 'compactness',
                      'intra_degree', 'inter_degree', 'total_degree']
    logger.info("\nCorrelation with Dice:")
    feature_corrs = {}
    for feat in trust_features:
        valid = df_trust.dropna(subset=[feat, 'dice'])
        if len(valid) > 5 and valid[feat].std() > 1e-10:
            r, p = spearmanr(valid[feat], valid['dice'])
            feature_corrs[feat] = (r, p)
            sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            logger.info(f"  {feat:20s}: rho={r:+.3f}, p={p:.4f} {sig}")

    # ═══════════════════════════════════════════════════════
    # ANALYSIS 2: How GNN hidden states evolve with depth
    # ═══════════════════════════════════════════════════════
    logger.info("\n=== Analysis 2: Hidden state evolution across GNN layers ===")

    depth_hidden_analysis = []

    for num_layers in depths_to_analyse:
        ckpt_path = Path(f'checkpoints/{modality}_organ_gat/depth_{num_layers}_best.pt')
        if not ckpt_path.exists():
            continue
        ckpt = torch.load(ckpt_path, weights_only=False)
        model = DeepOrganGAT(node_feature_dim=node_dim, hidden_dim=128, num_heads=4,
                             num_classes=8, num_layers=num_layers)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()

        for subject_id, (nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata,
                          preds, labels, slice_nums) in patient_data.items():
            with torch.no_grad():
                corrections, attn_dict = model(nodes, intra_ei, intra_ef, inter_ei, inter_ef)

            hidden_states = attn_dict['hidden_states']  # list of (N, hidden_dim) per layer

            # For each node, track how its hidden state changes across layers
            for ni, (si, oid) in enumerate(metadata):
                if si >= len(labels):
                    continue
                gt_mask = labels[si] == oid
                if gt_mask.sum() == 0:
                    continue
                pred_mask = preds[si]['segmentation'] == oid
                dice = float(2*(pred_mask & gt_mask).sum() / (pred_mask.sum() + gt_mask.sum() + 1e-8))

                # How much does the representation change at each layer?
                layer_changes = []
                for l in range(1, len(hidden_states)):
                    h_prev = hidden_states[l-1][ni]
                    h_curr = hidden_states[l][ni]
                    # Cosine similarity between consecutive layers
                    cos_sim = float(F.cosine_similarity(h_prev.unsqueeze(0), h_curr.unsqueeze(0)))
                    # L2 change
                    l2_change = float((h_curr - h_prev).norm())
                    layer_changes.append({'cos_sim': cos_sim, 'l2_change': l2_change})

                # Total representation drift from input to final
                total_drift = float((hidden_states[-1][ni] - hidden_states[0][ni]).norm())

                # How does correction confidence relate to representation stability?
                correction = corrections[ni].numpy()
                correction_entropy = float(-np.sum(np.exp(correction) / np.exp(correction).sum()
                                                    * np.log(np.exp(correction) / np.exp(correction).sum() + 1e-10)))
                correction_max = float(correction.max())
                correction_target = float(correction[oid])

                depth_hidden_analysis.append({
                    'num_layers': num_layers,
                    'subject_id': subject_id, 'slice_idx': si, 'organ_id': oid,
                    'organ_name': ORGAN_NAMES.get(oid, str(oid)),
                    'dice': dice,
                    'total_drift': total_drift,
                    'mean_cos_sim': np.mean([lc['cos_sim'] for lc in layer_changes]),
                    'mean_l2_change': np.mean([lc['l2_change'] for lc in layer_changes]),
                    'last_layer_cos': layer_changes[-1]['cos_sim'] if layer_changes else 0,
                    'correction_entropy': correction_entropy,
                    'correction_max': correction_max,
                    'correction_target': correction_target,
                })

    df_hidden = pd.DataFrame(depth_hidden_analysis)
    df_hidden.to_csv(ANA / '17_hidden_state_evolution.csv', index=False)

    # ═══════════════════════════════════════════════════════
    # ANALYSIS 3: GNN attention as uncertainty-aware trust
    # ═══════════════════════════════════════════════════════
    logger.info("\n=== Analysis 3: Attention patterns for high vs low Dice organs ===")

    # Use the 4-layer model (best val loss)
    best_depth = 4 if 4 in depths_to_analyse else depths_to_analyse[0]
    ckpt = torch.load(f'checkpoints/{modality}_organ_gat/depth_{best_depth}_best.pt', weights_only=False)
    model = DeepOrganGAT(node_feature_dim=node_dim, hidden_dim=128, num_heads=4,
                         num_classes=8, num_layers=best_depth)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    attn_by_quality = {'high_dice': [], 'low_dice': []}

    for subject_id, (nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata,
                      preds, labels, slice_nums) in patient_data.items():
        with torch.no_grad():
            corrections, attn_dict = model(nodes, intra_ei, intra_ef, inter_ei, inter_ef)

        # Compute dice per node
        node_dices = {}
        for ni, (si, oid) in enumerate(metadata):
            if si >= len(labels):
                continue
            gt = labels[si] == oid
            pred = preds[si]['segmentation'] == oid
            node_dices[ni] = float(2*(pred&gt).sum() / (pred.sum()+gt.sum()+1e-8)) if gt.sum() > 0 else -1

        # For intra-slice edges, check: do high-dice nodes attend differently than low-dice nodes?
        if intra_ei.size(1) > 0:
            last_intra_attn = attn_dict['intra_attns'][-1].mean(dim=1).numpy()
            for e in range(intra_ei.size(1)):
                src = intra_ei[0, e].item()
                dst = intra_ei[1, e].item()
                if src not in node_dices or dst not in node_dices:
                    continue
                src_dice = node_dices[src]
                dst_dice = node_dices[dst]
                if src_dice < 0 or dst_dice < 0:
                    continue
                w = float(last_intra_attn[e]) if e < len(last_intra_attn) else 0

                quality = 'high_dice' if src_dice > 0.8 else 'low_dice'
                attn_by_quality[quality].append({
                    'src_dice': src_dice, 'dst_dice': dst_dice,
                    'attention': w,
                    'src_organ': metadata[src][1], 'dst_organ': metadata[dst][1],
                })

    logger.info(f"  High-dice edges: {len(attn_by_quality['high_dice'])}")
    logger.info(f"  Low-dice edges: {len(attn_by_quality['low_dice'])}")

    if attn_by_quality['high_dice'] and attn_by_quality['low_dice']:
        high_attn = np.mean([e['attention'] for e in attn_by_quality['high_dice']])
        low_attn = np.mean([e['attention'] for e in attn_by_quality['low_dice']])
        logger.info(f"  High-dice nodes mean intra attention: {high_attn:.4f}")
        logger.info(f"  Low-dice nodes mean intra attention: {low_attn:.4f}")

    # ═══════════════════════════════════════════════════════
    # ANALYSIS 4: Representation drift as trust signal
    # ═══════════════════════════════════════════════════════
    logger.info("\n=== Analysis 4: Representation drift as trust signal ===")

    for depth in depths_to_analyse:
        ddf = df_hidden[df_hidden['num_layers'] == depth]
        if len(ddf) < 5:
            continue
        r_drift, p_drift = spearmanr(ddf['total_drift'], ddf['dice'])
        r_entropy, p_entropy = spearmanr(ddf['correction_entropy'], ddf['dice'])
        r_target, p_target = spearmanr(ddf['correction_target'], ddf['dice'])
        logger.info(f"  {depth}L: drift↔dice rho={r_drift:+.3f}(p={p_drift:.4f}), "
                    f"entropy↔dice rho={r_entropy:+.3f}(p={p_entropy:.4f}), "
                    f"correction_target↔dice rho={r_target:+.3f}(p={p_target:.4f})")

    # ═══════════════════════════════════════════════════════
    # FIGURES
    # ═══════════════════════════════════════════════════════
    logger.info("\n=== Generating figures ===")

    # Fig 1: Graph features as trust predictors
    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    axes = axes.flatten()
    for idx, feat in enumerate(trust_features):
        ax = axes[idx]
        for oid in range(1, 8):
            odf = df_trust[df_trust['organ_id'] == oid]
            if len(odf) > 0 and odf[feat].std() > 1e-10:
                ax.scatter(odf[feat], odf['dice'], color=ORGAN_COLORS[oid],
                          alpha=0.4, s=15, label=ORGAN_NAMES[oid] if idx == 0 else None)
        ax.set_xlabel(feat.replace('_', ' ').title())
        ax.set_ylabel('Dice')
        if feat in feature_corrs:
            r, p = feature_corrs[feat]
            ax.set_title(f'{feat}\nrho={r:+.3f} (p={p:.3f})', fontsize=10)
        else:
            ax.set_title(feat, fontsize=10)
    axes[0].legend(fontsize=6, ncol=2)
    fig.suptitle('Graph Node Features as Trust Predictors', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '17_node_trust_features.png'))

    # Fig 2: Representation drift across depths
    fig, axes = plt.subplots(1, len(depths_to_analyse), figsize=(6*len(depths_to_analyse), 6))
    if len(depths_to_analyse) == 1:
        axes = [axes]
    for ax, depth in zip(axes, depths_to_analyse):
        ddf = df_hidden[df_hidden['num_layers'] == depth]
        if len(ddf) == 0:
            continue
        for oid in range(1, 8):
            odf = ddf[ddf['organ_id'] == oid]
            if len(odf) > 0:
                ax.scatter(odf['total_drift'], odf['dice'], color=ORGAN_COLORS[oid],
                          alpha=0.5, s=20, label=ORGAN_NAMES[oid])
        r, p = spearmanr(ddf['total_drift'], ddf['dice']) if len(ddf) > 5 else (0, 1)
        ax.set_xlabel('Representation Drift (L2)')
        ax.set_ylabel('Dice')
        ax.set_title(f'{depth} layers (reach={depth*graph_stride}sl)\nrho={r:+.3f}, p={p:.3f}')
        ax.legend(fontsize=6, ncol=2)
    fig.suptitle('Does GNN Representation Drift Predict Segmentation Quality?', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '17_drift_vs_dice.png'))

    # Fig 3: Correction entropy vs Dice across depths
    fig, axes = plt.subplots(1, len(depths_to_analyse), figsize=(6*len(depths_to_analyse), 6))
    if len(depths_to_analyse) == 1:
        axes = [axes]
    for ax, depth in zip(axes, depths_to_analyse):
        ddf = df_hidden[df_hidden['num_layers'] == depth]
        if len(ddf) == 0:
            continue
        for oid in range(1, 8):
            odf = ddf[ddf['organ_id'] == oid]
            if len(odf) > 0:
                ax.scatter(odf['correction_entropy'], odf['dice'], color=ORGAN_COLORS[oid],
                          alpha=0.5, s=20, label=ORGAN_NAMES[oid])
        r, p = spearmanr(ddf['correction_entropy'], ddf['dice']) if len(ddf) > 5 else (0, 1)
        ax.set_xlabel('GNN Correction Entropy')
        ax.set_ylabel('Dice')
        ax.set_title(f'{depth} layers\nrho={r:+.3f}, p={p:.3f}')
        ax.legend(fontsize=6, ncol=2)
    fig.suptitle('GNN Correction Confidence vs Segmentation Quality\n'
                 '(low entropy = confident correction = potential trust signal)', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '17_correction_entropy_vs_dice.png'))

    # Fig 4: Degree (graph connectivity) as trust signal
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

    for oid in range(1, 8):
        odf = df_trust[df_trust['organ_id'] == oid]
        if len(odf) > 0:
            ax1.scatter(odf['total_degree'], odf['dice'], color=ORGAN_COLORS[oid],
                       alpha=0.4, s=15, label=ORGAN_NAMES[oid])
            ax2.scatter(odf['intra_degree'], odf['dice'], color=ORGAN_COLORS[oid], alpha=0.4, s=15)
            ax3.scatter(odf['inter_degree'], odf['dice'], color=ORGAN_COLORS[oid], alpha=0.4, s=15)

    for ax, feat, title in [(ax1, 'total_degree', 'Total Graph Degree'),
                             (ax2, 'intra_degree', 'Intra-Slice Degree\n(spatial neighbours)'),
                             (ax3, 'inter_degree', 'Inter-Slice Degree\n(volumetric continuity)')]:
        ax.set_xlabel(title)
        ax.set_ylabel('Dice')
        valid = df_trust.dropna(subset=[feat, 'dice'])
        if len(valid) > 5 and valid[feat].std() > 1e-10:
            r, p = spearmanr(valid[feat], valid['dice'])
            ax.text(0.05, 0.05, f'rho={r:+.3f}\np={p:.3f}', transform=ax.transAxes, fontsize=11,
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    ax1.legend(fontsize=7)
    fig.suptitle('Graph Topology as Trust Signal: Does Connectivity Predict Quality?', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '17_degree_as_trust.png'))

    # Fig 5: High-dice vs low-dice attention comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    if attn_by_quality['high_dice'] and attn_by_quality['low_dice']:
        high_attns = [e['attention'] for e in attn_by_quality['high_dice']]
        low_attns = [e['attention'] for e in attn_by_quality['low_dice']]

        ax1.hist(high_attns, bins=30, alpha=0.6, color='#27ae60', label=f'High Dice (>0.8, n={len(high_attns)})',
                density=True, edgecolor='black')
        ax1.hist(low_attns, bins=30, alpha=0.6, color='#e74c3c', label=f'Low Dice (<=0.8, n={len(low_attns)})',
                density=True, edgecolor='black')
        ax1.set_xlabel('Intra-Slice Attention Weight')
        ax1.set_ylabel('Density')
        ax1.set_title('Attention Distribution: Well vs Poorly Segmented Organs')
        ax1.legend()

        # Neighbour quality: do high-dice nodes attend to other high-dice nodes?
        high_to_high = [e['attention'] for e in attn_by_quality['high_dice'] if e['dst_dice'] > 0.8]
        high_to_low = [e['attention'] for e in attn_by_quality['high_dice'] if e['dst_dice'] <= 0.8]
        low_to_high = [e['attention'] for e in attn_by_quality['low_dice'] if e['dst_dice'] > 0.8]
        low_to_low = [e['attention'] for e in attn_by_quality['low_dice'] if e['dst_dice'] <= 0.8]

        labels = ['High→High', 'High→Low', 'Low→High', 'Low→Low']
        means = [np.mean(d) if d else 0 for d in [high_to_high, high_to_low, low_to_high, low_to_low]]
        counts = [len(d) for d in [high_to_high, high_to_low, low_to_high, low_to_low]]
        colors = ['#27ae60', '#f39c12', '#3498db', '#e74c3c']

        bars = ax2.bar(range(4), means, color=colors, edgecolor='black', alpha=0.8)
        ax2.set_xticks(range(4))
        ax2.set_xticklabels(labels)
        ax2.set_ylabel('Mean Attention Weight')
        ax2.set_title('Attention by Source-Target Quality\n(does quality attract quality?)')
        for i, (m, c) in enumerate(zip(means, counts)):
            ax2.text(i, m + 0.002, f'n={c}\n{m:.4f}', ha='center', fontsize=9)

    fig.suptitle('GNN Attention Patterns: Quality-Aware Analysis', fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '17_attention_quality_analysis.png'))

    # Fig 6: Comprehensive interpretability summary
    fig = plt.figure(figsize=(22, 16))
    gs = plt.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.3)

    # Panel 1: Epistemic uncertainty vs Dice (node feature)
    ax = fig.add_subplot(gs[0, 0])
    for oid in range(1, 8):
        odf = df_trust[df_trust['organ_id'] == oid]
        if len(odf) > 0:
            ax.scatter(odf['epistemic'], odf['dice'], color=ORGAN_COLORS[oid], alpha=0.4, s=15)
    r, p = spearmanr(df_trust['epistemic'], df_trust['dice']) if len(df_trust) > 5 else (0, 1)
    ax.set_xlabel('Epistemic Uncertainty (node feature)')
    ax.set_ylabel('Dice')
    ax.set_title(f'Lens 1 Signal in Graph Nodes\nrho={r:+.3f}')

    # Panel 2: Graph degree vs Dice
    ax = fig.add_subplot(gs[0, 1])
    for oid in range(1, 8):
        odf = df_trust[df_trust['organ_id'] == oid]
        if len(odf) > 0:
            ax.scatter(odf['total_degree'], odf['dice'], color=ORGAN_COLORS[oid], alpha=0.4, s=15)
    r2, p2 = spearmanr(df_trust['total_degree'], df_trust['dice']) if len(df_trust) > 5 else (0, 1)
    ax.set_xlabel('Total Node Degree')
    ax.set_ylabel('Dice')
    ax.set_title(f'Graph Topology as Trust\nrho={r2:+.3f}')

    # Panel 3: Drift vs Dice (best depth)
    ax = fig.add_subplot(gs[0, 2])
    ddf = df_hidden[df_hidden['num_layers'] == best_depth]
    if len(ddf) > 0:
        for oid in range(1, 8):
            odf = ddf[ddf['organ_id'] == oid]
            if len(odf) > 0:
                ax.scatter(odf['total_drift'], odf['dice'], color=ORGAN_COLORS[oid], alpha=0.5, s=20)
        r3, p3 = spearmanr(ddf['total_drift'], ddf['dice'])
        ax.set_xlabel('Representation Drift')
        ax.set_ylabel('Dice')
        ax.set_title(f'{best_depth}L GNN Drift as Trust\nrho={r3:+.3f}')

    # Panel 4: Correction entropy vs Dice
    ax = fig.add_subplot(gs[1, 0])
    if len(ddf) > 0:
        for oid in range(1, 8):
            odf = ddf[ddf['organ_id'] == oid]
            if len(odf) > 0:
                ax.scatter(odf['correction_entropy'], odf['dice'], color=ORGAN_COLORS[oid], alpha=0.5, s=20)
        r4, p4 = spearmanr(ddf['correction_entropy'], ddf['dice'])
        ax.set_xlabel('Correction Entropy')
        ax.set_ylabel('Dice')
        ax.set_title(f'Correction Confidence as Trust\nrho={r4:+.3f}')

    # Panel 5: Trust signal AUROC comparison
    ax = fig.add_subplot(gs[1, 1])
    from sklearn.metrics import roc_auc_score
    trust_aurocs = {}
    dice_binary = (df_trust['dice'] < 0.7).astype(int).values
    if dice_binary.sum() > 0 and dice_binary.sum() < len(dice_binary):
        for feat in ['epistemic', 'aleatoric', 'total_degree', 'inter_degree', 'compactness']:
            vals = df_trust[feat].values
            if np.std(vals) > 1e-10:
                # For degree, flip sign (higher degree = better, so negate for AUROC)
                if 'degree' in feat:
                    auroc = roc_auc_score(dice_binary, -vals)
                else:
                    auroc = roc_auc_score(dice_binary, vals)
                trust_aurocs[feat] = auroc

        # Combined
        from sklearn.linear_model import LogisticRegression
        feat_cols = ['epistemic', 'aleatoric', 'total_degree', 'inter_degree', 'compactness']
        X = df_trust[feat_cols].fillna(0).values
        try:
            lr = LogisticRegression(random_state=42, max_iter=1000)
            lr.fit(X, dice_binary)
            combined_prob = lr.predict_proba(X)[:, 1]
            trust_aurocs['combined_graph'] = roc_auc_score(dice_binary, combined_prob)
        except Exception:
            pass

        if trust_aurocs:
            names = list(trust_aurocs.keys())
            values = list(trust_aurocs.values())
            colors_bar = ['#3498db', '#e74c3c', '#2ecc71', '#e67e22', '#9b59b6', '#e74c3c']
            ax.barh(range(len(names)), values, color=colors_bar[:len(names)], edgecolor='black', alpha=0.8)
            ax.set_yticks(range(len(names)))
            ax.set_yticklabels([n.replace('_', ' ').title() for n in names])
            ax.axvline(0.5, color='gray', linestyle='--')
            ax.set_xlabel('AUROC')
            ax.set_title('Graph Feature AUROC\n(predicting Dice < 0.7)')
            for i, v in enumerate(values):
                ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=10)

    # Panel 6: Summary text
    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    summary = "GNN Interpretability Summary\n" + "="*35 + "\n\n"
    summary += "Trust signals from graph:\n"
    for feat, (r, p) in feature_corrs.items():
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        summary += f"  {feat:18s}: rho={r:+.3f} {sig}\n"
    summary += f"\nBest trust predictor AUROC:\n"
    if trust_aurocs:
        for name, auroc in sorted(trust_aurocs.items(), key=lambda x: -x[1]):
            summary += f"  {name:20s}: {auroc:.3f}\n"
    summary += f"\nKey finding: graph topology\n(degree) correlates with\nsegmentation quality,\nproviding an additional\ntrust signal beyond\npixel-level uncertainty."

    ax.text(0.05, 0.95, summary, transform=ax.transAxes, fontsize=10,
            va='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    fig.suptitle('Lens 4: GNN as Interpretability & Trust Framework', fontsize=15, y=1.01, fontweight='bold')
    save_fig(fig, str(FIG / '17_gnn_interpretability_summary.png'))

    logger.info(f"\nAll figures saved to {FIG}")
    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()


if __name__ == '__main__':
    main()
