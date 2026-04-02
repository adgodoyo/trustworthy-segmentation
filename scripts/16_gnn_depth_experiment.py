#!/usr/bin/env python3
"""Script 16: GNN depth experiment — does deeper message passing strengthen inter-slice flow?

With stride=3:
  2 layers → 6-slice reach
  4 layers → 12-slice reach
  6 layers → 18-slice reach
  8 layers → 24-slice reach

We train GNNs at each depth and measure:
1. Inter-slice attention patterns (do deeper models use inter-slice edges more?)
2. Same-slice vs cross-slice impact in leave-one-organ-out
3. Whether organs at greater distances (many slices apart) influence each other
4. Actual correction effect on predictions
"""
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict
from copy import deepcopy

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


class DeepOrganGAT(nn.Module):
    """Organ GAT with configurable depth."""

    def __init__(self, node_feature_dim, hidden_dim=128, num_heads=4,
                 num_classes=8, num_layers=2):
        super().__init__()
        self.num_layers = num_layers
        self.input_proj = nn.Linear(node_feature_dim, hidden_dim)

        self.intra_layers = nn.ModuleList()
        self.inter_layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            self.intra_layers.append(GATLayer(hidden_dim, hidden_dim, num_heads, edge_dim=3))
            self.inter_layers.append(GATLayer(hidden_dim, hidden_dim, num_heads, edge_dim=4))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.output_head = nn.Linear(hidden_dim, num_classes)

    def forward(self, nodes, intra_edges, intra_feats, inter_edges, inter_feats):
        h = F.relu(self.input_proj(nodes))

        all_intra_attn = []
        all_inter_attn = []

        for i in range(self.num_layers):
            h_intra, attn_intra = self.intra_layers[i](h, intra_edges, intra_feats)
            h_inter, attn_inter = self.inter_layers[i](h, inter_edges, inter_feats)
            h = self.norms[i](h + F.elu(h_intra + h_inter))
            all_intra_attn.append(attn_intra)
            all_inter_attn.append(attn_inter)

        corrections = self.output_head(h)
        return corrections, {
            'intra_attns': all_intra_attn,
            'inter_attns': all_inter_attn,
            'intra_last': all_intra_attn[-1],
            'inter_last': all_inter_attn[-1],
        }


def compute_gnn_loss(corrections, node_metadata, labels, num_classes=8):
    """CE loss on GNN corrections."""
    total_loss = torch.tensor(0.0, requires_grad=True)
    count = 0
    for node_idx, (slice_idx, organ_id) in enumerate(node_metadata):
        if slice_idx >= len(labels):
            continue
        gt_mask = labels[slice_idx] == organ_id
        if gt_mask.sum() == 0:
            continue
        loss = F.cross_entropy(corrections[node_idx].unsqueeze(0), torch.tensor([organ_id]))
        total_loss = total_loss + loss
        count += 1
    if count > 0:
        return total_loss / count
    return total_loss


def load_patient_data(pred_dir, manifest_entries, gnn_cfg, cooccurrence, flip):
    """Load predictions and build graph."""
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


def leave_one_organ_out_analysis(model, nodes, intra_ei, intra_ef, inter_ei, inter_ef,
                                  metadata, corrections_full):
    """Run leave-one-organ-out and measure same-slice vs cross-slice impact."""
    same_slice_impacts = []
    cross_slice_impacts = []

    for removed_oid in range(1, 8):
        keep_mask = [i for i, (si, oid) in enumerate(metadata) if oid != removed_oid]
        if len(keep_mask) == 0 or len(keep_mask) == len(metadata):
            continue

        old_to_new = {old: new for new, old in enumerate(keep_mask)}
        nodes_abl = nodes[keep_mask]

        def filter_edges(ei, ef, mapping):
            keep = [e for e in range(ei.size(1)) if ei[0,e].item() in mapping and ei[1,e].item() in mapping]
            if not keep:
                return torch.zeros(2, 0, dtype=torch.long), torch.zeros(0, ef.size(1) if ef.size(0) > 0 else 3)
            new_ei = torch.stack([
                torch.tensor([mapping[ei[0,e].item()] for e in keep]),
                torch.tensor([mapping[ei[1,e].item()] for e in keep]),
            ])
            new_ef = ef[keep] if ef.size(0) > 0 else torch.zeros(len(keep), 3)
            return new_ei, new_ef

        intra_abl, intra_ef_abl = filter_edges(intra_ei, intra_ef, old_to_new)
        inter_abl, inter_ef_abl = filter_edges(inter_ei, inter_ef, old_to_new)

        with torch.no_grad():
            corrections_abl, _ = model(nodes_abl, intra_abl, intra_ef_abl, inter_abl, inter_ef_abl)

        # Slices where removed organ existed
        removed_slices = set(si for si, oid in metadata if oid == removed_oid)

        for new_idx, old_idx in enumerate(keep_mask):
            si, oid = metadata[old_idx]
            change = float((corrections_full[old_idx] - corrections_abl[new_idx]).abs().mean().item())

            if si in removed_slices:
                same_slice_impacts.append(change)
            else:
                cross_slice_impacts.append(change)

    return (np.mean(same_slice_impacts) if same_slice_impacts else 0,
            np.mean(cross_slice_impacts) if cross_slice_impacts else 0,
            len(same_slice_impacts), len(cross_slice_impacts))


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'16_gnn_depth_{modality}', config)
    set_seed(42)

    gnn_cfg = config.get('gnn', {})
    graph_stride = gnn_cfg.get('graph_stride', 3)
    FIG = Path('outputs/figures')
    ANA = Path('outputs/analysis')

    # Co-occurrence
    stats = torch.load(ANA / f'01_training_statistics_{modality}.pt', weights_only=False)
    cooccurrence = stats.get('cooccurrence', np.eye(7))

    # Flip
    flip = False
    if (ANA / '00_flip_decision.json').exists():
        with open(ANA / '00_flip_decision.json') as f:
            flip = json.load(f).get('flip_ct', False) and 'ct' in modality

    # Load manifests
    splits = {}
    for split in ['train', 'val', 'test']:
        with open(ANA / f'01_manifests/{modality}_{split}.json') as f:
            manifest = json.load(f)
        subjects = defaultdict(list)
        for e in manifest:
            subjects[e['subject_id']].append(e)
        splits[split] = subjects

    pred_bases = {split: Path(f'outputs/predictions/{modality}/{split}') for split in ['train', 'val', 'test']}

    # Build all patient graphs
    logger.info("=== Loading patient graphs ===")
    patient_graphs = {}
    for split in ['train', 'val', 'test']:
        for subject_id, entries in splits[split].items():
            pred_dir = pred_bases[split] / subject_id
            if not pred_dir.exists():
                continue
            graph_data = load_patient_data(pred_dir, entries, gnn_cfg, cooccurrence, flip)
            if graph_data[0].size(0) > 0:
                patient_graphs[(split, subject_id)] = graph_data
                logger.info(f"  {split}/{subject_id}: {graph_data[0].size(0)} nodes")

    train_keys = [(s, sid) for s, sid in patient_graphs if s == 'train']
    val_keys = [(s, sid) for s, sid in patient_graphs if s == 'val']
    test_keys = [(s, sid) for s, sid in patient_graphs if s == 'test']

    node_dim = patient_graphs[train_keys[0]][0].size(1)
    logger.info(f"Node feature dim: {node_dim}")

    # ═══════════════════════════════════════════════════════
    # EXPERIMENT: Train GNNs at different depths
    # ═══════════════════════════════════════════════════════
    depths = [2, 4, 6, 8]
    all_depth_results = []

    for num_layers in depths:
        reach = num_layers * graph_stride
        logger.info(f"\n{'='*60}")
        logger.info(f"Training {num_layers}-layer GNN (reach = {reach} slices)")
        logger.info(f"{'='*60}")

        set_seed(42)
        model = DeepOrganGAT(
            node_feature_dim=node_dim, hidden_dim=128, num_heads=4,
            num_classes=8, num_layers=num_layers)

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        # Train
        best_val_loss = float('inf')
        best_state = None
        patience = 15
        patience_counter = 0

        for epoch in range(1, 101):
            model.train()
            epoch_loss = 0
            for key in train_keys:
                nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata, preds, labels, _ = patient_graphs[key]
                optimizer.zero_grad()
                corrections, _ = model(nodes, intra_ei, intra_ef, inter_ei, inter_ef)
                loss = compute_gnn_loss(corrections, metadata, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()

            # Validate
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for key in val_keys:
                    nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata, preds, labels, _ = patient_graphs[key]
                    corrections, _ = model(nodes, intra_ei, intra_ef, inter_ei, inter_ef)
                    loss = compute_gnn_loss(corrections, metadata, labels)
                    val_loss += loss.item()

            avg_val = val_loss / max(len(val_keys), 1)

            if avg_val < best_val_loss:
                best_val_loss = avg_val
                best_state = deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                logger.info(f"  Early stop at epoch {epoch}")
                break

            if epoch % 20 == 0:
                logger.info(f"  Epoch {epoch}: train={epoch_loss/len(train_keys):.4f}, val={avg_val:.4f}")

        # Load best
        model.load_state_dict(best_state)
        model.eval()
        logger.info(f"  Best val loss: {best_val_loss:.4f}")

        # Save checkpoint
        ckpt_path = Path(f'checkpoints/{modality}_organ_gat/depth_{num_layers}_best.pt')
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'model_state_dict': best_state, 'num_layers': num_layers,
                    'node_feature_dim': node_dim}, ckpt_path)

        # ═══════ Evaluate on test set ═══════
        logger.info(f"  Evaluating on test set...")

        for key in test_keys:
            nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata, preds, labels, slice_nums = patient_graphs[key]
            subject_id = key[1]

            with torch.no_grad():
                corrections, attn_dict = model(nodes, intra_ei, intra_ef, inter_ei, inter_ef)

            # 1. Inter-slice attention statistics
            inter_attn_mean = 0
            inter_attn_std = 0
            if inter_ei.size(1) > 0 and 'inter_last' in attn_dict:
                inter_w = attn_dict['inter_last'].mean(dim=1).numpy()
                inter_attn_mean = float(inter_w.mean())
                inter_attn_std = float(inter_w.std())

            # 2. Intra-slice attention statistics
            intra_attn_mean = 0
            intra_attn_std = 0
            if intra_ei.size(1) > 0 and 'intra_last' in attn_dict:
                intra_w = attn_dict['intra_last'].mean(dim=1).numpy()
                intra_attn_mean = float(intra_w.mean())
                intra_attn_std = float(intra_w.std())

            # 3. Attention entropy (concentrated vs diffuse)
            # Higher entropy = more uniform = less structured
            if inter_ei.size(1) > 0 and 'inter_last' in attn_dict:
                iw = attn_dict['inter_last'].mean(dim=1)
                # Per-destination softmax entropy
                inter_entropy = float(-(iw * torch.log(iw + 1e-10)).mean())
            else:
                inter_entropy = 0

            # 4. Leave-one-organ-out: same vs cross-slice
            same_impact, cross_impact, n_same, n_cross = leave_one_organ_out_analysis(
                model, nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata, corrections)

            # 5. Per-layer inter-slice attention (does it grow deeper?)
            per_layer_inter_attn = []
            for layer_idx, attn in enumerate(attn_dict.get('inter_attns', [])):
                if attn.size(0) > 0:
                    per_layer_inter_attn.append(float(attn.mean(dim=1).std()))  # attention variability
                else:
                    per_layer_inter_attn.append(0)

            all_depth_results.append({
                'num_layers': num_layers,
                'reach_slices': reach,
                'subject_id': subject_id,
                'n_nodes': nodes.size(0),
                'n_inter_edges': inter_ei.size(1) // 2,
                'inter_attn_mean': inter_attn_mean,
                'inter_attn_std': inter_attn_std,
                'intra_attn_mean': intra_attn_mean,
                'intra_attn_std': intra_attn_std,
                'inter_entropy': inter_entropy,
                'same_slice_impact': same_impact,
                'cross_slice_impact': cross_impact,
                'cross_to_same_ratio': cross_impact / (same_impact + 1e-10),
                'n_same': n_same,
                'n_cross': n_cross,
                'val_loss': best_val_loss,
                'per_layer_inter_std': per_layer_inter_attn,
            })

            logger.info(f"  {subject_id} @ {num_layers}L: "
                        f"inter_attn_std={inter_attn_std:.4f}, "
                        f"same_impact={same_impact:.4f}, "
                        f"cross_impact={cross_impact:.4f}, "
                        f"cross/same={cross_impact/(same_impact+1e-10):.4f}")

    # ═══════════════════════════════════════════════════════
    # SAVE AND VISUALIZE
    # ═══════════════════════════════════════════════════════
    df = pd.DataFrame(all_depth_results)
    # Expand per_layer_inter_std into columns
    max_layers = max(depths)
    for i in range(max_layers):
        df[f'layer_{i}_inter_std'] = df['per_layer_inter_std'].apply(
            lambda x: x[i] if i < len(x) else np.nan)
    df.drop(columns=['per_layer_inter_std'], inplace=True)
    df.to_csv(ANA / '16_gnn_depth_experiment.csv', index=False)

    # Aggregate per depth
    depth_summary = df.groupby('num_layers').agg({
        'inter_attn_std': 'mean',
        'intra_attn_std': 'mean',
        'same_slice_impact': 'mean',
        'cross_slice_impact': 'mean',
        'cross_to_same_ratio': 'mean',
        'val_loss': 'first',
    }).reset_index()
    depth_summary['reach'] = depth_summary['num_layers'] * graph_stride

    logger.info(f"\n{'='*70}")
    logger.info(f"DEPTH EXPERIMENT SUMMARY")
    logger.info(f"{'='*70}")
    for _, row in depth_summary.iterrows():
        logger.info(f"  {int(row['num_layers'])} layers (reach={int(row['reach'])} slices): "
                    f"inter_attn_std={row['inter_attn_std']:.4f}, "
                    f"same_impact={row['same_slice_impact']:.4f}, "
                    f"cross_impact={row['cross_slice_impact']:.4f}, "
                    f"cross/same={row['cross_to_same_ratio']:.4f}, "
                    f"val_loss={row['val_loss']:.4f}")

    # ═══════ FIGURES ═══════

    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # Panel 1: Cross-slice impact vs depth
    ax = axes[0, 0]
    ax.plot(depth_summary['num_layers'], depth_summary['cross_slice_impact'],
            'o-', color='#3498db', linewidth=2.5, markersize=10, label='Cross-slice impact')
    ax.plot(depth_summary['num_layers'], depth_summary['same_slice_impact'],
            's-', color='#e74c3c', linewidth=2.5, markersize=10, label='Same-slice impact')
    ax.set_xlabel('Number of GNN Layers')
    ax.set_ylabel('Mean Leave-One-Out Impact')
    ax.set_title('Information Flow vs GNN Depth')
    ax.legend()
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(depth_summary['num_layers'].values)
    ax2.set_xticklabels([f'{int(r)} slices' for r in depth_summary['reach'].values])
    ax2.set_xlabel('Message-Passing Reach')

    # Panel 2: Cross/same ratio vs depth
    ax = axes[0, 1]
    ax.plot(depth_summary['num_layers'], depth_summary['cross_to_same_ratio'],
            'D-', color='#27ae60', linewidth=2.5, markersize=10)
    ax.set_xlabel('Number of GNN Layers')
    ax.set_ylabel('Cross-Slice / Same-Slice Impact Ratio')
    ax.set_title('Inter-Slice Information Strength\n(higher = more cross-slice influence)')
    for _, row in depth_summary.iterrows():
        ax.annotate(f"reach={int(row['reach'])}",
                   (row['num_layers'], row['cross_to_same_ratio']),
                   textcoords="offset points", xytext=(10, 5), fontsize=9)

    # Panel 3: Attention variability vs depth
    ax = axes[0, 2]
    ax.plot(depth_summary['num_layers'], depth_summary['inter_attn_std'],
            'o-', color='#e67e22', linewidth=2.5, markersize=10, label='Inter-slice attn std')
    ax.plot(depth_summary['num_layers'], depth_summary['intra_attn_std'],
            's-', color='#9b59b6', linewidth=2.5, markersize=10, label='Intra-slice attn std')
    ax.set_xlabel('Number of GNN Layers')
    ax.set_ylabel('Attention Weight Std Dev')
    ax.set_title('Attention Variability vs Depth\n(higher std = more structured/selective)')
    ax.legend()

    # Panel 4: Per-layer attention variability
    ax = axes[1, 0]
    for depth in depths:
        layer_stds = []
        for i in range(depth):
            col = f'layer_{i}_inter_std'
            if col in df.columns:
                vals = df[df['num_layers'] == depth][col].dropna()
                layer_stds.append(vals.mean() if len(vals) > 0 else 0)
        if layer_stds:
            ax.plot(range(len(layer_stds)), layer_stds, 'o-',
                   label=f'{depth} layers', linewidth=2, markersize=8)
    ax.set_xlabel('Layer Index')
    ax.set_ylabel('Inter-Slice Attention Std')
    ax.set_title('Attention Structure Across Layers\n(does it sharpen at deeper layers?)')
    ax.legend()

    # Panel 5: Val loss vs depth
    ax = axes[1, 1]
    ax.bar(range(len(depths)), depth_summary['val_loss'].values,
           color=['#3498db', '#2ecc71', '#e67e22', '#e74c3c'],
           edgecolor='black', alpha=0.8)
    ax.set_xticks(range(len(depths)))
    ax.set_xticklabels([f'{d}L\n({d*graph_stride}sl)' for d in depths])
    ax.set_ylabel('Best Validation Loss')
    ax.set_title('Training Quality vs Depth')

    # Panel 6: Summary comparison table as text
    ax = axes[1, 2]
    ax.axis('off')
    table_text = f"GNN Depth Experiment Summary (stride={graph_stride})\n\n"
    table_text += f"{'Layers':>7} {'Reach':>7} {'Cross':>8} {'Same':>8} {'Ratio':>8} {'ValLoss':>8}\n"
    table_text += "-" * 50 + "\n"
    for _, row in depth_summary.iterrows():
        table_text += (f"{int(row['num_layers']):>7} {int(row['reach']):>5}sl "
                      f"{row['cross_slice_impact']:>8.4f} {row['same_slice_impact']:>8.4f} "
                      f"{row['cross_to_same_ratio']:>8.4f} {row['val_loss']:>8.4f}\n")
    table_text += "\nCross = cross-slice leave-one-out impact\n"
    table_text += "Same = same-slice leave-one-out impact\n"
    table_text += "Ratio = cross/same (higher = stronger inter-slice flow)"
    ax.text(0.05, 0.95, table_text, transform=ax.transAxes, fontsize=10,
            va='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9))

    fig.suptitle('Does Deeper Message Passing Strengthen Inter-Slice Information Flow?',
                 fontsize=15, y=1.01, fontweight='bold')
    save_fig(fig, str(FIG / '16_gnn_depth_experiment.png'))

    # ═══════ Per-patient detail figure ═══════
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for i, subject_id in enumerate(df['subject_id'].unique()):
        ax = axes[i] if i < 2 else None
        if ax is None:
            break
        sdf = df[df['subject_id'] == subject_id]
        ax.plot(sdf['num_layers'], sdf['cross_slice_impact'], 'o-',
               color='#3498db', linewidth=2, markersize=10, label='Cross-slice')
        ax.plot(sdf['num_layers'], sdf['same_slice_impact'], 's-',
               color='#e74c3c', linewidth=2, markersize=10, label='Same-slice')
        ax.set_xlabel('GNN Layers')
        ax.set_ylabel('Leave-One-Out Impact')
        ax.set_title(f'{subject_id}')
        ax.legend()
        ax2 = ax.twiny()
        ax2.set_xlim(ax.get_xlim())
        ax2.set_xticks(sdf['num_layers'].values)
        ax2.set_xticklabels([f'{int(n*graph_stride)}sl' for n in sdf['num_layers'].values])

    fig.suptitle('Per-Patient: Cross-Slice vs Same-Slice Impact by GNN Depth',
                 fontsize=14, y=1.02)
    save_fig(fig, str(FIG / '16_gnn_depth_per_patient.png'))

    logger.info(f"\nAll figures saved to {FIG}")
    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()


if __name__ == '__main__':
    main()
