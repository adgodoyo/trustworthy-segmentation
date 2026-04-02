#!/usr/bin/env python3
"""Script 07: Train organ-instance GNN (Lens 4)."""
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging, log_metrics
from src.utils.reproducibility import set_seed
from src.models.organ_graph import build_organ_graph, OrganGAT
from src.evaluation.metrics import dice_coefficient, mean_dice
from tqdm import tqdm


def load_patient_data(pred_dir, manifest_entries, flip=False):
    """Load all predictions and GT for a patient."""
    predictions = []
    bottleneck_maps = []
    images = []
    labels = []
    slice_nums = []

    # Sort by slice number
    seg_files = sorted(pred_dir.glob('slice_*_segmentation.npy'))

    entry_lookup = {e['slice_num']: e for e in manifest_entries}

    for seg_file in seg_files:
        slice_num = int(seg_file.stem.split('_')[1])
        slice_nums.append(slice_num)

        seg = np.load(seg_file)

        probs_file = pred_dir / f'slice_{slice_num:03d}_probs.npy'
        ep_file = pred_dir / f'slice_{slice_num:03d}_epistemic.npy'
        al_file = pred_dir / f'slice_{slice_num:03d}_aleatoric.npy'
        bn_file = pred_dir / f'slice_{slice_num:03d}_bottleneck.npy'

        probs = np.load(probs_file).astype(np.float32) if probs_file.exists() else np.zeros((8, 256, 256), dtype=np.float32)
        epistemic = np.load(ep_file).astype(np.float32) if ep_file.exists() else np.zeros((1, 256, 256), dtype=np.float32)
        aleatoric = np.load(al_file).astype(np.float32) if al_file.exists() else np.zeros((1, 256, 256), dtype=np.float32)
        bottleneck = np.load(bn_file).astype(np.float32) if bn_file.exists() else None

        predictions.append({
            'segmentation': seg,
            'probs': probs,
            'epistemic': epistemic,
            'aleatoric': aleatoric,
        })
        bottleneck_maps.append(bottleneck)

        # Load GT and image
        if slice_num in entry_lookup:
            data = np.load(entry_lookup[slice_num]['path'])
            img = data['image'].astype(np.float32)
            lbl = data['label']
            if flip:
                img = np.flip(img, axis=1).copy()
                lbl = np.flip(lbl, axis=1).copy()
            images.append(img)
            labels.append(lbl)
        else:
            images.append(np.zeros((256, 256), dtype=np.float32))
            labels.append(np.zeros((256, 256), dtype=np.int64))

    return predictions, bottleneck_maps, images, labels, slice_nums


def compute_gnn_loss(corrections, node_metadata, predictions, labels,
                     graph_stride, num_classes=8):
    """Compute loss for GNN-refined predictions."""
    total_dice_loss = 0.0
    count = 0

    for node_idx, (slice_idx, organ_id) in enumerate(node_metadata):
        # Get the slice's GT
        label_idx = slice_idx // graph_stride if graph_stride > 1 else slice_idx
        if label_idx >= len(labels):
            continue

        label = labels[slice_idx] if slice_idx < len(labels) else None
        if label is None:
            continue

        gt_mask = (label == organ_id)
        if gt_mask.sum() == 0:
            continue

        # The correction for this organ
        correction = corrections[node_idx]  # (num_classes,)

        # Simple supervision: the correction should increase the probability of the correct class
        target = torch.zeros(num_classes)
        target[organ_id] = 1.0

        loss = F.cross_entropy(correction.unsqueeze(0), torch.tensor([organ_id]))
        total_dice_loss += loss
        count += 1

    if count > 0:
        return total_dice_loss / count
    return torch.tensor(0.0, requires_grad=True)


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'07_train_gnn_{modality}', config)

    set_seed(42)
    gnn_cfg = config.get('gnn', {})

    # Check dependencies
    pred_base = Path(f'outputs/predictions/{modality}/train')
    if not pred_base.exists():
        logger.error("Training predictions not found. Run script 03 with --split train first.")
        sys.exit(1)

    # Load training statistics (co-occurrence matrix)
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

    # Load manifests
    train_manifest_path = f'outputs/analysis/01_manifests/{modality}_train.json'
    val_manifest_path = f'outputs/analysis/01_manifests/{modality}_val.json'

    with open(train_manifest_path) as f:
        train_manifest = json.load(f)
    with open(val_manifest_path) as f:
        val_manifest = json.load(f)

    # Group by subject
    train_subjects = defaultdict(list)
    for e in train_manifest:
        train_subjects[e['subject_id']].append(e)
    val_subjects = defaultdict(list)
    for e in val_manifest:
        val_subjects[e['subject_id']].append(e)

    # Build graphs for all training patients
    logger.info("=== Building graphs for training patients ===")
    train_graphs = []

    for subject_id in sorted(train_subjects.keys()):
        pred_dir = pred_base / subject_id
        if not pred_dir.exists():
            continue

        preds, bn_maps, imgs, lbls, slice_nums = load_patient_data(
            pred_dir, train_subjects[subject_id], flip)

        nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
            preds, bn_maps, imgs, gnn_cfg, cooccurrence)

        if nodes.size(0) == 0:
            continue

        train_graphs.append({
            'nodes': nodes, 'intra_edges': intra_ei, 'intra_feats': intra_ef,
            'inter_edges': inter_ei, 'inter_feats': inter_ef,
            'metadata': metadata, 'labels': lbls, 'predictions': preds,
            'subject_id': subject_id,
        })

        logger.info(f"  {subject_id}: {nodes.size(0)} nodes, "
                    f"{intra_ei.size(1)} intra edges, {inter_ei.size(1)} inter edges")

    # Build validation graphs
    logger.info("=== Building graphs for validation patients ===")
    val_pred_base = Path(f'outputs/predictions/{modality}/val')
    val_graphs = []

    for subject_id in sorted(val_subjects.keys()):
        pred_dir = val_pred_base / subject_id
        if not pred_dir.exists():
            continue

        preds, bn_maps, imgs, lbls, slice_nums = load_patient_data(
            pred_dir, val_subjects[subject_id], flip)

        nodes, intra_ei, intra_ef, inter_ei, inter_ef, metadata = build_organ_graph(
            preds, bn_maps, imgs, gnn_cfg, cooccurrence)

        if nodes.size(0) == 0:
            continue

        val_graphs.append({
            'nodes': nodes, 'intra_edges': intra_ei, 'intra_feats': intra_ef,
            'inter_edges': inter_ei, 'inter_feats': inter_ef,
            'metadata': metadata, 'labels': lbls, 'predictions': preds,
            'subject_id': subject_id,
        })

    if not train_graphs:
        logger.error("No training graphs built. Check predictions exist.")
        sys.exit(1)

    # Initialize GNN
    node_dim = train_graphs[0]['nodes'].size(1)
    logger.info(f"Node feature dimension: {node_dim}")

    model = OrganGAT(config, node_feature_dim=node_dim)
    param_count = sum(p.numel() for p in model.parameters())
    logger.info(f"GNN parameters: {param_count:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=gnn_cfg.get('gnn_lr', 0.001))

    # Training loop
    gnn_epochs = gnn_cfg.get('gnn_epochs', 50)
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0

    ckpt_dir = Path(f'checkpoints/{modality}_organ_gat')
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Training GNN for {gnn_epochs} epochs on {len(train_graphs)} patients")

    for epoch in range(1, gnn_epochs + 1):
        model.train()
        epoch_loss = 0

        for graph in train_graphs:
            optimizer.zero_grad()

            corrections, attn_dict = model(
                graph['nodes'], graph['intra_edges'], graph['intra_feats'],
                graph['inter_edges'], graph['inter_feats'])

            loss = compute_gnn_loss(
                corrections, graph['metadata'], graph['predictions'],
                graph['labels'], gnn_cfg.get('graph_stride', 3))

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_graphs)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for graph in val_graphs:
                corrections, _ = model(
                    graph['nodes'], graph['intra_edges'], graph['intra_feats'],
                    graph['inter_edges'], graph['inter_feats'])
                loss = compute_gnn_loss(
                    corrections, graph['metadata'], graph['predictions'],
                    graph['labels'], gnn_cfg.get('graph_stride', 3))
                val_loss += loss.item()

        avg_val_loss = val_loss / max(len(val_graphs), 1)

        if epoch % 5 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'node_feature_dim': node_dim,
                'val_loss': best_val_loss,
            }, ckpt_dir / 'best_gnn.pt')
        else:
            patience_counter += 1

        if patience_counter >= patience:
            logger.info(f"Early stopping at epoch {epoch}")
            break

    # Save graph data for analysis
    torch.save({
        'train_graphs': [{k: v for k, v in g.items() if k != 'predictions'} for g in train_graphs],
        'val_graphs': [{k: v for k, v in g.items() if k != 'predictions'} for g in val_graphs],
    }, ckpt_dir / 'graph_data.pt')

    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()
    logger.info(f"GNN training complete. Best val loss: {best_val_loss:.4f}")


if __name__ == '__main__':
    main()
