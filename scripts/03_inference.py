#!/usr/bin/env python3
"""Script 03: Run inference on all splits, save predictions and embeddings."""
import sys
import json
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.utils.reproducibility import set_seed, get_device
from src.data.dataset import AbdominalDataset
from src.models.unet import EvidentialUNet
from src.evaluation.metrics import dice_coefficient, mean_dice
from tqdm import tqdm
from skimage.measure import perimeter as measure_perimeter


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    split = config.get('split', 'test')
    logger = setup_logging(f'03_inference_{modality}_{split}', config)

    set_seed(config.get('training', {}).get('seed', 42))
    device = get_device()
    logger.info(f"Device: {device}, Modality: {modality}, Split: {split}")

    # Load model
    ckpt_path = config.get('checkpoint', f'checkpoints/{modality}_evidential_unet/best_model.pt')
    if not Path(ckpt_path).exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = EvidentialUNet(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    logger.info(f"Model loaded from {ckpt_path} (epoch {checkpoint.get('epoch', '?')})")

    # Load flip decision
    flip = False
    flip_path = Path('outputs/analysis/00_flip_decision.json')
    if flip_path.exists():
        with open(flip_path) as f:
            flip_decision = json.load(f)
        if flip_decision.get('flip_ct') and 'ct' in modality:
            flip = True

    # Load dataset (no stride, no augmentation for inference)
    manifest_path = f'outputs/analysis/01_manifests/{modality}_{split}.json'
    dataset = AbdominalDataset(manifest_path, config, augment=False, stride=1, flip_horizontal=flip)

    # Output directory
    out_base = Path(f'outputs/predictions/{modality}/{split}')

    # Group by subject for organized output
    subject_data = defaultdict(lambda: {'slices': [], 'metrics': []})

    logger.info(f"Running inference on {len(dataset)} slices")

    save_predictions = config.get('logging', {}).get('save_predictions', True)

    with torch.no_grad():
        for idx in tqdm(range(len(dataset)), desc=f"Inference {split}"):
            images, labels, meta = dataset[idx]
            subject_id = meta['subject_id']
            slice_num = meta['slice_num']

            images_batch = images.unsqueeze(0).to(device)
            output = model(images_batch)

            seg = output['segmentation'][0].cpu().numpy()
            probs = output['probs'][0].cpu().numpy()
            gt = labels.numpy()

            # Dice metrics
            d = dice_coefficient(seg, gt)
            md = mean_dice(d)

            slice_metrics = {
                'slice_num': slice_num,
                'dice_per_class': {str(k): v for k, v in d.items()},
                'dice_mean': md,
            }
            subject_data[subject_id]['metrics'].append(slice_metrics)

            if save_predictions:
                subj_dir = out_base / subject_id
                subj_dir.mkdir(parents=True, exist_ok=True)

                np.save(subj_dir / f'slice_{slice_num:03d}_segmentation.npy', seg.astype(np.uint8))
                np.save(subj_dir / f'slice_{slice_num:03d}_probs.npy', probs.astype(np.float16))

                if 'epistemic' in output:
                    ep = output['epistemic'][0].cpu().numpy()
                    np.save(subj_dir / f'slice_{slice_num:03d}_epistemic.npy', ep.astype(np.float16))

                if 'aleatoric' in output:
                    al = output['aleatoric'][0].cpu().numpy()
                    np.save(subj_dir / f'slice_{slice_num:03d}_aleatoric.npy', al.astype(np.float16))

                if 'bottleneck_spatial' in output:
                    bn = output['bottleneck_spatial'][0].cpu().numpy()
                    np.save(subj_dir / f'slice_{slice_num:03d}_bottleneck.npy', bn.astype(np.float16))

            # Organ summaries for GNN
            organ_summary = {}
            for organ_id in range(1, 8):
                mask = seg == organ_id
                area = int(mask.sum())
                if area == 0:
                    continue
                ys, xs = np.where(mask)
                try:
                    perim = measure_perimeter(mask.astype(np.uint8))
                    compactness = (4 * np.pi * area) / (perim ** 2 + 1e-6)
                except Exception:
                    compactness = 0.0

                summary = {
                    'area': area,
                    'centroid_x': float(xs.mean()),
                    'centroid_y': float(ys.mean()),
                    'compactness': float(compactness),
                    'mean_intensity': float(images[2].numpy()[mask].mean()),  # center slice
                }

                if 'epistemic' in output:
                    ep = output['epistemic'][0, 0].cpu().numpy()
                    summary['mean_epistemic'] = float(ep[mask].mean())
                if 'aleatoric' in output:
                    al = output['aleatoric'][0, 0].cpu().numpy()
                    summary['mean_aleatoric'] = float(al[mask].mean())
                if 'probs' in output:
                    summary['mean_prob'] = float(probs[organ_id][mask].mean())

                organ_summary[str(organ_id)] = summary

            subject_data[subject_id]['slices'].append({
                'slice_num': slice_num,
                'organs': organ_summary,
            })

    # Save per-subject summaries
    for subject_id, data in subject_data.items():
        subj_dir = out_base / subject_id
        subj_dir.mkdir(parents=True, exist_ok=True)

        with open(subj_dir / 'metrics.json', 'w') as f:
            json.dump(data['metrics'], f, indent=2)

        with open(subj_dir / 'organ_summaries.json', 'w') as f:
            json.dump(data['slices'], f, indent=2)

        # Log subject summary
        all_dice = [m['dice_mean'] for m in data['metrics']]
        logger.info(f"  {subject_id}: {len(all_dice)} slices, mean Dice={np.mean(all_dice):.3f}")

    # Write completion marker
    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()

    logger.info(f"Inference complete for {modality}/{split}")


if __name__ == '__main__':
    main()
