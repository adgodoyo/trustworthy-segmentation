#!/usr/bin/env python3
"""Script 10: Distribution shift experiments."""
import sys
import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging
from src.utils.reproducibility import set_seed, get_device
from src.utils.visualization import setup_style, save_fig, ORGAN_NAMES
from src.data.dataset import AbdominalDataset
from src.data.augmentation import apply_corruption
from src.models.unet import EvidentialUNet
from src.evaluation.metrics import dice_coefficient, mean_dice
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'10_shift_{modality}', config)

    set_seed(42)
    device = get_device()

    Path('outputs/analysis').mkdir(parents=True, exist_ok=True)
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)

    # Load model
    ckpt_path = f'checkpoints/{modality}_evidential_unet/best_model.pt'
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = EvidentialUNet(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load flip decision
    flip = False
    flip_path = Path('outputs/analysis/00_flip_decision.json')
    if flip_path.exists():
        with open(flip_path) as f:
            fd = json.load(f)
        if fd.get('flip_ct') and 'ct' in modality:
            flip = True

    # Load test dataset
    manifest_path = f'outputs/analysis/01_manifests/{modality}_test.json'
    dataset = AbdominalDataset(manifest_path, config, augment=False, stride=1, flip_horizontal=flip)

    shift_cfg = config.get('shift', {})
    corruption_types = shift_cfg.get('corruption_types', ['gaussian_noise', 'gaussian_blur', 'brightness', 'contrast'])
    severities = shift_cfg.get('severity_levels', [1, 2, 3, 4, 5])

    all_results = []

    # 1. Clean baseline
    logger.info("=== Clean baseline ===")
    clean_dices = []
    clean_epistemic = []

    with torch.no_grad():
        for idx in range(len(dataset)):
            images, labels, meta = dataset[idx]
            output = model(images.unsqueeze(0).to(device))
            seg = output['segmentation'][0].cpu().numpy()
            gt = labels.numpy()
            d = dice_coefficient(seg, gt)
            md = mean_dice(d)
            clean_dices.append(md)
            if 'epistemic' in output:
                clean_epistemic.append(float(output['epistemic'].mean().cpu()))

    logger.info(f"  Clean: mean Dice={np.mean(clean_dices):.3f}, mean epistemic={np.mean(clean_epistemic):.4f}")

    all_results.append({
        'corruption': 'clean', 'severity': 0,
        'mean_dice': float(np.mean(clean_dices)),
        'std_dice': float(np.std(clean_dices)),
        'mean_epistemic': float(np.mean(clean_epistemic)),
    })

    # 2. Synthetic corruptions
    logger.info("=== Synthetic corruptions ===")
    for corruption in corruption_types:
        for severity in severities:
            dices = []
            epistemics = []

            with torch.no_grad():
                for idx in range(len(dataset)):
                    images, labels, meta = dataset[idx]

                    # Apply corruption to all channels
                    corrupted = images.numpy().copy()
                    for c in range(corrupted.shape[0]):
                        corrupted[c] = apply_corruption(corrupted[c], corruption, severity)

                    corrupted_tensor = torch.from_numpy(corrupted).unsqueeze(0).float().to(device)
                    output = model(corrupted_tensor)

                    seg = output['segmentation'][0].cpu().numpy()
                    gt = labels.numpy()
                    d = dice_coefficient(seg, gt)
                    dices.append(mean_dice(d))
                    if 'epistemic' in output:
                        epistemics.append(float(output['epistemic'].mean().cpu()))

            result = {
                'corruption': corruption, 'severity': severity,
                'mean_dice': float(np.mean(dices)),
                'std_dice': float(np.std(dices)),
                'mean_epistemic': float(np.mean(epistemics)) if epistemics else 0,
            }
            all_results.append(result)
            logger.info(f"  {corruption} sev={severity}: Dice={result['mean_dice']:.3f}, "
                       f"epistemic={result['mean_epistemic']:.4f}")

    # 3. Cross-modality experiment
    logger.info("=== Cross-modality experiment ===")
    other_modality = 'mr_256' if 'ct' in modality else 'ct_256'
    other_manifest = f'outputs/analysis/01_manifests/{other_modality}_test.json'

    if Path(other_manifest).exists():
        # For cross-modality, always flip (CT model on MR or vice versa)
        cross_dataset = AbdominalDataset(other_manifest, config, augment=False, stride=1, flip_horizontal=True)

        cross_dices = []
        cross_epistemics = []

        with torch.no_grad():
            for idx in range(len(cross_dataset)):
                images, labels, meta = cross_dataset[idx]
                output = model(images.unsqueeze(0).to(device))
                seg = output['segmentation'][0].cpu().numpy()
                gt = labels.numpy()
                d = dice_coefficient(seg, gt)
                cross_dices.append(mean_dice(d))
                if 'epistemic' in output:
                    cross_epistemics.append(float(output['epistemic'].mean().cpu()))

        result = {
            'corruption': f'cross_modality_{other_modality}',
            'severity': 6,  # beyond synthetic
            'mean_dice': float(np.mean(cross_dices)),
            'std_dice': float(np.std(cross_dices)),
            'mean_epistemic': float(np.mean(cross_epistemics)) if cross_epistemics else 0,
        }
        all_results.append(result)
        logger.info(f"  Cross-modality ({other_modality}): Dice={result['mean_dice']:.3f}")

    # Save results
    df = pd.DataFrame(all_results)
    df.to_csv('outputs/analysis/10_shift_results.csv', index=False)

    # Plot: multi-panel shift spectrum
    setup_style()
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=False)

    for corruption in corruption_types:
        cdf = df[df['corruption'] == corruption]
        if len(cdf) == 0:
            continue
        axes[0].plot(cdf['severity'], cdf['mean_dice'], 'o-', label=corruption)
        axes[1].plot(cdf['severity'], cdf['mean_epistemic'], 'o-', label=corruption)

    # Add clean baseline
    axes[0].axhline(all_results[0]['mean_dice'], color='black', linestyle='--', label='Clean', alpha=0.5)
    axes[1].axhline(all_results[0]['mean_epistemic'], color='black', linestyle='--', label='Clean', alpha=0.5)

    axes[0].set_ylabel('Mean Dice')
    axes[0].set_title('Segmentation Quality Under Distribution Shift')
    axes[0].legend()
    axes[0].set_xlabel('Corruption Severity')

    axes[1].set_ylabel('Mean Epistemic Uncertainty')
    axes[1].set_title('Uncertainty Response to Distribution Shift')
    axes[1].legend()
    axes[1].set_xlabel('Corruption Severity')

    save_fig(fig, 'outputs/figures/10_shift_spectrum.png')

    # Cross-modality figure
    cross_rows = df[df['corruption'].str.contains('cross_modality')]
    if len(cross_rows) > 0:
        fig, ax = plt.subplots(figsize=(8, 5))
        categories = ['Clean', f'Cross-modality\n({other_modality})']
        dice_vals = [all_results[0]['mean_dice'], cross_rows.iloc[0]['mean_dice']]
        colors = ['#2ecc71', '#e74c3c']
        ax.bar(categories, dice_vals, color=colors)
        ax.set_ylabel('Mean Dice')
        ax.set_title('Cross-Modality Generalization')
        ax.set_ylim(0, 1)
        save_fig(fig, 'outputs/figures/10_crossmodality_results.png')

    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()
    logger.info("Distribution shift analysis complete")


if __name__ == '__main__':
    main()
