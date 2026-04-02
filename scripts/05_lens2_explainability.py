#!/usr/bin/env python3
"""Script 05: Lens 2 - Grad-CAM explainability and grounding analysis."""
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
from src.utils.visualization import setup_style, save_fig, ORGAN_NAMES, ORGAN_COLORS
from src.data.dataset import AbdominalDataset
from src.models.unet import EvidentialUNet
from src.lenses.lens2_explainability import GradCAM, compute_grounding_decomposition
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm


def main():
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'05_lens2_{modality}', config)

    set_seed(42)
    device = get_device()

    # Load model
    ckpt_path = f'checkpoints/{modality}_evidential_unet/best_model.pt'
    if not Path(ckpt_path).exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = EvidentialUNet(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Setup Grad-CAM on last encoder block
    target_layer = model.encoder.layer4
    gradcam = GradCAM(model, target_layer)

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

    Path('outputs/analysis').mkdir(parents=True, exist_ok=True)
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)

    all_grounding = []
    example_data = []
    percentile = config.get('explainability', {}).get('activation_percentile', 50)

    logger.info(f"Computing Grad-CAM for {len(dataset)} test slices")

    for idx in tqdm(range(len(dataset)), desc="Grad-CAM"):
        images, labels, meta = dataset[idx]
        images_batch = images.unsqueeze(0).to(device)
        images_batch.requires_grad_(True)

        # Get prediction first
        with torch.no_grad():
            output = model(images_batch)
            seg = output['segmentation'][0].cpu().numpy()

        gt = labels.numpy()

        # For each predicted organ, compute Grad-CAM
        unique_organs = [o for o in np.unique(seg) if o > 0]

        for organ_class in unique_organs:
            organ_mask = (seg == organ_class)

            try:
                model.zero_grad()
                cam = gradcam.compute(images_batch, organ_class, organ_mask)
            except Exception as e:
                continue

            decomp = compute_grounding_decomposition(cam, seg, organ_class, percentile)

            # Compute Dice for this organ
            gt_mask = gt == organ_class
            intersection = (organ_mask & gt_mask).sum()
            organ_dice = (2 * intersection) / (organ_mask.sum() + gt_mask.sum() + 1e-8)

            row = {
                'subject_id': meta['subject_id'],
                'slice_num': meta['slice_num'],
                'organ_id': organ_class,
                'organ_name': ORGAN_NAMES.get(organ_class, str(organ_class)),
                'target_attention': decomp['target_attention'],
                'contextual_attention': decomp['contextual_attention'],
                'background_attention': decomp['background_attention'],
                'dice': float(organ_dice),
            }
            all_grounding.append(row)

            # Save examples
            if len(example_data) < 8:
                example_data.append({
                    'image': images[2].numpy(),  # center slice
                    'seg': seg,
                    'cam': cam,
                    'organ_class': organ_class,
                    'decomp': decomp,
                    'meta': meta,
                })

    # Save grounding CSV
    df = pd.DataFrame(all_grounding)
    df.to_csv('outputs/analysis/05_grounding_per_organ.csv', index=False)
    logger.info(f"Saved grounding stats for {len(df)} organ instances")

    # Per-organ average attention decomposition
    setup_style()
    if len(df) > 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        organs = sorted(df['organ_id'].unique())
        organ_names = [ORGAN_NAMES.get(o, str(o)) for o in organs]

        target_means = [df[df['organ_id'] == o]['target_attention'].mean() for o in organs]
        context_means = [df[df['organ_id'] == o]['contextual_attention'].mean() for o in organs]
        bg_means = [df[df['organ_id'] == o]['background_attention'].mean() for o in organs]

        x = np.arange(len(organs))
        width = 0.25
        ax.bar(x - width, target_means, width, label='Target', color='#2ecc71')
        ax.bar(x, context_means, width, label='Contextual', color='#3498db')
        ax.bar(x + width, bg_means, width, label='Background', color='#e74c3c')
        ax.set_xticks(x)
        ax.set_xticklabels(organ_names, rotation=45, ha='right')
        ax.set_ylabel('Attention Fraction')
        ax.set_title('Grad-CAM Attention Decomposition by Organ')
        ax.legend()
        save_fig(fig, 'outputs/figures/05_attention_decomposition_barplot.png')

    # Background attention vs Dice
    if len(df) > 0:
        fig, ax = plt.subplots(figsize=(8, 6))
        for organ_id in sorted(df['organ_id'].unique()):
            odf = df[df['organ_id'] == organ_id]
            ax.scatter(odf['background_attention'], odf['dice'],
                      label=ORGAN_NAMES.get(organ_id, str(organ_id)),
                      color=ORGAN_COLORS.get(organ_id, '#333'), alpha=0.4, s=20)
        ax.set_xlabel('Background Attention Fraction')
        ax.set_ylabel('Dice Score')
        ax.set_title('Background Attention vs Segmentation Quality')
        ax.legend(fontsize=8)
        save_fig(fig, 'outputs/figures/05_background_attention_vs_dice.png')

    # Grad-CAM examples
    if example_data:
        n_examples = min(4, len(example_data))
        fig, axes = plt.subplots(n_examples, 3, figsize=(12, 4 * n_examples))
        if n_examples == 1:
            axes = axes[np.newaxis, :]

        for i in range(n_examples):
            ex = example_data[i]
            axes[i, 0].imshow(ex['image'], cmap='gray')
            axes[i, 0].set_title(f"Image (organ {ORGAN_NAMES.get(ex['organ_class'], ex['organ_class'])})")
            axes[i, 1].imshow(ex['seg'], cmap='tab10', vmin=0, vmax=7)
            axes[i, 1].set_title('Segmentation')
            axes[i, 2].imshow(ex['image'], cmap='gray', alpha=0.5)
            axes[i, 2].imshow(ex['cam'], cmap='jet', alpha=0.5)
            axes[i, 2].set_title(f"Grad-CAM (bg={ex['decomp']['background_attention']:.2f})")
            for j in range(3):
                axes[i, j].axis('off')

        save_fig(fig, 'outputs/figures/05_gradcam_examples.png')

    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()
    logger.info("Lens 2 analysis complete")


if __name__ == '__main__':
    main()
