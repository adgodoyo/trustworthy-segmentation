#!/usr/bin/env python3
"""Script 02: Train 2.5D Evidential U-Net."""
import sys
import json
import time
import shutil
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import get_config
from src.utils.logging_utils import setup_logging, log_metrics
from src.utils.reproducibility import set_seed, get_device
from src.data.dataset import AbdominalDataset
from src.models.unet import EvidentialUNet
from src.models.evidential_head import EvidentialLoss
from src.evaluation.metrics import dice_coefficient, mean_dice
from tqdm import tqdm


def check_dependencies():
    required = [
        'outputs/analysis/01_manifests',
    ]
    missing = [f for f in required if not Path(f).exists()]
    if missing:
        print(f"Missing dependencies: {missing}")
        print("Run scripts 00 and 01 first.")
        sys.exit(1)


def evaluate(model, dataloader, criterion, device, epoch=0):
    """Run evaluation on a dataloader."""
    model.eval()
    all_dice = []
    total_loss = 0
    n_batches = 0

    with torch.no_grad():
        for images, labels, meta in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            output = model(images)
            loss = criterion(output, labels, epoch)
            total_loss += loss['total'].item()
            n_batches += 1

            # Per-class Dice
            pred = output['segmentation'].cpu().numpy()
            gt = labels.cpu().numpy()
            for b in range(pred.shape[0]):
                d = dice_coefficient(pred[b], gt[b])
                all_dice.append(d)

    # Average per-class Dice
    avg_dice = {}
    for c in range(8):
        vals = [d[c] for d in all_dice if c in d]
        avg_dice[c] = float(np.mean(vals)) if vals else 0.0

    return {
        'loss': total_loss / max(n_batches, 1),
        'dice_per_class': avg_dice,
        'dice_mean': mean_dice(avg_dice),
    }


def main():
    check_dependencies()
    config = get_config()
    modality = config.get('modality', 'ct_256')
    logger = setup_logging(f'02_train_{modality}', config)

    set_seed(config.get('training', {}).get('seed', 42))
    device = get_device()
    logger.info(f"Device: {device}")
    logger.info(f"Modality: {modality}")

    # Load flip decision
    flip = False
    flip_path = Path('outputs/analysis/00_flip_decision.json')
    if flip_path.exists():
        with open(flip_path) as f:
            flip_decision = json.load(f)
        if flip_decision.get('flip_ct') and 'ct' in modality:
            flip = True
            logger.info("Applying horizontal flip to CT data")

    # Load datasets
    train_manifest = f'outputs/analysis/01_manifests/{modality}_train.json'
    val_manifest = f'outputs/analysis/01_manifests/{modality}_val.json'

    stride = config.get('preprocessing', {}).get('stride', 3)

    train_dataset = AbdominalDataset(train_manifest, config, augment=True, stride=stride, flip_horizontal=flip)
    val_dataset = AbdominalDataset(val_manifest, config, augment=False, stride=1, flip_horizontal=flip)

    batch_size = config.get('training', {}).get('batch_size', 16)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                             num_workers=0, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=0, pin_memory=True)

    logger.info(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    # Load class weights
    weights_path = f'outputs/analysis/01_class_weights_{modality}.pt'
    class_weights = None
    if Path(weights_path).exists():
        class_weights = torch.load(weights_path, weights_only=True).to(device)
        logger.info(f"Class weights loaded: {class_weights}")

    # Build model
    model = EvidentialUNet(config).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {param_count:,}")

    # Loss and optimizer
    criterion = EvidentialLoss(config, class_weights).to(device)

    lr = config.get('training', {}).get('learning_rate', 0.001)
    wd = config.get('training', {}).get('weight_decay', 0.0001)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    epochs = config.get('training', {}).get('epochs', 150)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Checkpoint dir
    ckpt_dir = Path(f'checkpoints/{modality}_evidential_unet')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2('configs/default.yaml', ckpt_dir / 'training_config.yaml')

    # Training loop
    best_dice = 0.0
    patience_counter = 0
    patience = config.get('training', {}).get('early_stopping_patience', 20)
    log_interval = config.get('logging', {}).get('log_interval_batches', 50)
    ckpt_interval = config.get('logging', {}).get('checkpoint_interval_epochs', 10)

    logger.info(f"Starting training for {epochs} epochs")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0
        epoch_dice_sum = 0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for batch_idx, (images, labels, meta) in enumerate(pbar):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            output = model(images)
            losses = criterion(output, labels, epoch)
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += losses['total'].item()
            n_batches += 1

            # Batch Dice
            with torch.no_grad():
                pred = output['segmentation'].cpu().numpy()
                gt = labels.cpu().numpy()
                batch_dice = np.mean([mean_dice(dice_coefficient(pred[b], gt[b])) for b in range(pred.shape[0])])
                epoch_dice_sum += batch_dice

            pbar.set_postfix({'loss': f"{losses['total'].item():.4f}", 'dice': f"{batch_dice:.3f}"})

            if (batch_idx + 1) % log_interval == 0:
                log_metrics(logger, 'batch', epoch=epoch, batch=batch_idx+1,
                           loss=losses['total'].item(), dice=batch_dice)

        scheduler.step()

        avg_train_loss = epoch_loss / max(n_batches, 1)
        avg_train_dice = epoch_dice_sum / max(n_batches, 1)

        # Validation
        val_results = evaluate(model, val_loader, criterion, device, epoch)

        logger.info(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}, train_dice={avg_train_dice:.3f}, "
                    f"val_loss={val_results['loss']:.4f}, val_dice={val_results['dice_mean']:.3f}")

        log_metrics(logger, 'val_epoch', epoch=epoch,
                   train_loss=avg_train_loss, val_loss=val_results['loss'],
                   val_dice_mean=val_results['dice_mean'],
                   val_dice_per_class=val_results['dice_per_class'])

        # Checkpointing
        if val_results['dice_mean'] > best_dice:
            best_dice = val_results['dice_mean']
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': best_dice,
                'config': config,
            }, ckpt_dir / 'best_model.pt')
            logger.info(f"  New best model saved (Dice={best_dice:.4f})")
        else:
            patience_counter += 1

        if epoch % ckpt_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_dice': val_results['dice_mean'],
            }, ckpt_dir / f'epoch_{epoch}.pt')

        # Early stopping
        if patience_counter >= patience:
            logger.info(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    logger.info(f"Training complete. Best val Dice: {best_dice:.4f}")

    # Write completion marker
    marker = Path(logger.log_dir) / 'COMPLETED'
    marker.touch()


if __name__ == '__main__':
    main()
