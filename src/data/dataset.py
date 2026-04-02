"""Dataset class with 2.5D loading for abdominal segmentation."""
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path


class AbdominalDataset(Dataset):
    """
    2.5D abdominal segmentation dataset.

    Loads a window of adjacent slices (default 5) centered on each target slice.
    Boundary slices use reflection padding.
    """

    def __init__(self, manifest_path: str, config: dict, augment: bool = False,
                 stride: int = 1, flip_horizontal: bool = False):
        with open(manifest_path, 'r') as f:
            self.manifest = json.load(f)

        self.config = config
        self.augment = augment
        self.flip_horizontal = flip_horizontal
        self.window_size = config.get('preprocessing', {}).get('window_size', 5)
        self.half_window = self.window_size // 2

        # Group slices by subject for 2.5D context
        self.subjects = {}
        for entry in self.manifest:
            subj = entry['subject_id']
            if subj not in self.subjects:
                self.subjects[subj] = []
            self.subjects[subj].append(entry)

        # Sort slices within each subject by slice number
        for subj in self.subjects:
            self.subjects[subj].sort(key=lambda x: x['slice_num'])

        # Build index: list of (subject_id, position_in_subject_list)
        self.index = []
        for subj, slices in self.subjects.items():
            for i in range(0, len(slices), stride):
                self.index.append((subj, i))

    def __len__(self):
        return len(self.index)

    def _load_slice(self, path: str) -> tuple:
        """Load a single .npz file, return (image, label)."""
        data = np.load(path)
        image = data['image'].astype(np.float32)
        label = data['label'].astype(np.int64)
        if self.flip_horizontal:
            image = np.flip(image, axis=1).copy()
            label = np.flip(label, axis=1).copy()
        return image, label

    def __getitem__(self, idx):
        subj, pos = self.index[idx]
        slices = self.subjects[subj]
        n_slices = len(slices)

        # Load center slice
        center_path = slices[pos]['path']
        center_image, center_label = self._load_slice(center_path)

        # Build 2.5D window with reflection padding at boundaries
        images = []
        for offset in range(-self.half_window, self.half_window + 1):
            slice_idx = pos + offset
            # Reflection padding
            if slice_idx < 0:
                slice_idx = -slice_idx
            elif slice_idx >= n_slices:
                slice_idx = 2 * (n_slices - 1) - slice_idx
            slice_idx = max(0, min(n_slices - 1, slice_idx))

            img, _ = self._load_slice(slices[slice_idx]['path'])
            images.append(img)

        # Stack to (window_size, H, W)
        image_stack = np.stack(images, axis=0)

        # Apply augmentations
        if self.augment:
            image_stack, center_label = self._augment(image_stack, center_label)

        return (
            torch.from_numpy(image_stack).float(),
            torch.from_numpy(center_label).long(),
            {'subject_id': subj, 'slice_num': slices[pos]['slice_num'], 'path': center_path}
        )

    def _augment(self, images: np.ndarray, label: np.ndarray):
        """Apply data augmentations to image stack and label."""
        aug_cfg = self.config.get('training', {}).get('augmentation', {})

        # Horizontal flip
        if aug_cfg.get('horizontal_flip', False) and np.random.random() > 0.5:
            images = np.flip(images, axis=2).copy()
            label = np.flip(label, axis=1).copy()

        # Vertical flip
        if aug_cfg.get('vertical_flip', False) and np.random.random() > 0.5:
            images = np.flip(images, axis=1).copy()
            label = np.flip(label, axis=0).copy()

        # Rotation
        rot_deg = aug_cfg.get('rotation_degrees', 0)
        if rot_deg > 0 and np.random.random() > 0.5:
            from scipy.ndimage import rotate
            angle = np.random.uniform(-rot_deg, rot_deg)
            for i in range(images.shape[0]):
                images[i] = rotate(images[i], angle, reshape=False, order=1, mode='reflect')
            label = rotate(label, angle, reshape=False, order=0, mode='reflect')

        # Brightness jitter
        bj = aug_cfg.get('brightness_jitter', 0)
        if bj > 0:
            delta = np.random.uniform(-bj, bj)
            images = np.clip(images + delta, 0, 1)

        # Contrast jitter
        cj = aug_cfg.get('contrast_jitter', 0)
        if cj > 0:
            factor = np.random.uniform(1 - cj, 1 + cj)
            mean = images.mean()
            images = np.clip((images - mean) * factor + mean, 0, 1)

        # Gaussian noise
        noise_std = aug_cfg.get('gaussian_noise_std', 0)
        if noise_std > 0:
            noise = np.random.normal(0, noise_std, images.shape).astype(np.float32)
            images = np.clip(images + noise, 0, 1)

        return images, label
