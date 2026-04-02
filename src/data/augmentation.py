"""Medical image augmentation and corruption functions."""
import numpy as np
from scipy.ndimage import gaussian_filter


def apply_gaussian_noise(image: np.ndarray, severity: int) -> np.ndarray:
    """Add Gaussian noise at specified severity level."""
    sigma_map = {1: 0.02, 2: 0.05, 3: 0.1, 4: 0.15, 5: 0.2}
    sigma = sigma_map.get(severity, 0.1)
    noisy = image + np.random.normal(0, sigma, image.shape).astype(image.dtype)
    return np.clip(noisy, 0, 1)


def apply_gaussian_blur(image: np.ndarray, severity: int) -> np.ndarray:
    """Apply Gaussian blur at specified severity level."""
    sigma_map = {1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 3.0}
    sigma = sigma_map.get(severity, 1.5)
    return gaussian_filter(image, sigma=sigma)


def apply_brightness_shift(image: np.ndarray, severity: int) -> np.ndarray:
    """Apply brightness shift at specified severity level."""
    delta_map = {1: 0.05, 2: 0.10, 3: 0.15, 4: 0.20, 5: 0.25}
    delta = delta_map.get(severity, 0.15)
    return np.clip(image + delta, 0, 1)


def apply_contrast_change(image: np.ndarray, severity: int) -> np.ndarray:
    """Apply contrast change at specified severity level."""
    factor_map = {1: 0.8, 2: 0.6, 3: 0.5, 4: 0.4, 5: 0.3}
    factor = factor_map.get(severity, 0.5)
    mean = image.mean()
    return np.clip((image - mean) * factor + mean, 0, 1)


CORRUPTION_FUNCTIONS = {
    'gaussian_noise': apply_gaussian_noise,
    'gaussian_blur': apply_gaussian_blur,
    'brightness': apply_brightness_shift,
    'contrast': apply_contrast_change,
}


def apply_corruption(image: np.ndarray, corruption_type: str, severity: int) -> np.ndarray:
    """Apply a corruption of given type and severity."""
    fn = CORRUPTION_FUNCTIONS[corruption_type]
    return fn(image, severity)
