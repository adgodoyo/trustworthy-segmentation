"""Plotting utilities with consistent styling."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

ORGAN_COLORS = {
    0: "#2d2d2d",   # Background
    1: "#e74c3c",   # Liver
    2: "#2ecc71",   # Right Kidney
    3: "#1abc9c",   # Left Kidney
    4: "#3498db",   # Spleen
    5: "#f1c40f",   # Pancreas
    6: "#9b59b6",   # Gallbladder
    7: "#e67e22",   # Stomach
}

ORGAN_NAMES = {
    0: "Background", 1: "Liver", 2: "Right Kidney", 3: "Left Kidney",
    4: "Spleen", 5: "Pancreas", 6: "Gallbladder", 7: "Stomach"
}


def setup_style():
    """Set consistent matplotlib style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'figure.figsize': (10, 6),
        'figure.dpi': 150,
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 12,
    })


def save_fig(fig, path: str, tight=True):
    """Save figure with consistent settings."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def label_to_rgb(label: np.ndarray) -> np.ndarray:
    """Convert label mask to RGB image using organ colors."""
    rgb = np.zeros((*label.shape, 3), dtype=np.uint8)
    for cls_id, color_hex in ORGAN_COLORS.items():
        r = int(color_hex[1:3], 16)
        g = int(color_hex[3:5], 16)
        b = int(color_hex[5:7], 16)
        mask = label == cls_id
        rgb[mask] = [r, g, b]
    return rgb
