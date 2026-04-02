"""Lens 2: Grad-CAM explainability and grounding analysis."""
import torch
import torch.nn.functional as F
import numpy as np


class GradCAM:
    """Grad-CAM for segmentation models."""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        # Register hooks
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def compute(self, input_tensor, organ_class, organ_mask=None):
        """
        Compute Grad-CAM for a specific organ class.

        Args:
            input_tensor: (1, C, H, W) model input
            organ_class: int, target organ class
            organ_mask: optional (H, W) binary mask of the organ

        Returns:
            cam: (H, W) Grad-CAM heatmap, normalized to [0, 1]
        """
        self.model.zero_grad()
        output = self.model(input_tensor)
        probs = output['probs']

        # Target: mean probability for this class
        if organ_mask is not None:
            mask_tensor = torch.from_numpy(organ_mask).bool().to(probs.device)
            target = probs[0, organ_class][mask_tensor].mean()
        else:
            target = probs[0, organ_class].mean()

        target.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            return np.zeros((input_tensor.shape[2], input_tensor.shape[3]))

        # Global average pool gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H', W')
        cam = F.relu(cam)

        # Upsample to input size
        cam = F.interpolate(cam, size=(input_tensor.shape[2], input_tensor.shape[3]),
                           mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalize
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam


def compute_grounding_decomposition(cam, pred_segmentation, organ_class, percentile=50):
    """
    Decompose Grad-CAM activation into target, contextual, and background attention.

    Args:
        cam: (H, W) Grad-CAM heatmap
        pred_segmentation: (H, W) predicted segmentation
        organ_class: int, target organ
        percentile: top X% of activation to consider

    Returns:
        dict with target_attention, contextual_attention, background_attention
    """
    threshold = np.percentile(cam, 100 - percentile)
    active = cam >= threshold

    if active.sum() == 0:
        return {'target_attention': 0.0, 'contextual_attention': 0.0, 'background_attention': 1.0}

    target_mask = pred_segmentation == organ_class
    other_organ_mask = (pred_segmentation > 0) & (pred_segmentation != organ_class)
    background_mask = pred_segmentation == 0

    active_sum = active.sum()
    target_attention = (active & target_mask).sum() / active_sum
    contextual_attention = (active & other_organ_mask).sum() / active_sum
    background_attention = (active & background_mask).sum() / active_sum

    return {
        'target_attention': float(target_attention),
        'contextual_attention': float(contextual_attention),
        'background_attention': float(background_attention),
    }
