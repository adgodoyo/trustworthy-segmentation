"""Evidential Deep Learning loss functions."""
import torch
import torch.nn.functional as F


def edl_ce_loss(alpha, target_onehot):
    """Expected cross-entropy loss under Dirichlet."""
    S = alpha.sum(dim=1, keepdim=True)
    device = alpha.device
    if device.type == 'mps':
        ce = (target_onehot.cpu() * (torch.digamma(S.cpu()) - torch.digamma(alpha.cpu()))).to(device)
    else:
        ce = target_onehot * (torch.digamma(S) - torch.digamma(alpha))
    return ce.sum(dim=1).mean()


def kl_divergence(alpha, target_onehot, num_classes):
    """KL divergence between Dirichlet posterior and uniform prior."""
    alpha_tilde = target_onehot + (1 - target_onehot) * (alpha - 1) + 1
    S_tilde = alpha_tilde.sum(dim=1, keepdim=True)
    device = alpha.device

    if device.type == 'mps':
        a_t_cpu = alpha_tilde.cpu()
        s_t_cpu = S_tilde.cpu()
        kl = (
            torch.lgamma(s_t_cpu) - torch.lgamma(torch.tensor(float(num_classes)))
            - torch.lgamma(a_t_cpu).sum(dim=1, keepdim=True)
            + ((a_t_cpu - 1) * (torch.digamma(a_t_cpu) - torch.digamma(s_t_cpu))).sum(dim=1, keepdim=True)
        ).to(device)
    else:
        kl = (
            torch.lgamma(S_tilde) - torch.lgamma(torch.tensor(float(num_classes), device=device))
            - torch.lgamma(alpha_tilde).sum(dim=1, keepdim=True)
            + ((alpha_tilde - 1) * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde))).sum(dim=1, keepdim=True)
        )
    return kl.mean()


def dice_loss(probs, target_onehot, class_weights=None):
    """Soft Dice loss computed from expected probabilities."""
    dims = (0,) + tuple(range(2, probs.ndim))
    intersection = (probs * target_onehot).sum(dim=dims)
    cardinality = (probs + target_onehot).sum(dim=dims)
    dice = (2.0 * intersection + 1e-6) / (cardinality + 1e-6)
    if class_weights is not None:
        dice = dice * class_weights
    return 1.0 - dice.mean()


class EvidentialLoss(torch.nn.Module):
    """Combined evidential loss: Dice + EDL CE + KL divergence."""

    def __init__(self, config: dict, class_weights=None):
        super().__init__()
        loss_cfg = config.get('training', {}).get('loss', {})
        self.dice_weight = loss_cfg.get('dice_weight', 1.0)
        self.ce_weight = loss_cfg.get('ce_weight', 0.5)
        self.kl_weight = loss_cfg.get('kl_weight', 0.1)
        self.edl_annealing_epochs = config.get('model', {}).get('edl_annealing_epochs', 10)
        self.num_classes = config.get('classes', {}).get('num_classes', 8)

        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.class_weights = None

    def forward(self, output: dict, target: torch.Tensor, epoch: int = 0):
        alpha = output['alpha']
        probs = output['probs']
        target_onehot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()

        l_dice = dice_loss(probs, target_onehot, self.class_weights)
        l_ce = edl_ce_loss(alpha, target_onehot)
        annealing_coeff = min(1.0, epoch / max(1, self.edl_annealing_epochs))
        l_kl = kl_divergence(alpha, target_onehot, self.num_classes)

        total = (
            self.dice_weight * l_dice
            + self.ce_weight * l_ce
            + self.kl_weight * annealing_coeff * l_kl
        )

        return {
            'total': total,
            'dice': l_dice,
            'ce': l_ce,
            'kl': l_kl,
            'annealing_coeff': annealing_coeff,
        }
