"""Multi-lens disagreement analysis."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def collect_trust_signals(lens1_scores, lens2_scores, lens3_scores, lens4_scores=None):
    """
    Collect trust signals from all lenses into a unified matrix.

    Each input is a list of dicts with organ-level trust scores.
    Returns (N, 4) array of trust scores and metadata.
    """
    signals = []
    for i in range(len(lens1_scores)):
        row = [
            lens1_scores[i],   # epistemic uncertainty (lower = more trustworthy)
            lens2_scores[i],   # background attention (lower = more trustworthy)
            lens3_scores[i],   # plausibility z-score (lower = more trustworthy)
            lens4_scores[i] if lens4_scores else 0.0,  # GNN trust
        ]
        signals.append(row)
    return np.array(signals, dtype=np.float32)


def binarize_at_median(scores):
    """Binarize trust scores at median: 1 = trustworthy, 0 = untrustworthy."""
    median = np.median(scores)
    return (scores <= median).astype(int)  # Lower score = more trustworthy


def build_disagreement_matrix(trust_matrix, dice_scores, num_lenses=3):
    """
    Build 2^num_lenses disagreement matrix.

    Args:
        trust_matrix: (N, num_lenses) binary trust indicators
        dice_scores: (N,) per-organ Dice scores

    Returns:
        dict mapping cell_id (tuple of 0/1) -> stats dict
    """
    cells = {}

    for i in range(2 ** num_lenses):
        cell_key = tuple((i >> j) & 1 for j in range(num_lenses))
        mask = np.ones(len(dice_scores), dtype=bool)
        for j in range(num_lenses):
            mask &= (trust_matrix[:, j] == cell_key[j])

        if mask.sum() > 0:
            cells[cell_key] = {
                'count': int(mask.sum()),
                'mean_dice': float(dice_scores[mask].mean()),
                'std_dice': float(dice_scores[mask].std()),
                'indices': np.where(mask)[0].tolist(),
            }
        else:
            cells[cell_key] = {
                'count': 0,
                'mean_dice': 0.0,
                'std_dice': 0.0,
                'indices': [],
            }

    return cells


def compute_auroc_per_lens(trust_signals, dice_scores, dice_threshold=0.7):
    """
    Compute AUROC for predicting poor segmentation (Dice < threshold) using each lens.

    Returns dict mapping lens_name -> AUROC
    """
    labels = (dice_scores < dice_threshold).astype(int)

    if labels.sum() == 0 or labels.sum() == len(labels):
        return {f'lens_{i+1}': 0.5 for i in range(trust_signals.shape[1])}

    aurocs = {}
    lens_names = ['uncertainty', 'explainability', 'plausibility', 'volumetric']

    for i in range(trust_signals.shape[1]):
        try:
            auroc = roc_auc_score(labels, trust_signals[:, i])
            aurocs[lens_names[i]] = float(auroc)
        except Exception:
            aurocs[lens_names[i]] = 0.5

    # Combined (logistic regression)
    try:
        lr = LogisticRegression(random_state=42, max_iter=1000)
        lr.fit(trust_signals, labels)
        combined_probs = lr.predict_proba(trust_signals)[:, 1]
        aurocs['combined'] = float(roc_auc_score(labels, combined_probs))
    except Exception:
        aurocs['combined'] = 0.5

    return aurocs
