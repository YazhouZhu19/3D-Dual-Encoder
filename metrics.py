"""Per-case region metrics and macro averages on the evaluated grid."""

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from data import REGIONS


def hd95(a, b, spacing):
    """Pooled symmetric 95th percentile of 6-connected surface distances in mm."""
    if not a.any() or not b.any():
        return None if a.any() or b.any() else 0.0

    def surface(mask):
        return np.argwhere(mask ^ binary_erosion(mask)) * spacing

    x, y = surface(a), surface(b)
    distances = np.concatenate([cKDTree(x).query(y)[0], cKDTree(y).query(x)[0]])
    return float(np.percentile(distances, 95))


def score_regions(prediction, target, spacing=(1, 1, 1), *, include_hd95=False):
    """Evaluate binary WT, TC and ET arrays in Z,Y,X,C order."""
    if prediction.shape != target.shape or target.ndim != 4 or target.shape[-1] != 3:
        raise ValueError("Expected matching Z,Y,X,3 prediction and target")
    if len(spacing) != 3 or not np.all(np.isfinite(spacing)) or min(spacing) <= 0:
        raise ValueError("Expected positive finite spacing in Z,Y,X order")
    scores = {}
    for i, region in enumerate(REGIONS):
        p = prediction[..., i].astype(bool)
        t = target[..., i].astype(bool)
        tp = np.count_nonzero(p & t)
        positives, predicted = np.count_nonzero(t), np.count_nonzero(p)
        negatives = t.size - positives
        total = predicted + positives
        scores[f"dice_{region}"] = 2 * tp / total if total else 1.0
        scores[f"sensitivity_{region}"] = tp / positives if positives else None
        scores[f"specificity_{region}"] = 1 - (predicted - tp) / negatives if negatives else None
        if include_hd95:
            scores[f"hd95_{region}"] = hd95(p, t, spacing)
    scores["mean_dice"] = sum(scores[f"dice_{r}"] for r in REGIONS) / len(REGIONS)
    return scores


def summarize(rows):
    if not rows:
        raise ValueError("Cannot average an empty evaluation")
    summary = {}
    for key in rows[0]:
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values)) if values else None,
            "n": len(values),
        }
    return summary
