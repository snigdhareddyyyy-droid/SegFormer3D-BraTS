"""BraTS region metrics: whole tumour (WT), tumour core (TC), enhancing tumour (ET)."""
import numpy as np
import torch

REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
EMPTY_HD95 = 373.13  # BraTS penalty when exactly one of prediction / truth is empty


def region_mask(labels, region):
    return torch.isin(labels, torch.tensor(REGIONS[region], device=labels.device))


def dice_scores(pred, target):
    """Dice per region for two label maps. Both empty counts as 1, one empty as 0."""
    scores = {}
    for r in REGIONS:
        p, t = region_mask(pred, r), region_mask(target, r)
        total = (p.sum() + t.sum()).item()
        scores[r] = 2 * (p & t).sum().item() / total if total else 1.0
    return scores


def hd95_scores(pred, target):
    """95th percentile Hausdorff distance in mm (BraTS volumes are 1 mm isotropic)."""
    from monai.metrics import compute_hausdorff_distance

    scores = {}
    for r in REGIONS:
        p, t = region_mask(pred, r), region_mask(target, r)
        if p.any() and t.any():
            idx = torch.nonzero(p | t)  # crop to the union so the distance transform is cheap
            box = tuple(slice(a, b + 1) for a, b in zip(idx.amin(0).tolist(), idx.amax(0).tolist()))
            pad = (1,) * 6
            p, t = (torch.nn.functional.pad(m[box].float(), pad)[None, None] for m in (p, t))
            scores[r] = compute_hausdorff_distance(p, t, include_background=True, percentile=95).item()
        else:
            scores[r] = 0.0 if not (p.any() or t.any()) else EMPTY_HD95
    return scores


def mean_scores(rows):
    out = {r: float(np.mean([row[r] for row in rows])) for r in REGIONS}
    out["mean"] = float(np.mean(list(out.values())))
    return out
