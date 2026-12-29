"""Full-volume evaluation on the held-out test patients.

    python -m segformer3d.evaluate --checkpoint runs/robust/best.pt --out results/robust.json --sweep
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import torch
from monai.inferers import sliding_window_inference

from .data import MODALITIES, load_case, minmax, zscore
from .metrics import dice_scores, hd95_scores, mean_scores
from .model import SegFormer3D

SUBSETS = [c for n in range(4, 0, -1) for c in combinations(range(4), n)]  # all 15


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def predict_volume(model, image, device, patch, overlap=0.5):
    """Sliding-window label map for one (4, D, H, W) volume."""
    model.eval()
    logits = sliding_window_inference(image[None].to(device), (patch,) * 3, 2, model,
                                      overlap=overlap, mode="gaussian")
    return logits[0].argmax(0).to(torch.uint8).cpu()


def load_model(path, device, legacy=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = SegFormer3D(legacy=legacy)
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--splits", default="results/splits.json")
    ap.add_argument("--patch", type=int, default=80)
    ap.add_argument("--cases", type=int, default=None, help="limit the number of test patients")
    ap.add_argument("--sweep", action="store_true", help="all 15 modality subsets, Dice only")
    ap.add_argument("--legacy", action="store_true", help="original course model and normalisation")
    args = ap.parse_args()

    device = pick_device()
    model = load_model(args.checkpoint, device, args.legacy)
    names = json.loads(Path(args.splits).read_text())["test"][:args.cases]
    subsets = SUBSETS if args.sweep else SUBSETS[:1]
    rows = {s: [] for s in subsets}
    distances = []
    for name in names:
        image, seg = load_case(args.cache, name, minmax if args.legacy else zscore)
        image, seg = torch.from_numpy(image), torch.from_numpy(seg)
        for s in subsets:
            x = torch.zeros_like(image)
            x[list(s)] = image[list(s)]
            pred = predict_volume(model, x, device, args.patch, 0.25 if args.sweep else 0.5)
            rows[s].append(dice_scores(pred, seg))
            if not args.sweep:
                distances.append(hd95_scores(pred, seg))
    result = {"checkpoint": args.checkpoint, "patients": len(names),
              "dice": {"+".join(MODALITIES[i] for i in s): mean_scores(r) for s, r in rows.items()}}
    if distances:
        result["hd95_mm"] = mean_scores(distances)
        result["per_patient"] = {n: {"dice": d, "hd95_mm": h}
                                 for n, d, h in zip(names, rows[subsets[0]], distances)}
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "per_patient"}, indent=1))


if __name__ == "__main__":
    main()
