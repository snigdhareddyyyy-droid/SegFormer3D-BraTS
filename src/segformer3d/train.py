"""Train SegFormer3D.

    python -m segformer3d.train --name robust --modality-dropout 0.5
"""
import argparse
import json
import time
from pathlib import Path

import torch
from monai.losses import DiceCELoss
from torch.utils.data import DataLoader

from .data import PatchDataset, load_case
from .evaluate import pick_device, predict_volume
from .metrics import dice_scores, mean_scores
from .model import SegFormer3D


def lr_at(step, total, warmup):
    """Linear warm-up, then cosine decay to zero (as a multiplier)."""
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + torch.cos(torch.tensor(t * torch.pi)).item())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--splits", default="results/splits.json")
    ap.add_argument("--modality-dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=250, help="optimiser steps per epoch")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--patch", type=int, default=80)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--val-cases", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    splits = json.loads(Path(args.splits).read_text())
    out = Path("runs") / args.name
    out.mkdir(parents=True, exist_ok=True)

    data = PatchDataset(args.cache, splits["train"], args.patch, args.steps * args.batch,
                        args.modality_dropout, args.seed)
    model = SegFormer3D().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * args.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, min(250, total // 10 + 1)))
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False, batch=True)

    history, best = [], -1.0
    for epoch in range(args.epochs):
        start = time.time()
        data.epoch = epoch  # workers are re-created each epoch, so they see the new value
        loader = DataLoader(data, args.batch, num_workers=args.workers)
        model.train()
        running = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y[:, None])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running += loss.detach()
        rows = []
        for name in splits["val"][:args.val_cases]:
            image, seg = load_case(args.cache, name)
            pred = predict_volume(model, torch.from_numpy(image), device, args.patch, overlap=0.25)
            rows.append(dice_scores(pred, torch.from_numpy(seg)))
        val = mean_scores(rows)
        history.append({"epoch": epoch + 1, "loss": float(running) / len(loader), "val_dice": val,
                        "seconds": round(time.time() - start, 1)})
        print(json.dumps(history[-1]), flush=True)
        if val["mean"] > best:
            best = val["mean"]
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch + 1}, out / "best.pt")
        (out / "history.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=1))


if __name__ == "__main__":
    main()
