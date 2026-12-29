"""Segment one patient from whichever MRI sequences are available.

    python -m segformer3d.predict --flair f.nii.gz --t1ce c.nii.gz --out seg.nii.gz

Inputs must be co-registered and skull-stripped, as in BraTS. Research use only.
"""
import argparse

import nibabel as nib
import numpy as np
import torch

from .data import MODALITIES, zscore
from .evaluate import load_model, pick_device, predict_volume


def segment(paths, model, device, patch=80):
    """``paths`` maps modality name -> NIfTI path. Missing modalities are filled with zeros.
    Returns a NIfTI image using BraTS labels (1 necrosis, 2 oedema, 4 enhancing)."""
    if not paths:
        raise ValueError("at least one modality is required")
    loaded = {m: nib.load(p) for m, p in paths.items()}
    reference = next(iter(loaded.values()))
    for m, img in loaded.items():
        if img.shape != reference.shape or not np.allclose(img.affine, reference.affine, atol=1e-3):
            raise ValueError(f"{m} is not on the same voxel grid as the other sequences")
    image = np.zeros((len(MODALITIES), *reference.shape), np.float32)
    for i, m in enumerate(MODALITIES):
        if m in loaded:
            image[i] = np.asarray(loaded[m].dataobj)
    idx = np.argwhere((image > 0).any(0))
    if not len(idx):
        raise ValueError("the input scans are empty")
    box = tuple(slice(a, b + 1) for a, b in zip(idx.min(0), idx.max(0)))
    pred = predict_volume(model, torch.from_numpy(zscore(image[(slice(None), *box)])), device, patch).numpy()
    pred[pred == 3] = 4
    out = np.zeros(reference.shape, np.uint8)
    out[box] = pred
    return nib.Nifti1Image(out, reference.affine)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for m in MODALITIES:
        ap.add_argument(f"--{m}")
    ap.add_argument("--checkpoint", default="weights/robust.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    paths = {m: getattr(args, m) for m in MODALITIES if getattr(args, m)}
    if not paths:
        ap.error("give at least one of --flair --t1 --t1ce --t2")
    device = pick_device()
    result = segment(paths, load_model(args.checkpoint, device), device)
    nib.save(result, args.out)
    print(f"used {', '.join(paths)}; wrote {args.out}")


if __name__ == "__main__":
    main()
