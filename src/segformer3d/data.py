"""BraTS 2021 preprocessing, patient-level splits and patch sampling.

    python -m segformer3d.data --raw BraTS2021_Training_Data --cache data_cache
"""
import argparse
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

MODALITIES = ("flair", "t1", "t1ce", "t2")  # channel order everywhere


def make_splits(patients, n_train=400, n_val=50, n_test=100, pinned_train=100, seed=0):
    """Patient-level split. The first ``pinned_train`` patients always go to train because
    the original course model was trained on them; this keeps val/test unseen by every model."""
    patients = sorted(patients)
    if n_train < pinned_train or len(patients) < n_train + n_val + n_test:
        raise ValueError("not enough patients for the requested split")
    pinned, rest = patients[:pinned_train], patients[pinned_train:]
    random.Random(seed).shuffle(rest)
    test, val = rest[:n_test], rest[n_test:n_test + n_val]
    train = pinned + rest[n_test + n_val:n_val + n_test + n_train - pinned_train]
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def preprocess_case(case_dir, out_dir):
    """Crop to the brain, remap label 4 -> 3 and store arrays that can be memory-mapped."""
    import nibabel as nib

    case_dir, out_dir = Path(case_dir), Path(out_dir)
    name = case_dir.name
    if (out_dir / f"{name}_seg.npy").exists():
        return name
    load = lambda s: np.asarray(nib.load(case_dir / f"{name}_{s}.nii.gz").dataobj)
    image = np.stack([load(m) for m in MODALITIES]).astype(np.float32)
    seg = load("seg").astype(np.uint8)
    seg[seg == 4] = 3
    idx = np.argwhere((image > 0).any(0))
    box = tuple(slice(a, b + 1) for a, b in zip(idx.min(0), idx.max(0)))
    np.save(out_dir / f"{name}_img.npy", image[(slice(None), *box)].astype(np.int16))
    np.save(out_dir / f"{name}_seg.npy", seg[box])
    return name


def zscore(image):
    """Per-modality z-score over brain voxels; background stays exactly 0."""
    out = np.zeros(image.shape, np.float32)
    for c, channel in enumerate(image):
        mask = channel > 0
        if mask.any():
            values = channel[mask].astype(np.float32)
            out[c][mask] = (values - values.mean()) / (values.std() + 1e-5)
    return out


def minmax(image):
    """The original course normalisation: one min-max over all four modalities."""
    image = image.astype(np.float32)
    return (image - image.min()) / (image.max() - image.min() + 1e-8)


def load_case(cache, name, normalise=zscore):
    cache = Path(cache)
    return normalise(np.load(cache / f"{name}_img.npy")), np.load(cache / f"{name}_seg.npy")


def modality_dropout(image, p, rng):
    """With probability ``p`` blank a random, non-exhaustive subset of modalities."""
    if rng.random() < p:
        n_drop = rng.integers(1, len(image))
        image[rng.choice(len(image), n_drop, replace=False)] = 0
    return image


class PatchDataset(Dataset):
    """Random training patches, two thirds of them centred on a tumour voxel."""

    def __init__(self, cache, names, patch=80, length=1000, drop_p=0.0, seed=0):
        self.cache, self.names = cache, names
        self.patch, self.length, self.drop_p, self.seed = patch, length, drop_p, seed
        self.epoch = 0

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        image, seg = load_case(self.cache, self.names[rng.integers(len(self.names))])
        p = self.patch
        pad = [max(0, p - s) for s in seg.shape]
        if any(pad):
            image = np.pad(image, [(0, 0)] + [(0, q) for q in pad])
            seg = np.pad(seg, [(0, q) for q in pad])
        tumour = np.flatnonzero(seg)
        if len(tumour) and rng.random() < 2 / 3:
            centre = np.unravel_index(tumour[rng.integers(len(tumour))], seg.shape)
            start = [int(np.clip(c - rng.integers(p // 4, 3 * p // 4), 0, s - p))
                     for c, s in zip(centre, seg.shape)]
        else:
            start = [int(rng.integers(0, s - p + 1)) for s in seg.shape]
        box = tuple(slice(a, a + p) for a in start)
        image, seg = image[(slice(None), *box)].copy(), seg[box]
        for axis in range(3):
            if rng.random() < 0.5:
                image, seg = np.flip(image, axis + 1), np.flip(seg, axis)
        image = image.copy()
        shape = (4, 1, 1, 1)
        scale = rng.uniform(0.9, 1.1, shape).astype(np.float32)
        shift = rng.uniform(-0.1, 0.1, shape).astype(np.float32)
        image = np.where(image != 0, image * scale + shift, 0)
        image = modality_dropout(image, self.drop_p, rng)
        return torch.from_numpy(image), torch.from_numpy(seg.astype(np.int64))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--cache", default="data_cache")
    ap.add_argument("--splits", default="results/splits.json")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    raw, cache, splits_path = Path(args.raw), Path(args.cache), Path(args.splits)
    cache.mkdir(parents=True, exist_ok=True)
    if splits_path.exists():
        splits = json.loads(splits_path.read_text())
    else:
        splits = make_splits([p.name for p in raw.iterdir() if p.is_dir()])
        splits_path.parent.mkdir(parents=True, exist_ok=True)
        splits_path.write_text(json.dumps(splits, indent=1))
    names = [n for part in splits.values() for n in part]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(preprocess_case, [raw / n for n in names], [cache] * len(names), chunksize=4))
    print(f"cached {len(names)} patients in {cache}")


if __name__ == "__main__":
    main()
