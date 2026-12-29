# SegFormer3D-BraTS: brain tumour segmentation that survives missing MRI sequences

[![tests](https://github.com/snigdhareddyyyy-droid/SegFormer3D-BraTS/actions/workflows/tests.yml/badge.svg)](https://github.com/snigdhareddyyyy-droid/SegFormer3D-BraTS/actions/workflows/tests.yml)

A compact (4.15 M parameter) 3D transformer that outlines brain tumours in MRI, built from scratch in PyTorch and trained in about 40 minutes on a laptop.

Most BraTS models assume all four MRI sequences are present. In practice one is often skipped, corrupted or acquired differently. This project trains SegFormer3D with **modality dropout** and measures what happens on **all 15 combinations** of available sequences.

| Held-out patients, mean Dice | Standard training | Modality dropout |
|---|---|---|
| All 4 sequences (100 patients) | **0.878** | 0.873 |
| Average over the 14 incomplete combinations (50 patients) | 0.378 | **0.581** |
| FLAIR missing (50 patients) | 0.481 | **0.809** |

With every sequence present the two models are statistically tied (paired difference −0.004, 95% bootstrap CI −0.016 to +0.005). With sequences missing, modality dropout is far better.

![Dice for each combination of available sequences](assets/missing_modalities.png)

## Architecture

```mermaid
flowchart LR
    X["Input<br/>4 x 80³"] --> S1["Stage 1<br/>32 x 40³"]
    S1 --> S2["Stage 2<br/>64 x 20³"]
    S2 --> S3["Stage 3<br/>160 x 10³"]
    S3 --> S4["Stage 4<br/>256 x 5³"]
    S1 --> D["MLP decoder<br/>project to 128, upsample to 40³,<br/>concatenate, fuse"]
    S2 --> D
    S3 --> D
    S4 --> D
    D --> Y["Upsample<br/>4 classes x 80³"]
```

Each encoder stage is an overlapping patch embedding followed by two transformer blocks:

| Stage | Channels | Heads | Tokens (N) | Reduction per axis | Keys/values |
|---|---|---|---|---|---|
| 1 | 32 | 1 | 64,000 | 4 | 1,000 |
| 2 | 64 | 2 | 8,000 | 2 | 1,000 |
| 3 | 160 | 5 | 1,000 | 1 | 1,000 |
| 4 | 256 | 8 | 125 | 1 | 125 |

- **Overlapping patch embedding.** A stride-2, 3×3×3 convolution halves the resolution while neighbouring patches share voxels.
- **Efficient self-attention.** Keys and values are downsampled by *r* per axis, so cost falls from O(N²) to O(N²/r³). In stage 1 that is 64× fewer attention entries.
- **Mix-FFN.** A depth-wise convolution inside the MLP supplies positional information, so there are no positional embeddings and any input size works.
- **MLP decoder.** 1×1×1 projections bring all four scales to one width before fusion.

Differences from the [SegFormer3D paper](https://arxiv.org/abs/2404.10156): the first stage downsamples by 2 instead of 4, the decoder is narrower, and the depth-wise convolution is factorised (see below).

## Results

100 held-out BraTS 2021 patients, full volumes, all four sequences. WT = whole tumour, TC = tumour core, ET = enhancing tumour. HD95 is the 95th-percentile boundary error; lower is better.

| Model | Dice WT | Dice TC | Dice ET | Mean Dice | Mean HD95 (mm) |
|---|---|---|---|---|---|
| Original course version | 0.369 | 0.458 | 0.475 | 0.434 | 85.3 |
| Standard training | 0.891 | 0.891 | 0.852 | **0.878** | 16.6 |
| Modality dropout | 0.889 | 0.882 | 0.848 | 0.873 | **14.6** |

The original version was trained on 80 patients, on tumour-centred crops only, so it over-segments healthy tissue in full volumes. The gap reflects all the changes below together, not any single one.

![Example segmentation](assets/qualitative.png)

*The median test patient by Dice, not a hand-picked one.*

<details>
<summary>All 15 combinations (mean Dice, 50 patients)</summary>

| Available | Standard | Modality dropout |
|---|---|---|
| FLAIR + T1 + T1ce + T2 | 0.892 | 0.877 |
| FLAIR + T1 + T1ce | 0.885 | 0.872 |
| FLAIR + T1 + T2 | 0.382 | 0.471 |
| FLAIR + T1ce + T2 | 0.852 | 0.855 |
| T1 + T1ce + T2 | 0.481 | 0.809 |
| FLAIR + T1 | 0.322 | 0.477 |
| FLAIR + T1ce | 0.819 | 0.832 |
| FLAIR + T2 | 0.322 | 0.457 |
| T1 + T1ce | 0.320 | 0.694 |
| T1 + T2 | 0.000 | 0.406 |
| T1ce + T2 | 0.448 | 0.776 |
| FLAIR | 0.266 | 0.469 |
| T1 | 0.000 | 0.085 |
| T1ce | 0.194 | 0.560 |
| T2 | 0.000 | 0.377 |

</details>

**What the sweep shows**
- **FLAIR** is what standard training leans on. Without it, that model finds almost nothing from T1 and T2.
- **T1ce** (contrast-enhanced) cannot be replaced. Without it, neither model outlines enhancing tumour well (ET Dice below 0.20), because that boundary is defined by contrast uptake. Modality dropout does not create missing information.
- **T1 alone** is not usable with either model.

![Training curves](assets/training_curves.png)

## What changed from the first version

This began as a CS736 (Medical Image Computing) course project whose training log peaked at 0.245 Dice.

1. **The metric was wrong.** Validation called MONAI's `Activations(softmax=True)` on a batched tensor. That transform expects no batch axis, so softmax ran *across patches*. On 30 unseen patients, the same weights scored 0.21 with the bug and 0.62 without it (tumour-centred crops). The bug also chose which epoch was saved. A regression test now covers it.
2. **Evaluation was too easy.** It used random tumour-centred crops. It now runs a sliding window over whole volumes, on a fixed patient-level split, and reports the standard BraTS regions.
3. **No positional information.** The original transformer blocks used a plain MLP. Mix-FFN fixes that, and the decoder gained normalisation and a non-linearity.
4. **Normalisation.** One min-max over all four sequences became a z-score per sequence over brain voxels.
5. **Training was slow on Apple GPUs.** Depth-wise `Conv3d` took 369 ms per forward and backward pass on MPS. Factorising it into a 2D and a 1D convolution took 7 ms, making a full training step about 5× faster.

## Usage

```bash
git clone https://github.com/snigdhareddyyyy-droid/SegFormer3D-BraTS.git
cd SegFormer3D-BraTS
pip install -e ".[dev]"
```

**Segment a scan** with the included weights. Pass whichever sequences you have; they must be co-registered and skull-stripped, as in BraTS.

```bash
python -m segformer3d.predict --flair flair.nii.gz --t1ce t1ce.nii.gz --out seg.nii.gz
```

**Reproduce the results.** Download [BraTS 2021 Task 1](https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1) and extract it to `BraTS2021_Training_Data/`. The cache needs about 15 GB.

```bash
python -m segformer3d.data --raw BraTS2021_Training_Data
python -m segformer3d.train --name standard
python -m segformer3d.train --name robust --modality-dropout 0.5
python -m segformer3d.evaluate --checkpoint runs/robust/best.pt --out results/robust.json
python -m segformer3d.evaluate --checkpoint runs/robust/best.pt --out results/robust_sweep.json --sweep --cases 50
pytest
```

Training: 400 patients, 80³ patches, batch 2, 4,000 AdamW steps with warm-up and cosine decay, Dice + cross-entropy loss, 50 validation patients reserved (12 used for checkpoint selection). Runs on CUDA, Apple MPS or CPU; the times here are from an M4 Pro.

## Code map

| File | Purpose |
|---|---|
| [`model.py`](src/segformer3d/model.py) | Encoder, attention, Mix-FFN, decoder |
| [`data.py`](src/segformer3d/data.py) | Preprocessing, splits, patch sampling, modality dropout |
| [`train.py`](src/segformer3d/train.py) | Training loop |
| [`evaluate.py`](src/segformer3d/evaluate.py) | Sliding-window test and 15-combination sweep |
| [`predict.py`](src/segformer3d/predict.py) | Segment new scans |
| [`metrics.py`](src/segformer3d/metrics.py) | Dice and HD95 per BraTS region |
| [`figures.py`](src/segformer3d/figures.py) | Rebuild the figures above |
| [`results/`](results) | Split, training histories and per-patient scores |

## Limitations

- One seed and one split per model, using 550 of the 1,251 patients. This is not a BraTS leaderboard result.
- Missing sequences are simulated by blanking them, on data from the same source as training.
- Research and teaching code only. Not for clinical use.

## Credits

By Snigdha Reddy and Charishma Varala. The first version was our joint CS736 course project.

- Architecture: Perera, Navard and Yilmaz, [*SegFormer3D: an Efficient Transformer for 3D Medical Image Segmentation*](https://arxiv.org/abs/2404.10156), 2024.
- Data: the RSNA-ASNR-MICCAI [BraTS 2021](https://arxiv.org/abs/2107.02314) challenge. No patient volumes are included here.
