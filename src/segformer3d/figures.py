"""Rebuild every README figure from ``results/*.json`` and the checkpoints.

    python -m segformer3d.figures
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

from .data import MODALITIES, load_case
from .evaluate import load_model, pick_device, predict_volume

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6a66"
LABELS = ListedColormap([(0, 0, 0, 0), "#2a78d6", "#1baf7a", "#eda100"])
NAMES = dict(zip(MODALITIES, ("FLAIR", "T1", "T1ce", "T2")))
ASSETS = Path("assets")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "savefig.dpi": 160, "savefig.bbox": "tight"})


def read(name):
    return json.loads(Path("results", name).read_text())


def missing_modalities():
    """Dumbbell chart: one row per available-sequence subset."""
    std, rob = read("standard_sweep.json")["dice"], read("robust_sweep.json")["dice"]
    keys = list(std)[::-1]
    y = np.arange(len(keys))
    s, r = ([d[k]["mean"] for k in keys] for d in (std, rob))
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.hlines(y, s, r, color="#d5d4cf", lw=2, zorder=1)
    ax.scatter(s, y, s=55, color=ORANGE, label="Standard training", zorder=2)
    ax.scatter(r, y, s=55, color=BLUE, label="With modality dropout", zorder=2)
    ax.set_yticks(y, [" + ".join(NAMES[m] for m in k.split("+")) for k in keys])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean Dice (WT, TC, ET) on held-out patients")
    ax.grid(axis="x", color="#ecebe6")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    fig.savefig(ASSETS / "missing_modalities.png")
    plt.close(fig)


def training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for name, label, colour in (("standard", "Standard training", ORANGE), ("robust", "With modality dropout", BLUE)):
        h = read(f"{name}_history.json")["history"]
        epochs = [e["epoch"] for e in h]
        axes[0].plot(epochs, [e["loss"] for e in h], color=colour, lw=2, label=label)
        axes[1].plot(epochs, [e["val_dice"]["mean"] for e in h], color=colour, lw=2)
    axes[0].set(title="Training loss", xlabel="Epoch")
    axes[1].set(title="Validation Dice (full volumes)", xlabel="Epoch", ylim=(0, 1))
    for ax in axes:
        ax.grid(axis="y", color="#ecebe6")
    axes[0].legend(frameon=False)
    fig.savefig(ASSETS / "training_curves.png")
    plt.close(fig)


def qualitative():
    """The median test patient, so the picture is typical and not hand-picked."""
    per = read("robust.json")["per_patient"]
    order = sorted(per, key=lambda n: np.mean(list(per[n]["dice"].values())))
    name = order[len(order) // 2]
    device = pick_device()
    image, seg = load_case("data_cache", name)
    k = int((seg > 0).sum((0, 1)).argmax())
    no_t1ce = image.copy()
    no_t1ce[MODALITIES.index("t1ce")] = 0
    panels = [("Ground truth", seg)]
    for run, title in (("standard", "Standard"), ("robust", "Modality dropout")):
        model = load_model(f"runs/{run}/best.pt", device)
        for vol, note in ((image, "all 4 sequences"), (no_t1ce, "T1ce missing")):
            panels.append((f"{title}\n{note}", predict_volume(model, torch.from_numpy(vol), device, 80).numpy()))
    fig, axes = plt.subplots(1, 6, figsize=(15, 3.4))
    flair = np.rot90(image[0, :, :, k])
    for ax, (title, lab) in zip(axes, [("FLAIR input", None)] + panels):
        ax.imshow(flair, cmap="gray")
        if lab is not None:
            ax.imshow(np.rot90(lab[:, :, k]), cmap=LABELS, vmin=0, vmax=3, alpha=0.75, interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LABELS(i)) for i in (1, 2, 3)]
    fig.legend(handles, ["Necrotic core", "Oedema", "Enhancing tumour"], loc="lower center", ncol=3, frameon=False)
    fig.savefig(ASSETS / "qualitative.png")
    plt.close(fig)
    print("qualitative patient:", name)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    training_curves()
    missing_modalities()
    qualitative()
