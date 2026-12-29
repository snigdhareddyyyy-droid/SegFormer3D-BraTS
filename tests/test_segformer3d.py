import numpy as np
import pytest
import torch
from monai.transforms import Activations, AsDiscrete, Compose

from segformer3d import SegFormer3D
from segformer3d.data import PatchDataset, make_splits, modality_dropout, zscore
from segformer3d.evaluate import SUBSETS, predict_volume
from segformer3d.model import SeparableDWConv3d
from segformer3d.metrics import EMPTY_HD95, dice_scores, hd95_scores


@pytest.mark.parametrize("legacy", [False, True])
def test_output_shape_and_gradients(legacy):
    model = SegFormer3D(legacy=legacy)
    out = model(torch.randn(1, 4, 32, 32, 32))
    assert out.shape == (1, 4, 32, 32, 32)
    out.mean().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_separable_conv_keeps_voxel_positions():
    """A single active token must spread to exactly its 3x3x3 neighbourhood."""
    shape = (5, 6, 7)
    conv = SeparableDWConv3d(2)
    for p in conv.parameters():
        torch.nn.init.constant_(p, 1.0 if p.dim() > 1 else 0.0)
    x = torch.zeros(1, 2, *shape)
    x[0, 1, 2, 3, 4] = 1
    out = conv(x.flatten(2).transpose(1, 2), shape).transpose(1, 2).reshape(x.shape)
    expected = torch.zeros_like(x)
    expected[0, 1, 1:4, 2:5, 3:6] = 1
    assert torch.allclose(out, expected, atol=1e-5)


def test_dice_known_values():
    target = torch.zeros(8, 8, 8, dtype=torch.uint8)
    target[:4] = 2
    pred = torch.zeros_like(target)
    pred[:2] = 2
    scores = dice_scores(pred, target)
    assert scores["WT"] == pytest.approx(2 / 3)
    assert scores["TC"] == scores["ET"] == 1.0  # empty in both
    assert dice_scores(target, target)["WT"] == 1.0
    pred[7] = 3
    assert dice_scores(pred, target)["ET"] == 0.0  # false positive on an empty region


def test_hd95_known_values():
    a = torch.zeros(20, 20, 20, dtype=torch.uint8)
    b = a.clone()
    a[5:10, 5:10, 5:10] = 3
    b[8:13, 5:10, 5:10] = 3
    assert hd95_scores(a, a)["ET"] == 0
    assert hd95_scores(a, b)["ET"] == pytest.approx(3)
    assert hd95_scores(a, torch.zeros_like(a))["ET"] == EMPTY_HD95


def test_original_metric_bug():
    """Regression: MONAI's Activations expects no batch axis, so on a batched tensor its
    softmax ran across patches and a perfect prediction was scored as wrong."""
    labels = torch.randint(0, 4, (2, 1, 8, 8, 8))
    logits = torch.zeros(2, 4, 8, 8, 8).scatter_(1, labels, 10.0)
    logits[1] *= 3  # patches differ in confidence, as they do in practice
    buggy = Compose([Activations(softmax=True), AsDiscrete(argmax=True, dim=1)])(logits)
    assert (buggy != labels).any()
    assert dice_scores(logits.argmax(1), labels[:, 0])["WT"] == 1.0


def test_modality_dropout_keeps_at_least_one():
    rng = np.random.default_rng(0)
    counts = {int(modality_dropout(np.ones((4, 2, 2, 2)), 1.0, rng).any((1, 2, 3)).sum()) for _ in range(200)}
    assert counts == {1, 2, 3}
    assert modality_dropout(np.ones((4, 2, 2, 2)), 0.0, rng).all()


def test_splits_are_disjoint_and_pinned():
    names = [f"p{i:04d}" for i in range(700)]
    s = make_splits(names)
    assert [len(s[k]) for k in ("train", "val", "test")] == [400, 50, 100]
    assert not (set(s["train"]) & set(s["val"]) or set(s["train"]) & set(s["test"]) or set(s["val"]) & set(s["test"]))
    assert set(names[:100]) <= set(s["train"])
    assert s == make_splits(names[::-1])


def test_zscore_ignores_background():
    image = np.zeros((4, 6, 6, 6), np.int16)
    image[:, 2:5, 2:5, 2:5] = np.arange(1, 28).reshape(3, 3, 3)
    out = zscore(image)
    assert (out[image == 0] == 0).all()
    assert abs(out[0][image[0] > 0].mean()) < 1e-5


def test_patches_are_reproducible_and_padded(tmp_path):
    rng = np.random.default_rng(0)
    np.save(tmp_path / "a_img.npy", rng.integers(1, 100, (4, 20, 40, 40)).astype(np.int16))
    np.save(tmp_path / "a_seg.npy", rng.integers(0, 4, (20, 40, 40)).astype(np.uint8))
    ds = PatchDataset(tmp_path, ["a"], patch=32, length=4, drop_p=0.5)
    x, y = ds[1]
    assert x.shape == (4, 32, 32, 32) and y.shape == (32, 32, 32)
    assert torch.equal(x, ds[1][0])
    ds.epoch = 1
    assert not torch.equal(x, ds[1][0])


def test_sliding_window_and_subsets():
    pred = predict_volume(SegFormer3D(), torch.randn(4, 40, 36, 33), torch.device("cpu"), 32)
    assert pred.shape == (40, 36, 33)
    assert len(SUBSETS) == len(set(SUBSETS)) == 15


def test_segment_with_missing_modalities(tmp_path):
    import nibabel as nib

    from segformer3d.predict import segment

    affine = np.diag([1, 1, 1, 1])
    vol = np.zeros((40, 40, 40), np.int16)
    vol[4:36, 4:36, 4:36] = np.random.default_rng(0).integers(1, 500, (32, 32, 32))
    nib.save(nib.Nifti1Image(vol, affine), tmp_path / "flair.nii.gz")
    nib.save(nib.Nifti1Image(vol[:39], affine), tmp_path / "t2.nii.gz")
    model, cpu = SegFormer3D(), torch.device("cpu")
    out = segment({"flair": tmp_path / "flair.nii.gz"}, model, cpu, 32)
    labels = np.asarray(out.dataobj)
    assert out.shape == vol.shape and set(np.unique(labels)) <= {0, 1, 2, 4}
    assert not labels[vol == 0].any()
    with pytest.raises(ValueError, match="voxel grid"):
        segment({"flair": tmp_path / "flair.nii.gz", "t2": tmp_path / "t2.nii.gz"}, model, cpu, 32)
