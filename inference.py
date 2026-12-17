"""Prediction helpers shared by model selection and held-out evaluation."""

from itertools import product
from pathlib import Path

import numpy as np
import torch

import data
from dataset import load_case
from metrics import score_regions


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu")
    return device


def _starts(n, size, overlap):
    if size >= n:
        return [0]
    stride = max(1, int(size * (1 - overlap)))
    return [*range(0, n - size, stride), n - size]


@torch.inference_mode()
def predict(model, image, device, patch_size=None, overlap=0.5, tta=False):
    """Average overlapping window probabilities on CPU to bound GPU memory."""
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if patch_size is not None and (len(patch_size) != 3 or min(patch_size) < 1):
        raise ValueError("Expected three positive patch sizes")
    model.eval()
    shape = image.shape[:3]
    window = patch_size or shape
    starts = [_starts(n, k, overlap) for n, k in zip(shape, window)]
    probability = np.zeros((*shape, 3), np.float32)
    count = np.zeros(shape, np.float32)
    for origin in product(*starts):
        index = tuple(slice(a, a + k) for a, k in zip(origin, window))
        patch = image[index]
        x = torch.from_numpy(patch.transpose(3, 0, 1, 2).astype(np.float32, order="C", copy=True))
        x = x.unsqueeze(0).to(device)
        pads = [(max(0, k - n) // 2, max(0, k - n + 1) // 2) for k, n in zip(window, shape)]
        if any(a + b for a, b in pads):
            x = torch.nn.functional.pad(x, [v for pair in reversed(pads) for v in pair], value=-9)
        y = model(x).float().sigmoid()
        if tta:
            for axis in (2, 3, 4):
                y += model(x.flip([axis])).float().sigmoid().flip([axis])
            y /= 4
        crop = tuple(slice(a, a + n) for (a, _), n in zip(pads, patch.shape))
        probability[index] += y[0].permute(1, 2, 3, 0)[crop].cpu().numpy()
        count[index] += 1
    probability /= count[..., None]
    if not np.isfinite(probability).all():
        raise FloatingPointError("Non-finite prediction")
    return probability


def evaluate(
    model,
    data_dir,
    ids,
    device,
    *,
    patch_size=None,
    overlap=0.5,
    threshold=0.5,
    tta=False,
    labeled=True,
    include_hd95=False,
    output=None,
    save_probabilities=False,
):
    """Return scores keyed by case ID, using exactly the labels written to disk."""
    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1")
    scores = {}
    root = Path(data_dir)
    if output:
        output = Path(output)
        (output / "labels").mkdir(parents=True, exist_ok=True)
        if save_probabilities:
            (output / "probabilities").mkdir(exist_ok=True)
    for case_id in ids:
        image, target = load_case(root, case_id, labeled=labeled)
        probability = predict(model, image, device, patch_size, overlap, tta)
        valid = data.valid_window(root, case_id, image.shape[:3])
        labels = np.zeros(image.shape[:3], dtype=np.uint8)
        labels[valid] = data.regions_to_labels(probability[valid] >= threshold)
        if labeled:
            scores[case_id] = score_regions(
                *data.scoring_grid(labels, target, root, case_id),
                spacing=data.spacing_zyx(root, case_id),
                include_hd95=include_hd95,
            )
        if output:
            np.save(output / "labels" / f"{case_id}.npy", labels)
            if save_probabilities:
                np.save(output / "probabilities" / f"{case_id}.npy", probability)
            if (root / "meta" / f"{case_id}.json").is_file():
                data.save_nifti(labels, root, case_id, output / "nifti" / f"{case_id}.nii.gz")
    return scores
