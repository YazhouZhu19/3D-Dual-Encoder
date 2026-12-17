"""Case-level partitions and lazy training samples for BraTS arrays."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def case_ids(data_dir, labeled=True):
    root = Path(data_dir)
    ids = sorted(p.stem for p in (root / "image").glob("*.npy") if p.is_file())
    if not ids:
        raise ValueError(f"No cases under {root / 'image'}")
    if labeled:
        masks = {p.stem for p in (root / "mask").glob("*.npy") if p.is_file()}
        mismatch = masks.symmetric_difference(ids)
        if mismatch:
            raise ValueError(f"Image/mask ID mismatch: {sorted(mismatch)[:5]}")
    return ids


def load_case(data_dir, case_id, labeled=True):
    def read(folder, channels):
        path = Path(data_dir) / folder / f"{case_id}.npy"
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.ndim != 4 or arr.shape[-1] != channels or min(arr.shape) < 1:
            raise ValueError(f"{path}: expected Z,Y,X,{channels}, got {arr.shape}")
        return arr

    image = read("image", 4)
    if image.dtype.kind not in "iuf" or not np.isfinite(image).all():
        raise ValueError(f"{case_id}: invalid image intensities")
    mask = None
    if labeled:
        mask = read("mask", 3)
        if image.shape[:3] != mask.shape[:3] or not binary_regions(mask):
            raise ValueError(f"{case_id}: expected aligned binary masks with ET <= TC <= WT")
    return image, mask


def binary_regions(mask):
    return (
        (mask.dtype.kind in "biuf")
        and ((mask == 0) | (mask == 1)).all()
        and (mask[..., 2] <= mask[..., 1]).all()
        and (mask[..., 1] <= mask[..., 0]).all()
    )


def validate_split(split, ids=None):
    if not isinstance(split, dict) or set(split) - {"train", "val", "test"}:
        raise ValueError("Split must map train, val and optional test to lists of IDs")
    if not split.get("train") or not split.get("val"):
        raise ValueError("Both train and val must be nonempty")
    seen = set()
    for group in split.values():
        if not isinstance(group, list) or not all(isinstance(case, str) for case in group):
            raise ValueError("Expected lists of case IDs")
        if len(set(group)) != len(group) or seen.intersection(group):
            raise ValueError("Duplicated or overlapping IDs in split")
        seen.update(group)
    unknown = seen.difference(ids) if ids is not None else set()
    if unknown:
        raise ValueError(f"Unknown case IDs in split: {sorted(unknown)[:5]}")
    return split


def make_split(ids, seed=42, val_fraction=0.2, test_fraction=0.0, split_file=None):
    """Split by subject, independently of model initialization and sampling."""
    if split_file is not None:
        return validate_split(json.loads(Path(split_file).read_text(encoding="utf-8")), ids)
    if not (0 < val_fraction < 1 and 0 <= test_fraction < 1 - val_fraction):
        raise ValueError("Require val_fraction > 0, test_fraction >= 0 and sum < 1")
    order = np.random.default_rng(seed).permutation(sorted(ids)).tolist()
    n_val = max(1, round(len(ids) * val_fraction))
    n_test = max(1, round(len(ids) * test_fraction)) if test_fraction else 0
    if n_val + n_test >= len(ids):
        raise ValueError("Too few cases to reserve validation/test sets and train")
    return {
        "train": order[n_val + n_test :],
        "val": order[:n_val],
        "test": order[n_val : n_val + n_test],
    }


def _crop(image, mask, shape, rng):
    # Half the time, choose a window containing a uniformly selected WT voxel.
    center = None
    if rng.random() < 0.5:
        foreground = np.flatnonzero(mask[..., 0])
        if foreground.size:
            center = np.unravel_index(rng.choice(foreground), mask.shape[:3])
    window, padding = [], []
    for i, (length, size) in enumerate(zip(mask.shape, shape)):
        lower, upper = 0, max(0, length - size)
        if center is not None:
            lower = max(0, center[i] - size + 1)
            upper = min(upper, center[i])
        start = int(rng.integers(lower, upper + 1))
        window.append(slice(start, start + size))
        deficit = max(0, size - length)
        padding.append((deficit // 2, deficit - deficit // 2))
    image, mask = image[tuple(window)], mask[tuple(window)]
    if any(a + b for a, b in padding):
        image = np.pad(image.astype(np.float32), padding + [(0, 0)], constant_values=-9)
        mask = np.pad(mask, padding + [(0, 0)])
    return image, mask


class TrainDataset(Dataset):
    def __init__(self, data_dir, ids, seed, patch_size=None, augment=False):
        self.data_dir = data_dir
        self.ids = ids
        self.seed = seed
        self.epoch = 0
        self.patch_size = patch_size
        self.augment = augment

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image, mask = load_case(self.data_dir, self.ids[index])
        rng = np.random.default_rng([self.seed, self.epoch, index])
        if self.patch_size:
            image, mask = _crop(image, mask, self.patch_size, rng)
        if self.augment:
            for axis in range(3):
                if rng.random() < 0.5:
                    image, mask = np.flip(image, axis), np.flip(mask, axis)
        return tuple(
            torch.from_numpy(x.transpose(3, 0, 1, 2).copy().astype(np.float32, copy=False))
            for x in (image, mask)
        )
