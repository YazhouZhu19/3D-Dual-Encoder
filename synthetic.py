"""Create deterministic toy NIfTI volumes for testing the entire pipeline."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

from data import MODALITIES, fresh_output, preprocess


def phantom(size, rng):
    """Four noisy contrasts of concentric, randomly displaced ellipsoids."""
    grid = np.indices((size,) * 3, dtype=np.float32) / (size - 1) * 2 - 1
    support = (grid**2).sum(0) < 0.94**2
    center = rng.uniform(-0.22, 0.22, (3, 1, 1, 1))
    radii = rng.uniform(0.38, 0.54, (3, 1, 1, 1))
    radius = (((grid - center) / radii) ** 2).sum(0) ** 0.5
    labels = np.select([radius < 0.43, radius < 0.72, radius < 1], [4, 1, 2], 0).astype(np.uint8)
    # Rows denote unlabeled tissue, core, edema, unused label 3 and enhancing core.
    contrast = np.array(
        [[50, 70, 65, 55], [90, 25, 45, 90], [110, 55, 60, 95], [0, 0, 0, 0], [90, 45, 130, 80]],
        dtype=np.float32,
    )
    images = contrast[labels] + rng.normal(0, 3, labels.shape + (4,))
    images[~support] = 0
    return images.astype(np.float32), labels


def generate(output, cases=16, size=24, seed=2020):
    if cases < 1 or size < 8:
        raise ValueError("Require cases >= 1 and size >= 8")
    rng = np.random.default_rng(seed)
    affine = np.diag([-1.0, 1.0, 1.0, 1.0])
    affine[0, 3] = size - 1
    with fresh_output(output) as dest:
        for i in range(cases):
            case = f"toy_{i:03}"
            folder = dest / "raw" / case
            folder.mkdir(parents=True)
            images, labels = phantom(size, rng)
            for j, suffix in enumerate((*MODALITIES, "seg")):
                array = labels if suffix == "seg" else images[..., j]
                volume = nib.Nifti1Image(array, affine)
                volume.header.set_xyzt_units("mm")
                nib.save(volume, folder / f"{case}_{suffix}.nii.gz")
        preprocess(dest / "raw", dest / "prepared", shape=None)
    return Path(output) / "prepared"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=16)
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2020)
    generate(**vars(parser.parse_args()))
