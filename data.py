"""Prepare BraTS 2020 NIfTI cases and restore predictions to the source grid.

Arrays on disk use the original repository's (Z, Y, X, channels) order.
NIfTI uses (X, Y, Z). No reorientation, interpolation or registration is done.
"""

import argparse
import json
import warnings
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np

MODALITIES = ("flair", "t1", "t1ce", "t2")
REGIONS = ("WT", "TC", "ET")
DEFAULT_SHAPE = (160, 160, 160)


def normalize(img, bottom=99, down=1):
    """Clip percentiles, standardize foreground and retain the -9 background."""
    img = np.asarray(img, dtype=np.float32)
    if not np.isfinite(img).all():
        raise ValueError("MRI contains non-finite intensities")
    if not 0 <= down < bottom <= 100:
        raise ValueError("expected 0 <= down < bottom <= 100")
    result = np.full_like(img, -9)
    foreground = img != 0
    values = img[foreground]
    if values.size:
        low, high = np.percentile(img, (down, bottom))
        # A very sparse foreground may fall entirely outside both percentiles.
        if low < high:
            np.clip(values, low, high, out=values)
        std = values.std(dtype=np.float64)
        result[foreground] = (values - values.mean(dtype=np.float64)) / std if std else 0
    return result


def labels_to_regions(labels):
    """Expand a BraTS 2020 segmentation into nested WT, TC and ET masks."""
    labels = np.asarray(labels)
    if labels.ndim != 3 or not np.isin(labels, [0, 1, 2, 4]).all():
        raise ValueError("expected a 3D BraTS 2020 segmentation with labels 0, 1, 2, 4")
    et = labels == 4
    return np.stack((labels != 0, (labels == 1) | et, et), axis=-1).astype(np.uint8)


def regions_to_labels(regions):
    """Resolve overlapping binary predictions in priority order ET > TC > WT."""
    regions = np.asarray(regions)
    if regions.ndim != 4 or regions.shape[-1] != 3 or not np.isin(regions, [0, 1]).all():
        raise ValueError("expected binary (Z,Y,X,3) regions in WT, TC, ET order")
    labels = np.zeros(regions.shape[:3], dtype=np.uint8)
    for index, value in enumerate((2, 1, 4)):
        labels[regions[..., index] != 0] = value
    return labels


def _windows(source, target):
    # floor division gives the original leading 3, trailing 2 pads for 155 -> 160.
    raw, prepared = [], []
    for old, new in zip(source, target):
        start = (old - new) // 2
        length = min(old, new)
        raw.append(slice(max(start, 0), max(start, 0) + length))
        prepared.append(slice(max(-start, 0), max(-start, 0) + length))
    return tuple(raw), tuple(prepared)


def _metadata_file(data_dir, case_id):
    return Path(data_dir) / "meta" / f"{case_id}.json"


def spacing_zyx(data_dir, case_id):
    """Return millimeters per voxel, assuming unit spacing for old NumPy cases."""
    path = _metadata_file(data_dir, case_id)
    if not path.exists():
        return (1.0, 1.0, 1.0)
    return tuple(json.loads(path.read_text(encoding="utf-8"))["spacing_zyx"])


def valid_window(data_dir, case_id, shape):
    """Return Z,Y,X slices covering acquired voxels, excluding artificial padding."""
    path = _metadata_file(data_dir, case_id)
    if not path.exists():
        return (slice(None),) * 3
    meta = json.loads(path.read_text(encoding="utf-8"))
    if tuple(shape) != tuple(meta["shape_zyx"]):
        raise ValueError(f"{case_id}: shape {tuple(shape)} disagrees with {path}")
    return _windows(meta["original_shape_zyx"], shape)[1]


def _restore(array, meta):
    """Undo the center transform for labels or region tensors."""
    shape = tuple(meta["original_shape_zyx"])
    if array.shape[:3] == shape:
        return array
    restored = np.zeros(shape + array.shape[3:], dtype=array.dtype)
    raw, prepared = _windows(shape, array.shape[:3])
    restored[raw] = array[prepared]
    return restored


def scoring_grid(labels, target, data_dir, case_id):
    """Restore both sides to the native grid, including missed tumors outside a crop."""
    path = _metadata_file(data_dir, case_id)
    if not path.is_file():
        return labels_to_regions(labels), target
    meta = json.loads(path.read_text(encoding="utf-8"))
    prediction = labels_to_regions(_restore(labels, meta))
    if meta.get("cropped_tumor_voxels", 0):
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
            truth = labels_to_regions(archive["source_labels"])
        if truth.shape != prediction.shape:
            raise ValueError(f"{case_id}: native label shape disagrees with metadata")
    else:
        truth = _restore(target, meta)
    return prediction, truth


def save_nifti(labels, data_dir, case_id, output_path):
    """Undo padding and fill cropped-away voxels with background on the raw grid."""
    path = _metadata_file(data_dir, case_id)
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}, cannot reconstruct the NIfTI grid")
    meta = json.loads(path.read_text(encoding="utf-8"))
    labels = np.asarray(labels)
    if labels.shape != tuple(meta["shape_zyx"]) or not np.isin(labels, [0, 1, 2, 4]).all():
        raise ValueError(f"{case_id}: expected labels 0, 1, 2, 4 of shape {meta['shape_zyx']}")
    restored = _restore(labels.astype(np.uint8, copy=False), meta)
    output = nib.Nifti1Image(restored.T, np.asarray(meta["affine"]))
    output.header.set_xyzt_units(meta["spatial_unit"])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, output_path)


def _correct_n4(volume, spacing):
    try:
        import SimpleITK as sitk
    except ImportError as exc:
        raise ImportError("--n4 requires pip install SimpleITK") from exc
    if not (volume > 0).any():
        return volume
    image = sitk.GetImageFromArray(volume)
    image.SetSpacing(tuple(reversed(spacing)))
    return sitk.GetArrayFromImage(sitk.N4BiasFieldCorrection(image, image > 0))


def _case_paths(root, unlabeled):
    # Allow nested HGG/LGG folders, but never silently merge duplicate IDs.
    folders = {p.parent for p in root.rglob("*.nii*") if p.name.endswith((".nii", ".nii.gz"))}
    if not folders:
        raise ValueError(f"no NIfTI cases found in {root}")
    cases = {}
    for folder in sorted(folders):
        case_id = folder.name
        if case_id in cases:
            raise ValueError(f"duplicate case ID {case_id}")
        paths = {}
        for name in MODALITIES if unlabeled else (*MODALITIES, "seg"):
            prefix = f"{case_id}_{name}.nii"
            choices = [p for p in (folder / prefix, folder / (prefix + ".gz")) if p.is_file()]
            if len(choices) != 1:
                raise ValueError(f"expected exactly one {folder / prefix}[.gz]")
            paths[name] = choices[0]
        cases[case_id] = paths
    return cases


def _load_case(paths, shape, n4):
    reference = nib.load(paths["flair"])
    source = reference.shape[::-1]
    if len(source) != 3 or min(source) < 1:
        raise ValueError(f"expected 3D volume at {paths['flair']}")
    shape = source if shape is None else shape
    raw, prepared = _windows(source, shape)
    unit = reference.header.get_xyzt_units()[0]
    to_mm = {"meter": 1000.0, "micron": 0.001}.get(unit, 1.0)
    spacing = nib.affines.voxel_sizes(reference.affine)[::-1] * to_mm
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError(f"invalid spacing at {paths['flair']}")
    meta = {
        "original_shape_zyx": source,
        "shape_zyx": shape,
        "affine": reference.affine.tolist(),
        "spatial_unit": unit,
        "spacing_zyx": spacing.tolist(),
    }

    def read(name):
        image = nib.load(paths[name])
        if (
            image.shape != reference.shape
            or image.header.get_xyzt_units()[0] != unit
            or not np.allclose(image.affine, reference.affine, atol=1e-4, rtol=0)
        ):
            raise ValueError(f"grid mismatch between {paths[name]} and {paths['flair']}")
        volume = image.get_fdata(dtype=np.float32).T
        if not np.isfinite(volume).all():
            raise ValueError(f"non-finite values in {paths[name]}")
        return volume

    image = np.full((*shape, 4), -9, dtype=np.float32)
    for i, name in enumerate(MODALITIES):
        volume = read(name)
        if n4:
            volume = _correct_n4(volume, meta["spacing_zyx"])
        image[prepared + (i,)] = normalize(volume)[raw]

    mask = source_labels = None
    if "seg" in paths:
        labels = read("seg")
        regions = labels_to_regions(labels)
        mask = np.zeros((*shape, 3), dtype=np.uint8)
        mask[prepared] = regions[raw]
        lost = int(np.count_nonzero(regions[..., 0]) - np.count_nonzero(mask[..., 0]))
        meta["cropped_tumor_voxels"] = lost
        if lost:
            source_labels = labels.astype(np.uint8)
            warnings.warn(
                f"{paths['seg']}: center crop excludes {lost} tumor voxels. "
                "Use --keep-shape to retain them in the input."
            )
    return image, mask, meta, source_labels


@contextmanager
def fresh_output(output):
    """Publish a complete dataset only after every case has passed validation."""
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"choose a new or empty output directory instead of {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        yield staged
        if output.exists():
            output.rmdir()  # An existing empty directory on Windows cannot be replaced.
        staged.rename(output)


def preprocess(input_dir, output, shape=DEFAULT_SHAPE, *, unlabeled=False, n4=False):
    """Convert a case directory or directory tree, one subject at a time."""
    if shape is not None and (len(shape) != 3 or min(shape) < 1):
        raise ValueError("shape must contain three positive sizes in Z Y X order")
    cases = _case_paths(Path(input_dir), unlabeled)
    with fresh_output(output) as dest:
        (dest / "image").mkdir()
        (dest / "meta").mkdir()
        if not unlabeled:
            (dest / "mask").mkdir()
        for i, (case_id, paths) in enumerate(cases.items(), 1):
            print(f"[{i}/{len(cases)}] {case_id}", flush=True)
            image, mask, meta, source_labels = _load_case(paths, shape, n4)
            if source_labels is not None:
                np.savez_compressed(dest / "meta" / f"{case_id}.npz", source_labels=source_labels)
            np.save(dest / "image" / f"{case_id}.npy", image)
            if mask is not None:
                np.save(dest / "mask" / f"{case_id}.npy", mask)
            _metadata_file(dest, case_id).write_text(
                json.dumps(meta, indent=2) + "\n", encoding="utf-8"
            )
            del image, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="BraTS 2020 NIfTI directory")
    parser.add_argument("--output", type=Path, required=True, help="new or empty output directory")
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument(
        "--shape",
        nargs=3,
        type=int,
        metavar=("Z", "Y", "X"),
        default=DEFAULT_SHAPE,
        help="center crop/pad to this size (default 160 160 160)",
    )
    sizes.add_argument("--keep-shape", action="store_true", help="keep the entire source grid")
    parser.add_argument("--unlabeled", action="store_true", help="skip segmentation masks")
    parser.add_argument(
        "--n4", action="store_true", help="apply SimpleITK N4 bias correction first"
    )
    args = parser.parse_args()
    preprocess(
        args.input,
        args.output,
        None if args.keep_shape else args.shape,
        unlabeled=args.unlabeled,
        n4=args.n4,
    )


if __name__ == "__main__":
    main()
