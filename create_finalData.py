"""Convert between per-case BraTS arrays and legacy stacked NumPy files.

Stack order is recorded in ids.txt. Image and mask rows in an old pair of
stacks must already correspond. Their order cannot be inferred from the data.
"""

import argparse
from pathlib import Path, PureWindowsPath
from shutil import copyfile

import numpy as np

from data import fresh_output


def _check_ids(ids):
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("case IDs must be nonempty and unique")
    for name in ids:
        if (
            not name
            or name.startswith(".")
            or Path(name).name != name
            or PureWindowsPath(name).name != name
            or len(name.splitlines()) != 1
        ):
            raise ValueError(f"invalid case ID {name!r}")


def _copy_meta(source, dest, ids):
    for name in ids:
        path = source / "meta" / f"{name}.json"
        if path.is_file():
            (dest / "meta").mkdir(exist_ok=True)
            copyfile(path, dest / "meta" / path.name)
            native = path.with_suffix(".npz")
            if native.is_file() and (
                (dest / "mask").exists() or (dest / "finalMask.npy").is_file()
            ):
                copyfile(native, dest / "meta" / native.name)


def _checked(array, expected, name):
    if array.shape != expected or array.dtype.kind not in "biuf":
        raise ValueError(f"{name}: expected a numeric array of shape {expected}")
    if expected[-1] == 4:
        image = np.asarray(array, dtype=np.float32)
        if not np.isfinite(image).all():
            raise ValueError(f"{name}: non-finite image values")
        return image
    if not np.isin(array, [0, 1]).all() or (array[..., 1:] > array[..., :-1]).any():
        raise ValueError(f"{name}: mask must be binary with ET inside TC inside WT")
    return np.asarray(array, dtype=np.uint8)


def _write_stack(folder, path, ids, shape, dtype):
    # A single NumPy header followed by C-order records keeps memory bounded,
    # including when the destination is larger than available virtual memory.
    header = {"descr": np.dtype(dtype).str, "fortran_order": False, "shape": (len(ids), *shape)}
    with path.open("wb") as stream:
        np.lib.format.write_array_header_1_0(stream, header)
        for name in ids:
            file = folder / f"{name}.npy"
            array = np.load(file, mmap_mode="r")
            np.ascontiguousarray(_checked(array, shape, file)).tofile(stream)


def pack(data_dir, output):
    """Pair by exact filename and stream each case into a stack."""
    data_dir = Path(data_dir)
    images = data_dir / "image"
    masks = data_dir / "mask"
    ids = sorted(path.stem for path in images.glob("*.npy"))
    _check_ids(ids)
    if masks.exists() and sorted(path.stem for path in masks.glob("*.npy")) != ids:
        raise ValueError("image and mask case IDs do not match")
    first = np.load(images / f"{ids[0]}.npy", mmap_mode="r")
    if first.ndim != 4 or min(first.shape) < 1:
        raise ValueError("expected images with shape (Z,Y,X,4)")
    spatial = first.shape[:3]
    with fresh_output(output) as dest:
        _write_stack(images, dest / "finalImage.npy", ids, (*spatial, 4), np.float32)
        if masks.exists():
            _write_stack(masks, dest / "finalMask.npy", ids, (*spatial, 3), np.uint8)
        (dest / "ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        _copy_meta(data_dir, dest, ids)


def unpack(images, output, *, masks=None, ids=None):
    """Stream an old (N,Z,Y,X,C) pair of stacks into individual .npy files."""
    image = np.load(images, mmap_mode="r")
    if image.ndim != 5 or min(image.shape) < 1 or image.shape[-1] != 4:
        raise ValueError("expected stacked images of shape (N,Z,Y,X,4)")
    mask = None
    if masks is not None:
        mask = np.load(masks, mmap_mode="r")
        if mask.shape != (*image.shape[:-1], 3):
            raise ValueError("expected matching stacked masks of shape (N,Z,Y,X,3)")
    if ids is None:
        names = [f"case_{i:04d}" for i in range(len(image))]
    else:
        names = Path(ids).read_text(encoding="utf-8").splitlines()
    _check_ids(names)
    if len(names) != len(image):
        raise ValueError("expected one case ID for every image")
    with fresh_output(output) as dest:
        for folder, stack in [("image", image), ("mask", mask)]:
            if stack is None:
                continue
            (dest / folder).mkdir()
            for i, name in enumerate(names):
                np.save(dest / folder / f"{name}.npy", _checked(stack[i], stack.shape[1:], name))
        if ids is not None:
            _copy_meta(Path(ids).parent, dest, names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pack", help="stack cases in sorted case ID order")
    p.add_argument(
        "--data-dir", type=Path, required=True, help="directory with image/ and optional mask/"
    )
    p.add_argument("--output", type=Path, required=True, help="new or empty output directory")
    u = commands.add_parser("unpack", help="split existing stacks into per-case arrays")
    u.add_argument("--images", type=Path, required=True, help="stacked N,Z,Y,X,4 NumPy file")
    u.add_argument("--masks", type=Path, help="matching N,Z,Y,X,3 NumPy file")
    u.add_argument(
        "--ids", type=Path, help="ordered IDs, one per line (default case_0000, case_0001, ...)"
    )
    u.add_argument("--output", type=Path, required=True, help="new or empty output directory")
    args = parser.parse_args()
    if args.command == "pack":
        pack(args.data_dir, args.output)
    else:
        unpack(args.images, args.output, masks=args.masks, ids=args.ids)


if __name__ == "__main__":
    main()
