"""Save an aligned axial MRI, reference, prediction and label error comparison as PNG."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data import MODALITIES, regions_to_labels, spacing_zyx
from dataset import load_case

# Exclusive BraTS 2020 labels, ordered from the outermost to innermost tissue.
LABELS = {
    2: ("#48D4BC", "Edema (2)"),
    1: ("#F2B451", "Non-enhancing core (1)"),
    4: ("#ED75AC", "Enhancing core (4)"),
}
ERRORS = {
    1: ("#FF7058", "Extra tumor"),
    2: ("#58B8FF", "Missed tumor"),
    3: ("#C899FF", "Wrong subtype"),
}


def choose_slice(mask, prediction, slice_index=None):
    """Prefer the largest reference WT, then predicted WT, then the middle slice."""
    depth = prediction.shape[0]
    if slice_index is not None:
        if not 0 <= slice_index < depth:
            raise ValueError(f"slice index must be between 0 and {depth - 1}")
        return slice_index
    if mask is not None and mask[..., 0].any():
        return int(np.count_nonzero(mask[..., 0], axis=(1, 2)).argmax())
    counts = np.count_nonzero(prediction, axis=(1, 2))
    return int(counts.argmax()) if counts.any() else depth // 2


def error_map(target, prediction):
    """Mark extra, missed and misclassified tumor pixels separately."""
    extra = (target == 0) & (prediction != 0)
    missed = (target != 0) & (prediction == 0)
    return np.select([extra, missed, target != prediction], [1, 2, 3], 0).astype(np.uint8)


def _window(image):
    """Window the slice without letting the preprocessing background set its range."""
    foreground = image != -9
    pixels = np.zeros(image.shape, dtype=np.uint8)
    values = image[foreground].astype(np.float64)
    if values.size:
        low, high = np.percentile(values, (0.5, 99.5))
        if high > low:
            pixels[foreground] = 28 + 202 * np.clip((values - low) / (high - low), 0, 1)
        else:
            pixels[foreground] = 128 if values.any() or not foreground.all() else 0
    return Image.fromarray(pixels)


def _overlay(gray, labels, palette):
    classes = Image.fromarray(labels.astype(np.uint8)).resize(gray.size, Image.Resampling.NEAREST)
    base = gray.convert("RGB")
    tint = base.copy()
    for value, (color, _) in palette.items():
        tint.paste(color, mask=classes.point(lambda pixel: 255 if pixel == value else 0))
    return Image.blend(base, tint, 0.86)


def _font(size, bold=False):
    for name in (
        ("DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold else ("DejaVuSans.ttf", "Arial.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow 10.0
        return ImageFont.load_default()


def _render(image, target, prediction, modality, z, spacing):
    # The same physical aspect ratio and intensity window apply to every panel.
    side, margin, gap = 360, 36, 20
    height, width = image.shape
    scale = side / max(width * spacing[2], height * spacing[1])
    size = (max(1, round(width * spacing[2] * scale)), max(1, round(height * spacing[1] * scale)))
    gray = _window(image).resize(size, Image.Resampling.BILINEAR)
    panels = [(modality.upper() + " MRI", gray, None)]
    if target is not None:
        panels.append(("Reference", _overlay(gray, target, LABELS), target))
    panels.append(("Prediction", _overlay(gray, prediction, LABELS), prediction))
    legends = [("TUMOR LABELS", LABELS)]
    if target is not None:
        errors = error_map(target, prediction)
        dimmed = gray.point(lambda value: int(0.55 * value))
        panels.append(("Label errors", _overlay(dimmed, errors, ERRORS), errors))
        legends.append(("ERROR TYPES", ERRORS))

    total = margin * 2 + (side + gap) * len(panels) - gap
    canvas = Image.new("RGB", (total, side + 248), "#101824")
    draw = ImageDraw.Draw(canvas)
    bright, muted = "#F1F5FC", "#ACBDD1"
    title, heading = _font(32, True), _font(22, True)
    body, small = _font(18), _font(15, True)
    draw.text((margin, 42), "Segmentation review", bright, title, anchor="lm")
    detail = f"Axial z = {z}     /     {width} x {height} pixels"
    draw.text((total - margin, 42), detail, muted, body, anchor="rm")
    draw.line((margin, 78, total - margin, 78), "#324257")
    for i, (name, panel, labels) in enumerate(panels):
        x = margin + i * (side + gap)
        draw.text((x, 111), name, bright, heading, anchor="lm")
        if labels is not None:
            count = f"{np.count_nonzero(labels):,} px"
            draw.text((x + side, 111), count, muted, body, anchor="rm")
        draw.rectangle((x, 136, x + side - 1, 136 + side - 1), "black")
        canvas.paste(panel, (x + (side - panel.width) // 2, 136 + (side - panel.height) // 2))

    for i, (heading, palette) in enumerate(legends):
        x = margin + i * 2 * (side + gap)
        y = side + 209
        draw.text((x, y - 35), heading, muted, small, anchor="lm")
        for color, label in palette.values():
            draw.rounded_rectangle((x, y - 8, x + 16, y + 8), radius=4, fill=color)
            draw.text((x + 26, y), label, bright, body, anchor="lm")
            x += 60 + round(draw.textlength(label, font=body))
    return canvas


def visualize(data_dir, predictions, case_id, output, slice_index=None, modality="flair"):
    """Write one PNG and return its zero-based index on the prepared Z grid."""
    if not case_id or case_id in {".", ".."} or "/" in case_id or "\\" in case_id:
        raise ValueError("expected a case ID without a path")
    output = Path(output)
    if output.suffix.lower() != ".png":
        raise ValueError("output must be a .png file")
    labeled = (Path(data_dir) / "mask" / f"{case_id}.npy").is_file()
    image, mask = load_case(data_dir, case_id, labeled=labeled)
    path = Path(predictions) / "labels" / f"{case_id}.npy"
    prediction = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        prediction.shape != image.shape[:3]
        or prediction.dtype.kind not in "iuf"
        or not np.isin(prediction, [0, 1, 2, 4]).all()
    ):
        raise ValueError("expected an aligned Z,Y,X prediction with labels 0, 1, 2, 4")
    z = choose_slice(mask, prediction, slice_index)
    target = None if mask is None else regions_to_labels(mask[z : z + 1])[0]
    canvas = _render(
        image[z, ..., MODALITIES.index(modality)],
        target,
        prediction[z],
        modality,
        z,
        spacing_zyx(data_dir, case_id),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return z


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, required=True, help="prepared image and optional mask directories"
    )
    parser.add_argument(
        "--predictions", type=Path, required=True, help="prediction directory containing labels/"
    )
    parser.add_argument("--case-id", required=True, help="case stem without .npy")
    parser.add_argument("--output", type=Path, required=True, help="destination .png file")
    parser.add_argument(
        "--slice",
        dest="slice_index",
        type=int,
        help="zero-based Z index, default largest tumor slice",
    )
    parser.add_argument("--modality", choices=MODALITIES, default="flair")
    args = parser.parse_args(argv)
    try:
        z = visualize(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {args.modality.upper()} comparison at axial slice z={z}")


if __name__ == "__main__":
    main()
