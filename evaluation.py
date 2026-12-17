"""Score a held-out subset or export segmentations for unlabeled cases."""

import argparse
from pathlib import Path

from data import fresh_output
from dataset import case_ids, validate_split
from inference import evaluate, resolve_device
from main import load_model, write_csv, write_json
from metrics import summarize


def run_evaluation(
    data_dir,
    checkpoint,
    output,
    *,
    device="auto",
    subset="val",
    predict_only=False,
    patch_size=None,
    overlap=None,
    threshold=None,
    tta=False,
    save_probabilities=False,
    hd95=True,
    metrics_only=False,
):
    if metrics_only and (save_probabilities or predict_only):
        raise ValueError("--metrics-only requires labeled cases and no probability export")
    device = resolve_device(device)
    model, cfg, split, epoch = load_model(checkpoint, device)
    ids = case_ids(data_dir, labeled=not predict_only)
    if subset != "all":
        if not split:
            raise ValueError("No recorded split in checkpoint. Use --subset all on external data")
        validate_split(split)
        missing = set(split.get(subset, [])) - set(ids)
        if missing:
            raise ValueError(f"Missing {subset} cases: {sorted(missing)[:5]}")
        ids = split.get(subset)
        if not ids:
            raise ValueError(f"No cases in the {subset} split")
    options = {
        "patch_size": patch_size if patch_size is not None else cfg.patch_size,
        "threshold": threshold if threshold is not None else cfg.threshold,
        "overlap": overlap if overlap is not None else cfg.overlap,
        "tta": tta,
        "labeled": not predict_only,
        "save_probabilities": save_probabilities,
        "include_hd95": hd95 and not predict_only,
    }
    with fresh_output(output) as dest:
        scores = evaluate(
            model, data_dir, ids, device, output=None if metrics_only else dest, **options
        )
        report = {
            "subset": subset,
            "cases": ids,
            "metrics_only": metrics_only,
            "without_native_metadata": [
                case for case in ids if not (Path(data_dir) / "meta" / f"{case}.json").is_file()
            ],
            "epoch": epoch,
            "variant": cfg.variant,
            "loss": cfg.loss,
            "seed": cfg.seed if epoch is not None else None,
            **options,
        }
        if scores:
            report["metrics"] = summarize(list(scores.values()))
            write_csv(dest / "cases.csv", [{"case_id": k, **v} for k, v in scores.items()])
            print(f"{subset} mean Dice: {report['metrics']['mean_dice']['mean']:.5f}")
        write_json(dest / "summary.json", report)
    print(f"Saved results for {len(ids)} cases in {output}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--subset",
        choices=["train", "val", "test", "all"],
        help="default val for evaluation, all for --predict-only",
    )
    parser.add_argument("--predict-only", action="store_true", help="do not read any masks")
    parser.add_argument("--patch-size", type=int, nargs=3, metavar=("Z", "Y", "X"))
    parser.add_argument("--overlap", type=float)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--tta", action="store_true", help="also average three axis flips")
    parser.add_argument("--save-probabilities", action="store_true")
    parser.add_argument("--metrics-only", action="store_true", help="skip array and NIfTI export")
    parser.add_argument("--skip-hd95", dest="hd95", action="store_false")
    args = parser.parse_args()
    if not args.subset:
        args.subset = "all" if args.predict_only else "val"
    run_evaluation(**vars(args))


if __name__ == "__main__":
    main()
