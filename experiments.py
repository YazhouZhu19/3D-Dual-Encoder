"""Run controlled architecture and loss ablations on a single subject split."""

import argparse
import csv
import json
from pathlib import Path

import torch

from evaluation import run_evaluation
from main import Config, add_training_options, split_from_args, train, write_csv, write_json
from metrics import summarize

# Each key is a separate arm in the paired experiment.
ARMS = {
    "single": ("single", "dice_bce"),
    "dual": ("dual", "dice_bce"),
    "attention": ("dual_attention", "dice_bce"),
    "attention_original": ("dual_attention", "original"),
    "legacy_original": ("legacy", "original"),
}


def run_suite(args):
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        raise ValueError("Choose distinct training seeds and experiment arms")
    split = split_from_args(args)
    if not split.get("test"):
        raise ValueError("Reserve a disjoint test set for experiments")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    options = {k: v for k, v in vars(args).items() if k in Config.__dataclass_fields__}
    settings = {
        **options,
        "seeds": args.seeds,
        "arms": args.arms,
        "epochs": args.epochs,
        "device": args.device,
        "metrics_only": args.metrics_only,
        "hd95": args.hd95,
    }
    if args.resume:
        saved = json.loads((output / "settings.json").read_text(encoding="utf-8"))
        # The initial runner always exported volumes and computed HD95.
        saved.setdefault("metrics_only", False)
        saved.setdefault("hd95", True)
        saved_split = json.loads((output / "split.json").read_text(encoding="utf-8"))
        if saved != settings or saved_split != split:
            raise ValueError("Suite settings or partition changed since the previous run")
    else:
        if any(output.iterdir()):
            raise FileExistsError("Choose a new output directory or resume the existing suite")
        write_json(output / "split.json", split)
        write_json(output / "settings.json", settings)
    rows, cases, aggregate = [], [], {}
    for arm in args.arms:
        variant, loss = ARMS[arm]
        by_seed = []
        for seed in args.seeds:
            print(f"\n{arm} | seed {seed}", flush=True)
            folder = output / arm / f"seed-{seed}"
            cfg = Config(**options, variant=variant, loss=loss, seed=seed)
            last = folder / "last.pt"
            history = []
            if args.resume and last.exists():
                history = torch.load(last, map_location="cpu", weights_only=True)["history"]
            if len(history) < args.epochs:
                history = train(
                    args.data_dir,
                    folder,
                    split,
                    cfg,
                    args.epochs,
                    args.device,
                    args.workers,
                    resume=args.resume and folder.exists() and any(folder.iterdir()),
                )
            report_path = folder / "test" / "summary.json"
            if args.resume and report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
            else:
                report = run_evaluation(
                    args.data_dir,
                    folder / "best.pt",
                    folder / "test",
                    subset="test",
                    device=args.device,
                    metrics_only=args.metrics_only,
                    hd95=args.hd95,
                )
            best = history[report["epoch"] - 1]
            scores = {
                k: report["metrics"][k]["mean"]
                for k in ("dice_WT", "dice_TC", "dice_ET", "mean_dice")
            }
            by_seed.append(scores)
            run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            rows.append(
                {
                    "arm": arm,
                    "variant": variant,
                    "loss": loss,
                    "seed": seed,
                    "trainable": run["trainable_parameters"],
                    "best_epoch": best["epoch"],
                    "val_mean_dice": best["val_mean_dice"],
                    **scores,
                }
            )
            write_csv(output / "results.csv", rows)
            with (folder / "test" / "cases.csv").open(encoding="utf-8", newline="") as stream:
                cases.extend({"arm": arm, "seed": seed, **row} for row in csv.DictReader(stream))
            write_csv(output / "cases.csv", cases)
        aggregate[arm] = summarize(by_seed)
        write_json(output / "aggregate.json", aggregate)
        print(f"{arm} test Dice across seeds: {aggregate[arm]['mean_dice']['mean']:.5f}")
    return aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 42])
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument(
        "--resume", action="store_true", help="continue a suite with the same arguments"
    )
    parser.add_argument("--metrics-only", action="store_true", help="omit prediction volumes")
    parser.add_argument("--skip-hd95", dest="hd95", action="store_false")
    add_training_options(parser)
    parser.set_defaults(test_fraction=0.2)
    run_suite(parser.parse_args())


if __name__ == "__main__":
    main()
