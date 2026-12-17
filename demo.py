"""Run the documented CPU experiment on synthetic NIfTI cases."""

import argparse
from pathlib import Path

from check_result import visualize
from dataset import case_ids, make_split
from evaluation import run_evaluation
from main import Config, train
from synthetic import generate


def run_demo(output, epochs=35):
    output = Path(output)
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Choose a new or empty demo directory instead of {output}")

    data_dir = generate(output / "data", cases=20, size=24, seed=2026)
    partition = Path(__file__).resolve().parent / "docs" / "synthetic" / "split.json"
    split = make_split(case_ids(data_dir), split_file=partition)
    cfg = Config(base_channels=2, batch_size=2, lr=0.002, augment=True, seed=7)
    model_dir = output / "model"
    train(data_dir, model_dir, split, cfg, epochs, device="cpu")

    test_dir = output / "test"
    report = run_evaluation(data_dir, model_dir / "best.pt", test_dir, subset="test", device="cpu")
    case = report["cases"][0]
    preview = output / "preview.png"
    z = visualize(data_dir, test_dir, case, preview)
    print(f"Selected epoch {report['epoch']} of {epochs} on validation Dice")
    print(f"Synthetic test metrics: {test_dir / 'summary.json'}")
    print(f"Preview of {case}, slice {z}: {preview}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/quickstart"),
        help="new or empty directory (default runs/quickstart)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=35,
        help="35 for the reference run, 1 for an installation check",
    )
    args = parser.parse_args()
    try:
        run_demo(args.output, args.epochs)
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
