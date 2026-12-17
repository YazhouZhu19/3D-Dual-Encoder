"""Train a 3D dual encoder and select the best epoch on validation cases."""

import argparse
import csv
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import TrainDataset, case_ids, make_split, validate_split
from inference import evaluate, resolve_device
from loss import LOSS_NAMES, segmentation_loss
from metrics import summarize
from model import VARIANTS, seg_net


@dataclass
class Config:
    variant: str = "dual_attention"
    base_channels: int = 8
    loss: str = "dice_bce"
    batch_size: int = 1
    lr: float = 1e-4
    seed: int = 42
    patch_size: Optional[list] = None
    augment: bool = False
    amp: bool = False
    overlap: float = 0.5
    threshold: float = 0.5
    val_every: int = 1

    def __post_init__(self):
        if self.variant not in VARIANTS or self.loss not in LOSS_NAMES:
            raise ValueError("Invalid variant or loss")
        if self.lr <= 0 or not math.isfinite(self.lr) or self.seed < 0:
            raise ValueError("Use a finite positive learning rate and nonnegative seed")
        if min(self.batch_size, self.base_channels, self.val_every) < 1:
            raise ValueError("Batch size, channel width and validation interval must be positive")
        if self.patch_size is not None and (len(self.patch_size) != 3 or min(self.patch_size) < 1):
            raise ValueError("Use three positive patch dimensions")
        if not 0 < self.threshold < 1 or not 0 <= self.overlap < 1:
            raise ValueError("Require 0 < threshold < 1 and 0 <= overlap < 1")


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path, obj):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def load_model(checkpoint, device):
    """Load a run checkpoint or the original torch.save(state_dict) .npz file."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "model" not in state:
        # State dictionaries from the original training script have no config.
        state = {"config": asdict(Config(variant="legacy", loss="original")), "model": state}
    cfg = Config(**state["config"])
    model = seg_net(cfg.base_channels, cfg.variant)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), cfg, state.get("split"), state.get("epoch")


def _check_interrupted_start(output, cfg, split):
    """An interrupted first epoch may leave just the initial run metadata."""
    allowed = {"config.json", "split.json", "run.json"}
    if any(p.name not in allowed or p.is_symlink() or not p.is_file() for p in output.iterdir()):
        raise FileExistsError(
            f"No last.pt and unexpected artifacts in {output}. Choose a new run directory"
        )
    saved_cfg = json.loads((output / "config.json").read_text(encoding="utf-8"))
    saved_split = json.loads((output / "split.json").read_text(encoding="utf-8"))
    if saved_cfg != asdict(cfg) or saved_split != split:
        raise ValueError("Training settings or partition changed since the interrupted start")


def train(data_dir, output, split, cfg, epochs, device="auto", workers=0, resume=False):
    """Train through the requested total epoch. The test subset is never scored here."""
    output = Path(output)
    device = resolve_device(device)
    if epochs < 1 or workers < 0:
        raise ValueError("epochs must be positive and workers nonnegative")
    if cfg.amp and device.type != "cuda":
        raise ValueError("Mixed precision requires a CUDA device")
    validate_split(split, case_ids(data_dir))
    output.mkdir(parents=True, exist_ok=True)
    if not resume and any(output.iterdir()):
        raise FileExistsError(f"Use --resume or a new run directory, {output} is not empty")
    if resume and not (output / "last.pt").exists():
        _check_interrupted_start(output, cfg, split)
        print("No checkpoint saved yet. Restarting epoch 1.", flush=True)
        resume = False
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = seg_net(cfg.base_channels, cfg.variant).to(device)
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=cfg.lr, betas=(0.5, 0.999)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)
    start, best, history = 1, -1.0, []
    if resume:
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        if state["config"] != asdict(cfg) or state["split"] != split:
            raise ValueError("Training settings or partition changed since last.pt")
        start = state["epoch"] + 1
        if start > epochs:
            raise ValueError(f"--epochs must be at least {start} to resume")
        if not (output / "best.pt").is_file():
            raise FileNotFoundError("Missing best.pt in the run being resumed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        best, history = state["best_dice"], state["history"]
        del state

    dataset = TrainDataset(data_dir, split["train"], cfg.seed, cfg.patch_size, cfg.augment)
    generator = torch.Generator()
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    write_json(output / "split.json", split)
    write_json(output / "config.json", asdict(cfg))
    write_json(
        output / "run.json",
        {
            "epochs": epochs,
            "workers": workers,
            "device": str(device),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        },
    )
    for epoch in range(start, epochs + 1):
        t0 = time.monotonic()
        dataset.epoch = epoch
        generator.manual_seed(cfg.seed + epoch)
        model.train()
        total = 0.0
        for image, mask in loader:
            image, mask = image.to(device), mask.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=cfg.amp):
                logits = model(image)
                loss = segmentation_loss(logits, mask, cfg.loss)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(image)
        train_loss = total / len(dataset)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_dice_WT": None,
            "val_dice_TC": None,
            "val_dice_ET": None,
            "val_mean_dice": None,
        }
        snapshot = {
            "config": asdict(cfg),
            "split": split,
            "epoch": epoch,
            "model": model.state_dict(),
        }
        message = f"epoch {epoch}/{epochs}  train loss {train_loss:.5f}"
        if epoch == 1 or epoch % cfg.val_every == 0:
            scores = evaluate(
                model,
                data_dir,
                split["val"],
                device,
                patch_size=cfg.patch_size,
                threshold=cfg.threshold,
                overlap=cfg.overlap,
            )
            summary = summarize(list(scores.values()))
            for metric in ("dice_WT", "dice_TC", "dice_ET", "mean_dice"):
                row["val_" + metric] = summary[metric]["mean"]
            dice = row["val_mean_dice"]
            message += f"  validation Dice {dice:.5f}"
            if dice > best:
                best = dice
                save_checkpoint(output / "best.pt", {**snapshot, "best_dice": best})
        history.append(row)
        save_checkpoint(
            output / "last.pt",
            {
                **snapshot,
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best_dice": best,
            },
        )
        write_csv(output / "history.csv", history)
        print(f"{message}  ({time.monotonic() - t0:.1f}s)", flush=True)
    return history


def add_training_options(parser):
    parser.add_argument("--epochs", "--num_epoch", type=int, default=100)
    parser.add_argument("--batch-size", "--batch_size", type=int, default=1)
    parser.add_argument("--base-channels", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--augment", action="store_true", help="random spatial flips")
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        metavar=("Z", "Y", "X"),
        help="random training crops and sliding-window evaluation",
    )
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--device", default="auto", help="auto (CUDA or CPU), cpu, cuda, cuda:0 ..."
    )
    parser.add_argument("--amp", action="store_true", help="CUDA mixed precision")
    parser.add_argument(
        "--split-file", type=Path, help="JSON partition with train, val, optional test"
    )
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.0)


def split_from_args(args):
    return make_split(
        case_ids(args.data_dir),
        args.split_seed,
        args.val_fraction,
        args.test_fraction,
        args.split_file,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="dual_attention")
    parser.add_argument("--loss", choices=LOSS_NAMES, default="dice_bce")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume", action="store_true", help="continue last.pt or retry an interrupted first epoch"
    )
    add_training_options(parser)
    args, _ = parser.parse_known_args()
    if args.resume:
        parser.set_defaults(**json.loads((args.output / "config.json").read_text(encoding="utf-8")))
        if not args.split_file:
            parser.set_defaults(split_file=args.output / "split.json")
    args = parser.parse_args()
    cfg = Config(**{key: vars(args)[key] for key in Config.__dataclass_fields__})
    train(
        args.data_dir,
        args.output,
        split_from_args(args),
        cfg,
        args.epochs,
        args.device,
        args.workers,
        args.resume,
    )


if __name__ == "__main__":
    main()
