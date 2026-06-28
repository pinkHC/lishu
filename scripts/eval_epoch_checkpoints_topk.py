#!/usr/bin/env python3
"""Evaluate saved epoch checkpoints on the original validation split."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_calligraphy_baseline import (
    build_model_for_checkpoint,
    get_device,
    get_int_arg,
    load_split,
    make_loader,
    split_samples,
)


EPOCH_RE = re.compile(r"epoch_(\d+)\.pt$")


@torch.no_grad()
def evaluate_topk(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    no_progress: bool,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_top1 = 0
    total_top5 = 0
    total_count = 0

    for images, labels in tqdm(loader, desc="validation", leave=False, disable=no_progress):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        _, top5 = logits.topk(k=min(5, logits.size(1)), dim=1)
        total_loss += loss.item() * batch_size
        total_top1 += (top5[:, 0] == labels).sum().item()
        total_top5 += (top5 == labels.unsqueeze(1)).any(dim=1).sum().item()
        total_count += batch_size

    return {
        "val_loss": total_loss / total_count,
        "val_top1_acc": total_top1 / total_count,
        "val_top5_acc": total_top5 / total_count,
        "num_val_samples": total_count,
    }


def checkpoint_epoch(path: Path) -> int:
    match = EPOCH_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot parse epoch number from checkpoint name: {path}")
    return int(match.group(1))


def load_epoch_logs(run_dir: Path) -> dict[int, dict]:
    logs: dict[int, dict] = {}
    log_dir = run_dir / "epoch_logs"
    if not log_dir.exists():
        return logs

    for path in sorted(log_dir.glob("epoch_*.json")):
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        logs[int(data["epoch"])] = data
    return logs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/calligraphy_cnn_min5_40ep")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output-csv", default=None)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--start-epoch", type=int, default=None)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else run_dir / "epoch_checkpoints"
    output_csv = Path(args.output_csv) if args.output_csv else run_dir / "epoch_validation_top5.csv"

    samples, class_to_idx, _ = load_split(run_dir)
    val_samples = split_samples(samples, "val")
    if not val_samples:
        raise ValueError(f"No validation samples found in {run_dir / 'split.csv'}")

    checkpoints = sorted(checkpoint_dir.glob("epoch_*.pt"), key=checkpoint_epoch)
    if args.start_epoch is not None:
        checkpoints = [path for path in checkpoints if checkpoint_epoch(path) >= args.start_epoch]
    if not checkpoints:
        raise FileNotFoundError(f"No epoch checkpoints found in {checkpoint_dir}")

    first_checkpoint = torch.load(checkpoints[0], map_location="cpu")
    model_args = first_checkpoint.get("args", {})
    channels = get_int_arg(model_args, "channels", 1)

    device = get_device()
    model = build_model_for_checkpoint(model_args, num_classes=len(class_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss()
    val_loader = make_loader(
        val_samples,
        image_size=args.image_size,
        channels=channels,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    epoch_logs = load_epoch_logs(run_dir)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    file_mode = "a" if args.append else "w"
    write_header = not args.append or not output_csv.exists() or output_csv.stat().st_size == 0
    with output_csv.open(file_mode, newline="", encoding="utf-8") as handle:
        fieldnames = [
            "epoch",
            "checkpoint",
            "val_loss",
            "val_top1_acc",
            "val_top5_acc",
            "num_val_samples",
            "logged_val_top1_acc",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for checkpoint_path in checkpoints:
            epoch = checkpoint_epoch(checkpoint_path)
            checkpoint = torch.load(checkpoint_path, map_location=device)
            if checkpoint.get("class_to_idx") != class_to_idx:
                raise ValueError(f"class_to_idx mismatch for {checkpoint_path}")
            if checkpoint.get("args", {}).get("model") != model_args.get("model"):
                raise ValueError(f"Model type mismatch for {checkpoint_path}")
            model.load_state_dict(checkpoint["model_state"])

            metrics = evaluate_topk(model, val_loader, criterion, device, args.no_progress)
            logged = epoch_logs.get(epoch, {})
            row = {
                "epoch": epoch,
                "checkpoint": str(checkpoint_path),
                "val_loss": metrics["val_loss"],
                "val_top1_acc": metrics["val_top1_acc"],
                "val_top5_acc": metrics["val_top5_acc"],
                "num_val_samples": metrics["num_val_samples"],
                "logged_val_top1_acc": logged.get("val_acc", ""),
            }
            writer.writerow(row)
            handle.flush()
            print(
                f"epoch={epoch} "
                f"val_top1_acc={metrics['val_top1_acc']:.4f} "
                f"val_top5_acc={metrics['val_top5_acc']:.4f}"
            )

    print(f"Saved validation top-k CSV to: {output_csv}")


if __name__ == "__main__":
    main()
