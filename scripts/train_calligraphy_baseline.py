#!/usr/bin/env python3
"""Train/test a lightweight Chinese calligraphy character classifier."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


EXPECTED_ENV = "lishu"
EXPECTED_PREFIX = Path("/home/uragano/miniforge3/envs/lishu")


def require_lishu_env() -> None:
    executable = Path(sys.executable).resolve()
    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    conda_prefix = os.environ.get("CONDA_PREFIX")

    print(f"Detected Python executable: {executable}")
    print(f"Detected CONDA_DEFAULT_ENV: {conda_env}")
    print(f"Detected CONDA_PREFIX: {conda_prefix}")

    in_named_env = conda_env == EXPECTED_ENV
    in_expected_prefix = str(executable).startswith(str(EXPECTED_PREFIX))
    if not (in_named_env or in_expected_prefix):
        raise SystemExit(
            "This script must be run inside the Miniforge 'lishu' environment.\n"
            "Use:\n"
            "  conda run -n lishu python scripts/train_calligraphy_baseline.py ...\n"
            f"Expected prefix: {EXPECTED_PREFIX}\n"
            f"Actual executable: {executable}"
        )


require_lishu_env()

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.polarity import apply_polarity

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


@dataclass(frozen=True)
class Sample:
    path: Path
    char: str
    label: int
    split: str


class CalligraphyDataset(Dataset):
    def __init__(self, samples: list[Sample], image_size: int, channels: int) -> None:
        self.samples = samples
        self.image_size = image_size
        self.channels = channels

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image = load_image(sample.path, self.image_size, self.channels)
        return image, sample.label


class SmallCalligraphyCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),
            nn.MaxPool2d(2),
            conv_block(32, 64),
            nn.MaxPool2d(2),
            conv_block(64, 128),
            nn.MaxPool2d(2),
            conv_block(128, 256),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(args: argparse.Namespace | dict, num_classes: int) -> nn.Module:
    model_name = get_str_arg(args, "model", "small_cnn")
    pretrained = get_str_arg(args, "pretrained", "none")

    if model_name == "small_cnn":
        return SmallCalligraphyCNN(num_classes=num_classes)
    if model_name == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported model: {model_name}")


def build_model_for_checkpoint(args: argparse.Namespace | dict, num_classes: int) -> nn.Module:
    if isinstance(args, dict):
        model_args = dict(args)
        model_args["pretrained"] = "none"
    else:
        model_args = argparse.Namespace(**vars(args))
        model_args.pretrained = "none"
    return build_model(model_args, num_classes=num_classes)


def build_resnet18(num_classes: int, pretrained: str) -> nn.Module:
    try:
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:
        raise RuntimeError(
            "torchvision is required for --model resnet18. "
            "Install it with: conda run -n lishu python -m pip install -r requirements.txt"
        ) from exc

    if pretrained == "imagenet":
        weights = ResNet18_Weights.DEFAULT
    elif pretrained == "none":
        weights = None
    else:
        raise ValueError(f"Unsupported pretrained setting for resnet18: {pretrained}")

    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def get_arg(args: argparse.Namespace | dict, name: str, default=None):
    if isinstance(args, dict):
        return args.get(name, default)
    return getattr(args, name, default)


def get_str_arg(args: argparse.Namespace | dict, name: str, default: str) -> str:
    value = get_arg(args, name, default)
    if isinstance(value, str):
        return value
    if value is None:
        return default
    return str(value)


def get_int_arg(args: argparse.Namespace | dict, name: str, default: int) -> int:
    value = get_arg(args, name, default)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return int(value)
    if value is None:
        return default
    raise TypeError(f"Argument {name!r} must be int-compatible, got {value!r}")


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def load_image(path: Path, image_size: int, channels: int) -> torch.Tensor:
    if channels not in {1, 3}:
        raise ValueError(f"Unsupported channel count: {channels}")

    with Image.open(path) as image:
        image = apply_polarity(image.convert("L"))
        width, height = image.size
        side = max(width, height)
        canvas = Image.new("L", (side, side), color=255)
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        canvas = canvas.resize((image_size, image_size), Image.Resampling.BILINEAR)
        array = np.asarray(canvas, dtype=np.float32) / 255.0
        array = (array - 0.5) / 0.5
        tensor = torch.from_numpy(array).unsqueeze(0)
        if channels == 3:
            tensor = tensor.repeat(3, 1, 1)
        return tensor


def scan_dataset(data_root: Path) -> dict[str, list[Path]]:
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {data_root}")
    if not data_root.is_dir():
        raise NotADirectoryError(f"Dataset root is not a directory: {data_root}")

    classes: dict[str, list[Path]] = {}
    for class_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        files = sorted(
            p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if files:
            classes[class_dir.name] = files
    return classes


def build_split(
    data_root: Path,
    min_samples: int,
    max_classes: int | None,
    seed: int,
) -> tuple[list[Sample], dict[str, int], dict[int, str], dict[str, int]]:
    all_classes = scan_dataset(data_root)
    eligible = {char: paths for char, paths in all_classes.items() if len(paths) >= min_samples}
    if max_classes is not None:
        selected = sorted(eligible.items(), key=lambda item: (-len(item[1]), item[0]))[:max_classes]
        eligible = dict(selected)

    ordered_chars = sorted(eligible)
    class_to_idx = {char: idx for idx, char in enumerate(ordered_chars)}
    idx_to_class = {idx: char for char, idx in class_to_idx.items()}

    rng = random.Random(seed)
    samples: list[Sample] = []
    split_counts = {"train": 0, "val": 0, "test": 0}

    for char in ordered_chars:
        paths = list(eligible[char])
        rng.shuffle(paths)
        n = len(paths)
        test_count = max(1, round(0.1 * n))
        val_count = max(1, round(0.1 * n))
        if n - test_count - val_count < 1:
            raise ValueError(f"Class {char!r} has too few samples after split: {n}")

        split_for_paths = (
            ["test"] * test_count
            + ["val"] * val_count
            + ["train"] * (n - test_count - val_count)
        )
        for path, split in zip(paths, split_for_paths, strict=True):
            samples.append(Sample(path=path, char=char, label=class_to_idx[char], split=split))
            split_counts[split] += 1

    if not samples:
        raise ValueError(
            f"No classes found with at least {min_samples} samples under {data_root}"
        )
    return samples, class_to_idx, idx_to_class, split_counts


def save_split(out_dir: Path, samples: list[Sample], class_to_idx: dict[str, int]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_to_class = {idx: char for char, idx in class_to_idx.items()}
    write_json(out_dir / "class_to_idx.json", class_to_idx)
    write_json(out_dir / "idx_to_class.json", {str(k): v for k, v in idx_to_class.items()})

    with (out_dir / "split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "char", "label", "split"])
        writer.writeheader()
        for sample in samples:
            writer.writerow(
                {
                    "path": str(sample.path),
                    "char": sample.char,
                    "label": sample.label,
                    "split": sample.split,
                }
            )


def load_split(out_dir: Path) -> tuple[list[Sample], dict[str, int], dict[int, str]]:
    class_to_idx_path = out_dir / "class_to_idx.json"
    split_path = out_dir / "split.csv"
    if not class_to_idx_path.exists() or not split_path.exists():
        raise FileNotFoundError(
            f"Missing split artifacts in {out_dir}. Run --mode train first."
        )

    class_to_idx = read_json(class_to_idx_path)
    idx_to_class = {idx: char for char, idx in class_to_idx.items()}
    samples: list[Sample] = []
    with split_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            samples.append(
                Sample(
                    path=Path(row["path"]),
                    char=row["char"],
                    label=int(row["label"]),
                    split=row["split"],
                )
            )
    return samples, class_to_idx, idx_to_class


def split_samples(samples: Iterable[Sample], split: str) -> list[Sample]:
    return [sample for sample in samples if sample.split == split]


def configure_trainable_parameters(model: nn.Module, args: argparse.Namespace, epoch: int) -> None:
    if args.model != "resnet18":
        for parameter in model.parameters():
            parameter.requires_grad = True
        return

    trainable_prefixes = ["fc"] if epoch <= args.freeze_epochs else parse_layers(args.finetune_layers)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = any(
            name == prefix or name.startswith(f"{prefix}.") for prefix in trainable_prefixes
        )

    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"Trainable parameters at epoch {epoch}: "
        f"{trainable_count}/{total_count} ({trainable_count / total_count:.2%})"
    )


def parse_layers(layers: str) -> list[str]:
    parsed = [layer.strip() for layer in layers.split(",") if layer.strip()]
    if not parsed:
        raise ValueError("--finetune-layers must contain at least one layer name")
    return parsed


def make_optimizer(model: nn.Module, args: argparse.Namespace, epoch: int) -> torch.optim.Optimizer:
    lr = args.finetune_lr if args.model == "resnet18" and epoch > args.freeze_epochs else args.lr
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("No trainable parameters are enabled")
    return torch.optim.AdamW(parameters, lr=lr, weight_decay=args.weight_decay)


def make_loader(
    samples: list[Sample],
    image_size: int,
    channels: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        CalligraphyDataset(samples, image_size, channels),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    data_root = Path(args.data_root)

    if args.split_source_dir:
        samples, class_to_idx, idx_to_class = load_split(Path(args.split_source_dir))
        split_counts = {
            "train": len(split_samples(samples, "train")),
            "val": len(split_samples(samples, "val")),
            "test": len(split_samples(samples, "test")),
        }
    else:
        samples, class_to_idx, idx_to_class, split_counts = build_split(
            data_root=data_root,
            min_samples=args.min_samples,
            max_classes=args.max_classes,
            seed=args.seed,
        )
    save_split(out_dir, samples, class_to_idx)

    train_samples = split_samples(samples, "train")
    val_samples = split_samples(samples, "val")
    test_samples = split_samples(samples, "test")

    print(f"Classes: {len(class_to_idx)}")
    print(f"Images: {len(samples)}")
    print(f"Split counts: {split_counts}")

    device = get_device()
    model = build_model(args, num_classes=len(class_to_idx)).to(device)
    configure_trainable_parameters(model, args, epoch=1)
    optimizer = make_optimizer(model, args, epoch=1)
    criterion = nn.CrossEntropyLoss()

    train_loader = make_loader(
        train_samples, args.image_size, args.channels, args.batch_size, True, args.num_workers
    )
    val_loader = make_loader(
        val_samples, args.image_size, args.channels, args.batch_size, False, args.num_workers
    )
    test_loader = make_loader(
        test_samples, args.image_size, args.channels, args.batch_size, False, args.num_workers
    )

    best_val_acc = -math.inf
    best_epoch = 0
    train_log_path = out_dir / "train_log.csv"
    with train_log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"],
        )
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            if args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
                configure_trainable_parameters(model, args, epoch=epoch)
                optimizer = make_optimizer(model, args, epoch=epoch)

            train_metrics = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer,
                f"train {epoch}/{args.epochs}",
                args.no_progress,
            )
            val_metrics = evaluate(
                model, val_loader, criterion, device, f"val {epoch}/{args.epochs}", args.no_progress
            )
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_metrics["loss"],
                    "train_acc": train_metrics["acc"],
                    "val_loss": val_metrics["loss"],
                    "val_acc": val_metrics["acc"],
                }
            )
            handle.flush()

            print(
                f"epoch={epoch} "
                f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['acc']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f}"
            )

            if (
                args.save_epoch_checkpoints_from is not None
                and epoch >= args.save_epoch_checkpoints_from
            ):
                epoch_checkpoint_path = out_dir / "epoch_checkpoints" / f"epoch_{epoch:03d}.pt"
                save_checkpoint(
                    epoch_checkpoint_path,
                    model,
                    class_to_idx,
                    args,
                    epoch,
                    val_metrics["acc"],
                )
                write_json(
                    out_dir / "epoch_logs" / f"epoch_{epoch:03d}.json",
                    {
                        "epoch": epoch,
                        "checkpoint": str(epoch_checkpoint_path),
                        "train_loss": train_metrics["loss"],
                        "train_acc": train_metrics["acc"],
                        "val_loss": val_metrics["loss"],
                        "val_acc": val_metrics["acc"],
                    },
                )

            if val_metrics["acc"] > best_val_acc:
                best_val_acc = val_metrics["acc"]
                best_epoch = epoch
                save_checkpoint(
                    out_dir / "best.pt",
                    model,
                    class_to_idx,
                    args,
                    best_epoch,
                    best_val_acc,
                )

    checkpoint = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = evaluate(model, test_loader, criterion, device, "test", args.no_progress)

    metrics = {
        "model": args.model,
        "pretrained": args.pretrained,
        "channels": args.channels,
        "image_size": args.image_size,
        "num_classes": len(class_to_idx),
        "num_images": len(samples),
        "split_counts": split_counts,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_loss": test_metrics["loss"],
        "test_top1_acc": test_metrics["acc"],
        "idx_to_class_preview": {str(k): idx_to_class[k] for k in sorted(idx_to_class)[:20]},
    }
    write_json(out_dir / "metrics.json", metrics)
    print(f"Final test_loss={test_metrics['loss']:.4f} test_top1_acc={test_metrics['acc']:.4f}")
    print(f"Saved outputs to: {out_dir}")


def test(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    samples, class_to_idx, _ = load_split(out_dir)
    test_samples = split_samples(samples, "test")
    if not test_samples:
        raise ValueError(f"No test samples found in {out_dir / 'split.csv'}")

    device = get_device()
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_args = checkpoint.get("args", vars(args))
    model = build_model_for_checkpoint(model_args, num_classes=len(class_to_idx)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    criterion = nn.CrossEntropyLoss()
    channels = get_int_arg(model_args, "channels", args.channels)
    test_loader = make_loader(
        test_samples,
        args.image_size,
        channels,
        args.batch_size,
        False,
        args.num_workers,
    )
    metrics = evaluate(model, test_loader, criterion, device, "test", args.no_progress)
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"test_loss={metrics['loss']:.4f} test_top1_acc={metrics['acc']:.4f}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer,
    description: str,
    no_progress: bool,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for images, labels in tqdm(loader, desc=description, leave=False, disable=no_progress):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_count += batch_size
    return summarize(total_loss, total_correct, total_count)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    description: str,
    no_progress: bool,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for images, labels in tqdm(loader, desc=description, leave=False, disable=no_progress):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_count += batch_size
    return summarize(total_loss, total_correct, total_count)


def summarize(total_loss: float, total_correct: int, total_count: int) -> dict[str, float]:
    if total_count == 0:
        return {"loss": float("nan"), "acc": float("nan")}
    return {"loss": total_loss / total_count, "acc": total_correct / total_count}


def save_checkpoint(
    path: Path,
    model: nn.Module,
    class_to_idx: dict[str, int],
    args: argparse.Namespace,
    epoch: int,
    val_acc: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "class_to_idx": class_to_idx,
            "epoch": epoch,
            "val_acc": val_acc,
            "args": vars(args),
        },
        path,
    )


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "test"], required=True)
    parser.add_argument(
        "--data-root",
        default="Sources/chinese-calligraphy-dataset/chinese-calligraphy-dataset",
        help="Path to the character-folder dataset.",
    )
    parser.add_argument("--out-dir", default="runs/calligraphy_cnn_min5")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--split-source-dir", default=None)
    parser.add_argument("--model", choices=["small_cnn", "resnet18"], default="small_cnn")
    parser.add_argument("--pretrained", choices=["none", "imagenet"], default="none")
    parser.add_argument("--channels", type=int, choices=[1, 3], default=1)
    parser.add_argument("--freeze-epochs", type=int, default=0)
    parser.add_argument("--finetune-layers", default="layer4,fc")
    parser.add_argument("--finetune-lr", type=float, default=1e-4)
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--max-classes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars.")
    parser.add_argument(
        "--save-epoch-checkpoints-from",
        type=int,
        default=None,
        help="Save per-epoch checkpoints and JSON logs starting at this epoch.",
    )
    args = parser.parse_args()

    if args.mode == "test" and not args.checkpoint:
        args.checkpoint = str(Path(args.out_dir) / "best.pt")
    return args


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train(args)
    elif args.mode == "test":
        test(args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    main()
