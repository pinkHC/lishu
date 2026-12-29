#!/usr/bin/env python3
"""Train Chinese calligraphy classifier with train-only mild data augmentation."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch import nn
from torch.utils.data import DataLoader, Dataset

from scripts.polarity import apply_polarity
from scripts.train_calligraphy_baseline import (
    Sample,
    build_model,
    build_split,
    configure_trainable_parameters,
    evaluate,
    get_device,
    load_image,
    load_split,
    make_optimizer,
    parse_args,
    read_json,
    run_epoch,
    save_checkpoint,
    save_split,
    set_seed,
    split_samples,
    write_json,
)


AUGMENTATION_CONFIG = {
    "name": "mild_calligraphy_aug",
    "train_only": True,
    "rotation_degrees": 5,
    "translate_fraction": 0.04,
    "scale_range": [0.94, 1.06],
    "shear_degrees": 3,
    "brightness_range": [0.9, 1.1],
    "contrast_range": [0.9, 1.12],
    "gaussian_noise_probability": 0.2,
    "gaussian_noise_std": 0.025,
}


class AugmentedCalligraphyDataset(Dataset):
    def __init__(self, samples: list[Sample], image_size: int, channels: int, augment: bool) -> None:
        self.samples = samples
        self.image_size = image_size
        self.channels = channels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[index]
        if self.augment:
            image = load_augmented_image(sample.path, self.image_size, self.channels)
        else:
            image = load_image(sample.path, self.image_size, self.channels)
        return image, sample.label


def load_augmented_image(path: Path, image_size: int, channels: int) -> torch.Tensor:
    if channels not in {1, 3}:
        raise ValueError(f"Unsupported channel count: {channels}")

    with Image.open(path) as image:
        image = apply_polarity(image.convert("L"))
        width, height = image.size
        side = max(width, height)
        canvas = Image.new("L", (side, side), color=255)
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        canvas = apply_mild_augmentation(canvas)
        canvas = canvas.resize((image_size, image_size), Image.Resampling.BILINEAR)
        array = np.asarray(canvas, dtype=np.float32) / 255.0

    if random.random() < AUGMENTATION_CONFIG["gaussian_noise_probability"]:
        noise = np.random.normal(0.0, AUGMENTATION_CONFIG["gaussian_noise_std"], array.shape)
        array = np.clip(array + noise, 0.0, 1.0)

    array = (array - 0.5) / 0.5
    tensor = torch.from_numpy(array.astype(np.float32)).unsqueeze(0)
    if channels == 3:
        tensor = tensor.repeat(3, 1, 1)
    return tensor


def apply_mild_augmentation(image: Image.Image) -> Image.Image:
    width, height = image.size
    rotation = random.uniform(-5.0, 5.0)
    translate_x = random.uniform(-0.04, 0.04) * width
    translate_y = random.uniform(-0.04, 0.04) * height
    scale = random.uniform(0.94, 1.06)
    shear = random.uniform(-3.0, 3.0)

    image = image.rotate(rotation, resample=Image.Resampling.BILINEAR, fillcolor=255)
    image = affine_transform(
        image,
        translate_x=translate_x,
        translate_y=translate_y,
        scale=scale,
        shear_degrees=shear,
    )

    brightness = random.uniform(0.9, 1.1)
    contrast = random.uniform(0.9, 1.12)
    image = ImageEnhance.Brightness(image).enhance(brightness)
    image = ImageEnhance.Contrast(image).enhance(contrast)
    return image


def affine_transform(
    image: Image.Image,
    translate_x: float,
    translate_y: float,
    scale: float,
    shear_degrees: float,
) -> Image.Image:
    shear = math.tan(math.radians(shear_degrees))
    inverse_scale = 1.0 / scale
    width, height = image.size
    center_x = width / 2.0
    center_y = height / 2.0

    a = inverse_scale
    b = -shear * inverse_scale
    d = 0.0
    e = inverse_scale
    c = center_x - a * center_x - b * center_y - translate_x
    f = center_y - d * center_x - e * center_y - translate_y
    return image.transform(
        image.size,
        Image.Transform.AFFINE,
        (a, b, c, d, e, f),
        resample=Image.Resampling.BILINEAR,
        fillcolor=255,
    )


def make_augmented_loader(
    samples: list[Sample],
    image_size: int,
    channels: int,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    augment: bool,
) -> DataLoader:
    return DataLoader(
        AugmentedCalligraphyDataset(samples, image_size, channels, augment),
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

    print("Training with mild train-only augmentation")
    print(f"Augmentation config: {AUGMENTATION_CONFIG}")
    print(f"Classes: {len(class_to_idx)}")
    print(f"Images: {len(samples)}")
    print(f"Split counts: {split_counts}")

    device = get_device()
    model = build_model(args, num_classes=len(class_to_idx)).to(device)
    configure_trainable_parameters(model, args, epoch=1)
    optimizer = make_optimizer(model, args, epoch=1)
    criterion = nn.CrossEntropyLoss()

    train_loader = make_augmented_loader(
        train_samples, args.image_size, args.channels, args.batch_size, True, args.num_workers, True
    )
    val_loader = make_augmented_loader(
        val_samples, args.image_size, args.channels, args.batch_size, False, args.num_workers, False
    )
    test_loader = make_augmented_loader(
        test_samples, args.image_size, args.channels, args.batch_size, False, args.num_workers, False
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
        "augmentation": AUGMENTATION_CONFIG,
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


def main() -> None:
    args = parse_args()
    if args.mode == "train":
        train(args)
    else:
        raise ValueError("Augmented script currently supports --mode train only")


if __name__ == "__main__":
    main()
