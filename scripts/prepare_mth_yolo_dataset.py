#!/usr/bin/env python3
"""Prepare TKH/MTH character-box labels as a single-class YOLO dataset."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageRecord:
    source_name: str
    image_path: Path
    label_path: Path
    output_stem: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", required=True, help="Source dataset roots such as Sources/TKH.")
    parser.add_argument("--output-dir", required=True, help="Output YOLO dataset directory.")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def find_records(source: Path) -> list[ImageRecord]:
    image_dir = source / "img"
    label_dir = source / "label_char"
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Missing image directory: {image_dir}")
    if not label_dir.is_dir():
        raise NotADirectoryError(f"Missing character label directory: {label_dir}")

    records: list[ImageRecord] = []
    for image_path in sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS):
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label for {image_path}: {label_path}")
        records.append(
            ImageRecord(
                source_name=source.name,
                image_path=image_path,
                label_path=label_path,
                output_stem=f"{source.name}__{image_path.stem}",
            )
        )
    return records


def convert_label_file(label_path: Path, image_path: Path) -> tuple[list[str], int]:
    with Image.open(image_path) as image:
        image_width, image_height = image.size
    if image_width <= 0 or image_height <= 0:
        raise ValueError(f"Invalid image size for {image_path}: {image_width}x{image_height}")

    converted: list[str] = []
    skipped = 0
    with label_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                skipped += 1
                continue
            try:
                x0, y0, x1, y1 = (float(value) for value in parts[-4:])
            except ValueError:
                skipped += 1
                continue

            left = max(0.0, min(x0, x1))
            right = min(float(image_width), max(x0, x1))
            top = max(0.0, min(y0, y1))
            bottom = min(float(image_height), max(y0, y1))
            if right <= left or bottom <= top:
                skipped += 1
                continue

            x_center = ((left + right) / 2.0) / image_width
            y_center = ((top + bottom) / 2.0) / image_height
            width = (right - left) / image_width
            height = (bottom - top) / image_height
            values = [x_center, y_center, width, height]
            if any(value < 0.0 or value > 1.0 for value in values):
                raise ValueError(f"Normalized coordinate out of range in {label_path}:{line_number}")
            converted.append("0 " + " ".join(f"{value:.8f}" for value in values))
    return converted, skipped


def link_image(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    try:
        destination.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, destination)


def write_data_yaml(output_dir: Path) -> None:
    payload = (
        f"path: {output_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: char\n"
    )
    (output_dir / "data.yaml").write_text(payload, encoding="utf-8")


def prepare_split(records: list[ImageRecord], output_dir: Path, split_name: str) -> dict[str, int]:
    image_out_dir = output_dir / "images" / split_name
    label_out_dir = output_dir / "labels" / split_name
    image_out_dir.mkdir(parents=True, exist_ok=True)
    label_out_dir.mkdir(parents=True, exist_ok=True)

    stats = {"images": 0, "boxes": 0, "skipped_labels": 0}
    for record in records:
        output_image = image_out_dir / f"{record.output_stem}{record.image_path.suffix.lower()}"
        output_label = label_out_dir / f"{record.output_stem}.txt"
        yolo_lines, skipped = convert_label_file(record.label_path, record.image_path)
        link_image(record.image_path, output_image)
        output_label.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        stats["images"] += 1
        stats["boxes"] += len(yolo_lines)
        stats["skipped_labels"] += skipped
    return stats


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir}. Use --overwrite to replace it.")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[ImageRecord] = []
    source_summaries = []
    for source_arg in args.sources:
        source = Path(source_arg)
        source_records = find_records(source)
        records.extend(source_records)
        source_summaries.append({"name": source.name, "path": str(source), "images": len(source_records)})

    rng = random.Random(args.seed)
    shuffled = list(records)
    rng.shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * args.val_ratio))
    val_records = shuffled[:val_count]
    train_records = shuffled[val_count:]

    train_stats = prepare_split(train_records, output_dir, "train")
    val_stats = prepare_split(val_records, output_dir, "val")
    write_data_yaml(output_dir)

    metadata = {
        "sources": source_summaries,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "classes": [{"id": 0, "name": "char"}],
        "train": train_stats,
        "val": val_stats,
        "total": {
            "images": train_stats["images"] + val_stats["images"],
            "boxes": train_stats["boxes"] + val_stats["boxes"],
            "skipped_labels": train_stats["skipped_labels"] + val_stats["skipped_labels"],
        },
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
