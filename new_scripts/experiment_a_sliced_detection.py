#!/usr/bin/env python3
"""Experiment A: compare full-page YOLO inference with overlapping sliced inference."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.ops import nms

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_lishu_segmentation_count import evaluate, write_outputs
from scripts.predict_lishu_yolo import boxes_to_records, count_text, read_manifest


DEFAULT_MANIFEST = "Sources/lishu_full_dataset/image_text.csv"
DEFAULT_IMAGE_ROOT = "Sources/lishu_full_dataset"
DEFAULT_MODEL = "models/detectors/yolo26s_char_tkh_mth1000_20ep_img1024_b8_best.pt"
DEFAULT_OUTPUT_ROOT = "new_scripts/experiment_a_results"


@dataclass(frozen=True)
class Variant:
    name: str
    full_imgsz: int
    tile_size: int | None
    tile_imgsz: int | None
    overlap: float


VARIANTS = {
    "full_1024": Variant(
        name="full_1024",
        full_imgsz=1024,
        tile_size=None,
        tile_imgsz=None,
        overlap=0.0,
    ),
    "full_plus_tiles_1024_o20": Variant(
        name="full_plus_tiles_1024_o20",
        full_imgsz=1024,
        tile_size=1024,
        tile_imgsz=1024,
        overlap=0.20,
    ),
    "full_plus_tiles_1536_o15": Variant(
        name="full_plus_tiles_1536_o15",
        full_imgsz=1024,
        tile_size=1536,
        tile_imgsz=1536,
        overlap=0.15,
    ),
}


@dataclass(frozen=True)
class InputItem:
    row_index: int
    row: dict[str, str]
    image_path: Path
    image_rel: str
    text_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--image-field", default="image_path")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7, help="Per-prediction YOLO NMS IoU.")
    parser.add_argument("--global-nms-iou", type=float, default=0.5)
    parser.add_argument("--max-det", type=int, default=2000)
    parser.add_argument("--polarity", choices=["original", "invert"], default="invert")
    parser.add_argument("--count-mode", choices=["cjk", "nonspace"], default="cjk")
    parser.add_argument("--include-empty", action="store_true")
    parser.add_argument("--min-text-count", type=int, default=1)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--work-id", default=None)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(VARIANTS),
        default=list(VARIANTS),
    )
    args = parser.parse_args()
    if not 0.0 <= args.global_nms_iou <= 1.0:
        raise ValueError("--global-nms-iou must be between 0 and 1")
    if args.max_det <= 0:
        raise ValueError("--max-det must be positive")
    if args.max_rows is not None and args.max_rows < 0:
        raise ValueError("--max-rows cannot be negative")
    return args


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda:"):
        return requested.split(":", 1)[1]
    return requested


def select_items(args: argparse.Namespace) -> list[InputItem]:
    rows = read_manifest(Path(args.manifest))
    image_root = Path(args.image_root)
    selected: list[InputItem] = []
    for row_index, row in enumerate(rows, start=1):
        if args.work_id and row.get("work_id") != args.work_id:
            continue
        text_count = count_text(row.get("text", ""), args.count_mode)
        if not args.include_empty and text_count < args.min_text_count:
            continue
        if args.max_rows is not None and len(selected) >= args.max_rows:
            break
        image_rel = row.get(args.image_field, "")
        selected.append(
            InputItem(
                row_index=row_index,
                row=row,
                image_path=image_root / image_rel,
                image_rel=image_rel,
                text_count=text_count,
            )
        )
    return selected


def load_prepared_image(path: Path, polarity: str) -> np.ndarray:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if polarity == "invert":
            rgb = ImageOps.invert(rgb)
        return np.asarray(rgb)


def axis_starts(length: int, tile_size: int, overlap: float) -> list[int]:
    if length <= 0 or tile_size <= 0:
        raise ValueError("length and tile_size must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")
    if length <= tile_size:
        return [0]
    step = max(1, round(tile_size * (1.0 - overlap)))
    last = length - tile_size
    starts = list(range(0, last + 1, step))
    if starts[-1] != last:
        starts.append(last)
    return starts


def generate_tiles(
    image_width: int,
    image_height: int,
    tile_size: int,
    overlap: float,
) -> list[tuple[int, int, int, int]]:
    if image_width <= tile_size and image_height <= tile_size:
        return []
    x_starts = axis_starts(image_width, tile_size, overlap)
    y_starts = axis_starts(image_height, tile_size, overlap)
    return [
        (x0, y0, min(image_width, x0 + tile_size), min(image_height, y0 + tile_size))
        for y0 in y_starts
        for x0 in x_starts
    ]


def synchronize(device: str) -> None:
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.synchronize(int(device))


def predict_array(
    model: Any,
    image: np.ndarray,
    imgsz: int,
    args: argparse.Namespace,
    device: str,
) -> tuple[list[dict[str, Any]], float]:
    synchronize(device)
    start = time.perf_counter()
    results = model.predict(
        source=image,
        imgsz=imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        device=device,
        verbose=False,
    )
    synchronize(device)
    elapsed = time.perf_counter() - start
    boxes = [] if not results else boxes_to_records(results[0])
    return boxes, elapsed


def tag_full_boxes(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**box, "source": "full", "tile_xyxy": []} for box in boxes]


def predict_tiles(
    model: Any,
    image: np.ndarray,
    variant: Variant,
    args: argparse.Namespace,
    device: str,
) -> tuple[list[dict[str, Any]], int, float]:
    if variant.tile_size is None or variant.tile_imgsz is None:
        return [], 0, 0.0
    height, width = image.shape[:2]
    tiles = generate_tiles(width, height, variant.tile_size, variant.overlap)
    records: list[dict[str, Any]] = []
    elapsed = 0.0
    for tile_index, (x0, y0, x1, y1) in enumerate(tiles):
        tile_boxes, tile_seconds = predict_array(
            model,
            image[y0:y1, x0:x1],
            variant.tile_imgsz,
            args,
            device,
        )
        elapsed += tile_seconds
        for box in tile_boxes:
            bx0, by0, bx1, by1 = box["xyxy"]
            records.append(
                {
                    **box,
                    "xyxy": [bx0 + x0, by0 + y0, bx1 + x0, by1 + y0],
                    "source": "tile",
                    "tile_index": tile_index,
                    "tile_xyxy": [x0, y0, x1, y1],
                }
            )
    return records, len(tiles), elapsed


def global_nms(
    boxes: list[dict[str, Any]],
    iou_threshold: float,
    max_det: int,
) -> list[dict[str, Any]]:
    if not boxes:
        return []
    coordinates = torch.tensor([box["xyxy"] for box in boxes], dtype=torch.float32)
    scores = torch.tensor([float(box["confidence"]) for box in boxes], dtype=torch.float32)
    keep = nms(coordinates, scores, iou_threshold).tolist()[:max_det]
    return [boxes[index] for index in keep]


def base_record(
    item: InputItem,
    args: argparse.Namespace,
    model_path: Path,
    device: str,
    variant: Variant,
) -> dict[str, Any]:
    return {
        "row_index": item.row_index,
        "image_field": args.image_field,
        "image_path": item.row.get("image_path", ""),
        "source_image_path": item.image_rel,
        "work_id": item.row.get("work_id", ""),
        "work_name": item.row.get("work_name", ""),
        "pdf_page": item.row.get("pdf_page", ""),
        "text_count": item.text_count,
        "text": item.row.get("text", ""),
        "polarity": args.polarity,
        "detector_model": str(model_path),
        "detector_conf": args.conf,
        "detector_iou": args.iou,
        "detector_device": device,
        "detector_max_det": args.max_det,
        "global_nms_iou": args.global_nms_iou,
        "variant": variant.name,
        "full_imgsz": variant.full_imgsz,
        "tile_size": variant.tile_size,
        "tile_imgsz": variant.tile_imgsz,
        "tile_overlap": variant.overlap,
    }


def evaluation_args(variant_dir: Path, count_mode: str) -> SimpleNamespace:
    return SimpleNamespace(
        predictions=str(variant_dir / "predictions.jsonl"),
        output_csv=str(variant_dir / "count_eval.csv"),
        output_json=str(variant_dir / "count_eval_summary.json"),
        count_mode=count_mode,
        min_confidence=None,
    )


def write_comparison(
    output_root: Path,
    variants: list[Variant],
    summaries: dict[str, dict[str, Any]],
    runtimes: dict[str, float],
    tile_counts: dict[str, int],
    args: argparse.Namespace,
    device: str,
) -> None:
    baseline = summaries.get("full_1024")
    rows: list[dict[str, Any]] = []
    for variant in variants:
        summary = summaries[variant.name]
        row = {
            "variant": variant.name,
            "tile_size": variant.tile_size or "",
            "overlap": variant.overlap,
            "rows_ok": summary["rows_ok"],
            "rows_error": summary["rows_error"],
            "text_total": summary["text_total"],
            "box_total": summary["box_total"],
            "box_recall_proxy": (
                summary["box_total"] / summary["text_total"] if summary["text_total"] else None
            ),
            "mean_abs_error": summary["mean_abs_error"],
            "median_abs_error": summary["median_abs_error"],
            "mean_abs_pct_error": summary["mean_abs_pct_error"],
            "within_5": summary["within_5"],
            "runtime_seconds": runtimes[variant.name],
            "tiles_processed": tile_counts[variant.name],
            "box_delta_vs_baseline": (
                summary["box_total"] - baseline["box_total"] if baseline else None
            ),
            "mae_delta_vs_baseline": (
                summary["mean_abs_error"] - baseline["mean_abs_error"] if baseline else None
            ),
        }
        rows.append(row)

    comparison_csv = output_root / "comparison.csv"
    with comparison_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "experiment": "A_full_vs_sliced_detection",
        "model": args.model,
        "device": device,
        "global_nms_iou": args.global_nms_iou,
        "count_metric_warning": "OCR character counts are proxy labels, not manually verified ground truth.",
        "variants": [asdict(variant) for variant in variants],
        "comparison": rows,
        "summaries": summaries,
    }
    with (output_root / "comparison.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    best = min(rows, key=lambda row: float(row["mean_abs_error"]))
    lines = [
        "# Experiment A: full-page vs sliced YOLO detection",
        "",
        f"- Model: `{args.model}`",
        f"- Device: `{device}`",
        f"- Global NMS IoU: `{args.global_nms_iou}`",
        f"- Best proxy MAE: `{best['variant']}` ({best['mean_abs_error']:.4f})",
        "- Warning: OCR character counts are proxy labels, not manually verified ground truth.",
        "",
        "| Variant | Boxes | Box/Text | MAE | Within 5 | Runtime (s) | Tiles |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['variant']} | {row['box_total']} | {row['box_recall_proxy']:.4f} | "
            f"{row['mean_abs_error']:.4f} | {row['within_5']:.4f} | "
            f"{row['runtime_seconds']:.2f} | {row['tiles_processed']} |"
        )
    (output_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Missing ultralytics. Install it with: pip install ultralytics") from exc

    model_path = Path(args.model)
    if not model_path.is_file():
        raise FileNotFoundError(f"Detector model not found: {model_path}")
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    variants = [VARIANTS[name] for name in args.variants]
    items = select_items(args)
    device = resolve_device(args.device)

    print(f"Device: {device}")
    print(f"Images: {len(items)}")
    print(f"Variants: {[variant.name for variant in variants]}")
    model = YOLO(str(model_path))

    runtimes = {variant.name: 0.0 for variant in variants}
    tile_counts = {variant.name: 0 for variant in variants}
    variant_paths = {
        variant.name: output_root / variant.name / "predictions.jsonl" for variant in variants
    }
    for path in variant_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        handles = {
            name: stack.enter_context(path.open("w", encoding="utf-8"))
            for name, path in variant_paths.items()
        }
        for processed, item in enumerate(items, start=1):
            try:
                image = load_prepared_image(item.image_path, args.polarity)
                height, width = image.shape[:2]
                full_boxes, full_seconds = predict_array(model, image, 1024, args, device)
                tagged_full = tag_full_boxes(full_boxes)
            except Exception as exc:  # noqa: BLE001
                for variant in variants:
                    record = {
                        **base_record(item, args, model_path, device, variant),
                        "status": "error",
                        "image_width": "",
                        "image_height": "",
                        "full_box_count": 0,
                        "tile_count": 0,
                        "tile_box_count_before_merge": 0,
                        "box_count_before_merge": 0,
                        "box_count_after_merge": 0,
                        "inference_seconds": 0.0,
                        "boxes": [],
                        "error": str(exc),
                    }
                    handles[variant.name].write(json.dumps(record, ensure_ascii=False) + "\n")
                    handles[variant.name].flush()
                if args.progress_every > 0 and processed % args.progress_every == 0:
                    print(f"processed={processed}/{len(items)}", flush=True)
                continue

            for variant in variants:
                try:
                    tile_boxes, num_tiles, tile_seconds = predict_tiles(
                        model,
                        image,
                        variant,
                        args,
                        device,
                    )
                    if variant.tile_size is None:
                        merged = tagged_full
                    else:
                        merged = global_nms(
                            tagged_full + tile_boxes,
                            args.global_nms_iou,
                            args.max_det,
                        )
                    runtimes[variant.name] += full_seconds + tile_seconds
                    tile_counts[variant.name] += num_tiles
                    record = {
                        **base_record(item, args, model_path, device, variant),
                        "status": "ok",
                        "image_width": width,
                        "image_height": height,
                        "full_box_count": len(tagged_full),
                        "tile_count": num_tiles,
                        "tile_box_count_before_merge": len(tile_boxes),
                        "box_count_before_merge": len(tagged_full) + len(tile_boxes),
                        "box_count_after_merge": len(merged),
                        "inference_seconds": full_seconds + tile_seconds,
                        "boxes": merged,
                        "error": "",
                    }
                    handles[variant.name].write(json.dumps(record, ensure_ascii=False) + "\n")
                    handles[variant.name].flush()
                except Exception as exc:  # noqa: BLE001
                    record = {
                        **base_record(item, args, model_path, device, variant),
                        "status": "error",
                        "image_width": width,
                        "image_height": height,
                        "full_box_count": len(tagged_full),
                        "tile_count": 0,
                        "tile_box_count_before_merge": 0,
                        "box_count_before_merge": len(tagged_full),
                        "box_count_after_merge": 0,
                        "inference_seconds": full_seconds,
                        "boxes": [],
                        "error": str(exc),
                    }
                    handles[variant.name].write(json.dumps(record, ensure_ascii=False) + "\n")
                    handles[variant.name].flush()
            if args.progress_every > 0 and processed % args.progress_every == 0:
                print(f"processed={processed}/{len(items)}", flush=True)

    summaries: dict[str, dict[str, Any]] = {}
    for variant in variants:
        variant_dir = output_root / variant.name
        eval_args = evaluation_args(variant_dir, args.count_mode)
        records, summary = evaluate(eval_args)
        write_outputs(records, summary, eval_args)
        summaries[variant.name] = summary

    write_comparison(
        output_root,
        variants,
        summaries,
        runtimes,
        tile_counts,
        args,
        device,
    )
    print(json.dumps({name: summaries[name] for name in summaries}, ensure_ascii=False, indent=2))
    print(f"Saved experiment outputs to: {output_root}")


if __name__ == "__main__":
    main()
