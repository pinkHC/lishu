#!/usr/bin/env python3
"""Detect and recognize calligraphy characters with YOLO and ResNet18."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.predict_lishu_yolo import boxes_to_records, count_text, read_manifest


DEFAULT_MANIFEST = "Sources/lishu_full_dataset/image_text.csv"
DEFAULT_IMAGE_ROOT = "Sources/lishu_full_dataset"
DEFAULT_OUTPUT_DIR = "runs/inference/yolo26s_resnet18_aug"
DEFAULT_DETECTOR_MODEL = "models/detectors/yolo26s_char_tkh_mth1000_20ep_img1024_b8_best.pt"
DEFAULT_CLASSIFIER_MODEL = "runs/calligraphy_resnet18_aug_40ep/best.pt"
DEFAULT_FONT_CANDIDATES = (
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
)


@dataclass(frozen=True)
class InputItem:
    row_index: int
    row: dict[str, str]
    image_path: Path
    image_rel: str
    text_count: int


@dataclass(frozen=True)
class ClassifierBundle:
    model: torch.nn.Module
    idx_to_char: dict[int, str]
    image_size: int
    channels: int
    checkpoint_epoch: int | None
    checkpoint_val_acc: float | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--manifest", default=None, help="CSV page manifest.")
    inputs.add_argument("--source", default=None, help="A single image path.")

    parser.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--image-field", default="image_path")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--output-jsonl", default=None)
    parser.add_argument("--annotated-dir", default=None)
    parser.add_argument(
        "--save-annotated",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument("--detector-model", default=DEFAULT_DETECTOR_MODEL)
    parser.add_argument("--detector-conf", type=float, default=0.25)
    parser.add_argument("--detector-iou", type=float, default=0.7)
    parser.add_argument("--detector-imgsz", type=int, default=1024)
    parser.add_argument("--detector-device", default="auto")
    parser.add_argument("--detector-max-det", type=int, default=2000)

    parser.add_argument("--classifier-model", default=DEFAULT_CLASSIFIER_MODEL)
    parser.add_argument("--classifier-device", default="auto")
    parser.add_argument("--classifier-batch-size", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--crop-padding", type=float, default=0.05)

    parser.add_argument("--polarity", choices=["original", "invert"], default="invert")
    parser.add_argument(
        "--reading-order",
        choices=["vertical-rtl", "horizontal-ltr", "none"],
        default="vertical-rtl",
    )
    parser.add_argument("--font", default=None, help="TrueType/OpenType font for annotations.")

    parser.add_argument("--count-mode", choices=["cjk", "nonspace"], default="cjk")
    parser.add_argument("--include-empty", action="store_true")
    parser.add_argument("--min-text-count", type=int, default=1)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--work-id", default=None)
    parser.add_argument("--progress-every", type=int, default=25)
    args = parser.parse_args()
    validate_args(args)
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    if args.classifier_batch_size <= 0:
        raise ValueError("--classifier-batch-size must be positive")
    if args.crop_padding < 0:
        raise ValueError("--crop-padding cannot be negative")
    if args.max_rows is not None and args.max_rows < 0:
        raise ValueError("--max-rows cannot be negative")


def resolve_classifier_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if requested.isdigit():
        requested = f"cuda:{requested}"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {requested}")
    return device


def resolve_detector_device(requested: str) -> str:
    if requested == "auto":
        return "0" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda:"):
        return requested.split(":", 1)[1]
    return requested


def select_input_items(args: argparse.Namespace) -> list[InputItem]:
    if args.source:
        source = Path(args.source)
        row = {
            "image_path": str(source),
            "work_id": "",
            "work_name": "",
            "pdf_page": "",
            "text": "",
        }
        return [
            InputItem(
                row_index=1,
                row=row,
                image_path=source,
                image_rel=str(source),
                text_count=0,
            )
        ]

    manifest = Path(args.manifest or DEFAULT_MANIFEST)
    rows = read_manifest(manifest)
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


def load_page_images(path: Path, polarity: str) -> tuple[Image.Image, Image.Image]:
    with Image.open(path) as image:
        original = image.convert("RGB")
    prepared = ImageOps.invert(original) if polarity == "invert" else original.copy()
    return original, prepared


def padded_crop_box(
    xyxy: list[float],
    image_width: int,
    image_height: int,
    padding: float,
) -> list[int] | None:
    if len(xyxy) != 4 or image_width <= 0 or image_height <= 0:
        return None
    x0, y0, x1, y1 = (float(value) for value in xyxy)
    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    width = right - left
    height = bottom - top
    if width <= 0 or height <= 0 or not all(math.isfinite(v) for v in (left, top, right, bottom)):
        return None
    left = max(0, math.floor(left - width * padding))
    top = max(0, math.floor(top - height * padding))
    right = min(image_width, math.ceil(right + width * padding))
    bottom = min(image_height, math.ceil(bottom + height * padding))
    if right <= left or bottom <= top:
        return None
    return [left, top, right, bottom]


def preprocess_character(image: Image.Image, image_size: int, channels: int) -> torch.Tensor:
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    if channels not in {1, 3}:
        raise ValueError(f"Unsupported channel count: {channels}")

    gray = image.convert("L")
    width, height = gray.size
    side = max(width, height)
    if side <= 0:
        raise ValueError("Cannot preprocess an empty image")
    canvas = Image.new("L", (side, side), color=255)
    canvas.paste(gray, ((side - width) // 2, (side - height) // 2))
    canvas = canvas.resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = (array - 0.5) / 0.5
    tensor = torch.from_numpy(array).unsqueeze(0)
    if channels == 3:
        tensor = tensor.repeat(3, 1, 1)
    return tensor


def load_classifier(path: Path, device: torch.device) -> ClassifierBundle:
    from scripts.train_calligraphy_baseline import (
        build_model_for_checkpoint,
        get_int_arg,
    )

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    class_to_idx = checkpoint.get("class_to_idx")
    if not isinstance(class_to_idx, dict) or not class_to_idx:
        raise ValueError(f"Checkpoint has no class_to_idx mapping: {path}")
    idx_to_char = {int(index): str(char) for char, index in class_to_idx.items()}
    model_args = checkpoint.get("args", {})
    model = build_model_for_checkpoint(model_args, num_classes=len(class_to_idx))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return ClassifierBundle(
        model=model,
        idx_to_char=idx_to_char,
        image_size=get_int_arg(model_args, "image_size", 128),
        channels=get_int_arg(model_args, "channels", 3),
        checkpoint_epoch=checkpoint.get("epoch"),
        checkpoint_val_acc=checkpoint.get("val_acc"),
    )


def decode_topk(
    probabilities: torch.Tensor,
    idx_to_char: dict[int, str],
    top_k: int,
) -> list[dict[str, int | float | str]]:
    if probabilities.ndim != 1:
        raise ValueError("Expected a one-dimensional probability tensor")
    k = min(top_k, probabilities.numel())
    values, indices = probabilities.topk(k=k)
    return [
        {
            "class_id": int(class_id),
            "char": idx_to_char.get(int(class_id), ""),
            "probability": float(probability),
        }
        for probability, class_id in zip(values.detach().cpu(), indices.detach().cpu(), strict=True)
    ]


@torch.inference_mode()
def classify_boxes(
    prepared_image: Image.Image,
    boxes: list[dict[str, Any]],
    bundle: ClassifierBundle,
    device: torch.device,
    batch_size: int,
    top_k: int,
    crop_padding: float,
) -> None:
    width, height = prepared_image.size
    valid: list[tuple[int, torch.Tensor]] = []
    for box_index, box in enumerate(boxes):
        crop_box = padded_crop_box(box.get("xyxy", []), width, height, crop_padding)
        box["crop_xyxy"] = crop_box or []
        box["top1_char"] = ""
        box["top1_probability"] = 0.0
        box["topk"] = []
        if crop_box is None:
            box["classification_error"] = "invalid crop box"
            continue
        crop = prepared_image.crop(tuple(crop_box))
        tensor = preprocess_character(crop, bundle.image_size, bundle.channels)
        valid.append((box_index, tensor))

    for start in range(0, len(valid), batch_size):
        batch_items = valid[start : start + batch_size]
        inputs = torch.stack([tensor for _, tensor in batch_items]).to(
            device,
            non_blocking=device.type == "cuda",
        )
        probabilities = torch.softmax(bundle.model(inputs), dim=1)
        for (box_index, _), row in zip(batch_items, probabilities, strict=True):
            topk = decode_topk(row, bundle.idx_to_char, top_k)
            boxes[box_index]["topk"] = topk
            if topk:
                boxes[box_index]["top1_char"] = topk[0]["char"]
                boxes[box_index]["top1_probability"] = topk[0]["probability"]


def box_center(box: dict[str, Any]) -> tuple[float, float]:
    x0, y0, x1, y1 = (float(value) for value in box["xyxy"])
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def box_extent(box: dict[str, Any], axis: str) -> float:
    x0, y0, x1, y1 = (float(value) for value in box["xyxy"])
    return abs(x1 - x0) if axis == "x" else abs(y1 - y0)


def cluster_boxes(
    boxes: list[dict[str, Any]],
    primary_axis: str,
) -> list[list[int]]:
    if not boxes:
        return []
    axis_index = 0 if primary_axis == "x" else 1
    extents = [box_extent(box, primary_axis) for box in boxes]
    positive_extents = [extent for extent in extents if extent > 0]
    threshold = 0.75 * statistics.median(positive_extents or [1.0])
    candidates = sorted(
        range(len(boxes)),
        key=lambda index: box_center(boxes[index])[axis_index],
        reverse=primary_axis == "x",
    )
    clusters: list[dict[str, Any]] = []
    for box_index in candidates:
        center = box_center(boxes[box_index])[axis_index]
        matches = [
            (abs(center - cluster["center"]), cluster_index)
            for cluster_index, cluster in enumerate(clusters)
            if abs(center - cluster["center"]) <= threshold
        ]
        if not matches:
            clusters.append({"center": center, "indices": [box_index]})
            continue
        _, cluster_index = min(matches)
        cluster = clusters[cluster_index]
        cluster["indices"].append(box_index)
        cluster["center"] = statistics.mean(
            box_center(boxes[index])[axis_index] for index in cluster["indices"]
        )

    clusters.sort(key=lambda cluster: cluster["center"], reverse=primary_axis == "x")
    return [cluster["indices"] for cluster in clusters]


def apply_reading_order(boxes: list[dict[str, Any]], mode: str) -> str:
    for box in boxes:
        box["order_index"] = None
        box["column_index"] = None
        box["row_group_index"] = None
    if not boxes:
        return ""

    if mode == "none":
        groups = [list(range(len(boxes)))]
    elif mode == "vertical-rtl":
        groups = cluster_boxes(boxes, primary_axis="x")
        for group in groups:
            group.sort(key=lambda index: box_center(boxes[index])[1])
    elif mode == "horizontal-ltr":
        groups = cluster_boxes(boxes, primary_axis="y")
        for group in groups:
            group.sort(key=lambda index: box_center(boxes[index])[0])
    else:
        raise ValueError(f"Unsupported reading order: {mode}")

    lines: list[str] = []
    order_index = 0
    for group_index, group in enumerate(groups):
        chars: list[str] = []
        for box_index in group:
            box = boxes[box_index]
            box["order_index"] = order_index
            if mode == "vertical-rtl":
                box["column_index"] = group_index
            elif mode == "horizontal-ltr":
                box["row_group_index"] = group_index
            chars.append(str(box.get("top1_char") or "□"))
            order_index += 1
        lines.append("".join(chars))
    return "\n".join(lines)


def annotation_font(font_path: str | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [Path(font_path)] if font_path else list(DEFAULT_FONT_CANDIDATES)
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def annotate_image(
    original: Image.Image,
    boxes: list[dict[str, Any]],
    output_path: Path,
    font_path: str | None,
) -> None:
    canvas = original.copy()
    draw = ImageDraw.Draw(canvas)
    heights = [box_extent(box, "y") for box in boxes if box_extent(box, "y") > 0]
    font_size = max(14, min(48, round(statistics.median(heights or [60.0]) * 0.3)))
    font = annotation_font(font_path, font_size)
    line_width = max(2, round(min(canvas.size) / 700))

    ordered = sorted(
        boxes,
        key=lambda box: box.get("order_index")
        if box.get("order_index") is not None
        else len(boxes),
    )
    for box in ordered:
        xyxy = [round(float(value)) for value in box["xyxy"]]
        draw.rectangle(xyxy, outline=(255, 64, 64), width=line_width)
        order = box.get("order_index")
        label = (
            f"{order if order is not None else '-'}:{box.get('top1_char') or '□'} "
            f"{float(box.get('top1_probability', 0.0)):.2f}/"
            f"{float(box.get('confidence', 0.0)):.2f}"
        )
        text_box = draw.textbbox((xyxy[0], xyxy[1]), label, font=font, stroke_width=1)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        text_x = max(0, min(xyxy[0], canvas.width - text_width - 4))
        text_y = xyxy[1] - text_height - 6
        if text_y < 0:
            text_y = min(canvas.height - text_height - 4, xyxy[1] + 4)
        background = [text_x, text_y, text_x + text_width + 4, text_y + text_height + 4]
        draw.rectangle(background, fill=(255, 235, 90))
        draw.text(
            (text_x + 2, text_y + 2),
            label,
            fill=(0, 0, 0),
            font=font,
            stroke_width=1,
            stroke_fill=(255, 255, 255),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")


def save_annotation_safely(
    original: Image.Image,
    boxes: list[dict[str, Any]],
    output_path: Path,
    font_path: str | None,
) -> str:
    try:
        annotate_image(original, boxes, output_path, font_path)
    except Exception as exc:  # noqa: BLE001
        return str(exc)
    return ""


def annotation_filename(item: InputItem) -> str:
    return f"{item.row_index:06d}_{item.image_path.stem}.png"


def base_record(
    item: InputItem,
    args: argparse.Namespace,
    detector_model: Path,
    classifier_model: Path,
    detector_device: str,
    classifier_device: torch.device,
    bundle: ClassifierBundle,
) -> dict[str, Any]:
    row = item.row
    return {
        "row_index": item.row_index,
        "image_field": args.image_field,
        "image_path": row.get("image_path", item.image_rel),
        "source_image_path": item.image_rel,
        "work_id": row.get("work_id", ""),
        "work_name": row.get("work_name", ""),
        "pdf_page": row.get("pdf_page", ""),
        "text_count": item.text_count,
        "text": row.get("text", ""),
        "polarity": args.polarity,
        "detector_model": str(detector_model),
        "detector_conf": args.detector_conf,
        "detector_iou": args.detector_iou,
        "detector_imgsz": args.detector_imgsz,
        "detector_device": detector_device,
        "detector_max_det": args.detector_max_det,
        "classifier_model": str(classifier_model),
        "classifier_device": str(classifier_device),
        "classifier_image_size": bundle.image_size,
        "classifier_channels": bundle.channels,
        "classifier_top_k": args.top_k,
        "classifier_batch_size": args.classifier_batch_size,
        "classifier_checkpoint_epoch": bundle.checkpoint_epoch,
        "classifier_checkpoint_val_acc": bundle.checkpoint_val_acc,
        "crop_padding": args.crop_padding,
        "reading_order": args.reading_order,
    }


def error_record(
    base: dict[str, Any],
    stage: str,
    exc: Exception,
    width: int | str = "",
    height: int | str = "",
    boxes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        **base,
        "status": "error",
        "error_stage": stage,
        "image_width": width,
        "image_height": height,
        "num_boxes": len(boxes or []),
        "recognized_text": "",
        "annotated_image_path": "",
        "annotation_error": "",
        "boxes": boxes or [],
        "error": str(exc),
    }


def process_item(
    item: InputItem,
    args: argparse.Namespace,
    detector: Any,
    detector_model: Path,
    classifier_model: Path,
    detector_device: str,
    classifier_device: torch.device,
    bundle: ClassifierBundle,
    annotated_dir: Path,
) -> dict[str, Any]:
    base = base_record(
        item,
        args,
        detector_model,
        classifier_model,
        detector_device,
        classifier_device,
        bundle,
    )
    try:
        original, prepared = load_page_images(item.image_path, args.polarity)
    except Exception as exc:  # noqa: BLE001
        return error_record(base, "load_image", exc)

    width, height = original.size
    try:
        results = detector.predict(
            source=np.asarray(prepared),
            imgsz=args.detector_imgsz,
            conf=args.detector_conf,
            iou=args.detector_iou,
            max_det=args.detector_max_det,
            device=detector_device,
            verbose=False,
        )
        boxes = [] if not results else boxes_to_records(results[0])
    except Exception as exc:  # noqa: BLE001
        return error_record(base, "detect", exc, width, height)

    try:
        classify_boxes(
            prepared,
            boxes,
            bundle,
            classifier_device,
            args.classifier_batch_size,
            args.top_k,
            args.crop_padding,
        )
        recognized_text = apply_reading_order(boxes, args.reading_order)
    except Exception as exc:  # noqa: BLE001
        return error_record(base, "classify", exc, width, height, boxes)

    annotated_path = ""
    annotation_error = ""
    if args.save_annotated:
        path = annotated_dir / annotation_filename(item)
        annotation_error = save_annotation_safely(original, boxes, path, args.font)
        if not annotation_error:
            annotated_path = str(path)

    return {
        **base,
        "status": "ok",
        "error_stage": "",
        "image_width": width,
        "image_height": height,
        "num_boxes": len(boxes),
        "recognized_text": recognized_text,
        "annotated_image_path": annotated_path,
        "annotation_error": annotation_error,
        "boxes": boxes,
        "error": "",
    }


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Missing ultralytics. Install it with: pip install ultralytics") from exc

    detector_model = Path(args.detector_model)
    classifier_model = Path(args.classifier_model)
    if not detector_model.is_file():
        raise FileNotFoundError(f"Detector model not found: {detector_model}")
    if not classifier_model.is_file():
        raise FileNotFoundError(f"Classifier model not found: {classifier_model}")

    detector_device = resolve_detector_device(args.detector_device)
    classifier_device = resolve_classifier_device(args.classifier_device)
    print(f"Detector device: {detector_device}")
    print(f"Classifier device: {classifier_device}")

    detector = YOLO(str(detector_model))
    bundle = load_classifier(classifier_model, classifier_device)
    items = select_input_items(args)

    output_dir = Path(args.output_dir)
    output_jsonl = Path(args.output_jsonl) if args.output_jsonl else output_dir / "predictions.jsonl"
    annotated_dir = Path(args.annotated_dir) if args.annotated_dir else output_dir / "annotated"
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if args.save_annotated:
        annotated_dir.mkdir(parents=True, exist_ok=True)

    with output_jsonl.open("w", encoding="utf-8") as handle:
        for processed, item in enumerate(items, start=1):
            record = process_item(
                item,
                args,
                detector,
                detector_model,
                classifier_model,
                detector_device,
                classifier_device,
                bundle,
                annotated_dir,
            )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            if args.progress_every > 0 and processed % args.progress_every == 0:
                print(f"processed={processed}/{len(items)}", flush=True)

    print(f"Processed images: {len(items)}")
    print(f"Saved predictions to: {output_jsonl}")
    if args.save_annotated:
        print(f"Saved annotations under: {annotated_dir}")


if __name__ == "__main__":
    main()
