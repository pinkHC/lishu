#!/usr/bin/env python3
"""Run YOLO character detection on the lishu page manifest."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.polarity import apply_polarity


CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
DEFAULT_DETECTOR_MODEL = "models/detectors/yolo26s_char_tkh_mth1000_20ep_img1024_b8_best.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="Sources/lishu_full_dataset/image_text.csv")
    parser.add_argument("--image-root", default="Sources/lishu_full_dataset")
    parser.add_argument("--image-field", default="image_path")
    parser.add_argument("--output-jsonl", default="runs/detect_experiments/yolo26s_lishu_count_eval_local/predictions.jsonl")
    parser.add_argument("--detector-model", default=DEFAULT_DETECTOR_MODEL)
    parser.add_argument("--detector-conf", type=float, default=0.25)
    parser.add_argument("--detector-iou", type=float, default=0.7)
    parser.add_argument("--detector-imgsz", type=int, default=1024)
    parser.add_argument("--detector-device", default="0")
    parser.add_argument("--detector-max-det", type=int, default=2000)
    parser.add_argument("--polarity", choices=["auto", "original", "invert"], default="auto")
    parser.add_argument("--count-mode", choices=["cjk", "nonspace"], default="cjk")
    parser.add_argument("--include-empty", action="store_true")
    parser.add_argument("--min-text-count", type=int, default=1)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--work-id", default=None)
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def count_text(text: str, mode: str) -> int:
    if mode == "cjk":
        return len(CJK_RE.findall(text or ""))
    return len(re.sub(r"\s+", "", text or ""))


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def prepare_image(path: Path, polarity: str) -> tuple[np.ndarray, int, int]:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        rgb = apply_polarity(rgb, polarity)
        return np.asarray(rgb), width, height


def boxes_to_records(result) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.detach().cpu().tolist()
    confs = boxes.conf.detach().cpu().tolist()
    classes = boxes.cls.detach().cpu().tolist()
    records = []
    for coords, conf, class_id in zip(xyxy, confs, classes, strict=True):
        records.append(
            {
                "xyxy": [float(value) for value in coords],
                "confidence": float(conf),
                "class_id": int(class_id),
            }
        )
    return records


def iter_rows(args: argparse.Namespace) -> list[tuple[int, dict[str, str], int]]:
    rows = read_manifest(Path(args.manifest))
    if args.work_id:
        rows = [row for row in rows if row.get("work_id") == args.work_id]

    selected = []
    processed = 0
    for row_index, row in enumerate(rows, start=1):
        text_count = count_text(row.get("text", ""), args.count_mode)
        if not args.include_empty and text_count < args.min_text_count:
            continue
        if args.max_rows is not None and processed >= args.max_rows:
            break
        processed += 1
        selected.append((row_index, row, text_count))
    return selected


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("Missing ultralytics. Install it with: pip install ultralytics") from exc

    model_path = Path(args.detector_model)
    if not model_path.exists():
        raise FileNotFoundError(f"Detector model not found: {model_path}")

    model = YOLO(str(model_path))
    image_root = Path(args.image_root)
    output_jsonl = Path(args.output_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)

    selected_rows = iter_rows(args)
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for processed, (row_index, row, text_count) in enumerate(selected_rows, start=1):
            image_rel = row.get(args.image_field, "")
            image_path = image_root / image_rel
            base = {
                "row_index": row_index,
                "image_field": args.image_field,
                "image_path": row.get("image_path", ""),
                "source_image_path": image_rel,
                "work_id": row.get("work_id", ""),
                "work_name": row.get("work_name", ""),
                "pdf_page": row.get("pdf_page", ""),
                "text_count": text_count,
                "text": row.get("text", ""),
                "polarity": args.polarity,
                "detector_model": str(model_path),
                "detector_conf": args.detector_conf,
                "detector_iou": args.detector_iou,
                "detector_imgsz": args.detector_imgsz,
                "detector_device": args.detector_device,
                "detector_max_det": args.detector_max_det,
            }

            try:
                image_array, width, height = prepare_image(image_path, args.polarity)
                results = model.predict(
                    source=image_array,
                    imgsz=args.detector_imgsz,
                    conf=args.detector_conf,
                    iou=args.detector_iou,
                    max_det=args.detector_max_det,
                    device=args.detector_device,
                    verbose=False,
                )
                boxes = [] if not results else boxes_to_records(results[0])
                record = {
                    **base,
                    "status": "ok",
                    "image_width": width,
                    "image_height": height,
                    "boxes": boxes,
                    "error": "",
                }
            except Exception as exc:  # noqa: BLE001
                record = {
                    **base,
                    "status": "error",
                    "image_width": "",
                    "image_height": "",
                    "boxes": [],
                    "error": str(exc),
                }

            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if args.progress_every > 0 and processed % args.progress_every == 0:
                print(f"processed={processed}/{len(selected_rows)}", flush=True)

    print(f"Saved predictions to: {output_jsonl}")


if __name__ == "__main__":
    main()
