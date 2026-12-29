#!/usr/bin/env python3
"""Detect characters on v2 pages, or compare detector settings against drawn boxes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.polarity import apply_polarity
from scripts.predict_lishu_yolo import DEFAULT_DETECTOR_MODEL, boxes_to_records, read_manifest

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "Sources/lishu_full_dataset_v2"
BASELINE = {"end2end": True, "preprocess": "gray", "imgsz": 1024, "conf": 0.25}
V2_CONFIG = {"end2end": False, "preprocess": "gray", "imgsz": 416, "conf": 0.25}


def preprocess(gray: np.ndarray, method: str) -> np.ndarray:
    gray = np.asarray(apply_polarity(Image.fromarray(gray)))
    if method == "binary":
        _, gray = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    elif method == "contrast":
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def predict(model: YOLO, gray: np.ndarray, config: dict, device: str) -> list[dict]:
    # Set the branch explicitly before Ultralytics sets up the predictor.
    result = model.predict(
        preprocess(gray, config["preprocess"]), imgsz=config["imgsz"],
        conf=config["conf"], iou=0.7, max_det=2000,
        end2end=config["end2end"], device=device, verbose=False,
    )[0]
    return boxes_to_records(result)


def score(boxes: list[dict], targets: list[list[int]]) -> dict[str, int]:
    """Greedy confidence-ordered one-to-one matching at IoU >= 0.50."""
    gt = np.asarray(targets, dtype=float).reshape(-1, 4)
    used = np.zeros(len(gt), dtype=bool)
    area = (gt[:, 2:] - gt[:, :2]).prod(axis=1)
    for box in sorted(boxes, key=lambda b: -b["confidence"]):
        if used.all():
            break
        p = np.asarray(box["xyxy"])
        intersection = (np.minimum(p[2:], gt[:, 2:]) - np.maximum(p[:2], gt[:, :2])).clip(0).prod(axis=1)
        union = area + (p[2:] - p[:2]).prod() - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)
        iou[used] = 0
        index = int(iou.argmax())
        if iou[index] >= 0.5:
            used[index] = True
    tp = int(used.sum())
    return {"tp": tp, "fp": len(boxes) - tp, "fn": len(gt) - tp}


def aggregate(scores: list[dict]) -> dict:
    tp, fp, fn = (sum(record[k] for record in scores) for k in ("tp", "fp", "fn"))
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn))


def load_gray(root: Path, path: str) -> np.ndarray:
    with Image.open(root / path) as image:
        return np.asarray(image.convert("L"))


def run_benchmark(weights: Path, root: Path, reference: Path, output: Path, device: str) -> None:
    pages = json.loads(reference.read_text())
    dev = [p for p in pages if p["split"] == "dev"]
    holdout = [p for p in pages if p["split"] == "holdout"]
    if not dev or not holdout:
        raise ValueError("Reference must include dev and holdout pages")
    validation_images = {}
    for page in pages:
        gray = load_gray(root, page["image_path"])
        if list(gray.shape[::-1]) != page["size"]:
            raise ValueError(f"Reference size mismatch on page {page['pdf_page']}")
        validation_images[page["pdf_page"]] = gray
    models = {branch: YOLO(weights) for branch in (True, False)}

    def evaluate(config: dict, split_pages: list[dict]) -> dict:
        by_page = {}
        for page in split_pages:
            n = page["pdf_page"]
            predicted = predict(models[config["end2end"]], validation_images[n], config, device)
            by_page[n] = score(predicted, page["boxes"])
        return {**aggregate(list(by_page.values())), "by_page": by_page}

    candidates = [{"end2end": False, "preprocess": method, "imgsz": size, "conf": conf}
                  for method in ("gray", "binary", "contrast")
                  for size in (416, 640, 832, 1024, 1280)
                  for conf in (0.10, 0.18, 0.25, 0.40)]
    candidates.insert(0, BASELINE)
    dev_results = []
    for config in candidates:
        dev_results.append({"config": config, **evaluate(config, dev)})
    dev_results.sort(key=lambda d: (d["f1"], d["precision"]), reverse=True)
    selected = dev_results[0]["config"]
    result = {"baseline": BASELINE, "selected": selected,
              "dev_candidates": dev_results,
              "holdout_baseline": evaluate(BASELINE, holdout),
              "holdout_selected": evaluate(selected, holdout)}
    (output / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "dev_candidates"}, indent=2))


def render_boxes(gray: np.ndarray, boxes: list[dict], destination: Path) -> None:
    image = Image.fromarray(gray).convert("RGB")
    draw = ImageDraw.Draw(image)
    for box in boxes:
        draw.rectangle(tuple(round(v) for v in box["xyxy"]), outline="red", width=3)
    image.thumbnail((1000, 1400), Image.Resampling.LANCZOS)
    image.save(destination, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, default=DATASET)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--weights", type=Path, default=ROOT / DEFAULT_DETECTOR_MODEL)
    parser.add_argument("--device", default="0")
    parser.add_argument("--output-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", type=Path, help="Benchmark with manually drawn reference boxes")
    mode.add_argument("--benchmark", type=Path, help="Use the selected settings from a benchmark")
    parser.add_argument("--annotate", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.reference:
        run_benchmark(args.weights, args.image_root, args.reference, args.output_dir, args.device)
        return

    config = V2_CONFIG
    if args.benchmark:
        benchmark = json.loads(args.benchmark.read_text())
        if benchmark["holdout_selected"]["f1"] <= benchmark["holdout_baseline"]["f1"]:
            raise ValueError("Selected configuration failed to improve holdout F1")
        config = benchmark["selected"]
    rows = read_manifest(args.manifest or args.image_root / "image_text.csv")
    model = YOLO(args.weights)
    annotated = args.output_dir / "annotated"
    if args.annotate:
        annotated.mkdir()
    total_boxes = zero = 0
    with (args.output_dir / "predictions.jsonl").open("w") as handle:
        for i, row in enumerate(rows, 1):
            gray = load_gray(args.image_root, row["image_path"])
            boxes = predict(model, gray, config, args.device)
            total_boxes += len(boxes)
            zero += not boxes
            record = {"pdf_page": row["pdf_page"], "image_path": row["image_path"],
                      "num_boxes": len(boxes), "boxes": boxes, "config": config}
            if args.annotate:
                name = Path(row["image_path"]).with_suffix(".jpg").name
                render_boxes(gray, boxes, annotated / name)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if i % 25 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    summary = {"pages": len(rows), "boxes": total_boxes, "zero_box_pages": zero, "config": config}
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
