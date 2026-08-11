#!/usr/bin/env python3
"""Summarize segmentation count errors by lishu work."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-csv", default="runs/segmentation_count_eval/count_eval.csv")
    parser.add_argument("--image-root", default="Sources/lishu_full_dataset")
    parser.add_argument("--output-csv", default="runs/segmentation_count_eval/count_eval_by_work.csv")
    parser.add_argument("--output-json", default="runs/segmentation_count_eval/count_eval_by_work_summary.json")
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--component-min-area", type=int, default=50)
    return parser.parse_args()


def read_eval_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row.get("status") == "ok"]


def safe_fmean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def safe_median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def pct(count: int, total: int) -> float | None:
    return count / total if total else None


def detect_ink(gray: np.ndarray, mode: str, threshold: int) -> str:
    if mode in {"dark", "light"}:
        return mode
    return "light" if float(gray.mean()) < threshold else "dark"


def build_foreground_mask(gray: np.ndarray, ink: str, threshold: int) -> np.ndarray:
    if ink == "light":
        return (gray >= threshold).astype(np.uint8)
    return (gray <= threshold).astype(np.uint8)


def quality_metrics(image_path: Path, threshold: int, component_min_area: int) -> dict[str, float | str]:
    gray = np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)
    ink = detect_ink(gray, "auto", threshold)
    mask = build_foreground_mask(gray, ink, threshold)
    foreground_pixels = int(mask.sum())
    total_pixels = int(mask.size)
    foreground_density = foreground_pixels / total_pixels if total_pixels else 0.0

    labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if labels > 1 else np.asarray([], dtype=np.int32)
    kept = areas[areas >= component_min_area]
    largest_component_area = int(areas.max()) if areas.size else 0
    area_mpx = total_pixels / 1_000_000.0 if total_pixels else 0.0

    return {
        "ink": ink,
        "foreground_density": foreground_density,
        "components_per_mpx": float(len(kept)) / area_mpx if area_mpx else 0.0,
        "largest_component_foreground_frac": largest_component_area / foreground_pixels if foreground_pixels else 0.0,
        "image_area_mpx": area_mpx,
        "aspect_ratio": gray.shape[1] / gray.shape[0] if gray.shape[0] else 0.0,
    }


def summarize_work(work_rows: list[dict[str, str]], image_root: Path, args: argparse.Namespace) -> dict:
    text_counts = [int(row["text_count"]) for row in work_rows]
    box_counts = [int(row["box_count"]) for row in work_rows]
    signed_errors = [int(row["signed_error"]) for row in work_rows]
    abs_errors = [int(row["abs_error"]) for row in work_rows]
    abs_pct_errors = [float(row["abs_pct_error"]) for row in work_rows if row["abs_pct_error"]]
    segmenters = Counter(row["segmenter"] for row in work_rows)

    quality_rows = []
    for row in work_rows:
        image_path = image_root / row["image_path"]
        quality_rows.append(quality_metrics(image_path, args.threshold, args.component_min_area))

    foreground_density = [float(row["foreground_density"]) for row in quality_rows]
    components_per_mpx = [float(row["components_per_mpx"]) for row in quality_rows]
    largest_component_frac = [float(row["largest_component_foreground_frac"]) for row in quality_rows]
    image_area_mpx = [float(row["image_area_mpx"]) for row in quality_rows]
    aspect_ratio = [float(row["aspect_ratio"]) for row in quality_rows]
    ink_counts = Counter(str(row["ink"]) for row in quality_rows)

    text_total = sum(text_counts)
    box_total = sum(box_counts)
    rows = len(work_rows)
    over = sum(1 for error in signed_errors if error > 0)
    under = sum(1 for error in signed_errors if error < 0)
    exact = sum(1 for error in signed_errors if error == 0)

    return {
        "work_id": work_rows[0]["work_id"],
        "work_name": work_rows[0]["work_name"],
        "rows": rows,
        "text_total": text_total,
        "box_total": box_total,
        "signed_total": box_total - text_total,
        "mean_signed_error": safe_fmean([float(value) for value in signed_errors]),
        "mean_abs_error": safe_fmean([float(value) for value in abs_errors]),
        "median_abs_error": safe_median([float(value) for value in abs_errors]),
        "mean_abs_pct_error": safe_fmean(abs_pct_errors),
        "within_2": pct(sum(1 for value in abs_errors if value <= 2), rows),
        "within_5": pct(sum(1 for value in abs_errors if value <= 5), rows),
        "within_10": pct(sum(1 for value in abs_errors if value <= 10), rows),
        "over_count": over,
        "under_count": under,
        "exact_count": exact,
        "over_rate": pct(over, rows),
        "under_rate": pct(under, rows),
        "yolo_rows": segmenters.get("yolo", 0),
        "hybrid_rows": segmenters.get("hybrid", 0),
        "components_rows": segmenters.get("components", 0),
        "projection_rows": segmenters.get("projection", 0),
        "mean_foreground_density": safe_fmean(foreground_density),
        "median_foreground_density": safe_median(foreground_density),
        "mean_components_per_mpx": safe_fmean(components_per_mpx),
        "mean_largest_component_foreground_frac": safe_fmean(largest_component_frac),
        "mean_image_area_mpx": safe_fmean(image_area_mpx),
        "mean_aspect_ratio": safe_fmean(aspect_ratio),
        "dominant_ink": ink_counts.most_common(1)[0][0] if ink_counts else "",
    }


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    dx = [value - mean_x for value in xs]
    dy = [value - mean_y for value in ys]
    denom = math.sqrt(sum(value * value for value in dx) * sum(value * value for value in dy))
    if denom == 0:
        return None
    return sum(x * y for x, y in zip(dx, dy, strict=True)) / denom


def build_summary(work_summaries: list[dict]) -> dict:
    mae = [float(row["mean_abs_error"]) for row in work_summaries if row["mean_abs_error"] is not None]
    signed = [float(row["mean_signed_error"]) for row in work_summaries if row["mean_signed_error"] is not None]
    quality_keys = [
        "mean_foreground_density",
        "mean_components_per_mpx",
        "mean_largest_component_foreground_frac",
        "mean_image_area_mpx",
    ]
    correlations = {}
    for key in quality_keys:
        paired = [
            (float(row[key]), float(row["mean_abs_error"]))
            for row in work_summaries
            if row.get(key) is not None and row.get("mean_abs_error") is not None
        ]
        correlations[f"{key}_vs_mean_abs_error"] = pearson(
            [item[0] for item in paired],
            [item[1] for item in paired],
        )

    return {
        "num_works": len(work_summaries),
        "mean_work_mae": safe_fmean(mae),
        "median_work_mae": safe_median(mae),
        "mean_work_signed_error": safe_fmean(signed),
        "correlations": correlations,
        "worst_by_mae": sorted(
            work_summaries,
            key=lambda row: float(row["mean_abs_error"] or 0.0),
            reverse=True,
        )[:10],
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "work_id",
        "work_name",
        "rows",
        "text_total",
        "box_total",
        "signed_total",
        "mean_signed_error",
        "mean_abs_error",
        "median_abs_error",
        "mean_abs_pct_error",
        "within_2",
        "within_5",
        "within_10",
        "over_count",
        "under_count",
        "exact_count",
        "over_rate",
        "under_rate",
        "yolo_rows",
        "hybrid_rows",
        "components_rows",
        "projection_rows",
        "mean_foreground_density",
        "median_foreground_density",
        "mean_components_per_mpx",
        "mean_largest_component_foreground_frac",
        "mean_image_area_mpx",
        "mean_aspect_ratio",
        "dominant_ink",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def main() -> None:
    args = parse_args()
    eval_rows = read_eval_rows(Path(args.eval_csv))
    by_work: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in eval_rows:
        by_work[(row["work_id"], row["work_name"])].append(row)

    work_summaries = [
        summarize_work(rows, Path(args.image_root), args)
        for _, rows in sorted(by_work.items(), key=lambda item: item[0][1])
    ]
    work_summaries.sort(key=lambda row: float(row["mean_abs_error"] or 0.0), reverse=True)
    summary = build_summary(work_summaries)

    write_csv(Path(args.output_csv), work_summaries)
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output_json).open("w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "works": work_summaries}, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved CSV to: {args.output_csv}")
    print(f"Saved summary to: {args.output_json}")


if __name__ == "__main__":
    main()
