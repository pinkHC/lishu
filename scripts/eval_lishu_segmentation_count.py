#!/usr/bin/env python3
"""Compare segmented box counts with transcription character counts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.predict_lishu_page import (  # noqa: E402
    build_foreground_mask,
    detect_ink,
    segment_boxes,
    sort_boxes,
)


CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="Sources/lishu_full_dataset/image_text.csv")
    parser.add_argument("--image-root", default="Sources/lishu_full_dataset")
    parser.add_argument("--output-csv", default="runs/segmentation_count_eval/count_eval.csv")
    parser.add_argument("--output-json", default="runs/segmentation_count_eval/count_eval_summary.json")
    parser.add_argument("--count-mode", choices=["cjk", "nonspace"], default="cjk")
    parser.add_argument("--include-empty", action="store_true")
    parser.add_argument("--min-text-count", type=int, default=1)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--work-id", default=None)
    parser.add_argument(
        "--layout",
        choices=["vertical-rl", "vertical-lr", "horizontal-lr", "horizontal-rl"],
        default="vertical-rl",
    )
    parser.add_argument("--ink", choices=["auto", "dark", "light"], default="auto")
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument(
        "--segmenter",
        choices=["auto", "components", "projection", "hybrid"],
        default="hybrid",
    )
    parser.add_argument("--min-box-size", type=int, default=24)
    parser.add_argument("--min-box-area", type=int, default=900)
    parser.add_argument("--min-density", type=float, default=0.015)
    parser.add_argument("--close-kernel", type=int, default=7)
    parser.add_argument("--dilate-kernel", type=int, default=21)
    parser.add_argument("--merge-margin", type=int, default=16)
    parser.add_argument("--crop-pad", type=int, default=14)
    parser.add_argument("--group-tolerance", type=float, default=0.65)
    parser.add_argument("--projection-primary-percentile", type=float, default=65.0)
    parser.add_argument("--projection-secondary-percentile", type=float, default=60.0)
    parser.add_argument("--projection-min-groups", type=int, default=2)
    parser.add_argument("--projection-fallback-below", type=int, default=4)
    parser.add_argument("--max-boxes", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=25)
    return parser.parse_args()


def count_text(text: str, mode: str) -> int:
    if mode == "cjk":
        return len(CJK_RE.findall(text or ""))
    return len(re.sub(r"\s+", "", text or ""))


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def segment_image(path: Path, args: argparse.Namespace) -> tuple[int, int, str, str]:
    gray = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    ink = detect_ink(gray, args.ink)
    mask = build_foreground_mask(gray, ink, args.threshold)
    boxes, segmenter_used = segment_boxes(
        mask,
        layout=args.layout,
        segmenter=args.segmenter,
        min_box_size=args.min_box_size,
        min_box_area=args.min_box_area,
        min_density=args.min_density,
        close_kernel=args.close_kernel,
        dilate_kernel=args.dilate_kernel,
        merge_margin=args.merge_margin,
        crop_pad=args.crop_pad,
        projection_primary_percentile=args.projection_primary_percentile,
        projection_secondary_percentile=args.projection_secondary_percentile,
        projection_min_groups=args.projection_min_groups,
        projection_fallback_below=args.projection_fallback_below,
        max_boxes=args.max_boxes,
    )
    groups = sort_boxes(boxes, args.layout, args.group_tolerance)
    return sum(len(group) for group in groups), len(groups), segmenter_used, ink


def evaluate(args: argparse.Namespace) -> tuple[list[dict], dict]:
    manifest_path = Path(args.manifest)
    image_root = Path(args.image_root)
    rows = read_manifest(manifest_path)
    if args.work_id:
        rows = [row for row in rows if row.get("work_id") == args.work_id]

    records: list[dict] = []
    processed = 0
    for row_index, row in enumerate(rows, start=1):
        text = row.get("text", "")
        text_count = count_text(text, args.count_mode)
        if not args.include_empty and text_count < args.min_text_count:
            continue
        if args.max_rows is not None and processed >= args.max_rows:
            break

        processed += 1
        image_path = image_root / row.get("image_path", "")
        base = {
            "row_index": row_index,
            "image_path": row.get("image_path", ""),
            "work_id": row.get("work_id", ""),
            "work_name": row.get("work_name", ""),
            "pdf_page": row.get("pdf_page", ""),
            "text_count": text_count,
            "text": text,
        }

        try:
            box_count, group_count, segmenter_used, ink = segment_image(image_path, args)
            signed_error = box_count - text_count
            abs_error = abs(signed_error)
            abs_pct_error = abs_error / text_count if text_count else None
            record = {
                **base,
                "status": "ok",
                "box_count": box_count,
                "group_count": group_count,
                "signed_error": signed_error,
                "abs_error": abs_error,
                "abs_pct_error": abs_pct_error,
                "segmenter": segmenter_used,
                "ink": ink,
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001
            record = {
                **base,
                "status": "error",
                "box_count": "",
                "group_count": "",
                "signed_error": "",
                "abs_error": "",
                "abs_pct_error": "",
                "segmenter": "",
                "ink": "",
                "error": str(exc),
            }
        records.append(record)

        if args.progress_every > 0 and processed % args.progress_every == 0:
            print(f"processed={processed}", flush=True)

    summary = summarize(records, args)
    return records, summary


def summarize(records: list[dict], args: argparse.Namespace) -> dict:
    ok_records = [record for record in records if record["status"] == "ok"]
    signed_errors = [int(record["signed_error"]) for record in ok_records]
    abs_errors = [int(record["abs_error"]) for record in ok_records]
    pct_errors = [
        float(record["abs_pct_error"])
        for record in ok_records
        if record["abs_pct_error"] not in {"", None}
    ]
    text_total = sum(int(record["text_count"]) for record in ok_records)
    box_total = sum(int(record["box_count"]) for record in ok_records)

    def fmean(values: list[float | int]) -> float | None:
        return statistics.fmean(values) if values else None

    def median(values: list[float | int]) -> float | None:
        return float(statistics.median(values)) if values else None

    def within(max_abs_error: int) -> float | None:
        if not abs_errors:
            return None
        return sum(1 for value in abs_errors if value <= max_abs_error) / len(abs_errors)

    worst = sorted(
        ok_records,
        key=lambda record: (int(record["abs_error"]), int(record["text_count"])),
        reverse=True,
    )[:10]

    return {
        "manifest": args.manifest,
        "image_root": args.image_root,
        "layout": args.layout,
        "segmenter": args.segmenter,
        "count_mode": args.count_mode,
        "rows_total": len(records),
        "rows_ok": len(ok_records),
        "rows_error": len(records) - len(ok_records),
        "text_total": text_total,
        "box_total": box_total,
        "total_signed_error": box_total - text_total,
        "mean_signed_error": fmean(signed_errors),
        "mean_abs_error": fmean(abs_errors),
        "median_abs_error": median(abs_errors),
        "rmse": math.sqrt(fmean([error * error for error in signed_errors])) if signed_errors else None,
        "mean_abs_pct_error": fmean(pct_errors),
        "median_abs_pct_error": median(pct_errors),
        "within_0": within(0),
        "within_2": within(2),
        "within_5": within(5),
        "within_10": within(10),
        "worst": [
            {
                "image_path": record["image_path"],
                "work_name": record["work_name"],
                "pdf_page": record["pdf_page"],
                "text_count": record["text_count"],
                "box_count": record["box_count"],
                "signed_error": record["signed_error"],
                "abs_error": record["abs_error"],
                "segmenter": record["segmenter"],
            }
            for record in worst
        ],
    }


def write_outputs(records: list[dict], summary: dict, args: argparse.Namespace) -> None:
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "row_index",
            "status",
            "image_path",
            "work_id",
            "work_name",
            "pdf_page",
            "text_count",
            "box_count",
            "group_count",
            "signed_error",
            "abs_error",
            "abs_pct_error",
            "segmenter",
            "ink",
            "error",
            "text",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field, "") for field in fieldnames})

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main() -> None:
    args = parse_args()
    records, summary = evaluate(args)
    write_outputs(records, summary, args)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved CSV to: {args.output_csv}")
    print(f"Saved summary to: {args.output_json}")


if __name__ == "__main__":
    main()
