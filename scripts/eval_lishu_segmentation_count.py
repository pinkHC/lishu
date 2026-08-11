#!/usr/bin/env python3
"""Compare predicted YOLO box counts with transcription character counts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path


CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", default="runs/detect_experiments/yolo26s_lishu_count_eval_local/predictions.jsonl")
    parser.add_argument("--output-csv", default="runs/detect_experiments/yolo26s_lishu_count_eval_local/count_eval.csv")
    parser.add_argument("--output-json", default="runs/detect_experiments/yolo26s_lishu_count_eval_local/count_eval_summary.json")
    parser.add_argument("--count-mode", choices=["cjk", "nonspace"], default="cjk")
    parser.add_argument("--min-confidence", type=float, default=None)
    return parser.parse_args()


def count_text(text: str, mode: str) -> int:
    if mode == "cjk":
        return len(CJK_RE.findall(text or ""))
    return len(re.sub(r"\s+", "", text or ""))


def read_predictions(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return records


def count_boxes(record: dict, min_confidence: float | None) -> int:
    boxes = record.get("boxes") or []
    if min_confidence is None:
        return len(boxes)
    return sum(1 for box in boxes if float(box.get("confidence", 0.0)) >= min_confidence)


def evaluate(args: argparse.Namespace) -> tuple[list[dict], dict]:
    predictions_path = Path(args.predictions)
    prediction_rows = read_predictions(predictions_path)

    records: list[dict] = []
    for prediction in prediction_rows:
        text_count = count_text(prediction.get("text", ""), args.count_mode)
        base = {
            "row_index": prediction.get("row_index", ""),
            "status": prediction.get("status", "error"),
            "image_path": prediction.get("image_path", ""),
            "source_image_path": prediction.get("source_image_path", prediction.get("image_path", "")),
            "work_id": prediction.get("work_id", ""),
            "work_name": prediction.get("work_name", ""),
            "pdf_page": prediction.get("pdf_page", ""),
            "text_count": text_count,
            "text": prediction.get("text", ""),
        }

        if prediction.get("status") != "ok":
            records.append(
                {
                    **base,
                    "box_count": "",
                    "group_count": "",
                    "signed_error": "",
                    "abs_error": "",
                    "abs_pct_error": "",
                    "segmenter": "yolo",
                    "ink": "",
                    "error": prediction.get("error", "prediction failed"),
                }
            )
            continue

        box_count = count_boxes(prediction, args.min_confidence)
        signed_error = box_count - text_count
        abs_error = abs(signed_error)
        abs_pct_error = abs_error / text_count if text_count else None
        records.append(
            {
                **base,
                "box_count": box_count,
                "group_count": 0,
                "signed_error": signed_error,
                "abs_error": abs_error,
                "abs_pct_error": abs_pct_error,
                "segmenter": "yolo",
                "ink": "",
                "error": "",
            }
        )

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
        "predictions": args.predictions,
        "segmenter": "yolo",
        "count_mode": args.count_mode,
        "min_confidence": args.min_confidence,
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
            "source_image_path",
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
