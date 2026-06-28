#!/usr/bin/env python3
"""Normalize an Ultralytics YOLO training run into the repo's log layout."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml


EPOCH_RE = re.compile(r"epoch(\d+)\.pt$")
RUN_CONFIG_KEYS = [
    "model",
    "data",
    "epochs",
    "imgsz",
    "batch",
    "device",
    "workers",
    "save_period",
    "max_det",
    "end2end",
    "project",
    "name",
    "save_dir",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--dataset-dir", required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in YAML file: {path}")
    return data


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def read_results(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, str]] = []
        for row in reader:
            rows.append({(key or "").strip(): (value or "").strip() for key, value in row.items()})
    return rows


def as_float(row: dict[str, str], key: str) -> float | None:
    value = row.get(key)
    if value in {None, ""}:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def copy_or_link(source: Path, destination: Path) -> None:
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def normalize_train_log(run_dir: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "epoch",
        "train_box_loss",
        "train_cls_loss",
        "train_dfl_loss",
        "val_box_loss",
        "val_cls_loss",
        "val_dfl_loss",
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
        "lr",
    ]
    with (run_dir / "train_log.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "epoch": int(as_float(row, "epoch") or index),
                    "train_box_loss": row.get("train/box_loss", ""),
                    "train_cls_loss": row.get("train/cls_loss", ""),
                    "train_dfl_loss": row.get("train/dfl_loss", ""),
                    "val_box_loss": row.get("val/box_loss", ""),
                    "val_cls_loss": row.get("val/cls_loss", ""),
                    "val_dfl_loss": row.get("val/dfl_loss", ""),
                    "precision": row.get("metrics/precision(B)", ""),
                    "recall": row.get("metrics/recall(B)", ""),
                    "mAP50": row.get("metrics/mAP50(B)", ""),
                    "mAP50_95": row.get("metrics/mAP50-95(B)", ""),
                    "lr": row.get("lr/pg0", ""),
                }
            )


def checkpoint_by_epoch(weights_dir: Path) -> dict[int, Path]:
    checkpoints: dict[int, Path] = {}
    for path in weights_dir.glob("epoch*.pt"):
        match = EPOCH_RE.search(path.name)
        if match:
            checkpoints[int(match.group(1))] = path
    return checkpoints


def normalize_epoch_outputs(run_dir: Path, rows: list[dict[str, str]]) -> dict[int, Path]:
    weights_dir = run_dir / "weights"
    source_checkpoints = checkpoint_by_epoch(weights_dir)
    zero_based_checkpoints = 0 in source_checkpoints
    checkpoint_dir = run_dir / "epoch_checkpoints"
    log_dir = run_dir / "epoch_logs"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    normalized: dict[int, Path] = {}
    for index, row in enumerate(rows, start=1):
        epoch = int(as_float(row, "epoch") or index)
        source_epoch = epoch - 1 if zero_based_checkpoints else epoch
        source = source_checkpoints.get(source_epoch)
        checkpoint = checkpoint_dir / f"epoch_{epoch:03d}.pt"
        if source is not None:
            copy_or_link(source, checkpoint)
            normalized[epoch] = checkpoint
        log_payload = {
            "epoch": epoch,
            "checkpoint": str(checkpoint) if checkpoint.exists() else None,
            "train_box_loss": as_float(row, "train/box_loss"),
            "train_cls_loss": as_float(row, "train/cls_loss"),
            "train_dfl_loss": as_float(row, "train/dfl_loss"),
            "val_box_loss": as_float(row, "val/box_loss"),
            "val_cls_loss": as_float(row, "val/cls_loss"),
            "val_dfl_loss": as_float(row, "val/dfl_loss"),
            "precision": as_float(row, "metrics/precision(B)"),
            "recall": as_float(row, "metrics/recall(B)"),
            "mAP50": as_float(row, "metrics/mAP50(B)"),
            "mAP50_95": as_float(row, "metrics/mAP50-95(B)"),
        }
        write_json(log_dir / f"epoch_{epoch:03d}.json", log_payload)
    return normalized


def gpu_summary() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            check=True,
            text=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def best_epoch(rows: list[dict[str, str]]) -> int | None:
    best: tuple[float, int] | None = None
    for index, row in enumerate(rows, start=1):
        epoch = int(as_float(row, "epoch") or index)
        score = as_float(row, "metrics/mAP50-95(B)")
        if score is None:
            continue
        if best is None or score > best[0]:
            best = (score, epoch)
    return best[1] if best else None


def metrics_for_epoch(rows: list[dict[str, str]], epoch: int | None) -> dict:
    if epoch is None:
        return {}
    for index, row in enumerate(rows, start=1):
        row_epoch = int(as_float(row, "epoch") or index)
        if row_epoch == epoch:
            return {
                "epoch": row_epoch,
                "precision": as_float(row, "metrics/precision(B)"),
                "recall": as_float(row, "metrics/recall(B)"),
                "mAP50": as_float(row, "metrics/mAP50(B)"),
                "mAP50_95": as_float(row, "metrics/mAP50-95(B)"),
                "train_box_loss": as_float(row, "train/box_loss"),
                "train_cls_loss": as_float(row, "train/cls_loss"),
                "train_dfl_loss": as_float(row, "train/dfl_loss"),
                "val_box_loss": as_float(row, "val/box_loss"),
                "val_cls_loss": as_float(row, "val/cls_loss"),
                "val_dfl_loss": as_float(row, "val/dfl_loss"),
            }
    return {}


def compact_run_config(args_yaml: Path) -> dict:
    if not args_yaml.exists():
        return {}
    config = read_yaml(args_yaml)
    return {key: config.get(key) for key in RUN_CONFIG_KEYS if key in config}


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    dataset_dir = Path(args.dataset_dir)
    results_csv = run_dir / "results.csv"
    if not results_csv.exists():
        raise FileNotFoundError(f"Missing Ultralytics results.csv: {results_csv}")

    rows = read_results(results_csv)
    normalize_train_log(run_dir, rows)
    normalized_checkpoints = normalize_epoch_outputs(run_dir, rows)

    dataset_metadata = read_json(dataset_dir / "metadata.json") if (dataset_dir / "metadata.json").exists() else {}
    existing_metrics = read_json(run_dir / "metrics.json") if (run_dir / "metrics.json").exists() else {}
    run_config = compact_run_config(run_dir / "args.yaml")
    best = best_epoch(rows)
    gpu = gpu_summary() or existing_metrics.get("gpu")
    metrics = {
        "model": run_config.get("model"),
        "task": "detect",
        "classes": [{"id": 0, "name": "char"}],
        "epochs": len(rows),
        "best_epoch": best,
        "best_metrics": metrics_for_epoch(rows, best),
        "final_metrics": metrics_for_epoch(rows, int(as_float(rows[-1], "epoch") or len(rows)) if rows else None),
        "best_weight": str(run_dir / "weights" / "best.pt"),
        "last_weight": str(run_dir / "weights" / "last.pt"),
        "epoch_checkpoints": len(normalized_checkpoints),
        "gpu": gpu,
        "dataset": dataset_metadata,
        "run_config": run_config,
        "results_csv": str(results_csv),
    }
    write_json(run_dir / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
