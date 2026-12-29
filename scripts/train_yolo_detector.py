#!/usr/bin/env python3
"""Train a YOLO detector on the prepared single-class character dataset."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.detector_training import PolarityTrainer


def str_to_bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="YOLO checkpoint, e.g. yolo11s.pt or yolo26s.pt.")
    parser.add_argument("--data", required=True, help="YOLO data.yaml path.")
    parser.add_argument("--run-dir", required=True, help="Exact output run directory.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-period", type=int, default=1)
    parser.add_argument("--max-det", type=int, default=2000)
    parser.add_argument("--end2end", type=str_to_bool, default=None)
    parser.add_argument("--exist-ok", action="store_true", default=True)
    return parser.parse_args()


def summarize_run(run_dir: Path, dataset_dir: Path) -> None:
    script = Path(__file__).resolve().parent / "summarize_yolo_training_run.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--run-dir",
            str(run_dir),
            "--dataset-dir",
            str(dataset_dir),
        ],
        check=True,
    )


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Missing data.yaml: {data_yaml}")

    run_dir = Path(args.run_dir).resolve()
    run_dir.parent.mkdir(parents=True, exist_ok=True)

    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": str(run_dir.parent),
        "name": run_dir.name,
        "save": True,
        "save_period": args.save_period,
        "exist_ok": args.exist_ok,
        "max_det": args.max_det,
    }
    if args.end2end is not None:
        train_kwargs["end2end"] = args.end2end

    model = YOLO(args.model)
    model.train(trainer=PolarityTrainer, **train_kwargs)
    summarize_run(run_dir, data_yaml.parent)


if __name__ == "__main__":
    main()
