#!/usr/bin/env python3
"""Fine-tune the character detection head with the rest of YOLO frozen."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.detector_training import PolarityTrainer
from scripts.predict_lishu_yolo import DEFAULT_DETECTOR_MODEL


class LishuHeadTrainer(PolarityTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        model.end2end = False
        model.yaml["end2end"] = False
        if model.end2end:
            raise RuntimeError("The training model must use the NMS detection branch")
        return model


def verify_head_only(trainer):
    head_prefix = f"model.{len(trainer.model.model) - 1}."
    trainable = [(name, param.numel()) for name, param in trainer.model.named_parameters() if param.requires_grad]
    if not trainable or any(not name.startswith(head_prefix) for name, _ in trainable):
        raise RuntimeError("Unexpected trainable parameters outside the detection head")
    parameters = {"head": head_prefix, "trainable_parameters": sum(count for _, count in trainable),
                  "trainable_tensors": [name for name, _ in trainable], "end2end": trainer.model.end2end}
    (trainer.save_dir / "trainable.json").write_text(json.dumps(parameters, indent=2) + "\n")


def fingerprint_frozen(model):
    head_prefix = f"model.{len(model.model) - 1}."
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith(head_prefix):
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("lishu_head.yaml"))
    parser.add_argument("--weights", type=Path, default=Path(DEFAULT_DETECTOR_MODEL))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error("--output-dir must be a new directory")
    if not args.weights.is_file() or not args.data.is_file():
        parser.error("Both --weights and --data must already exist")

    model = YOLO(args.weights)
    snapshot = {}

    def on_train_start(trainer):
        verify_head_only(trainer)
        snapshot["frozen_before"] = fingerprint_frozen(trainer.model)

    def on_train_end(trainer):
        snapshot["frozen_after"] = fingerprint_frozen(trainer.model)
        snapshot["unchanged"] = snapshot["frozen_before"] == snapshot["frozen_after"]
        (trainer.save_dir / "frozen_verification.json").write_text(json.dumps(snapshot, indent=2) + "\n")
        if not snapshot["unchanged"]:
            raise RuntimeError("Frozen layers changed during training")

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_end", on_train_end)
    model.train(
        trainer=LishuHeadTrainer, data=str(args.data.resolve()),
        project=str(output.parent), name=output.name, exist_ok=False,
        device=args.device, epochs=args.epochs, imgsz=416, batch=8, workers=2,
        freeze=len(model.model.model) - 1, end2end=False, max_det=2000,
        optimizer="AdamW", lr0=0.001, lrf=0.1, warmup_epochs=1, patience=15,
        amp=False, mosaic=0, fliplr=0, flipud=0, hsv_h=0, hsv_s=0, hsv_v=0.12,
        degrees=2, translate=0.04, scale=0.15, plots=True,
    )


if __name__ == "__main__":
    main()
