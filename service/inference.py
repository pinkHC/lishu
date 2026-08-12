"""In-memory CPU inference pipeline used by the HTTP service."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

from scripts.predict_lishu_yolo import boxes_to_records
from scripts.predict_lishu_yolo_resnet import (
    apply_reading_order,
    classify_boxes,
    load_classifier,
)


DETECTOR_MODEL = Path("models/detectors/yolo26s_char_tkh_mth1000_20ep_img1024_b8_best.pt")
CLASSIFIER_MODEL = Path("models/classifiers/resnet18_aug_40ep_best.pt")


class InferenceEngine:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.detector = YOLO(str(DETECTOR_MODEL))
        self.classifier = load_classifier(CLASSIFIER_MODEL, self.device)

    def predict(self, image_bytes: bytes) -> dict[str, Any]:
        with Image.open(BytesIO(image_bytes)) as image:
            original = image.convert("RGB")
        prepared = ImageOps.invert(original)

        results = self.detector.predict(
            source=np.asarray(prepared),
            imgsz=1024,
            conf=0.25,
            iou=0.7,
            max_det=2000,
            device="cpu",
            verbose=False,
        )
        boxes = [] if not results else boxes_to_records(results[0])
        classify_boxes(
            prepared,
            boxes,
            self.classifier,
            self.device,
            batch_size=128,
            top_k=5,
            crop_padding=0.05,
        )
        recognized_text = apply_reading_order(boxes, "vertical-rtl")

        return {
            "recognized_text": recognized_text,
            "image_width": original.width,
            "image_height": original.height,
            "num_boxes": len(boxes),
            "boxes": boxes,
        }
