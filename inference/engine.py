"""Shared in-memory CPU inference pipeline."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from scripts.polarity import apply_polarity
from scripts.predict_lishu_yolo import boxes_to_records
from scripts.predict_lishu_yolo_resnet import (
    apply_reading_order,
    classify_boxes,
    load_classifier,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_MODEL = PROJECT_ROOT / "models/detectors/yolo26s_lishu_v2_head_best.pt"
CLASSIFIER_MODEL = PROJECT_ROOT / "models/classifiers/resnet18_lishu_book.pt"
# Capture Pillow's decoder before Ultralytics installs its HEIF fallback.
# An invalid upload must not trigger an optional dependency installation.
_open_image = Image.open


class InvalidImage(ValueError):
    pass


class ImageTooLarge(ValueError):
    pass


def decode_image(image_bytes: bytes, max_pixels: int) -> Image.Image:
    try:
        with _open_image(BytesIO(image_bytes)) as image:
            if image.width * image.height > max_pixels:
                raise ImageTooLarge(f"图片像素不能超过 {max_pixels:,}，请缩小后重试")
            return ImageOps.exif_transpose(image).convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ImageTooLarge("图片像素过大，请缩小后重试") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        if isinstance(exc, ImageTooLarge):
            raise
        raise InvalidImage("无法读取图片，请上传有效的 PNG、JPEG 或 WebP 图片") from exc


class InferenceEngine:
    def __init__(self, max_pixels: int = 20_000_000, threads: int = 2) -> None:
        from ultralytics import YOLO

        self.max_pixels = max_pixels
        torch.set_num_threads(threads)
        self.device = torch.device("cpu")
        self.detector = YOLO(str(DETECTOR_MODEL))
        self.classifier = load_classifier(CLASSIFIER_MODEL, self.device)

    def predict(self, image_bytes: bytes) -> dict[str, Any]:
        original = decode_image(image_bytes, self.max_pixels)
        prepared = apply_polarity(original, "auto")
        detector_input = prepared.convert("L").convert("RGB")

        results = self.detector.predict(
            source=np.asarray(detector_input),
            end2end=False,
            imgsz=416,
            conf=0.77,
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
