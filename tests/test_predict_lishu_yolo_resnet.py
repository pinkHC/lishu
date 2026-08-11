from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from PIL import Image

from scripts.predict_lishu_yolo_resnet import (
    ClassifierBundle,
    InputItem,
    annotate_image,
    apply_reading_order,
    classify_boxes,
    decode_topk,
    load_page_images,
    padded_crop_box,
    preprocess_character,
    process_item,
    save_annotation_safely,
)


def make_box(x0: float, y0: float, x1: float, y1: float, char: str) -> dict:
    return {
        "xyxy": [x0, y0, x1, y1],
        "confidence": 0.9,
        "class_id": 0,
        "top1_char": char,
        "top1_probability": 0.8,
        "topk": [],
    }


class FixedClassifier(torch.nn.Module):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        logits = torch.tensor([0.0, 3.0, 1.0], device=inputs.device)
        return logits.unsqueeze(0).repeat(inputs.size(0), 1)


class EmptyDetector:
    def predict(self, **_kwargs):
        return [SimpleNamespace(boxes=[])]


def inference_args() -> SimpleNamespace:
    return SimpleNamespace(
        image_field="image_path",
        polarity="invert",
        detector_conf=0.25,
        detector_iou=0.7,
        detector_imgsz=1024,
        detector_max_det=2000,
        top_k=5,
        classifier_batch_size=128,
        crop_padding=0.05,
        reading_order="vertical-rtl",
        save_annotated=False,
        font=None,
    )


def classifier_bundle() -> ClassifierBundle:
    return ClassifierBundle(
        model=FixedClassifier().eval(),
        idx_to_char={0: "一", 1: "隶", 2: "书"},
        image_size=16,
        channels=3,
        checkpoint_epoch=1,
        checkpoint_val_acc=0.5,
    )


class PreprocessingTests(unittest.TestCase):
    def test_preprocess_character_pads_white_and_repeats_channels(self) -> None:
        image = Image.new("L", (4, 8), color=0)
        tensor = preprocess_character(image, image_size=8, channels=3)

        self.assertEqual(tuple(tensor.shape), (3, 8, 8))
        self.assertGreaterEqual(float(tensor.min()), -1.0)
        self.assertLessEqual(float(tensor.max()), 1.0)
        self.assertTrue(torch.equal(tensor[0], tensor[1]))
        self.assertTrue(torch.equal(tensor[1], tensor[2]))
        self.assertEqual(float(tensor[0, 0, 0]), 1.0)
        self.assertEqual(float(tensor[0, 4, 4]), -1.0)

    def test_padded_crop_box_clips_to_image(self) -> None:
        self.assertEqual(padded_crop_box([0, 2, 10, 12], 20, 20, 0.1), [0, 1, 11, 13])
        self.assertIsNone(padded_crop_box([4, 4, 4, 8], 20, 20, 0.1))
        self.assertIsNone(padded_crop_box([30, 30, 40, 40], 20, 20, 0.1))

    def test_missing_image_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_page_images(Path("does-not-exist.png"), "invert")


class ClassificationTests(unittest.TestCase):
    def test_decode_topk_maps_class_ids_to_unicode(self) -> None:
        decoded = decode_topk(torch.tensor([0.1, 0.7, 0.2]), {0: "一", 1: "隶", 2: "书"}, 2)
        self.assertEqual([item["char"] for item in decoded], ["隶", "书"])
        self.assertEqual([item["class_id"] for item in decoded], [1, 2])
        self.assertIn("隶", json.dumps(decoded, ensure_ascii=False))

    def test_classify_boxes_adds_topk_and_marks_invalid_crop(self) -> None:
        image = Image.new("RGB", (30, 30), color="white")
        boxes = [
            {"xyxy": [5, 5, 20, 20], "confidence": 0.9, "class_id": 0},
            {"xyxy": [7, 7, 7, 10], "confidence": 0.8, "class_id": 0},
        ]
        bundle = classifier_bundle()

        classify_boxes(image, boxes, bundle, torch.device("cpu"), 4, 2, 0.05)

        self.assertEqual(boxes[0]["top1_char"], "隶")
        self.assertEqual(len(boxes[0]["topk"]), 2)
        self.assertEqual(boxes[1]["topk"], [])
        self.assertEqual(boxes[1]["classification_error"], "invalid crop box")


class PipelineTests(unittest.TestCase):
    def make_item(self, image_path: Path) -> InputItem:
        return InputItem(
            row_index=1,
            row={"image_path": str(image_path), "text": ""},
            image_path=image_path,
            image_rel=str(image_path),
            text_count=0,
        )

    def test_invalid_image_becomes_error_record(self) -> None:
        record = process_item(
            self.make_item(Path("does-not-exist.png")),
            inference_args(),
            EmptyDetector(),
            Path("detector.pt"),
            Path("classifier.pt"),
            "cpu",
            torch.device("cpu"),
            classifier_bundle(),
            Path("unused"),
        )
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["error_stage"], "load_image")
        self.assertEqual(record["boxes"], [])

    def test_zero_detections_is_successful(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = Path(temp_dir) / "page.png"
            Image.new("RGB", (30, 40), color="black").save(image_path)
            record = process_item(
                self.make_item(image_path),
                inference_args(),
                EmptyDetector(),
                Path("detector.pt"),
                Path("classifier.pt"),
                "cpu",
                torch.device("cpu"),
                classifier_bundle(),
                Path(temp_dir) / "annotations",
            )
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["num_boxes"], 0)
        self.assertEqual(record["recognized_text"], "")


class ReadingOrderTests(unittest.TestCase):
    def test_vertical_right_to_left_then_top_to_bottom(self) -> None:
        boxes = [
            make_box(10, 30, 30, 50, "四"),
            make_box(90, 30, 110, 50, "二"),
            make_box(10, 0, 30, 20, "三"),
            make_box(90, 0, 110, 20, "一"),
        ]

        text = apply_reading_order(boxes, "vertical-rtl")

        self.assertEqual(text, "一二\n三四")
        by_char = {box["top1_char"]: box for box in boxes}
        self.assertEqual(by_char["一"]["order_index"], 0)
        self.assertEqual(by_char["二"]["order_index"], 1)
        self.assertEqual(by_char["三"]["column_index"], 1)

    def test_horizontal_left_to_right_then_top_to_bottom(self) -> None:
        boxes = [
            make_box(30, 50, 50, 70, "四"),
            make_box(0, 0, 20, 20, "一"),
            make_box(0, 50, 20, 70, "三"),
            make_box(30, 0, 50, 20, "二"),
        ]
        self.assertEqual(apply_reading_order(boxes, "horizontal-ltr"), "一二\n三四")

    def test_zero_boxes_returns_empty_text(self) -> None:
        self.assertEqual(apply_reading_order([], "vertical-rtl"), "")


class AnnotationTests(unittest.TestCase):
    def test_annotation_writes_png(self) -> None:
        image = Image.new("RGB", (120, 120), color="white")
        boxes = [make_box(10, 10, 60, 60, "隶")]
        apply_reading_order(boxes, "vertical-rtl")
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "annotated.png"
            annotate_image(image, boxes, output, None)
            self.assertTrue(output.is_file())
            with Image.open(output) as result:
                self.assertEqual(result.format, "PNG")

    def test_annotation_failure_is_returned(self) -> None:
        image = Image.new("RGB", (10, 10), color="white")
        with mock.patch(
            "scripts.predict_lishu_yolo_resnet.annotate_image",
            side_effect=OSError("cannot save"),
        ):
            error = save_annotation_safely(image, [], Path("unused.png"), None)
        self.assertEqual(error, "cannot save")


if __name__ == "__main__":
    unittest.main()
