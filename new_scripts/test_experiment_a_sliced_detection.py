from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from new_scripts.experiment_a_sliced_detection import (
    Variant,
    axis_starts,
    generate_tiles,
    global_nms,
    predict_tiles,
)


class DummyBoxes:
    def __init__(self) -> None:
        self.xyxy = torch.tensor([[10.0, 10.0, 20.0, 20.0]])
        self.conf = torch.tensor([0.8])
        self.cls = torch.tensor([0.0])

    def __len__(self) -> int:
        return 1


class DummyModel:
    def predict(self, **_kwargs):
        return [SimpleNamespace(boxes=DummyBoxes())]


def inference_args() -> SimpleNamespace:
    return SimpleNamespace(conf=0.25, iou=0.7, max_det=2000)


class TilingTests(unittest.TestCase):
    def test_axis_starts_covers_last_edge_without_duplicates(self) -> None:
        self.assertEqual(axis_starts(2000, 1024, 0.2), [0, 819, 976])
        self.assertEqual(axis_starts(900, 1024, 0.2), [0])

    def test_generate_tiles_skips_image_fully_covered_by_one_tile(self) -> None:
        self.assertEqual(generate_tiles(800, 900, 1024, 0.2), [])

    def test_generate_tiles_covers_entire_image(self) -> None:
        tiles = generate_tiles(1500, 2500, 1024, 0.2)
        self.assertIn((0, 0, 1024, 1024), tiles)
        self.assertIn((476, 1476, 1500, 2500), tiles)
        self.assertEqual(max(tile[2] for tile in tiles), 1500)
        self.assertEqual(max(tile[3] for tile in tiles), 2500)

    def test_tile_predictions_are_mapped_to_page_coordinates(self) -> None:
        image = np.zeros((200, 100, 3), dtype=np.uint8)
        variant = Variant("test", 1024, 100, 100, 0.0)

        boxes, tile_count, _ = predict_tiles(
            DummyModel(),
            image,
            variant,
            inference_args(),
            "cpu",
        )

        self.assertEqual(tile_count, 2)
        self.assertEqual(boxes[0]["xyxy"], [10.0, 10.0, 20.0, 20.0])
        self.assertEqual(boxes[1]["xyxy"], [10.0, 110.0, 20.0, 120.0])
        self.assertEqual(boxes[1]["tile_xyxy"], [0, 100, 100, 200])


class NmsTests(unittest.TestCase):
    def test_global_nms_keeps_highest_confidence_duplicate(self) -> None:
        boxes = [
            {"xyxy": [0, 0, 20, 20], "confidence": 0.7, "source": "full"},
            {"xyxy": [1, 1, 21, 21], "confidence": 0.9, "source": "tile"},
            {"xyxy": [50, 50, 60, 60], "confidence": 0.6, "source": "tile"},
        ]

        kept = global_nms(boxes, iou_threshold=0.5, max_det=10)

        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0]["confidence"], 0.9)
        self.assertEqual({box["source"] for box in kept}, {"tile"})

    def test_global_nms_handles_empty_input(self) -> None:
        self.assertEqual(global_nms([], iou_threshold=0.5, max_det=10), [])


if __name__ == "__main__":
    unittest.main()
