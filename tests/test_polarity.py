import unittest
from unittest.mock import Mock, patch
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps

from scripts.polarity import apply_polarity
from scripts.predict_lishu_yolo import prepare_image
from scripts.predict_lishu_yolo_resnet import load_page_images
from service.inference import InferenceEngine


class PolarityTests(unittest.TestCase):
    def setUp(self):
        self.paper = Image.new("RGB", (320, 240), "white")
        self.paper.paste("black", (30, 80, 290, 110))
        self.paper.paste("black", (135, 20, 165, 220))

    def test_light_and_dark(self):
        for page in (self.paper, ImageOps.invert(self.paper)):
            self.assertEqual(apply_polarity(page, "auto"), self.paper)

    def test_gray_default_matches_rgb(self):
        gray = self.paper.convert("L")
        self.assertEqual(apply_polarity(ImageOps.invert(gray)), gray)
        self.assertEqual(apply_polarity(gray), gray)

    def test_prediction_loaders_leave_original_unchanged(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scan.png"
            dark = ImageOps.invert(self.paper)
            dark.save(path)
            raw, prepared = load_page_images(path, "auto")
            pixels, width, height = prepare_image(path, "auto")
            self.assertEqual((width, height), dark.size)
            self.assertEqual(raw, dark)
            self.assertEqual(prepared, self.paper)
            np.testing.assert_array_equal(pixels, self.paper)
            with Image.open(path) as saved:
                np.testing.assert_array_equal(saved, dark)

    def test_shadowed_paper_and_frame(self):
        # Darker than mid-gray overall, with black strokes and a bright frame.
        gray = np.tile(np.linspace(60, 160, 320, dtype=np.uint8), (240, 1))
        gray[np.asarray(self.paper.convert("L")) == 0] = 10
        page = ImageOps.expand(Image.fromarray(gray), 8, fill=255).convert("RGB")
        self.assertEqual(apply_polarity(page, "auto"), page)
        self.assertEqual(apply_polarity(ImageOps.invert(page), "auto"), page)

    def test_blank_and_manual_modes(self):
        black = Image.new("RGB", (1, 1))
        self.assertEqual(apply_polarity(black, "auto"), ImageOps.invert(black))
        self.assertEqual(apply_polarity(black, "original"), black)
        self.assertEqual(apply_polarity(self.paper, "invert"), ImageOps.invert(self.paper))

    @patch("service.inference.classify_boxes")
    def test_engine_passes_same_polarity_to_both_models(self, classify):
        engine = InferenceEngine.__new__(InferenceEngine)
        engine.max_pixels = 100000
        engine.detector = Mock()
        engine.detector.predict.return_value = []
        engine.classifier = Mock()
        engine.device = "cpu"
        for page in (self.paper, ImageOps.invert(self.paper)):
            buf = BytesIO()
            page.save(buf, format="PNG")
            engine.predict(buf.getvalue())
            np.testing.assert_array_equal(engine.detector.predict.call_args.kwargs["source"], self.paper)
            self.assertEqual(classify.call_args.args[0], self.paper)
