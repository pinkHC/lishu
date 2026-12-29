"""Shared foreground/background normalization for training and inference."""

import numpy as np
from PIL import Image, ImageOps


def dark_background(gray: Image.Image) -> bool:
    """Estimate paper polarity from local gray distributions, ignoring flat margins."""
    # Sample without interpolation so opposite polarities give opposite votes.
    thumb = np.asarray(gray.resize((288, 288), Image.Resampling.NEAREST))
    # A tightly cropped glyph can have more ink than paper. On nearly binary
    # scans, its outer contour usually leaves the background visible at the edges.
    if np.mean((thumb <= 32) | (thumb >= 223)) > 0.90:
        # A scan may have a thin frame of the opposite color. Trust the
        # inset perimeter when it shows a clear majority, else use the rim.
        for edge, margin in ((thumb[8:-8, 8:-8], 0.2), (thumb, 0.1)):
            rim = np.concatenate((edge[0], edge[-1], edge[1:-1, 0], edge[1:-1, -1]))
            dark_fraction = np.mean(rim < 128)
            if abs(dark_fraction - 0.5) > margin:
                return bool(dark_fraction > 0.5)

    sample = thumb[16:-16, 16:-16]
    tiles = sample.reshape(4, 64, 4, 64).transpose(0, 2, 1, 3).reshape(16, -1)
    low, mid, high = np.percentile(tiles, (5, 50, 95), axis=1)
    # In each tile the background typically occupies more area than the strokes.
    # Weight by contrast so shadows and faint paper texture contribute less.
    contrast = high - low
    votes = low + high - 2 * mid
    strong = contrast >= 24
    score = votes[strong].sum()
    if abs(score) > 0.15 * contrast[strong].sum():
        return bool(score > 0)
    # Sparse writing or conflicting votes. Avoid the outer frame.
    return bool(np.median(sample[32:-32, 32:-32]) < 127.5)


def apply_polarity(image: Image.Image, polarity: str = "auto") -> Image.Image:
    """Normalize an L or RGB image once, before padding, augmentation or cropping."""
    if polarity == "auto":
        gray = image if image.mode == "L" else image.convert("L")
        polarity = "invert" if dark_background(gray) else "original"
    if polarity == "invert":
        return ImageOps.invert(image)
    if polarity == "original":
        return image
    raise ValueError(f"Unknown polarity: {polarity}")
