"""Extract entries from 实用隶书字汇. Physical pages, right-to-left columns."""

import csv
import os
from pathlib import Path
import json

os.environ.setdefault("PYMUPDF_USE_EXTRA", "0")
import pymupdf
import cv2
import numpy as np

OUT = Path("Sources/lishu_book")


def spans(mask, gap):
    ids = np.flatnonzero(mask)
    if ids.size:
        for part in np.split(ids, np.flatnonzero(np.diff(ids) > gap + 1) + 1):
            yield int(part[0]), int(part[-1]) + 1


def extract(page):
    pix = page.get_pixmap(colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
    img = cv2.resize(img, (1200, 1720), interpolation=cv2.INTER_AREA)
    ink = (img < 128).astype("uint8")
    # Find six vertical rules, allowing for skew.
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((72, 1), np.uint8))
    scores = cv2.boxFilter(
        rules.sum(0).astype(np.float32).reshape(1, -1), -1, (29, 1), normalize=False
    )[0]
    lines = []
    for i in range(6):
        lo = 60 + 190 * i
        hi = lo + 153
        x = lo + int(scores[lo:hi].argmax())
        if scores[x] < 320:
            return
        cols = rules[:, x - 16 : x + 17].sum(0)
        lines.append(round(x - 16 + np.average(np.arange(33), weights=cols)))
    if len(lines) != 6 or not all(158 < b - a < 222 for a, b in zip(lines, lines[1:])):
        return
    for left, right in reversed(list(zip(lines, lines[1:]))):
        x = left + 17
        col = ink[:, x : right - 17].copy()
        col[:115] = 0
        col[1570:] = 0
        for a, b in spans(col.sum(1) >= 3, 6):
            if b - a < 36 or b - a > 174:
                continue
            ys, xs = np.nonzero(col[a:b])
            l, r = int(xs.min()), int(xs.max()) + 1
            if r - l < 42:
                continue
            patch = col[a:b, l:r]
            contours, _ = cv2.findContours(
                patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            heading = any(
                65 <= w <= 90 and 65 <= h <= 90 and cv2.contourArea(c) > 0.72 * w * h
                for c in contours
                for _, _, w, h in [cv2.boundingRect(c)]
            )
            yield heading, [x + l, a, x + r, b], img[a:b, x + l : x + r]


def main():
    images = OUT / "images"
    images.mkdir(exist_ok=True, parents=True)
    doc = pymupdf.open(next(Path("Sources/complementary_books").glob("实用*.pdf")))
    entries = []
    heads = []
    count = 0
    current = None
    for n in range(87, len(doc) + 1):
        items = list(extract(doc[n - 1]))
        if not items:
            current = None
        for heading, box, patch in items:
            if heading:
                heads.append(cv2.resize(patch, (44, 44)))
                current = dict(page=n, box=box, samples=[])
                entries.append(current)
            elif current is not None:
                current["samples"].append([n, box, count])
                h, w = patch.shape
                side = max(w, h)
                canvas = np.full((side, side), 255, np.uint8)
                y, x = (side - h) // 2, (side - w) // 2
                canvas[y : y + h, x : x + w] = patch
                path = images / f"{count:06d}.png"
                if not cv2.imwrite(str(path), cv2.resize(canvas, (128, 128))):
                    raise OSError(f"Cannot write {path}")
                count += 1
    (OUT / "entries.json").write_text(json.dumps(entries))
    print(len(entries), count)
    labels = "".join(Path("scripts/lishu_labels/heads.txt").read_text().split())
    with (OUT / "labels.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "heading", "pdf_page", "left", "top", "right", "bottom"])
        for entry, label in zip(entries, labels, strict=True):
            for page, box, index in entry["samples"]:
                writer.writerow([f"images/{index:06d}.png", label, page, *box])
    for i in range(0, len(heads), 400):
        sheet = np.full((20 * 46, 20 * 46), 255, np.uint8)
        for j, h in enumerate(heads[i : i + 400]):
            y, x = j // 20 * 46, j % 20 * 46
            sheet[y : y + 44, x : x + 44] = h
        cv2.imwrite(str(OUT / f"heads{i}.png"), sheet)


if __name__ == "__main__":
    main()
