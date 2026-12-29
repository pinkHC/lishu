"""Compare classifiers using identical boxes from the production detector."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torchvision.ops import box_iou

from scripts.finetune_lishu_classifier import LABELS, ROOT, OUT, BASE, annotations
from scripts.polarity import apply_polarity
from scripts.predict_lishu_yolo_resnet import classify_boxes, load_classifier
from service.inference import CLASSIFIER_MODEL, InferenceEngine


def matched_labels(boxes, annotations, text):
    if not boxes:
        return {}
    overlaps = box_iou(
        torch.tensor([b["xyxy"] for b in boxes]), torch.tensor(annotations)
    )
    matches = {}
    while overlaps.max() >= 0.5:
        i, j = divmod(int(overlaps.argmax()), len(text))
        matches[i] = text[j]
        overlaps[i, :] = -1
        overlaps[:, j] = -1
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=CLASSIFIER_MODEL)
    args = parser.parse_args()
    labels = dict(
        line.split() for line in (LABELS / "rubbings.txt").read_text().splitlines()
    )
    engine = InferenceEngine()
    candidate = (
        engine.classifier
        if args.candidate == CLASSIFIER_MODEL
        else load_classifier(args.candidate, engine.device)
    )
    engine.classifier = load_classifier(BASE, engine.device)
    if engine.classifier.idx_to_char != candidate.idx_to_char:
        raise ValueError("Class mappings differ")
    classes = set(candidate.idx_to_char.values())
    totals = {}
    for row in annotations():
        split = row["split"]
        if split == "train":
            continue
        text = labels[str(row["pdf_page"])]
        if len(text) != len(row["boxes"]):
            raise ValueError(row["pdf_page"])
        path = ROOT / row["image_path"]
        boxes = engine.predict(path.read_bytes())["boxes"]
        matches = matched_labels(boxes, row["boxes"], text)
        matches = {i: c for i, c in matches.items() if c in classes}
        stats = totals.setdefault(
            split, dict(labelled=0, matched=0, old=0, new=0, old_top5=0, new_top5=0)
        )
        stats["labelled"] += sum(c in classes for c in text)
        stats["matched"] += len(matches)
        for name in ("old", "new"):
            if name == "new":
                with Image.open(path) as image:
                    classify_boxes(
                        apply_polarity(image.convert("RGB")),
                        boxes,
                        candidate,
                        engine.device,
                        128,
                        5,
                        0.05,
                    )
            stats[name] += sum(boxes[i]["top1_char"] == c for i, c in matches.items())
            stats[name + "_top5"] += sum(
                any(r["char"] == c for r in boxes[i]["topk"])
                for i, c in matches.items()
            )
    OUT.mkdir(exist_ok=True, parents=True)
    print(totals)
    (OUT / "detected.json").write_text(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
