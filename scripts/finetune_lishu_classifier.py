"""Fine-tune ResNet18 on dictionary entries and labelled rubbing boxes."""

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.polarity import apply_polarity
from scripts.predict_lishu_yolo_resnet import (
    load_classifier,
    padded_crop_box,
    preprocess_character,
)

ROOT = Path("Sources/lishu_full_dataset_v2/fine_tune_image")
BOOK = Path("Sources/lishu_book")
OUT = Path("runs/lishu_classifier")
LABELS = Path("scripts/lishu_labels")
BASE = Path("models/classifiers/resnet18_aug_40ep_best.pt")
DEVICE = "cuda"


def crop(im):
    return ((preprocess_character(im, 128, 1)[0] + 1) * 127.5).round().byte()


def checked_json(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{path} changed. Review positional labels before using them.")
    return json.loads(raw)


def annotations():
    return checked_json(
        ROOT / "annotations.json",
        "427775cf95fabba227bc9d1b3ed45809a45dd03fd8f599aa5a1d7e47d8eb7c03",
    )


def references(mapping):
    labels = {
        int(k): v
        for k, v in (
            line.split() for line in (LABELS / "rubbings.txt").read_text().splitlines()
        )
    }
    data = {}
    for page in annotations():
        if page["pdf_page"] not in labels:
            continue
        with Image.open(ROOT / page["image_path"]) as source:
            im = apply_polarity(source.convert("L"))
        for b, c in zip(page["boxes"], labels[page["pdf_page"]], strict=True):
            if c in mapping:
                data.setdefault(page["split"], []).append(
                    (crop(im.crop(padded_crop_box(b, *im.size, 0.05))), mapping[c])
                )
    return {k: pack(v) for k, v in data.items()}


def pack(pairs):
    x, y = zip(*pairs)
    return torch.stack(x).to(DEVICE), torch.tensor(y, device=DEVICE)


def original(mapping):
    with open("runs/calligraphy_resnet18_aug_40ep/split.csv") as f:
        rows = list(csv.DictReader(f))
    data = {}
    for split, limit in [("train", 18000), ("val", 4000), ("test", 13818)]:
        pool = [r for r in rows if r["split"] == split]
        pairs = []
        for row in random.sample(pool, limit):
            with Image.open(Path("Sources") / row["path"]) as im:
                pairs.append((crop(apply_polarity(im.convert("L"))), mapping[row["char"]]))
        data["original_" + split] = pack(pairs)
    return data


def inputs(x):
    return (
        (x[:, None].float() / 127.5 - 1)
        .expand(-1, 3, -1, -1)
        .contiguous(memory_format=torch.channels_last)
    )


def load_crops():
    with (BOOK / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    count = len(rows)
    crops = np.empty((count, 128, 128), dtype=np.uint8)
    for index, row in enumerate(rows):
        if row["image"] != f"images/{index:06d}.png":
            raise ValueError(f"Unexpected image at index {index}: {row['image']}")
        path = BOOK / row["image"]
        with Image.open(path) as image:
            if image.mode != "L" or image.size != (128, 128):
                raise ValueError(f"Expected a 128x128 grayscale crop at {path}")
            crops[index] = np.asarray(apply_polarity(image))
    return crops, [row["heading"] for row in rows]


@torch.no_grad()
def dictionary(model, mapping):
    crops, heads = load_crops()
    x = torch.from_numpy(crops).to(DEVICE)
    top = (
        torch.cat([model(inputs(batch)).topk(5).indices for batch in x.split(128)])
        .cpu()
        .numpy()
    )
    keep = []
    for i, c in enumerate(heads):
        if c in mapping and mapping[c] in top[i]:
            keep.append((i, mapping[c]))
    ids, y = zip(*keep)
    print("book", len(ids), len(set(y)), flush=True)
    (BOOK / "selected.json").write_text(json.dumps(keep))
    return x[list(ids)], torch.tensor(y, device=DEVICE)


def augment(x):
    # Simulate detection jitter, chipped strokes and multi-scale speckle.
    n = len(x)

    def rand(*shape):
        return torch.rand(n, *shape, device=x.device)

    x = x[:, None].float() / 255
    theta = torch.eye(2, 3, device=x.device).repeat(n, 1, 1)
    theta[:, :, :2] *= 0.93 + 0.26 * rand(1, 1)
    theta[:, 0, 1] = 0.16 * rand() - 0.08
    theta[:, 1, 0] = 0.16 * rand() - 0.08
    theta[:, :, 2] = 0.22 * rand(2) - 0.11
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    # White padding for geometric augmentation. Page polarity is already fixed.
    x = F.grid_sample(x - 1, grid, align_corners=False) + 1
    noise = sum(
        F.interpolate(
            torch.randn(n, 1, s, s, device=x.device),
            size=128,
            mode="bilinear",
            align_corners=False,
        )
        for s in (12, 40, 96)
    )
    mask = (noise > 3.4 - 2.35 * rand(1, 1, 1)) & (rand(1, 1, 1) < 0.75)
    x = torch.where(mask, 1 - x, x)
    x = x * (0.72 + rand(1, 1, 1) * 0.34) + rand(1, 1, 1) * 0.14
    return (
        (x.clamp(0, 1) * 2 - 1)
        .expand(-1, 3, -1, -1)
        .contiguous(memory_format=torch.channels_last)
    )


@torch.no_grad()
def evaluate(model, sets):
    metrics = {}
    for name, (x, y) in sets.items():
        hits = (
            torch.cat([model(inputs(batch)).topk(5).indices for batch in x.split(128)])
            == y[:, None]
        )
        metrics[name] = [int(hits[:, 0].sum()), int(hits.sum()), len(y)]
    print(metrics, flush=True)
    return metrics


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    random.seed(42)
    torch.manual_seed(42)
    bundle = load_classifier(BASE, torch.device(DEVICE))
    model = bundle.model.to(memory_format=torch.channels_last)
    mapping = {v: k for k, v in bundle.idx_to_char.items()}
    data = references(mapping)
    book = dictionary(model, mapping)
    data.update(original(mapping))
    replay = data.pop("original_train")
    real = data.pop("train")
    val = {k: data.pop(k) for k in ("validation", "original_val")}
    log = [evaluate(model, val)]

    initial = {k: v.clone() for k, v in model.named_parameters()}
    model.requires_grad_(False)
    # Keep batch normalization statistics and class prototypes fixed.
    layers = [model.layer2, model.layer3, model.layer4]
    opt = torch.optim.AdamW(
        [
            {"params": layer.requires_grad_(True).parameters(), "lr": lr}
            for layer, lr in zip(layers, [1e-5, 3e-5, 5e-5])
        ],
        weight_decay=0.03,
    )
    scaler = torch.amp.GradScaler("cuda")
    best = log[0]["validation"][0]
    epoch_best = 0
    candidate = OUT / "candidate.pt"
    for epoch in range(1, 7):
        for ids in torch.randperm(len(book[0]), device=DEVICE).split(60):
            batches = [
                (book, ids),
                (replay, torch.randint(len(replay[0]), (64,), device=DEVICE)),
                (real, torch.randint(len(real[0]), (8,), device=DEVICE)),
            ]
            x, y = [
                torch.cat([dataset[i][idx] for dataset, idx in batches])
                for i in range(2)
            ]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                loss = F.cross_entropy(model(augment(x)), y, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        # Evaluate interpolated weights without disturbing optimizer state.
        trained = {
            k: v.detach().clone()
            for k, v in model.named_parameters()
            if v.requires_grad
        }
        for alpha in (0.5, 0.75, 1.0):
            with torch.no_grad():
                for k, v in model.named_parameters():
                    if k in trained:
                        v.copy_(torch.lerp(initial[k], trained[k], alpha))
            metrics = evaluate(model, val)
            log.append(dict(epoch=epoch, alpha=alpha, **metrics))
            score = metrics["validation"][0]
            if (
                score > best
                and metrics["original_val"][0] >= log[0]["original_val"][0] - 40
            ):
                best = score
                epoch_best = epoch
                torch.save(
                    dict(
                        model_state=model.state_dict(),
                        class_to_idx=mapping,
                        args=dict(model="resnet18", image_size=128, channels=3),
                        epoch=epoch,
                        alpha=alpha,
                        val_acc=best / metrics["validation"][2],
                    ),
                    candidate,
                )
        if epoch - epoch_best >= 3:
            break
    baseline = evaluate(
        load_classifier(BASE, torch.device(DEVICE)).model.to(
            memory_format=torch.channels_last
        ),
        data,
    )
    result = baseline
    if epoch_best:
        candidate.replace(OUT / "best.pt")
        model.load_state_dict(
            torch.load(OUT / "best.pt", weights_only=True)["model_state"]
        )
        result = evaluate(model, data)
    (OUT / "metrics.json").write_text(
        json.dumps(
            dict(history=log, best_epoch=epoch_best, baseline=baseline, final=result),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
