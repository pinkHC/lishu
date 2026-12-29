#!/usr/bin/env python3
"""Train torchvision Faster R-CNN R50-FPN on the prepared character dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.polarity import apply_polarity

import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F


RESULT_FIELDNAMES = [
    "epoch",
    "time",
    "train/box_loss",
    "train/cls_loss",
    "train/dfl_loss",
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
    "val/box_loss",
    "val/cls_loss",
    "val/dfl_loss",
    "lr/pg0",
]

TRAIN_LOG_FIELDNAMES = [
    "epoch",
    "train_box_loss",
    "train_cls_loss",
    "train_dfl_loss",
    "val_box_loss",
    "val_cls_loss",
    "val_dfl_loss",
    "precision",
    "recall",
    "mAP50",
    "mAP50_95",
    "lr",
]


@dataclass
class EpochMetrics:
    epoch: int
    elapsed_seconds: float
    train_box_loss: float
    train_cls_loss: float
    train_total_loss: float
    precision: float | None
    recall: float | None
    mAP50: float | None
    mAP50_95: float | None
    lr: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--detections-per-img", type=int, default=2000)
    parser.add_argument("--rpn-pre-nms-top-n", type=int, default=4000)
    parser.add_argument("--rpn-post-nms-top-n", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--save-period", type=int, default=1)
    parser.add_argument("--print-every", type=int, default=100)
    return parser.parse_args()


class YoloDetectionDataset(Dataset):
    def __init__(self, dataset_dir: Path, split: str) -> None:
        self.dataset_dir = dataset_dir
        self.split = split
        self.image_dir = dataset_dir / "images" / split
        self.label_dir = dataset_dir / "labels" / split
        if not self.image_dir.is_dir():
            raise NotADirectoryError(f"Missing image directory: {self.image_dir}")
        if not self.label_dir.is_dir():
            raise NotADirectoryError(f"Missing label directory: {self.label_dir}")

        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        self.images = sorted(path for path in self.image_dir.iterdir() if path.suffix.lower() in image_extensions)
        if not self.images:
            raise FileNotFoundError(f"No images found in {self.image_dir}")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        image_path = self.images[index]
        label_path = self.label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label file for {image_path}: {label_path}")

        with Image.open(image_path) as pil_image:
            image = apply_polarity(pil_image.convert("RGB"))
            width, height = image.size
            image_tensor = F.to_tensor(image)

        boxes: list[list[float]] = []
        with label_path.open("r", encoding="utf-8") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    raise ValueError(f"Invalid YOLO label at {label_path}:{line_number}: {line}")
                class_id = int(float(parts[0]))
                if class_id != 0:
                    raise ValueError(f"Expected single class 0 at {label_path}:{line_number}, got {class_id}")
                x_center, y_center, box_width, box_height = (float(value) for value in parts[1:])
                x_min = (x_center - box_width / 2.0) * width
                y_min = (y_center - box_height / 2.0) * height
                x_max = (x_center + box_width / 2.0) * width
                y_max = (y_center + box_height / 2.0) * height
                x_min = max(0.0, min(float(width), x_min))
                y_min = max(0.0, min(float(height), y_min))
                x_max = max(0.0, min(float(width), x_max))
                y_max = max(0.0, min(float(height), y_max))
                if x_max > x_min and y_max > y_min:
                    boxes.append([x_min, y_min, x_max, y_max])

        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.ones((len(boxes),), dtype=torch.int64)
        area = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (boxes_tensor[:, 3] - boxes_tensor[:, 1])
        target = {
            "boxes": boxes_tensor,
            "labels": labels,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }
        return image_tensor, target


def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def move_targets_to_device(targets: list[dict[str, torch.Tensor]], device: torch.device) -> list[dict[str, torch.Tensor]]:
    return [{key: value.to(device) for key, value in target.items()} for target in targets]


def build_model(args: argparse.Namespace) -> Any:
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT if args.pretrained else None
    model = cast(Any, fasterrcnn_resnet50_fpn(
        weights=weights,
        weights_backbone=None if not args.pretrained else None,
        min_size=args.image_size,
        max_size=args.image_size,
        box_detections_per_img=args.detections_per_img,
        rpn_pre_nms_top_n_train=args.rpn_pre_nms_top_n,
        rpn_pre_nms_top_n_test=args.rpn_pre_nms_top_n,
        rpn_post_nms_top_n_train=args.rpn_post_nms_top_n,
        rpn_post_nms_top_n_test=args.rpn_post_nms_top_n,
    ))
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes=2)
    return model


def metric_tracker(detections_per_img: int):
    try:
        from torchmetrics.detection.mean_ap import MeanAveragePrecision
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Missing torchmetrics. Install on RunPod with: pip install torchmetrics pycocotools"
        ) from exc
    return MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        max_detection_thresholds=[1, 10, detections_per_img],
    )


def train_one_epoch(
    model,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    print_every: int,
) -> dict[str, float]:
    model.train()
    totals = {
        "loss_classifier": 0.0,
        "loss_box_reg": 0.0,
        "loss_objectness": 0.0,
        "loss_rpn_box_reg": 0.0,
        "loss_total": 0.0,
        "images": 0,
    }

    for step, (images, targets) in enumerate(loader, start=1):
        images = [image.to(device) for image in images]
        targets = move_targets_to_device(targets, device)

        loss_dict = cast(dict[str, torch.Tensor], model(images, targets))
        total_loss = sum(loss_dict.values(), torch.zeros((), device=device))

        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()

        batch_size = len(images)
        totals["images"] += batch_size
        totals["loss_total"] += float(total_loss.detach().cpu()) * batch_size
        for key in ("loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg"):
            totals[key] += float(loss_dict[key].detach().cpu()) * batch_size

        if print_every > 0 and step % print_every == 0:
            print(
                f"epoch={epoch} step={step}/{len(loader)} "
                f"loss={float(total_loss.detach().cpu()):.4f}",
                flush=True,
            )

    image_count = max(1, int(totals["images"]))
    return {key: value / image_count for key, value in totals.items() if key != "images"}


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, detections_per_img: int) -> dict[str, float | None]:
    model.eval()
    metric = metric_tracker(detections_per_img)
    for images, targets in loader:
        images = [image.to(device) for image in images]
        outputs = model(images)
        preds = [
            {
                "boxes": output["boxes"].detach().cpu(),
                "scores": output["scores"].detach().cpu(),
                "labels": output["labels"].detach().cpu(),
            }
            for output in outputs
        ]
        cpu_targets = [
            {
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
            }
            for target in targets
        ]
        metric.update(preds, cpu_targets)

    raw_metrics = metric.compute()
    recall_key = f"mar_{detections_per_img}"

    def as_optional_float(key: str) -> float | None:
        value = raw_metrics.get(key)
        if value is None:
            return None
        number = float(value.item())
        if math.isfinite(number) and number >= 0:
            return number
        return None

    return {
        "precision": None,
        "recall": as_optional_float(recall_key) or as_optional_float("mar_100"),
        "mAP50": as_optional_float("map_50"),
        "mAP50_95": as_optional_float("map"),
    }


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def write_args_yaml(run_dir: Path, args: argparse.Namespace, gpu: str | None) -> None:
    payload = vars(args).copy()
    payload["model"] = "fasterrcnn_resnet50_fpn"
    payload["gpu"] = gpu
    payload["classes"] = [{"id": 0, "name": "char"}]
    with (run_dir / "args.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=True)


def gpu_summary() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            check=True,
            text=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def append_csv(path: Path, fieldnames: list[str], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(
    model,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    run_dir: Path,
    epoch: int,
    metrics: EpochMetrics,
    is_best: bool,
) -> None:
    checkpoint_dir = run_dir / "epoch_checkpoints"
    weights_dir = run_dir / "weights"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f"epoch_{epoch:03d}.pt"
    payload = {
        "epoch": epoch,
        "model": "fasterrcnn_resnet50_fpn",
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "args": vars(args),
        "metrics": asdict(metrics),
        "classes": [{"id": 0, "name": "char"}],
    }
    torch.save(payload, checkpoint_path)
    shutil.copy2(checkpoint_path, weights_dir / "last.pt")
    if is_best:
        shutil.copy2(checkpoint_path, weights_dir / "best.pt")


def log_epoch(run_dir: Path, metrics: EpochMetrics, checkpoint_path: Path) -> None:
    log_payload = asdict(metrics)
    log_payload["checkpoint"] = str(checkpoint_path)
    write_json(run_dir / "epoch_logs" / f"epoch_{metrics.epoch:03d}.json", log_payload)

    append_csv(
        run_dir / "results.csv",
        RESULT_FIELDNAMES,
        {
            "epoch": metrics.epoch,
            "time": f"{metrics.elapsed_seconds:.3f}",
            "train/box_loss": metrics.train_box_loss,
            "train/cls_loss": metrics.train_cls_loss,
            "train/dfl_loss": "",
            "metrics/precision(B)": "" if metrics.precision is None else metrics.precision,
            "metrics/recall(B)": "" if metrics.recall is None else metrics.recall,
            "metrics/mAP50(B)": "" if metrics.mAP50 is None else metrics.mAP50,
            "metrics/mAP50-95(B)": "" if metrics.mAP50_95 is None else metrics.mAP50_95,
            "val/box_loss": "",
            "val/cls_loss": "",
            "val/dfl_loss": "",
            "lr/pg0": metrics.lr,
        },
    )
    append_csv(
        run_dir / "train_log.csv",
        TRAIN_LOG_FIELDNAMES,
        {
            "epoch": metrics.epoch,
            "train_box_loss": metrics.train_box_loss,
            "train_cls_loss": metrics.train_cls_loss,
            "train_dfl_loss": "",
            "val_box_loss": "",
            "val_cls_loss": "",
            "val_dfl_loss": "",
            "precision": "" if metrics.precision is None else metrics.precision,
            "recall": "" if metrics.recall is None else metrics.recall,
            "mAP50": "" if metrics.mAP50 is None else metrics.mAP50,
            "mAP50_95": "" if metrics.mAP50_95 is None else metrics.mAP50_95,
            "lr": metrics.lr,
        },
    )


def load_dataset_metadata(dataset_dir: Path) -> dict:
    metadata_path = dataset_dir / "metadata.json"
    if not metadata_path.exists():
        return {}
    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_metrics_summary(
    run_dir: Path,
    args: argparse.Namespace,
    gpu: str | None,
    dataset_metadata: dict,
    all_metrics: list[EpochMetrics],
    best_epoch: int | None,
) -> None:
    best_metrics = next((asdict(item) for item in all_metrics if item.epoch == best_epoch), {})
    final_metrics = asdict(all_metrics[-1]) if all_metrics else {}
    metrics = {
        "model": "fasterrcnn_resnet50_fpn",
        "task": "detect",
        "classes": [{"id": 0, "name": "char"}],
        "epochs": len(all_metrics),
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "final_metrics": final_metrics,
        "best_weight": str(run_dir / "weights" / "best.pt"),
        "last_weight": str(run_dir / "weights" / "last.pt"),
        "epoch_checkpoints": len(list((run_dir / "epoch_checkpoints").glob("epoch_*.pt"))),
        "gpu": gpu,
        "dataset": dataset_metadata,
        "run_config": vars(args),
        "results_csv": str(run_dir / "results.csv"),
    }
    write_json(run_dir / "metrics.json", metrics)


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    gpu = gpu_summary()
    write_args_yaml(run_dir, args, gpu)

    train_dataset = YoloDetectionDataset(dataset_dir, "train")
    val_dataset = YoloDetectionDataset(dataset_dir, "val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    model = build_model(args).to(device)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)

    all_metrics: list[EpochMetrics] = []
    best_epoch: int | None = None
    best_score = -1.0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_losses = train_one_epoch(model, train_loader, optimizer, device, epoch, args.print_every)
        val_metrics = evaluate(model, val_loader, device, args.detections_per_img)
        elapsed = time.time() - start_time
        train_box_loss = train_losses["loss_box_reg"] + train_losses["loss_rpn_box_reg"]
        train_cls_loss = train_losses["loss_classifier"] + train_losses["loss_objectness"]
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_metrics = EpochMetrics(
            epoch=epoch,
            elapsed_seconds=elapsed,
            train_box_loss=train_box_loss,
            train_cls_loss=train_cls_loss,
            train_total_loss=train_losses["loss_total"],
            precision=val_metrics["precision"],
            recall=val_metrics["recall"],
            mAP50=val_metrics["mAP50"],
            mAP50_95=val_metrics["mAP50_95"],
            lr=current_lr,
        )

        score = epoch_metrics.mAP50_95 if epoch_metrics.mAP50_95 is not None else -1.0
        is_best = score > best_score
        if is_best:
            best_score = score
            best_epoch = epoch
        save_checkpoint(model, optimizer, args, run_dir, epoch, epoch_metrics, is_best)
        log_epoch(run_dir, epoch_metrics, run_dir / "epoch_checkpoints" / f"epoch_{epoch:03d}.pt")
        all_metrics.append(epoch_metrics)
        write_metrics_summary(run_dir, args, gpu, load_dataset_metadata(dataset_dir), all_metrics, best_epoch)
        print(
            f"epoch={epoch} "
            f"mAP50={epoch_metrics.mAP50} "
            f"mAP50_95={epoch_metrics.mAP50_95} "
            f"recall={epoch_metrics.recall}",
            flush=True,
        )


if __name__ == "__main__":
    main()
