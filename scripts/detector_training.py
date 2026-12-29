"""Apply page polarity to individual training and validation images before augmentation."""

import numpy as np
from PIL import Image
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRDataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import unwrap_model

from scripts.polarity import apply_polarity


class _PolarityImages:
    def get_image_and_label(self, index):
        # This hook also runs for each additional image selected by Mosaic/MixUp.
        # Return a writable copy so transforms never modify the raw image cache.
        label = super().get_image_and_label(index)
        image = label["img"]
        if image.shape[-1] == 1:
            gray = apply_polarity(Image.fromarray(image[:, :, 0]))
            label["img"] = np.array(gray)[:, :, None]
        else:
            rgb = apply_polarity(Image.fromarray(image[:, :, ::-1]))
            label["img"] = np.asarray(rgb)[:, :, ::-1].copy()
        return label


class PolarityYOLODataset(_PolarityImages, YOLODataset):
    pass


class PolarityRTDETRDataset(_PolarityImages, RTDETRDataset):
    pass


class _DetectorData:
    def build_dataset(self, img_path, mode="train", batch=None):
        cfg = self.args
        training = mode == "train"
        options = dict(
            img_path=img_path, imgsz=cfg.imgsz, batch_size=batch, augment=training,
            hyp=cfg, cache=cfg.cache or None, single_cls=cfg.single_cls,
            prefix=f"{mode}: ", classes=cfg.classes, data=self.data,
            fraction=cfg.fraction if training else 1.0,
        )
        if isinstance(self, RTDETRTrainer):
            return PolarityRTDETRDataset(rect=False, **options)
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return PolarityYOLODataset(
            rect=cfg.rect or not training, stride=stride, pad=0.0 if training else 0.5,
            task=cfg.task, **options,
        )


class PolarityTrainer(_DetectorData, DetectionTrainer):
    pass


class PolarityRTDETRTrainer(_DetectorData, RTDETRTrainer):
    pass
