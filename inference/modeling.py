"""Model definitions needed to restore the character classifier checkpoint."""

from __future__ import annotations

import argparse

from torch import nn


class SmallCalligraphyCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 32),
            nn.MaxPool2d(2),
            conv_block(32, 64),
            nn.MaxPool2d(2),
            conv_block(64, 128),
            nn.MaxPool2d(2),
            conv_block(128, 256),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def get_arg(args: argparse.Namespace | dict, name: str, default=None):
    if isinstance(args, dict):
        return args.get(name, default)
    return getattr(args, name, default)


def get_str_arg(args: argparse.Namespace | dict, name: str, default: str) -> str:
    value = get_arg(args, name, default)
    if isinstance(value, str):
        return value
    if value is None:
        return default
    return str(value)


def get_int_arg(args: argparse.Namespace | dict, name: str, default: int) -> int:
    value = get_arg(args, name, default)
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return int(value)
    if value is None:
        return default
    raise TypeError(f"Argument {name!r} must be int-compatible, got {value!r}")


def build_resnet18(num_classes: int):
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_model_for_checkpoint(args: argparse.Namespace | dict, num_classes: int) -> nn.Module:
    model_name = get_str_arg(args, "model", "small_cnn")
    if model_name == "small_cnn":
        return SmallCalligraphyCNN(num_classes=num_classes)
    if model_name == "resnet18":
        return build_resnet18(num_classes=num_classes)
    raise ValueError(f"Unsupported model: {model_name}")
