"""Training configuration dataclass."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class TrainConfig:
    # paths
    model_cfg: str = "configs/yolov8_sga.yaml"
    data_cfg: str = "configs/data.yaml"
    weights: Optional[str] = None           # optional pretrained checkpoint
    project: str = "runs/train"
    name: str = "yolov8_sga"

    # optimization
    epochs: int = 100
    batch: int = 16
    imgsz: int = 640
    optimizer: str = "AdamW"
    lr0: float = 0.001
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: float = 3.0
    cos_lr: bool = True
    patience: int = 20
    workers: int = 8
    device: str = "0"                       # "cpu", "0", or "0,1"
    amp: bool = True
    seed: int = 0

    # loss weights
    box: float = 7.5
    cls: float = 0.5
    dfl: float = 1.5

    # augmentation
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    mosaic: float = 1.0
    mixup: float = 0.0
    copy_paste: float = 0.0
    close_mosaic: int = 10

    # validation
    val: bool = True
    plots: bool = True
    save_period: int = -1

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self) -> dict:
        return asdict(self)