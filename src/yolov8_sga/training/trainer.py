"""High-level YOLOv8-SGA trainer built on top of Ultralytics' YOLO API."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from yolov8_sga.models.registry import register_custom_modules
from yolov8_sga.training.config import TrainConfig

logger = logging.getLogger(__name__)


class SGATrainer:
    """
    Wraps Ultralytics YOLO to orchestrate training of the YOLOv8-SGA model.

    Custom modules are registered automatically. The trainer accepts either
    a YAML architecture path (to train from scratch) or a checkpoint (.pt)
    to resume or fine-tune.
    """

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        register_custom_modules()

    def _build_model(self):
        from ultralytics import YOLO

        init_source = self.cfg.weights if self.cfg.weights else self.cfg.model_cfg
        logger.info("Initializing YOLO from: %s", init_source)
        model = YOLO(init_source, task="detect")
        return model

    def train(self) -> Dict[str, Any]:
        model = self._build_model()

        train_kwargs = {
            "data": self.cfg.data_cfg,
            "epochs": self.cfg.epochs,
            "batch": self.cfg.batch,
            "imgsz": self.cfg.imgsz,
            "optimizer": self.cfg.optimizer,
            "lr0": self.cfg.lr0,
            "lrf": self.cfg.lrf,
            "momentum": self.cfg.momentum,
            "weight_decay": self.cfg.weight_decay,
            "warmup_epochs": self.cfg.warmup_epochs,
            "cos_lr": self.cfg.cos_lr,
            "patience": self.cfg.patience,
            "workers": self.cfg.workers,
            "device": self.cfg.device,
            "amp": self.cfg.amp,
            "seed": self.cfg.seed,
            "project": self.cfg.project,
            "name": self.cfg.name,
            "box": self.cfg.box,
            "cls": self.cfg.cls,
            "dfl": self.cfg.dfl,
            "hsv_h": self.cfg.hsv_h,
            "hsv_s": self.cfg.hsv_s,
            "hsv_v": self.cfg.hsv_v,
            "degrees": self.cfg.degrees,
            "translate": self.cfg.translate,
            "scale": self.cfg.scale,
            "shear": self.cfg.shear,
            "perspective": self.cfg.perspective,
            "flipud": self.cfg.flipud,
            "fliplr": self.cfg.fliplr,
            "mosaic": self.cfg.mosaic,
            "mixup": self.cfg.mixup,
            "copy_paste": self.cfg.copy_paste,
            "close_mosaic": self.cfg.close_mosaic,
            "val": self.cfg.val,
            "plots": self.cfg.plots,
            "save_period": self.cfg.save_period,
        }
        logger.info("Starting training for %d epochs", self.cfg.epochs)
        results = model.train(**train_kwargs)

        run_dir = Path(self.cfg.project) / self.cfg.name
        return {
            "results": results,
            "save_dir": str(run_dir),
            "best": str(run_dir / "weights" / "best.pt"),
            "last": str(run_dir / "weights" / "last.pt"),
        }