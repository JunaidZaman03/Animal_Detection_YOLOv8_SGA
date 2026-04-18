"""Evaluation wrapper producing standard detection metrics."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from yolov8_sga.models.registry import register_custom_modules

logger = logging.getLogger(__name__)


class SGAEvaluator:
    """Runs `model.val` with configurable split, TTA, and NMS thresholds."""

    def __init__(self, weights: str | Path):
        register_custom_modules()
        from ultralytics import YOLO

        self.weights = str(weights)
        self.model = YOLO(self.weights, task="detect")

    def evaluate(
        self,
        data: str,
        split: str = "test",
        imgsz: int = 640,
        conf: float = 0.001,
        iou: float = 0.6,
        augment: bool = False,
        device: str = "0",
        project: str = "runs/val",
        name: str = "eval",
        save_json: bool = False,
        plots: bool = True,
    ) -> Dict[str, Any]:
        logger.info(
            "Evaluating %s on split=%s conf=%.4f iou=%.2f tta=%s",
            self.weights, split, conf, iou, augment,
        )
        metrics = self.model.val(
            data=data,
            split=split,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            augment=augment,
            device=device,
            project=project,
            name=name,
            save_json=save_json,
            plots=plots,
        )
        return self._summarize(metrics)

    @staticmethod
    def _summarize(metrics: Any) -> Dict[str, Any]:
        box = getattr(metrics, "box", None)
        return {
            "mp": float(getattr(box, "mp", 0.0)) if box is not None else None,
            "mr": float(getattr(box, "mr", 0.0)) if box is not None else None,
            "map50": float(getattr(box, "map50", 0.0)) if box is not None else None,
            "map": float(getattr(box, "map", 0.0)) if box is not None else None,
            "fitness": float(getattr(metrics, "fitness", 0.0)),
        }