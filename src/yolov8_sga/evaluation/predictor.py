"""Inference wrapper for single images, folders, or video streams."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List, Union

from yolov8_sga.models.registry import register_custom_modules

logger = logging.getLogger(__name__)


class SGAPredictor:
    def __init__(self, weights: str | Path, device: str = "0"):
        register_custom_modules()
        from ultralytics import YOLO

        self.weights = str(weights)
        self.device = device
        self.model = YOLO(self.weights, task="detect")

    def predict(
        self,
        source: Union[str, Path, List[str]],
        imgsz: int = 640,
        conf: float = 0.25,
        iou: float = 0.45,
        augment: bool = False,
        save: bool = True,
        save_txt: bool = False,
        save_conf: bool = False,
        project: str = "runs/predict",
        name: str = "predict",
    ) -> List[Any]:
        logger.info("Running inference on: %s", source)
        results = self.model.predict(
            source=str(source) if not isinstance(source, list) else source,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            augment=augment,
            save=save,
            save_txt=save_txt,
            save_conf=save_conf,
            project=project,
            name=name,
            device=self.device,
        )
        return results