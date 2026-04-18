"""Training pipeline for YOLOv8-SGA."""

from yolov8_sga.training.config import TrainConfig
from yolov8_sga.training.trainer import SGATrainer

__all__ = ["TrainConfig", "SGATrainer"]