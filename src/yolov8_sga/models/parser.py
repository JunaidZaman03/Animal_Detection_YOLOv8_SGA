"""
Thin wrapper around `ultralytics.nn.tasks.parse_model` that ensures custom
modules are registered before parsing a model YAML.
"""

from __future__ import annotations

from typing import Any, Tuple

from yolov8_sga.models.registry import register_custom_modules


def parse_model(d: dict, ch: int = 3, verbose: bool = True) -> Tuple[Any, list]:
    """Parse a YOLOv8-SGA YAML configuration into an nn.Module."""
    register_custom_modules()
    from ultralytics.nn.tasks import parse_model as _parse

    return _parse(d, ch, verbose=verbose)


def build_model(cfg_path: str, nc: int, ch: int = 3, verbose: bool = True):
    """Build a DetectionModel from a YAML configuration path."""
    import yaml
    from ultralytics.nn.tasks import DetectionModel

    register_custom_modules()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["nc"] = nc
    model = DetectionModel(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
    return model