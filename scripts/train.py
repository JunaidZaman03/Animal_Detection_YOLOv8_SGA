#!/usr/bin/env python
"""
Train YOLOv8-SGA.

Usage:
    python scripts/train.py --config configs/yolov8_sga_train.yaml
    python scripts/train.py --model configs/yolov8_sga.yaml --data configs/data.yaml --epochs 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yolov8_sga.training import SGATrainer, TrainConfig
from yolov8_sga.utils.logging import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8-SGA.")
    parser.add_argument("--config", help="Optional training config YAML.")
    parser.add_argument("--model", default="configs/yolov8_sga.yaml")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="yolov8_sga")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)

    if args.config and Path(args.config).exists():
        cfg = TrainConfig.from_yaml(args.config)
    else:
        cfg = TrainConfig(
            model_cfg=args.model,
            data_cfg=args.data,
            weights=args.weights,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            project=args.project,
            name=args.name,
        )

    trainer = SGATrainer(cfg)
    out = trainer.train()
    print(json.dumps({"save_dir": out["save_dir"], "best": out["best"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())