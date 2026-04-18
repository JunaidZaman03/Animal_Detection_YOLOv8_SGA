#!/usr/bin/env python
"""
Run inference on an image, folder, or video with a YOLOv8-SGA checkpoint.

Usage:
    python scripts/predict.py --weights runs/train/yolov8_sga/weights/best.pt \
                              --source path/to/image_or_folder
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yolov8_sga.evaluation import SGAPredictor
from yolov8_sga.utils.logging import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLOv8-SGA inference.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--save-txt", action="store_true")
    parser.add_argument("--save-conf", action="store_true")
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="predict")
    parser.add_argument("--device", default="0")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    predictor = SGAPredictor(args.weights, device=args.device)
    results = predictor.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        augment=args.augment,
        save=True,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        project=args.project,
        name=args.name,
    )
    print(f"Predictions saved. Count: {len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())