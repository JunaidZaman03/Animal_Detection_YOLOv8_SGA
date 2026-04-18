#!/usr/bin/env python
"""
Evaluate a trained YOLOv8-SGA checkpoint on a dataset split.

Usage:
    python scripts/evaluate.py --weights runs/train/yolov8_sga/weights/best.pt \
                               --data configs/data.yaml --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yolov8_sga.evaluation import SGAEvaluator
from yolov8_sga.utils.logging import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8-SGA.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.6)
    parser.add_argument("--augment", action="store_true", help="Enable TTA.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", default="runs/val")
    parser.add_argument("--name", default="eval")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    evaluator = SGAEvaluator(args.weights)
    summary = evaluator.evaluate(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        augment=args.augment,
        device=args.device,
        project=args.project,
        name=args.name,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())