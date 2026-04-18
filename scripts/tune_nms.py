#!/usr/bin/env python
"""
Sweep confidence and IoU thresholds on the validation split to find the
combination that maximizes mAP@0.5. Intended for post-training NMS tuning
before final test-set evaluation.

Usage:
    python scripts/tune_nms.py --weights best.pt --data configs/data.yaml
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yolov8_sga.evaluation import SGAEvaluator
from yolov8_sga.utils.logging import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="NMS threshold tuning.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--confs", nargs="+", type=float,
                        default=[0.001, 0.01, 0.05, 0.1, 0.25])
    parser.add_argument("--ious", nargs="+", type=float,
                        default=[0.45, 0.5, 0.55, 0.6, 0.65, 0.7])
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    evaluator = SGAEvaluator(args.weights)

    results = []
    for i, (c, u) in enumerate(itertools.product(args.confs, args.ious)):
        summary = evaluator.evaluate(
            data=args.data,
            split=args.split,
            imgsz=args.imgsz,
            conf=c,
            iou=u,
            augment=args.augment,
            device=args.device,
            project="runs/tune",
            name=f"tune_{i:03d}",
            plots=False,
        )
        summary.update({"conf": c, "iou": u})
        results.append(summary)

    results.sort(key=lambda r: r.get("map50", 0) or 0, reverse=True)
    print(json.dumps(results[:10], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())