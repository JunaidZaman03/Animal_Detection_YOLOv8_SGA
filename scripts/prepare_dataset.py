#!/usr/bin/env python
"""
Validate an existing YOLO-format dataset and print a summary.

Usage:
    python scripts/prepare_dataset.py --data configs/data.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make src/ importable when running this script directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yolov8_sga.data import validate_dataset
from yolov8_sga.utils.logging import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a YOLO dataset YAML.")
    parser.add_argument("--data", required=True, help="Path to data YAML.")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    setup_logging(args.log_level)
    summary = validate_dataset(args.data)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())