# YOLOv8-SGA: Lightweight Animal Detection with SE Attention, GhostNet, and LSCDH

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics 8.2.103](https://img.shields.io/badge/Ultralytics-8.2.103-00ADD8.svg)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

YOLOv8-SGA is a lightweight object detection model designed for real-time animal detection on edge devices. It enhances the YOLOv8n baseline through three architectural contributions: Squeeze-and-Excitation (SE) attention in the backbone, GhostNet-based feature aggregation (`GhostConv`, `C2fGhost`) for parameter efficiency, and a Large Separable Convolution Detection Head (LSCDH) that enlarges the receptive field while reducing head parameters. A small-target P2 detection branch is added to handle distant or small-scale animals.

---

## Architecture

The model is organized into three sections. The backbone extracts multi-scale features using standard convolutions followed by `C2fGhost` blocks, each terminated by an SE attention module that recalibrates channel-wise feature responses. The neck implements a bidirectional feature pyramid network with top-down and bottom-up pathways, fusing features at four spatial resolutions: P2 (160x160), P3 (80x80), P4 (40x40), and P5 (20x20). The head is the Large Separable Convolution Detection Head (LSCDH), which decouples classification and regression using 7x7 depthwise separable convolutions across all four scales.

```
Input 640x640
     |
  Backbone: Conv -> C2f -> [C2fGhost -> SE] x 3 -> SPPF
     |
  Neck: FPN top-down -> PAN bottom-up (P2, P3, P4, P5)
     |
  Head: LSCDH (decoupled cls + reg with large-kernel DW-separable conv)
     |
  Outputs: (B, 4 + nc) per anchor across 4 scales
```

Detailed block diagrams are in `docs/images/`.

---

## Key Results

Results on the custom 6-class animal dataset (cat, cattle, dog, elephant, goat, sheep). Numbers from the accompanying paper. Values in the validation and test rows marked with an asterisk should be confirmed against your final training logs.

| Split              | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | FPS   |
|--------------------|-----------|--------|---------|--------------|-------|
| Validation         | 91.2%     | 86.4%  | 87.1%*  | 58.7%*       | 224.9 |
| Test (no TTA)      | 92.0%     | 87.0%  | 87.3%*  | 59.1%*       | 224.9 |
| Test (with TTA)    | 94.3%     | 89.9%  | 95.6%   | 65.5%        | 69.5  |
| Baseline YOLOv8n   | 91.0%     | 82.3%  | 90.3%   | 61.1%        | 149.3 |

### Ablation (from paper, on the same dataset)

| Configuration                 | Params (M) | mAP@0.5 | Delta vs. baseline |
|-------------------------------|------------|---------|--------------------|
| YOLOv8n (baseline)            | 3.01       | 90.3%   | -                  |
| + SE backbone                 | 3.05       | 92.7%   | +2.4               |
| + SE + C2fGhost               | 2.88       | 94.1%   | +3.8               |
| + SE + C2fGhost + LSCDH (SGA) | 2.82       | 95.6%   | +5.3               |

---

## Installation

Requires Python 3.10+ and CUDA-enabled PyTorch for GPU training.

```bash
git clone https://github.com/JunaidZaman03/yolov8-sga-animal-detection.git
cd yolov8-sga-animal-detection

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

---

## Dataset layout

The project follows the standard YOLO directory convention:

```
<dataset_root>/
├── images/
│   ├── train/
│   ├── valid/
│   └── test/
└── labels/
    ├── train/
    ├── valid/
    └── test/
```

Copy `configs/data.yaml.template` to `configs/data.yaml` and edit the `path` plus class `names` for your dataset. Validate the layout before training:

```bash
python scripts/prepare_dataset.py --data configs/data.yaml
```

---

## Training

```bash
python scripts/train.py \
  --model configs/yolov8_sga.yaml \
  --data configs/data.yaml \
  --epochs 100 \
  --batch 16 \
  --imgsz 640 \
  --device 0
```

Hyperparameters can also be loaded from a YAML file. See `src/yolov8_sga/training/config.py` for the full list of tunable fields.

---

## Evaluation

Evaluate a trained checkpoint on the held-out test split, with or without test-time augmentation:

```bash
# Without TTA (fast)
python scripts/evaluate.py \
  --weights runs/train/yolov8_sga/weights/best.pt \
  --data configs/data.yaml \
  --split test

# With TTA (slower, typically higher mAP)
python scripts/evaluate.py \
  --weights runs/train/yolov8_sga/weights/best.pt \
  --data configs/data.yaml \
  --split test \
  --augment
```

---

## Inference

```bash
python scripts/predict.py \
  --weights runs/train/yolov8_sga/weights/best.pt \
  --source path/to/image_or_folder
```

Results with overlaid bounding boxes are saved to `runs/predict/`.

---

## NMS threshold tuning

```bash
python scripts/tune_nms.py \
  --weights runs/train/yolov8_sga/weights/best.pt \
  --data configs/data.yaml \
  --split val
```

Prints the top 10 (conf, iou) combinations ranked by mAP@0.5.

---

## Testing

```bash
pytest tests/ -v
```

The test suite exercises each custom module, registry idempotence, and a full forward pass through the YAML-built architecture. If the full-model build test fails due to a missing config file or heavy memory use, skip it with `SKIP_MODEL_BUILD=1 pytest tests/`.

---

## Repository structure

```
yolov8-sga-animal-detection/
├── configs/              model and data configuration
├── docs/images/          architecture diagrams
├── scripts/              CLI entry points
├── src/yolov8_sga/       package source
│   ├── models/           custom modules, registry, parser
│   ├── data/             dataset adapter and validator
│   ├── training/         config + trainer
│   ├── evaluation/       evaluator + predictor
│   └── utils/            logging, patches
├── tests/                unit tests
└── pyproject.toml
```

---

## Implementation notes

The custom modules (`GhostConv`, `C2fGhost`, `SEAttention`, `CBAM`, `LSCDH`) are registered with Ultralytics at package import through `yolov8_sga.models.registry.register_custom_modules()`. This registration is idempotent and is invoked automatically whenever the `yolov8_sga` package is imported, so the architecture YAML can reference custom module names directly.

Each custom module guards its `__init__` against list-wrapped input channel counts, because Ultralytics' `parse_model` passes the output channels of the previous layer as a single-element list when they are auto-computed. This is handled by the `_unwrap` helper in `modules.py`.

The LSCDH head follows the anchor-free Distribution Focal Loss (DFL) formulation used by YOLOv8 but replaces the standard 3x3 convolutions in both branches with 7x7 depthwise separable convolutions. This enlarges the effective receptive field, which improves detection of partially occluded or scale-varying animals, while simultaneously reducing the parameter count of the head.

---

## Citation

If you use this code or the accompanying paper, please cite:

```
Junaid Zaman. "YOLOv8-SGA: A Lightweight Animal Detection Framework with
Squeeze-and-Excitation Attention, GhostNet, and Large Separable Convolution
Detection Head." 2026.
```

---

## License

Released under the MIT License. See [LICENSE](LICENSE).
