# Branch Segmentation - Project 1 (YOLO11 Detection)

This workspace implements branch object detection with YOLO11 using 2D slice rasters and YOLO bounding box labels.

## Class map
- 0: grass
- 1: trunk
- 2: branch
- 3: twigs

## Folder layout
- `input/trees_raw`: copied source tree datasets
- `input/dataset`: canonical YOLO train/val/test layout
- `configs/data.yaml`: Ultralytics dataset config
- `scripts`: split, validation, train, evaluate, backtranslation
- `artifacts`: generated manifests and JSON reports
- `reports`: model metrics and visual outputs
- `outputs/backtranslated`: 3D point-level outputs

## Quick start
1. `python scripts/prepare_splits.py`
2. `python scripts/validate_detection_dataset.py`
3. `python scripts/train_detect.py --epochs 3 --name smoke_detect`
4. `python scripts/train_detect.py --epochs 120 --model yolo11s.pt --name full_detect`
5. `python scripts/evaluate_detect.py --weights runs/detect/full_detect/weights/best.pt`

## Notes
- Split policy is tree-level to avoid leakage:
  - train: `tree_00001`
  - val: `tree_00321`
  - test: `tree_01033`
- For Colab use: `scripts/colab_runbook.md`
