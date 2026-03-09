# Colab Runbook (YOLO11 Detection)

## 1) Runtime setup
```python
from google.colab import drive
drive.mount('/content/drive')
```

```python
%cd /content/drive/MyDrive/YOLO11/branch_segmentation
!pip install -r requirements.txt
```

## 2) Build canonical splits
```python
!python scripts/prepare_splits.py
!python scripts/validate_detection_dataset.py
```

## 3) Smoke train (fast check)
```python
!python scripts/train_detect.py --epochs 3 --batch 8 --model yolo11n.pt --device 0 --name smoke_detect
```

## 4) Full train
```python
!python scripts/train_detect.py --epochs 120 --batch 16 --model yolo11s.pt --device 0 --name full_detect
```

## 5) Evaluate on test split
```python
!python scripts/evaluate_detect.py --weights runs/detect/full_detect/weights/best.pt --device 0
```

## 6) Resume training (if disconnected)
```python
!python scripts/train_detect.py --model runs/detect/full_detect/weights/last.pt --resume --name full_detect --device 0
```

## 7) Backtranslation
Prepare a detections JSON and metadata JSON first, then run:
```python
!python scripts/backtranslate_2d_to_3d.py --tree-id tree_01033 --detections artifacts/detections_tree_01033.json --metadata artifacts/tree_01033_metadata.json --las ../segmented_trees/tree_01033.las
```
