from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO11 detection model on test split.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--weights", type=Path, default=Path("runs/detect/tree_branch_detect/weights/best.pt"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--conf", type=float, default=0.03)
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--show-labels", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--show-conf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--line-width", type=int, default=2)
    parser.add_argument("--save-txt", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    data_path = (project_root / args.data).resolve() if not args.data.is_absolute() else args.data
    weights_path = (project_root / args.weights).resolve() if not args.weights.is_absolute() else args.weights

    reports_dir = project_root / "reports"
    pred_dir = reports_dir / "test_predictions"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    metrics = model.val(data=str(data_path), split="test", imgsz=args.imgsz, device=args.device)

    metrics_out = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    }
    (reports_dir / "test_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")

    test_images = sorted((project_root / "input" / "dataset" / "images" / "test").glob("*.png"))
    for image_path in test_images[: args.max_samples]:
        results = model.predict(
            source=str(image_path),
            conf=args.conf,
            device=args.device,
            save=False,
            save_txt=args.save_txt,
            project=str(reports_dir),
            name="test_predictions_txt",
            exist_ok=True,
            verbose=False,
        )
        for result in results:
            out_file = pred_dir / image_path.name
            rendered = result.plot(
                labels=args.show_labels,
                conf=args.show_conf,
                line_width=args.line_width,
            )
            cv2.imwrite(str(out_file), rendered)

    print(json.dumps(metrics_out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
