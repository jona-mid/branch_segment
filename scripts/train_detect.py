from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO11 detection model.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--model", type=str, default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--project", type=Path, default=Path("runs/detect"))
    parser.add_argument("--name", type=str, default="tree_branch_detect")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--patience", type=int, default=25)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    data_path = (project_root / args.data).resolve() if not args.data.is_absolute() else args.data
    runs_project = (project_root / args.project).resolve() if not args.project.is_absolute() else args.project

    train_config = {
        "data": str(data_path),
        "model": args.model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "project": str(runs_project),
        "name": args.name,
        "seed": args.seed,
        "resume": args.resume,
        "patience": args.patience,
    }

    artifacts_dir = project_root / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / "last_train_config.json").write_text(
        json.dumps(train_config, indent=2), encoding="utf-8"
    )

    model = YOLO(args.model)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(runs_project),
        name=args.name,
        seed=args.seed,
        resume=args.resume,
        patience=args.patience,
        exist_ok=True,
    )

    print("Training complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
