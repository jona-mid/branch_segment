from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import laspy


# Expected metadata JSON per tree:
# {
#   "pixel_size": 0.01,
#   "x_origin_global": 431500.0,
#   "y_origin_global": 5303500.0,
#   "z_min": 0.0,
#   "slice_thickness": 0.2
# }


def load_detections(pred_json: Path, conf_thresh: float) -> List[Dict]:
    raw = json.loads(pred_json.read_text(encoding="utf-8"))
    return [row for row in raw if float(row.get("confidence", 0.0)) >= conf_thresh]


def parse_slice_index(stem: str) -> int:
    if "_slice_" not in stem:
        raise ValueError(f"Cannot parse slice index from '{stem}'")
    return int(stem.rsplit("_slice_", 1)[1])


def pixel_to_world(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    pixel_size: float,
    x_origin: float,
    y_origin: float,
) -> Tuple[float, float, float, float]:
    world_x1 = x_origin + x1 * pixel_size
    world_x2 = x_origin + x2 * pixel_size
    world_y1 = y_origin + y1 * pixel_size
    world_y2 = y_origin + y2 * pixel_size
    return min(world_x1, world_x2), min(world_y1, world_y2), max(world_x1, world_x2), max(world_y1, world_y2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Backtranslate 2D detection boxes to 3D point labels.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--tree-id", type=str, required=True, help="Example: tree_01033")
    parser.add_argument("--detections", type=Path, required=True, help="JSON list with image, class_id, confidence, x1, y1, x2, y2")
    parser.add_argument("--metadata", type=Path, required=True, help="Metadata JSON with origin/pixel/z info")
    parser.add_argument("--las", type=Path, required=True, help="Source LAS file")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    detections_file = args.detections if args.detections.is_absolute() else (project_root / args.detections).resolve()
    metadata_file = args.metadata if args.metadata.is_absolute() else (project_root / args.metadata).resolve()
    las_file = args.las if args.las.is_absolute() else (project_root / args.las).resolve()

    meta = json.loads(metadata_file.read_text(encoding="utf-8"))
    dets = load_detections(detections_file, args.conf)

    las = laspy.read(str(las_file))
    x = las.x
    y = las.y
    z = las.z

    point_labels = [-1] * len(x)

    for det in dets:
        image_name = Path(det["image"]).stem
        slice_idx = parse_slice_index(image_name)

        z_min = float(meta["z_min"]) + slice_idx * float(meta["slice_thickness"])
        z_max = z_min + float(meta["slice_thickness"])

        wx1, wy1, wx2, wy2 = pixel_to_world(
            float(det["x1"]),
            float(det["y1"]),
            float(det["x2"]),
            float(det["y2"]),
            float(meta["pixel_size"]),
            float(meta["x_origin_global"]),
            float(meta["y_origin_global"]),
        )

        class_id = int(det["class_id"])
        for i in range(len(x)):
            if wx1 <= x[i] <= wx2 and wy1 <= y[i] <= wy2 and z_min <= z[i] <= z_max:
                point_labels[i] = class_id

    outputs_dir = project_root / "outputs" / "backtranslated"
    reports_dir = project_root / "reports"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    out_csv = outputs_dir / f"{args.tree_id}_point_labels.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y", "z", "pred_class_id"])
        for i in range(len(x)):
            writer.writerow([x[i], y[i], z[i], point_labels[i]])

    counts: Dict[str, int] = {}
    for label in point_labels:
        counts[str(label)] = counts.get(str(label), 0) + 1

    summary = {
        "tree_id": args.tree_id,
        "detections_used": len(dets),
        "points_total": len(point_labels),
        "point_counts_by_class": counts,
        "output_csv": str(out_csv),
    }
    (reports_dir / "backtranslation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
