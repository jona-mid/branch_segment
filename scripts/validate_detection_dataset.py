from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

VALID_SPLITS = ("train", "val", "test")
NUM_CLASSES = 4


def parse_label_line(line: str) -> Tuple[int, float, float, float, float]:
    parts = line.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Expected 5 fields, got {len(parts)}")

    class_id = int(parts[0])
    cx, cy, w, h = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
    return class_id, cx, cy, w, h


def validate_split(dataset_root: Path, split: str) -> Dict[str, object]:
    images_dir = dataset_root / "images" / split
    labels_dir = dataset_root / "labels" / split

    image_files = sorted(images_dir.glob("*.png"))
    label_files = sorted(labels_dir.glob("*.txt"))

    errors: List[str] = []
    warnings: List[str] = []

    image_stems = {p.stem for p in image_files}
    label_stems = {p.stem for p in label_files}

    missing_labels = sorted(image_stems - label_stems)
    orphan_labels = sorted(label_stems - image_stems)

    if missing_labels:
        errors.extend([f"{split}: missing label for image '{stem}.png'" for stem in missing_labels])
    if orphan_labels:
        errors.extend([f"{split}: orphan label '{stem}.txt'" for stem in orphan_labels])

    class_counts: Dict[int, int] = {i: 0 for i in range(NUM_CLASSES)}
    invalid_records = 0

    for label_path in label_files:
        lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            warnings.append(f"{split}: empty label file '{label_path.name}'")
            continue

        for idx, line in enumerate(lines, start=1):
            try:
                class_id, cx, cy, w, h = parse_label_line(line)
            except Exception as exc:
                errors.append(f"{split}: parse error in {label_path.name}:{idx} ({exc})")
                invalid_records += 1
                continue

            if class_id < 0 or class_id >= NUM_CLASSES:
                errors.append(f"{split}: class id {class_id} out of range in {label_path.name}:{idx}")
                invalid_records += 1
            else:
                class_counts[class_id] += 1

            values = (cx, cy, w, h)
            if any(v < 0.0 or v > 1.0 for v in values):
                errors.append(f"{split}: non-normalized bbox in {label_path.name}:{idx}")
                invalid_records += 1

            if w <= 0.0 or h <= 0.0:
                errors.append(f"{split}: non-positive bbox size in {label_path.name}:{idx}")
                invalid_records += 1

    if not image_files:
        errors.append(f"{split}: split has zero images")

    return {
        "split": split,
        "images": len(image_files),
        "labels": len(label_files),
        "class_counts": class_counts,
        "invalid_records": invalid_records,
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate YOLO detection dataset integrity.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to branch_segmentation root.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    dataset_root = project_root / "input" / "dataset"
    artifacts_root = project_root / "artifacts"

    split_reports = [validate_split(dataset_root, split) for split in VALID_SPLITS]

    all_errors: List[str] = []
    all_warnings: List[str] = []
    for report in split_reports:
        all_errors.extend(report["errors"])
        all_warnings.extend(report["warnings"])

    output = {
        "dataset_root": str(dataset_root),
        "num_classes": NUM_CLASSES,
        "splits": split_reports,
        "totals": {
            "errors": len(all_errors),
            "warnings": len(all_warnings),
        },
    }

    artifacts_root.mkdir(parents=True, exist_ok=True)
    out_file = artifacts_root / "dataset_validation.json"
    out_file.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(json.dumps(output, indent=2))
    if all_errors:
        print(f"Validation failed with {len(all_errors)} errors")
        return 1

    print("Validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
