from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

TREE_SPLITS = {
    "train": ["tree_00001"],
    "val": ["tree_00321"],
    "test": ["tree_01033"],
}


def ensure_empty_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.is_file() or child.is_symlink():
            child.unlink()
        elif child.is_dir():
            shutil.rmtree(child)


def copy_pairs(tree_dir: Path, split_images: Path, split_labels: Path) -> Tuple[int, int, int]:
    obj_train_data = tree_dir / "obj_train_data"
    if not obj_train_data.exists():
        raise FileNotFoundError(f"Missing obj_train_data in {tree_dir}")

    png_files = sorted(obj_train_data.glob("*.png"))
    copied = 0
    missing_labels = 0

    for image_path in png_files:
        label_path = image_path.with_suffix(".txt")
        if not label_path.exists():
            missing_labels += 1
            continue

        stem = image_path.stem
        out_image = split_images / f"{tree_dir.name}__{stem}.png"
        out_label = split_labels / f"{tree_dir.name}__{stem}.txt"

        shutil.copy2(image_path, out_image)
        shutil.copy2(label_path, out_label)
        copied += 1

    return len(png_files), copied, missing_labels


def write_manifest(paths: List[Path], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    lines = [str(p.as_posix()) for p in sorted(paths)]
    output_file.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare tree-level train/val/test splits.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to branch_segmentation root.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    trees_root = project_root / "input" / "trees_raw"
    dataset_root = project_root / "input" / "dataset"
    artifacts_root = project_root / "artifacts"

    ingest_summary: Dict[str, Dict[str, int]] = {}

    for split in ("train", "val", "test"):
        ensure_empty_dir(dataset_root / "images" / split)
        ensure_empty_dir(dataset_root / "labels" / split)

    for split, trees in TREE_SPLITS.items():
        for tree_name in trees:
            tree_dir = trees_root / tree_name
            if not tree_dir.exists():
                raise FileNotFoundError(f"Expected tree folder not found: {tree_dir}")

            img_total, copied, missing = copy_pairs(
                tree_dir,
                dataset_root / "images" / split,
                dataset_root / "labels" / split,
            )
            ingest_summary[tree_name] = {
                "split": split,
                "images_found": img_total,
                "pairs_copied": copied,
                "missing_labels": missing,
            }

    manifests = {}
    for split in ("train", "val", "test"):
        split_paths = sorted((dataset_root / "images" / split).glob("*.png"))
        manifest_path = artifacts_root / f"{split}_images.txt"
        write_manifest(split_paths, manifest_path)
        manifests[split] = len(split_paths)

    summary = {
        "tree_splits": TREE_SPLITS,
        "counts": ingest_summary,
        "manifest_counts": manifests,
    }
    artifacts_root.mkdir(parents=True, exist_ok=True)
    (artifacts_root / "ingest_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
