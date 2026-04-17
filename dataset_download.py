import os
import re
import shutil
import argparse
from pathlib import Path


LABEL_MAP = {
    # Healthy
    "healthy": "Healthy",

    # Bacterial Blight
    "bacterial blight":           "Bacterial_Blight",
    "bacterialblight":            "Bacterial_Blight",
    "bacterial_blight":           "Bacterial_Blight",
    "fire blight":                "Bacterial_Blight",
    "citrus greening":            "Bacterial_Blight",

    # Leaf Rust
    "rust":                       "Leaf_Rust",
    "leaf rust":                  "Leaf_Rust",
    "common rust":                "Leaf_Rust",
    "cedar apple rust":           "Leaf_Rust",
    "black rot":                  "Leaf_Rust", 

    # Late Blight
    "late blight":                "Late_Blight",
    "lateblight":                 "Late_Blight",
    "early blight":               "Late_Blight", 
    "earlyblight":                "Late_Blight",

    # Powdery Mildew
    "powdery mildew":             "Powdery_Mildew",
    "powderymildew":              "Powdery_Mildew",

    # Leaf Spot
    "leaf spot":                  "Leaf_Spot",
    "leafspot":                   "Leaf_Spot",
    "septoria leaf spot":         "Leaf_Spot",
    "septorialeafspot":           "Leaf_Spot",
    "cercospora leaf spot":       "Leaf_Spot",
    "cercosporaleafspot":         "Leaf_Spot",
    "target spot":                "Leaf_Spot",
    "targetspot":                 "Leaf_Spot",
    "spider mites":               "Leaf_Spot",
    "isariopsis leaf spot":       "Leaf_Spot",
    "haunglongbing":              "Leaf_Spot",
}

UNIFIED_CLASSES = [
    "Healthy",
    "Bacterial_Blight",
    "Leaf_Rust",
    "Late_Blight",
    "Powdery_Mildew",
    "Leaf_Spot",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

SORTED_KEYS = sorted(LABEL_MAP.keys(), key=len, reverse=True)


def _normalise(name: str) -> str:
    name = name.lower()
    name = re.sub(r"[_\-]+", " ", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def _map_label(folder_name: str) -> str | None:
    raw = _normalise(folder_name)

    if raw in LABEL_MAP:
        return LABEL_MAP[raw]

    for key in SORTED_KEYS:
        if key in raw:
            return LABEL_MAP[key]

    return None


def _collect_images(src_root: Path, dst_root: Path, dataset_tag: str):

    summary = {c: 0 for c in UNIFIED_CLASSES}
    summary["_unmapped"] = 0

    for dirpath, _, filenames in os.walk(src_root):
        folder = Path(dirpath).name
        label  = _map_label(folder)
        images = [f for f in filenames if Path(f).suffix.lower() in IMAGE_EXTS]
        if not images:
            continue
        if label is None:
            summary["_unmapped"] += len(images)
            continue

        dst_dir = dst_root / label
        dst_dir.mkdir(parents=True, exist_ok=True)

        for img_name in images:
            src = Path(dirpath) / img_name
            # Prefix with dataset tag to avoid filename collisions
            stem, ext = os.path.splitext(img_name)
            dst = dst_dir / f"{dataset_tag}_{stem}{ext}"
            if not dst.exists():
                shutil.copy2(src, dst)
            summary[label] += 1

    return summary


def build_unified_dataset(
    raw_dirs: list[Path],
    data_root: Path = Path("data"),
):

    print("\n LeafScan Dataset Builder \n")

    # Create unified output dirs
    for cls in UNIFIED_CLASSES:
        (data_root / cls).mkdir(parents=True, exist_ok=True)

    total_summary = {c: 0 for c in UNIFIED_CLASSES}
    total_summary["_unmapped"] = 0

    for src in raw_dirs:
        src = Path(src)
        if not src.exists():
            print(f"{src} not found — skipping")
            continue

        tag = src.name
        print(f"\n  Processing {tag} …")
        summary = _collect_images(src, data_root, tag)
        for k, v in summary.items():
            total_summary[k] = total_summary.get(k, 0) + v
        mapped = sum(v for k, v in summary.items() if k != "_unmapped")
        print(f"    Mapped: {mapped:,}   Unmapped/skipped: {summary['_unmapped']:,}")

    # Summary
    print("\n Unified Dataset Summary \n")
    grand = 0
    for cls in UNIFIED_CLASSES:
        n = total_summary[cls]
        grand += n
        print(f"  {cls:<22} {n:>6,} images")
    print(f"  {'TOTAL':<22} {grand:>6,} images")
    print(f"  Unmapped / skipped:    {total_summary['_unmapped']:>6,} images")
    print(f"\n  Output → {data_root.resolve()}\n")

    return data_root


# CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Unify leaf disease images from local folders"
    )
    parser.add_argument(
        "--raw-dirs",
        nargs="+",
        required=True,
        help="One or more root directories containing raw class sub folders (e.g. raw_data/PlantVillage)"
    )
    parser.add_argument(
        "--data-root",
        default="data",
        help="Unified output directory (default: ./data)"
    )
    args = parser.parse_args()

    raw_paths = [Path(p) for p in args.raw_dirs]
    build_unified_dataset(raw_dirs=raw_paths, data_root=Path(args.data_root))