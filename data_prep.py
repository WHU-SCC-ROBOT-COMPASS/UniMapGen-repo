#!/usr/bin/env python3
"""
Data preparation script for UniMapGen + OpenSatMap.

Converts raw OpenSatMap data into the format expected by dataset_loader.py:
    images_train/, annotations_train/, images_val/, annotations_val/

Also creates train/val splits from the annotation JSON files.

Usage:
    python data_prep.py --data_root /path/to/OpenSatMap --output_dir ./data
    python data_prep.py --data_root /path/to/OpenSatMap --output_dir ./data --use_zoom19
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare OpenSatMap data for UniMapGen")
    parser.add_argument("--data_root", type=str,
                       default="/home/lenovo/project/data/OpenSatMap",
                       help="Root of raw OpenSatMap data")
    parser.add_argument("--output_dir", type=str,
                       default="/home/lenovo/project/data/OpenSatMap_prepared",
                       help="Output directory for prepared data")
    parser.add_argument("--use_zoom19", action="store_true",
                       help="Use zoom-19 data instead of zoom-20")
    parser.add_argument("--train_ratio", type=float, default=0.75,
                       help="Ratio of data for training")
    parser.add_argument("--max_images", type=int, default=None,
                       help="Limit number of images (for quick testing)")
    parser.add_argument("--zip_base", type=str,
                       default="/home/lenovo/project/data/OpenSatMap/pic",
                       help="Base directory for extracted ZIP images "
                            "(will look for ./cities1/ subdirectory)")
    return parser.parse_args()


def load_annotations(data_root: str, use_zoom19: bool = False) -> dict:
    """Load annotation JSON."""
    fname = "annotrainval19.json" if use_zoom19 else "annotrainval20.json"
    path = os.path.join(data_root, fname)
    print(f"Loading annotations from {path}...")
    with open(path, 'r') as f:
        data = json.load(f)
    print(f"  Loaded {len(data)} annotated images")
    return data


def load_gps_info(data_root: str) -> dict:
    """Load GPS metadata."""
    path = os.path.join(data_root, "GPS_info_all.json")
    if not os.path.exists(path):
        print(f"  GPS info not found at {path}, skipping...")
        return {}
    print(f"Loading GPS info from {path}...")
    with open(path, 'r') as f:
        data = json.load(f)
    print(f"  Loaded GPS info for {len(data)} images")
    return data


def find_extracted_images(zip_base: str, annotation_keys: list) -> dict:
    """Find extracted satellite images matching annotation keys.

    Returns a dict: annotation_key -> full_image_path
    """
    pic_dir = os.path.join(zip_base, "cities1")
    if not os.path.exists(pic_dir):
        print(f"  pic/cities1/ not found at {pic_dir}")
        print(f"  Available dirs: {os.listdir(zip_base) if os.path.exists(zip_base) else 'none'}")
        return {}

    all_files = {}
    for fname in os.listdir(pic_dir):
        if fname.endswith('.png') or fname.endswith('.jpg'):
            all_files[fname] = os.path.join(pic_dir, fname)

    print(f"  Found {len(all_files)} extracted images in {pic_dir}")

    mapping = {}
    for key in annotation_keys:
        if key in all_files:
            mapping[key] = all_files[key]
    print(f"  Matched {len(mapping)}/{len(annotation_keys)} annotation keys to images")
    return mapping


def split_train_val(data: dict, train_ratio: float = 0.75):
    """Split data into train and val sets.

    Groups by city to avoid data leakage (similar areas should be in same split).
    """
    by_city = defaultdict(list)
    for key in data.keys():
        city = key.rsplit('_', 4)[0]
        by_city[city].append(key)

    train_keys = []
    val_keys = []

    import random
    random.seed(42)
    cities = list(by_city.keys())
    random.shuffle(cities)

    split_point = int(len(cities) * train_ratio)
    train_cities = set(cities[:split_point])
    val_cities = set(cities[split_point:])

    for city, keys in by_city.items():
        if city in train_cities:
            train_keys.extend(keys)
        else:
            val_keys.extend(keys)

    print(f"  Train: {len(train_keys)} images from {len(train_cities)} cities")
    print(f"  Val:   {len(val_keys)} images from {len(val_cities)} cities")
    return train_keys, val_keys


def convert_annotation_to_dataset_format(annotation: dict) -> dict:
    """Convert raw annotation format to dataset format expected by dataset_loader.

    Raw format: {lines: [{category, points, color, line_type, ...}]}
    Dataset format: {vectors: [{category, points, line_type, ...}]}
    """
    vectors = []
    for line in annotation.get("lines", []):
        points = line.get("points", [])
        if len(points) < 2:
            continue

        category = line.get("category", "Lane line")
        line_type_str = line.get("line_type", "Solid")
        line_type_map = {
            "Solid": "solid line",
            "Thick Solid": "thick solid line",
            "Dashed": "dashed line",
            "Short Dashed": "short dashed line",
            "None": "others",
        }
        line_type = line_type_map.get(line_type_str, "solid line")

        vectors.append({
            "points": [[float(px), float(py)] for px, py in points],
            "category": category,
            "line_type": line_type,
            "start_type": "start",
            "end_type": "end",
        })

    return {"vectors": vectors}


def prepare_dataset(
    data_root: str,
    output_dir: str,
    use_zoom19: bool = False,
    train_ratio: float = 0.75,
    max_images: int = None,
    zip_base: str = None,
):
    """Main preparation pipeline."""
    data_root = Path(data_root)
    output_dir = Path(output_dir)

    os.makedirs(output_dir, exist_ok=True)

    annotation_name = "annotrainval19" if use_zoom19 else "annotrainval20"
    image_size = 2048 if use_zoom19 else 4096

    print(f"\n{'='*60}")
    print(f"Preparing OpenSatMap data")
    print(f"{'='*60}")
    print(f"  Annotation: {annotation_name}.json")
    print(f"  Image size: {image_size}x{image_size}")
    print(f"  Train ratio: {train_ratio}")
    print(f"  Output: {output_dir}")

    annotations = load_annotations(str(data_root), use_zoom19)

    if max_images:
        keys = list(annotations.keys())[:max_images]
        annotations = {k: annotations[k] for k in keys}
        print(f"  Limited to first {max_images} images")

    train_keys, val_keys = split_train_val(annotations, train_ratio)

    found_images = {}
    if zip_base:
        zip_base = Path(zip_base)
        found_images = find_extracted_images(str(zip_base), list(annotations.keys()))

    for split, keys in [("train", train_keys), ("val", val_keys)]:
        img_out = output_dir / f"images_{split}"
        ann_out = output_dir / f"annotations_{split}"
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(ann_out, exist_ok=True)

        print(f"\nProcessing {split} ({len(keys)} images)...")

        for i, key in enumerate(keys):
            ann = convert_annotation_to_dataset_format(annotations[key])

            out_name = f"sample_{i+1:04d}"
            ann_path = ann_out / f"{out_name}.json"
            with open(ann_path, 'w') as f:
                json.dump(ann, f, indent=2)

            if key in found_images:
                src_img = found_images[key]
                dst_img = img_out / f"{out_name}.png"
                if not dst_img.exists():
                    try:
                        shutil.copy2(src_img, dst_img)
                    except Exception as e:
                        print(f"  Warning: could not copy {key}: {e}")
            else:
                pass

            if (i + 1) % 50 == 0:
                print(f"  Processed {i+1}/{len(keys)}...")

        img_count = len(list(img_out.glob("*.png")))
        ann_count = len(list(ann_out.glob("*.json")))
        print(f"  {split}: {img_count} images, {ann_count} annotations")

    print(f"\n{'='*60}")
    print(f"Data preparation complete!")
    print(f"Output directory: {output_dir}")
    print(f"  images_train/, annotations_train/ ({len(train_keys)} images)")
    print(f"  images_val/, annotations_val/ ({len(val_keys)} images)")
    print(f"\nTo train:")
    print(f"  python main.py train --data_root {output_dir} --no_pretrained")
    print(f"{'='*60}\n")


def main():
    args = parse_args()
    prepare_dataset(
        data_root=args.data_root,
        output_dir=args.output_dir,
        use_zoom19=args.use_zoom19,
        train_ratio=args.train_ratio,
        max_images=args.max_images,
        zip_base=args.zip_base,
    )


if __name__ == "__main__":
    main()
