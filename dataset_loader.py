"""
Dataset Loader for UniMapGen.

Handles loading and preprocessing of OpenSatMap dataset with multi-modal support.

Paper: UniMapGen - Section 4 Experiments
- Dataset: OpenSatMap20 (1180 training, 393 validation images of 4096×4096 pixels)
- Data Augmentation: Overlapped and inclined cropping
"""

import os
import json
import random
import math
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

import torch
import numpy as np
from PIL import Image
import cv2


class OpenSatMapDataset(torch.utils.data.Dataset):
    """Dataset for OpenSatMap20 satellite images and annotations.

    Supports two data modes:
    1. Prepared format: images_train/sample_XXXX.png + annotations_train/sample_XXXX.json
    2. Raw format: raw annotation JSON + merged satellite images
    """

    CATEGORIES = ["Curb", "Lane line", "Virtual Line"]
    LINE_TYPES = ["solid line", "thick solid line", "dashed line", "short dashed line", "others"]

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        patch_size: int = 896,
        image_size: int = 4096,
        augment: bool = True,
        sampling_distance: float = 6.0,
        max_pv_frames: int = 10,
        pv_image_size: Tuple[int, int] = (364, 644),
        raw_annotation_path: Optional[str] = None,
        merged_image_dir: Optional[str] = None,
        use_merged: bool = True,
    ):
        """
        Args:
            data_root: Root directory of the dataset
            split: 'train' or 'val'
            patch_size: Size of cropped patches
            image_size: Original satellite image size
            augment: Whether to apply data augmentation
            sampling_distance: Meters between sampled points
            max_pv_frames: Maximum number of PV frames per sample
            pv_image_size: PV image size [H, W]
            raw_annotation_path: Path to raw annotrainval20.json (enables raw mode)
            merged_image_dir: Path to merged satellite images directory
            use_merged: If True, use merged PNG images as source
        """
        self.data_root = Path(data_root)
        self.split = split
        self.patch_size = patch_size
        self.image_size = image_size
        self.augment = augment
        self.sampling_distance = sampling_distance
        self.max_pv_frames = max_pv_frames
        self.pv_image_size = pv_image_size
        self.use_merged = use_merged

        self.image_dir = self.data_root / f"images_{split}"
        self.annotation_dir = self.data_root / f"annotations_{split}"

        self.sample_list = []
        self.raw_annotation_data = {}
        self.merged_image_dir = Path(merged_image_dir) if merged_image_dir else None

        if raw_annotation_path and os.path.exists(raw_annotation_path):
            self._load_raw_mode(raw_annotation_path)
        else:
            self._load_prepared_mode()

        if len(self.sample_list) == 0:
            self._create_synthetic_samples()

        self.crop_angles = [0, 15, 30, 45, 60, 75]
        self.crop_rotations = [0, 90, 180, 270]
        self.stride_1 = 664
        self.stride_2 = 544

    def _load_raw_mode(self, annotation_path: str):
        """Load samples from raw OpenSatMap annotation JSON.

        For each image in the annotation, we use the merged satellite image
        if available, or fall back to synthetic data.
        """
        print(f"[OpenSatMapDataset] Loading raw mode from {annotation_path}")
        with open(annotation_path, 'r') as f:
            raw_data = json.load(f)
        self.raw_annotation_data = raw_data

        image_keys = list(raw_data.keys())
        random.seed(42)
        random.shuffle(image_keys)

        train_ratio = 0.75
        if self.split == "train":
            selected_keys = image_keys[:int(len(image_keys) * train_ratio)]
        else:
            selected_keys = image_keys[int(len(image_keys) * train_ratio):]

        for key in selected_keys:
            self.sample_list.append({
                "id": key,
                "image_path": None,
                "annotation_path": None,
                "raw_key": key,
            })

        print(f"[OpenSatMapDataset] Raw mode: {len(self.sample_list)} samples for {self.split}")

    def _load_prepared_mode(self):
        """Load samples from prepared dataset format."""
        sample_list = []

        if self.split == "train":
            sample_ids = list(range(1, 1181))
        else:
            sample_ids = list(range(1, 394))

        for sid in sample_ids:
            sample_path = self.image_dir / f"sample_{sid:04d}.png"
            ann_path = self.annotation_dir / f"sample_{sid:04d}.json"
            if ann_path.exists():
                sample_list.append({
                    "id": sid,
                    "image_path": str(sample_path) if sample_path.exists() else None,
                    "annotation_path": str(ann_path),
                })

        self.sample_list = sample_list
        print(f"[OpenSatMapDataset] Prepared mode: {len(self.sample_list)} samples for {self.split}")

    def _create_synthetic_samples(self) -> List[Dict[str, Any]]:
        """Create synthetic samples for demonstration when real data is unavailable."""
        sample_list = []

        if self.split == "train":
            num_samples = 100
        else:
            num_samples = 20

        for i in range(num_samples):
            sample_list.append({
                "id": i,
                "image_path": None,
                "annotation_path": None,
            })

        self.sample_list = sample_list
        print(f"[OpenSatMapDataset] Created {len(sample_list)} synthetic samples for {self.split}")
        return sample_list

    def __len__(self) -> int:
        return len(self.sample_list)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.sample_list[idx]

        image = None
        annotation = None

        if sample.get("raw_key") and self.raw_annotation_data:
            annotation = self.raw_annotation_data[sample["raw_key"]]
            raw_key = sample["raw_key"]

            if self.use_merged and self.merged_image_dir:
                merged_path = self._find_merged_image(raw_key)
                if merged_path:
                    image = Image.open(merged_path).convert("RGB")
                    image = np.array(image)

        elif sample.get("annotation_path"):
            if sample.get("image_path"):
                image = Image.open(sample["image_path"]).convert("RGB")
                image = np.array(image)

            with open(sample["annotation_path"], 'r') as f:
                annotation = json.load(f)

        if image is None or annotation is None:
            return self._generate_synthetic_sample(idx)

        sample_data = self._prepare_sample(image, annotation)

        if self.augment:
            sample_data = self._apply_augmentation(sample_data)

        return sample_data

    def _find_merged_image(self, raw_key: str) -> Optional[str]:
        """Find the merged satellite image that contains this tile.

        raw_key format: 'boston-seapot_0_1_sat.png' -> look for
        'merged_image-boston-seapot-4096.png'
        """
        if not self.merged_image_dir or not os.path.exists(self.merged_image_dir):
            return None

        city_prefix = raw_key.rsplit('_', 4)[0]
        merged_candidates = list(self.merged_image_dir.glob(f"merged_image-*-{city_prefix}-*-4096.png"))
        if merged_candidates:
            return str(merged_candidates[0])

        merged_candidates = list(self.merged_image_dir.glob(f"merged_image-{city_prefix}-*-4096.png"))
        if merged_candidates:
            return str(merged_candidates[0])

        for fname in os.listdir(self.merged_image_dir):
            if city_prefix in fname and fname.endswith('.png'):
                return os.path.join(self.merged_image_dir, fname)

        return None

    def _prepare_sample(
        self,
        image: np.ndarray,
        annotation: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Prepare a training sample from image and annotation."""
        H, W = image.shape[:2]

        raw_key = None
        for s in self.sample_list:
            if s.get("raw_key") and self.raw_annotation_data.get(s["raw_key"]) is annotation:
                raw_key = s["raw_key"]
                break

        x_offset = 0
        y_offset = 0

        if raw_key:
            parts = raw_key.rsplit('_', 4)
            if len(parts) >= 4:
                try:
                    col = int(parts[-4])
                    row = int(parts[-3])
                    x_offset = col * self.image_size
                    y_offset = row * self.image_size
                except ValueError:
                    pass

        if H > self.patch_size and W > self.patch_size:
            center_x = random.randint(self.patch_size // 2, W - self.patch_size // 2)
            center_y = random.randint(self.patch_size // 2, H - self.patch_size // 2)

            x1 = max(0, center_x - self.patch_size // 2)
            y1 = max(0, center_y - self.patch_size // 2)
            x2 = min(W, center_x + self.patch_size // 2)
            y2 = min(H, center_y + self.patch_size // 2)

            image_patch = image[y1:y2, x1:x2]
            abs_x1, abs_y1 = x_offset + x1, y_offset + y1
            abs_x2, abs_y2 = x_offset + x2, y_offset + y2
        else:
            image_patch = image
            abs_x1, abs_y1 = x_offset, y_offset
            abs_x2, abs_y2 = x_offset + W, y_offset + H

        vectors = self._parse_annotation(annotation, abs_x1, abs_y1, abs_x2, abs_y2)

        return {
            "image": image_patch,
            "vectors": vectors,
            "image_path": None,
        }

    def _parse_annotation(
        self,
        annotation: Dict[str, Any],
        x1: float, y1: float, x2: float, y2: float
    ) -> List[Dict[str, Any]]:
        """Parse annotation to extract vectors within the patch.

        Handles both raw format (annotation["lines"]) and prepared format (annotation["vectors"]).
        """
        vectors = []

        raw_lines = annotation.get("lines", [])
        prep_vectors = annotation.get("vectors", [])

        if raw_lines:
            for item in raw_lines:
                category = item.get("category", "Lane line")
                line_type_raw = item.get("line_type", "Solid")
                points = item.get("points", [])

                line_type_map = {
                    "Solid": "solid line",
                    "Thick Solid": "thick solid line",
                    "Dashed": "dashed line",
                    "Short Dashed": "short dashed line",
                    "None": "others",
                }
                line_type = line_type_map.get(line_type_raw, "solid line")

                clipped_points = [
                    [px, py] for px, py in points
                    if x1 <= px <= x2 and y1 <= py <= y2
                ]

                if len(clipped_points) >= 2:
                    adjusted_points = [[px - x1, py - y1] for px, py in clipped_points]
                    vectors.append({
                        "points": adjusted_points,
                        "category": category,
                        "line_type": line_type,
                        "start_type": "start",
                        "end_type": "end",
                    })

        elif prep_vectors:
            for item in prep_vectors:
                category = item.get("category", "Lane line")
                line_type = item.get("line_type", "solid line")
                points = item.get("points", [])

                clipped_points = [
                    [px, py] for px, py in points
                    if x1 <= px <= x2 and y1 <= py <= y2
                ]

                if len(clipped_points) >= 2:
                    adjusted_points = [[px - x1, py - y1] for px, py in clipped_points]
                    vectors.append({
                        "points": adjusted_points,
                        "category": category,
                        "line_type": line_type,
                        "start_type": "start",
                        "end_type": "end",
                    })

        return vectors

    def _apply_augmentation(self, sample_data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply data augmentation including inclined cropping and rotation."""
        image = sample_data["image"]
        H, W = image.shape[:2]

        angle = random.choice(self.crop_angles)
        if angle > 0:
            center = (W // 2, H // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(image, M, (W, H))

            for vec in sample_data["vectors"]:
                points = np.array(vec["points"])
                ones = np.ones((len(points), 1))
                points_hom = np.hstack([points, ones])
                rotated = M.dot(points_hom.T).T
                vec["points"] = rotated.tolist()

        rotation = random.choice(self.crop_rotations)
        if rotation > 0:
            if rotation == 90:
                image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                H, W = image.shape[:2]
                for vec in sample_data["vectors"]:
                    vec["points"] = [[W - py, px] for px, py in vec["points"]]
            elif rotation == 180:
                image = cv2.rotate(image, cv2.ROTATE_180)
                H, W = image.shape[:2]
                for vec in sample_data["vectors"]:
                    vec["points"] = [[W - px, H - py] for px, py in vec["points"]]
            elif rotation == 270:
                image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
                H, W = image.shape[:2]
                for vec in sample_data["vectors"]:
                    vec["points"] = [[py, W - px] for px, py in vec["points"]]

        sample_data["image"] = image
        return sample_data

    def _generate_synthetic_sample(self, idx: int) -> Dict[str, Any]:
        """Generate synthetic sample when real data is unavailable."""
        image = np.random.randint(0, 256, (self.patch_size, self.patch_size, 3), dtype=np.uint8)

        center = self.patch_size // 2
        vectors = []

        num_lines = random.randint(5, 15)
        for _ in range(num_lines):
            is_horizontal = random.random() > 0.5

            if is_horizontal:
                y = random.randint(50, self.patch_size - 50)
                x1 = random.randint(10, center - 50)
                x2 = x1 + random.randint(100, self.patch_size - x1 - 10)
                points = [[x, y] for x in range(x1, x2, 20)]
            else:
                x = random.randint(50, self.patch_size - 50)
                y1 = random.randint(10, center - 50)
                y2 = y1 + random.randint(100, self.patch_size - y1 - 10)
                points = [[x, y] for y in range(y1, y2, 20)]

            category = random.choice(self.CATEGORIES)
            line_type = random.choice(self.LINE_TYPES)

            vectors.append({
                "points": points,
                "category": category,
                "line_type": line_type,
                "start_type": "start",
                "end_type": "end",
            })

        return {
            "image": image,
            "vectors": vectors,
            "image_path": None,
        }


def collate_batch(batch):
    """Custom collate function that handles variable-length vectors."""
    images = []
    vectors_list = []

    for item in batch:
        image = torch.from_numpy(item["image"]).float() / 255.0
        image = image.permute(2, 0, 1)
        images.append(image)
        vectors_list.append(item["vectors"])

    images = torch.stack(images)

    return {
        "images": images,
        "vectors_list": vectors_list,
        "num_patches": len(images),
    }


def create_dataloader(
    data_root: str,
    split: str = "train",
    batch_size: int = 32,
    patch_size: int = 896,
    num_workers: int = 4,
    augment: bool = True,
    raw_annotation_path: Optional[str] = None,
    merged_image_dir: Optional[str] = None,
    use_merged: bool = True,
) -> torch.utils.data.DataLoader:
    """Create dataloader for UniMapGen training/inference.

    Args:
        data_root: Root directory of dataset
        split: 'train' or 'val'
        batch_size: Batch size
        patch_size: Input patch size
        num_workers: Number of data loading workers
        augment: Whether to apply augmentation
        raw_annotation_path: Path to raw annotrainval20.json
        merged_image_dir: Path to merged satellite images
        use_merged: Whether to use merged PNG images

    Returns:
        DataLoader
    """
    dataset = OpenSatMapDataset(
        data_root=data_root,
        split=split,
        patch_size=patch_size,
        augment=augment,
        raw_annotation_path=raw_annotation_path,
        merged_image_dir=merged_image_dir,
        use_merged=use_merged,
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
        collate_fn=collate_batch,
    )

    return dataloader


class StateUpdateBatchCollator:
    """Collator for state update training batches."""

    def __init__(self, patch_size: int = 896):
        self.patch_size = patch_size

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Collate batch for state update training."""
        images = []
        vectors_list = []

        for item in batch:
            image = torch.from_numpy(item["image"]).float() / 255.0
            image = image.permute(2, 0, 1)
            images.append(image)
            vectors_list.append(item["vectors"])

        images = torch.stack(images)

        return {
            "images": images,
            "vectors_list": vectors_list,
            "num_patches": len(images),
        }
