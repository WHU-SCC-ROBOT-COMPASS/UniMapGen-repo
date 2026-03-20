"""
UniMapGen: A Generative Framework for Large-Scale Map Construction from Multi-modal Data
Paper: https://arxiv.org/abs/2509.22262

This module provides the core data structures and utilities for UniMapGen.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Any, Optional
import numpy as np


@dataclass
class VectorLine:
    """Represents a vectorized line in the map.

    Each line consists of a sequence of 2D points and associated attributes.
    """
    points: List[Tuple[float, float]]  # List of (x, y) coordinates
    category: str  # Line category: 'Curb', 'Lane line', or 'Virtual Line'
    line_type: str = "solid line"  # Line type attribute
    start_type: str = "start"  # 'start', 'end', or 'cut'
    end_type: str = "end"  # 'start', 'end', or 'cut'
    occlusion_level: float = 0.0  # 0.0 to 1.0
    other_attributes: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.points, list):
            self.points = list(self.points)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "points": [[float(x), float(y)] for x, y in self.points],
            "category": self.category,
            "line_type": self.line_type,
            "start_type": self.start_type,
            "end_type": self.end_type,
            "occlusion_level": float(self.occlusion_level),
            **self.other_attributes
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VectorLine":
        return cls(
            points=[tuple(p) for p in data["points"]],
            category=data.get("category", "Lane line"),
            line_type=data.get("line_type", "solid line"),
            start_type=data.get("start_type", "start"),
            end_type=data.get("end_type", "end"),
            occlusion_level=data.get("occlusion_level", 0.0),
            other_attributes={k: v for k, v in data.items()
                            if k not in ["points", "category", "line_type",
                                        "start_type", "end_type", "occlusion_level"]}
        )


@dataclass
class MapState:
    """Represents a map state containing multiple vector lines.

    Used for iterative state update during large-scale map construction.
    """
    vectors: List[VectorLine] = field(default_factory=list)
    state_id: int = 0  # Current state index

    def add_vector(self, vector: VectorLine) -> None:
        self.vectors.append(vector)

    def to_list(self) -> List[Dict[str, Any]]:
        return [v.to_dict() for v in self.vectors]

    @classmethod
    def from_list(cls, data: List[Dict[str, Any]], state_id: int = 0) -> "MapState":
        return cls(
            vectors=[VectorLine.from_dict(v) for v in data],
            state_id=state_id
        )

    def __len__(self) -> int:
        return len(self.vectors)


@dataclass
class MultiModalInput:
    """Multi-modal input for UniMapGen.

    Supports flexible combinations of BEV image, PV frames, text prompt,
    and previous-state map.
    """
    # Bird's-Eye View satellite image
    bev_image: Optional[np.ndarray] = None
    bev_path: Optional[str] = None

    # Perspective-View frames (ground-level)
    pv_frames: List[np.ndarray] = field(default_factory=list)
    pv_positions: List[Tuple[float, float]] = field(default_factory=list)  # [x, y] in BEV coords
    pv_angles: List[float] = field(default_factory=list)  # 0-359 degrees

    # Text prompt for target map generation
    text_prompt: Optional[str] = None

    # Previous-state map for continuity
    prev_map: Optional[MapState] = None

    def has_bev(self) -> bool:
        return self.bev_image is not None or self.bev_path is not None

    def has_pv(self) -> bool:
        return len(self.pv_frames) > 0

    def has_text(self) -> bool:
        return self.text_prompt is not None and len(self.text_prompt) > 0

    def has_prev_map(self) -> bool:
        return self.prev_map is not None and len(self.prev_map) > 0


@dataclass
class GenerationMode:
    """Generation mode configuration."""
    use_bev: bool = True
    use_pv: bool = False
    use_text: bool = False
    use_prev_map: bool = False

    def to_text_prompt(self) -> str:
        """Generate appropriate text prompt based on enabled modalities."""
        prompts = []

        if self.use_bev and not self.use_pv and not self.use_text:
            return "Please construct the entire road map in the satellite image."

        if self.use_pv and not self.use_bev and not self.use_text:
            pv_info = []
            for pos, angle in zip(self.pv_positions, self.pv_angles):
                pv_info.append(f"{{point: [{pos[0]},{pos[1]}], angle: {angle}}}")
            return f"Please construct the road map referring to the perspective frames: [{', '.join(pv_info)}]"

        if self.use_bev and self.use_pv and not self.use_text:
            pv_info = []
            for pos, angle in zip(self.pv_positions, self.pv_angles):
                pv_info.append(f"{{point: [{pos[0]},{pos[1]}], angle: {angle}}}")
            return (f"Please construct the entire road map in the satellite image, "
                   f"referring to the perspective frames: [{', '.join(pv_info)}]")

        if self.use_bev and self.use_text and not self.use_pv:
            return f"Please construct the road map from ({self.pv_positions[0][0]},{self.pv_positions[0][1]}) to ({self.pv_positions[1][0]},{self.pv_positions[1][1]}) in the satellite image."

        if self.use_bev and self.use_pv and self.use_text:
            pv_info = []
            for pos, angle in zip(self.pv_positions, self.pv_angles):
                pv_info.append(f"{{point: [{pos[0]},{pos[1]}], angle: {angle}}}")
            return (f"Please construct the target road map in the satellite image, "
                   f"referring to the perspective frames and trace points: [{', '.join(pv_info)}]")

        return "Please construct the road map."


@dataclass
class EvaluationMetrics:
    """Container for evaluation metrics."""
    # Semantic-level metrics
    mIoU: float = 0.0
    category_IoU: Dict[str, float] = field(default_factory=dict)

    # Instance-level metrics
    AP_mask: float = 0.0
    AP_chamfer_0_9: float = 0.0
    AP_chamfer_1_5: float = 0.0
    AP_chamfer_3_0: float = 0.0
    AP_chamfer_4_5: float = 0.0

    # Lane topology metrics (on nuScenes)
    landmark_precision: float = 0.0
    landmark_recall: float = 0.0
    landmark_f1: float = 0.0
    reachability_precision: float = 0.0
    reachability_recall: float = 0.0
    reachability_f1: float = 0.0

    def summary(self) -> Dict[str, float]:
        return {
            "mIoU": self.mIoU,
            "AP_mask": self.AP_mask,
            "AP_chamfer_0.9": self.AP_chamfer_0_9,
            "AP_chamfer_1.5": self.AP_chamfer_1_5,
            "AP_chamfer_3.0": self.AP_chamfer_3_0,
            "AP_chamfer_4.5": self.AP_chamfer_4_5,
            "landmark_f1": self.landmark_f1,
            "reachability_f1": self.reachability_f1,
        }


CATEGORY_TO_ID = {
    "Curb": 0,
    "Lane line": 1,
    "Virtual Line": 2,
}

ID_TO_CATEGORY = {v: k for k, v in CATEGORY_TO_ID.items()}

LINE_TYPE_TO_ID = {
    "solid line": 0,
    "thick solid line": 1,
    "dashed line": 2,
    "short dashed line": 3,
    "others": 4,
}

ID_TO_LINE_TYPE = {v: k for k, v in LINE_TYPE_TO_ID.items()}
