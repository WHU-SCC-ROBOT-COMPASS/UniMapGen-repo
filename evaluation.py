"""
Evaluation Module for UniMapGen.

Implements evaluation metrics from the paper:
- mIoU: Semantic-level evaluation
- AP (Mask AP, Chamfer AP): Instance-level evaluation
- Lane Topology: Landmark/Reachability Precision-Recall

Paper: UniMapGen - Section 4 Experiments
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Any
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import precision_recall_curve
import cv2


class EvaluationMetrics:
    """Container for evaluation metrics."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all metrics."""
        self.total_iou = 0.0
        self.num_samples = 0
        self.num_classes = 3

        self.predicted_lines = []
        self.gt_lines = []
        self.all_confidences = []

    def compute_iou(self, pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
        """Compute IoU for a single class."""
        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union = np.logical_or(pred_mask, gt_mask).sum()

        if union == 0:
            return 1.0 if intersection == 0 else 0.0

        return intersection / union

    def compute_semantic_iou(
        self,
        pred_vectors: List[Dict],
        gt_vectors: List[Dict],
        image_size: Tuple[int, int] = (896, 896),
        line_width: int = 6,
    ) -> Dict[str, float]:
        """Compute semantic-level mIoU.

        Args:
            pred_vectors: Predicted vector lines
            gt_vectors: Ground truth vector lines
            image_size: Image dimensions
            line_width: Line width for rasterization

        Returns:
            Dictionary of IoU per class and mIoU
        """
        H, W = image_size

        category_ious = {cat: [] for cat in ["Curb", "Lane line", "Virtual Line"]}

        pred_masks = self._rasterize_vectors(pred_vectors, H, W, line_width)
        gt_masks = self._rasterize_vectors(gt_vectors, H, W, line_width)

        for cat, pred_mask in pred_masks.items():
            if cat in gt_masks:
                iou = self.compute_iou(pred_mask, gt_masks[cat])
                category_ious[cat].append(iou)

        for cat, gt_mask in gt_masks.items():
            if cat not in pred_masks or len(category_ious[cat]) == 0:
                category_ious[cat].append(0.0)

        iou_results = {}
        for cat, ious in category_ious.items():
            if len(ious) > 0:
                iou_results[cat] = np.mean(ious)
            else:
                iou_results[cat] = 0.0

        valid_ious = [v for v in iou_results.values() if v > 0]
        if len(valid_ious) > 0:
            iou_results["mIoU"] = np.mean(valid_ious)
        else:
            iou_results["mIoU"] = 0.0

        return iou_results

    def _rasterize_vectors(
        self,
        vectors: List[Dict],
        H: int,
        W: int,
        line_width: int,
    ) -> Dict[str, np.ndarray]:
        """Rasterize vector lines to masks.

        Args:
            vectors: List of vector dictionaries
            H, W: Image dimensions
            line_width: Line width

        Returns:
            Dictionary of masks per category
        """
        masks = {}

        for vec in vectors:
            category = vec.get("category", "Lane line")
            points = vec.get("points", [])

            if len(points) < 2:
                continue

            if category not in masks:
                masks[category] = np.zeros((H, W), dtype=np.uint8)

            pts = np.array(points, dtype=np.int32)
            cv2.polylines(masks[category], [pts], isClosed=False, color=1, thickness=line_width)

        return masks

    def compute_chamfer_distance(
        self,
        pred_points: np.ndarray,
        gt_points: np.ndarray,
    ) -> float:
        """Compute Chamfer distance between two point sets.

        Args:
            pred_points: Predicted points [N, 2]
            gt_points: Ground truth points [M, 2]

        Returns:
            Chamfer distance
        """
        if len(pred_points) == 0 or len(gt_points) == 0:
            return float('inf')

        dist_pred_to_gt = np.minimum.outer(
            np.linalg.norm(pred_points[:, None] - gt_points[None, :], axis=2),
            np.zeros(len(gt_points))
        ).sum(axis=1).mean()

        dist_gt_to_pred = np.minimum.outer(
            np.zeros(len(pred_points)),
            np.linalg.norm(gt_points[:, None] - pred_points[None, :], axis=2)
        ).sum(axis=1).mean()

        return (dist_pred_to_gt + dist_gt_to_pred) / 2

    def compute_chamfer_ap(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        threshold: float = 1.5,
    ) -> float:
        """Compute Chamfer Average Precision.

        Args:
            predictions: List of predicted vectors with confidences
            ground_truths: List of ground truth vectors
            threshold: Distance threshold in meters

        Returns:
            Average Precision
        """
        if len(predictions) == 0:
            return 0.0

        tp_count = 0
        matched_gt = set()

        for pred in sorted(predictions, key=lambda x: x.get("confidence", 1.0), reverse=True):
            pred_points = np.array(pred.get("points", []))

            if len(pred_points) == 0:
                continue

            best_match_idx = -1
            best_distance = float('inf')

            for gt_idx, gt in enumerate(ground_truths):
                if gt_idx in matched_gt:
                    continue

                gt_points = np.array(gt.get("points", []))
                if len(gt_points) == 0:
                    continue

                dist = self.compute_chamfer_distance(pred_points, gt_points)

                if dist < best_distance:
                    best_distance = dist
                    best_match_idx = gt_idx

            if best_distance <= threshold:
                tp_count += 1
                matched_gt.add(best_match_idx)

        precision = tp_count / len(predictions) if len(predictions) > 0 else 0.0
        recall = tp_count / len(ground_truths) if len(ground_truths) > 0 else 0.0

        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0

        return precision

    def compute_lane_topology_metrics(
        self,
        pred_graph: Dict,
        gt_graph: Dict,
    ) -> Dict[str, float]:
        """Compute lane topology metrics (Landmark & Reachability PR).

        Args:
            pred_graph: Predicted topology graph
            gt_graph: Ground truth topology graph

        Returns:
            Dictionary of topology metrics
        """
        metrics = {}

        pred_landmarks = set(pred_graph.get("landmarks", []))
        gt_landmarks = set(gt_graph.get("landmarks", []))

        tp_landmark = len(pred_landmarks & gt_landmarks)
        fp_landmark = len(pred_landmarks - gt_landmarks)
        fn_landmark = len(gt_landmarks - pred_landmarks)

        metrics["landmark_precision"] = tp_landmark / (tp_landmark + fp_landmark) if (tp_landmark + fp_landmark) > 0 else 0.0
        metrics["landmark_recall"] = tp_landmark / (tp_landmark + fn_landmark) if (tp_landmark + fn_landmark) > 0 else 0.0

        if metrics["landmark_precision"] + metrics["landmark_recall"] > 0:
            metrics["landmark_f1"] = 2 * metrics["landmark_precision"] * metrics["landmark_recall"] / (metrics["landmark_precision"] + metrics["landmark_recall"])
        else:
            metrics["landmark_f1"] = 0.0

        pred_edges = set(pred_graph.get("reachability_edges", []))
        gt_edges = set(gt_graph.get("reachability_edges", []))

        tp_edge = len(pred_edges & gt_edges)
        fp_edge = len(pred_edges - gt_edges)
        fn_edge = len(gt_edges - pred_edges)

        metrics["reachability_precision"] = tp_edge / (tp_edge + fp_edge) if (tp_edge + fp_edge) > 0 else 0.0
        metrics["reachability_recall"] = tp_edge / (tp_edge + fn_edge) if (tp_edge + fn_edge) > 0 else 0.0

        if metrics["reachability_precision"] + metrics["reachability_recall"] > 0:
            metrics["reachability_f1"] = 2 * metrics["reachability_precision"] * metrics["reachability_recall"] / (metrics["reachability_precision"] + metrics["reachability_recall"])
        else:
            metrics["reachability_f1"] = 0.0

        return metrics

    def evaluate_batch(
        self,
        pred_maps: List[Dict],
        gt_maps: List[Dict],
        image_size: Tuple[int, int] = (896, 896),
        line_width: int = 6,
    ) -> Dict[str, float]:
        """Evaluate a batch of predictions.

        Args:
            pred_maps: List of predicted maps
            gt_maps: List of ground truth maps
            image_size: Image dimensions
            line_width: Line width for rasterization

        Returns:
            Dictionary of evaluation metrics
        """
        all_results = []

        for pred, gt in zip(pred_maps, gt_maps):
            pred_vectors = pred.get("vectors", [])
            gt_vectors = gt.get("vectors", [])

            iou_results = self.compute_semantic_iou(
                pred_vectors, gt_vectors, image_size, line_width
            )
            all_results.append(iou_results)

        avg_results = {}
        for key in all_results[0].keys():
            avg_results[key] = np.mean([r[key] for r in all_results])

        return avg_results


class Evaluator:
    """Main evaluator for UniMapGen."""

    def __init__(self, config: Optional[Dict] = None):
        """
        Args:
            config: Evaluation configuration
        """
        self.config = config or {}
        self.metrics = EvaluationMetrics()
        self.reset()

    def reset(self):
        """Reset evaluator state."""
        self.results = []
        self.total_samples = 0

    def evaluate(
        self,
        predictions: List[Dict],
        ground_truths: List[Dict],
        compute_topology: bool = False,
    ) -> Dict[str, float]:
        """Evaluate predictions against ground truths.

        Args:
            predictions: List of predicted maps
            ground_truths: List of ground truth maps
            compute_topology: Whether to compute topology metrics

        Returns:
            Dictionary of all metrics
        """
        batch_results = self.metrics.evaluate_batch(predictions, ground_truths)

        self.total_samples += len(predictions)
        self.results.append(batch_results)

        if compute_topology:
            topo_metrics = self.metrics.compute_lane_topology_metrics(
                predictions[0] if len(predictions) > 0 else {},
                ground_truths[0] if len(ground_truths) > 0 else {},
            )
            batch_results.update(topo_metrics)

        return batch_results

    def compute_final_metrics(self) -> Dict[str, float]:
        """Compute final averaged metrics across all evaluations."""
        if len(self.results) == 0:
            return {}

        final_metrics = {}

        keys = self.results[0].keys()
        for key in keys:
            values = [r[key] for r in self.results if key in r]
            if len(values) > 0:
                final_metrics[f"avg_{key}"] = np.mean(values)
                final_metrics[f"std_{key}"] = np.std(values)

        return final_metrics

    def print_results(self):
        """Print evaluation results in a formatted table."""
        metrics = self.compute_final_metrics()

        print("\n" + "=" * 60)
        print("UniMapGen Evaluation Results")
        print("=" * 60)

        print(f"\nTotal samples evaluated: {self.total_samples}")

        print("\n--- Semantic Level Metrics ---")
        if "avg_mIoU" in metrics:
            print(f"  mIoU: {metrics['avg_mIoU']:.4f} ± {metrics['std_mIoU']:.4f}")

        print("\n--- Instance Level Metrics (Chamfer AP) ---")
        for thresh in ["0.9", "1.5", "3.0", "4.5"]:
            key = f"avg_AP_chamfer_{thresh}"
            if key in metrics:
                print(f"  AP@{thresh}m: {metrics[key]:.4f}")

        if "avg_AP_mask" in metrics:
            print(f"  AP_mask: {metrics['avg_AP_mask']:.4f}")

        print("\n--- Lane Topology Metrics (nuScenes) ---")
        if "avg_landmark_f1" in metrics:
            print(f"  Landmark F1: {metrics['avg_landmark_f1']:.4f}")
            print(f"  Landmark P/R: {metrics['avg_landmark_precision']:.4f} / {metrics['avg_landmark_recall']:.4f}")
        if "avg_reachability_f1" in metrics:
            print(f"  Reachability F1: {metrics['avg_reachability_f1']:.4f}")
            print(f"  Reachability P/R: {metrics['avg_reachability_precision']:.4f} / {metrics['avg_reachability_recall']:.4f}")

        print("\n" + "=" * 60)


def create_evaluator(config: Optional[Dict] = None) -> Evaluator:
    """Factory function to create evaluator.

    Args:
        config: Evaluation configuration

    Returns:
        Evaluator instance
    """
    return Evaluator(config=config)
