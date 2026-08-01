import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
try:
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
@dataclass
class Detection:
    center: Tuple[float, float]
    bbox: Tuple[int, int, int, int]                
    area: float
    contour: Any = None
    color_name: str = ""
    confidence: float = 1.0
@dataclass
class TrackedObject:
    obj_id: str
    last_center: Tuple[float, float] = (0.0, 0.0)
    last_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    frames_since_seen: int = 0
    total_frames_tracked: int = 0
    color_name: str = ""
class MultiObjectDetector:
    COLOR_RANGES = [        ("Orange", np.array([5, 120, 120]), np.array([25, 255, 255])),        ("Red_Lo", np.array([0, 120, 120]), np.array([10, 255, 255])),        ("Red_Hi", np.array([170, 120, 120]), np.array([180, 255, 255])),        ("Yellow", np.array([20, 100, 100]), np.array([38, 255, 255])),        ("Green",  np.array([35, 80, 80]),   np.array([85, 255, 255])),        ("Blue",   np.array([90, 80, 80]),   np.array([130, 255, 255])),        ("Cyan",   np.array([80, 80, 80]),   np.array([100, 255, 255])),    ]
    def __init__(        self,        noise_std: float = 3.0,        min_contour_area: float = 80.0,        max_objects: int = 10,        max_frames_lost: int = 30    ):
        self.noise_std = noise_std
        self.min_contour_area = min_contour_area
        self.max_objects = max_objects
        self.max_frames_lost = max_frames_lost
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(            history=60, varThreshold=30, detectShadows=False        )
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._tracked: Dict[str, TrackedObject] = {}
        self._next_id: int = 0
    def detect(self, frame_bgr: np.ndarray) -> Dict[str, Dict[str, Any]]:
        raw_detections = self._extract_detections(frame_bgr)
        assignments = self._match_detections(raw_detections)
        results: Dict[str, Dict[str, Any]] = {}
        for track_id, det_idx in assignments.items():
            det = raw_detections[det_idx]
            center = det.center
            if self.noise_std > 0:
                center = (                    center[0] + float(np.random.normal(0, self.noise_std)),                    center[1] + float(np.random.normal(0, self.noise_std))                )
            self._tracked[track_id].last_center = center
            self._tracked[track_id].last_bbox = det.bbox
            self._tracked[track_id].frames_since_seen = 0
            self._tracked[track_id].total_frames_tracked += 1
            self._tracked[track_id].color_name = det.color_name
            results[track_id] = {                "valid": True,                "center": center,                "bbox": det.bbox,                "area": det.area,                "color": det.color_name,                "confidence": det.confidence            }
        matched_ids = set(assignments.keys())
        for track_id, obj in list(self._tracked.items()):
            if track_id not in matched_ids:
                obj.frames_since_seen += 1
                if obj.frames_since_seen > self.max_frames_lost:
                    del self._tracked[track_id]
                else:
                    results[track_id] = {                        "valid": False,                        "center": None,                        "bbox": None,                        "area": 0.0,                        "color": obj.color_name,                        "confidence": 0.0                    }
        matched_det_indices = set(assignments.values())
        for i, det in enumerate(raw_detections):
            if i not in matched_det_indices and len(self._tracked) < self.max_objects:
                new_id = f"obj_{self._next_id:03d}"
                self._next_id += 1
                center = det.center
                if self.noise_std > 0:
                    center = (                        center[0] + float(np.random.normal(0, self.noise_std)),                        center[1] + float(np.random.normal(0, self.noise_std))                    )
                self._tracked[new_id] = TrackedObject(                    obj_id=new_id,                    last_center=center,                    last_bbox=det.bbox,                    color_name=det.color_name                )
                results[new_id] = {                    "valid": True,                    "center": center,                    "bbox": det.bbox,                    "area": det.area,                    "color": det.color_name,                    "confidence": det.confidence                }
        return results
    def detect_single(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        results = self.detect(frame_bgr)
        if not results:
            return {"valid": False, "center": None, "bbox": None}
        for obj_id, res in results.items():
            if res["valid"]:
                return res
        return next(iter(results.values()))
    def _extract_detections(self, frame_bgr: np.ndarray) -> List[Detection]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        detections: List[Detection] = []
        combined_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        color_masks: List[Tuple[str, np.ndarray]] = []
        for name, lower, upper in self.COLOR_RANGES:
            mask = cv2.inRange(hsv, lower, upper)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel)
            color_masks.append((name, mask))
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        contours, _ = cv2.findContours(            combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE        )
        if not contours or max(cv2.contourArea(c) for c in contours) < self.min_contour_area:
            fg_mask = self.bg_subtractor.apply(frame_bgr)
            fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.morph_kernel)
            contours, _ = cv2.findContours(                fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE            )
        else:
            self.bg_subtractor.apply(frame_bgr, learningRate=0.001)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_contour_area:
                continue
            M = cv2.moments(cnt)
            if M["m00"] <= 0:
                continue
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
            x, y, w, h = cv2.boundingRect(cnt)
            color_name = self._identify_color(hsv, cnt, color_masks)
            perimeter = cv2.arcLength(cnt, True)
            circularity = 4 * math.pi * area / (perimeter * perimeter + 1e-6)
            confidence = min(1.0, circularity * 1.5)                               
            detections.append(Detection(                center=(cx, cy),                bbox=(x, y, w, h),                area=area,                contour=cnt,                color_name=color_name,                confidence=confidence            ))
        detections.sort(key=lambda d: d.area, reverse=True)
        return detections[:self.max_objects]
    def _identify_color(        self,        hsv: np.ndarray,        contour: np.ndarray,        color_masks: List[Tuple[str, np.ndarray]]    ) -> str:
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        best_color = "Unknown"
        best_overlap = 0
        for name, cmask in color_masks:
            overlap = cv2.countNonZero(cv2.bitwise_and(mask, cmask))
            if overlap > best_overlap:
                best_overlap = overlap
                best_color = name
        return best_color
    def _match_detections(        self,        detections: List[Detection]    ) -> Dict[str, int]:
        if not self._tracked or not detections:
            return {}
        track_ids = list(self._tracked.keys())
        n_tracks = len(track_ids)
        n_dets = len(detections)
        cost_matrix = np.full((n_tracks, n_dets), 1e6, dtype=np.float64)
        for i, tid in enumerate(track_ids):
            t = self._tracked[tid]
            for j, det in enumerate(detections):
                dist = math.hypot(                    t.last_center[0] - det.center[0],                    t.last_center[1] - det.center[1]                )
                max_allowed = 200.0 + t.frames_since_seen * 50.0
                if dist < max_allowed:
                    cost_matrix[i, j] = dist
        if SCIPY_AVAILABLE:
            row_indices, col_indices = linear_sum_assignment(cost_matrix)
        else:
            row_indices, col_indices = self._greedy_assignment(cost_matrix)
        assignments: Dict[str, int] = {}
        for r, c in zip(row_indices, col_indices):
            if cost_matrix[r, c] < 1e5:                    
                assignments[track_ids[r]] = c
        return assignments
    @staticmethod
    def _greedy_assignment(        cost_matrix: np.ndarray    ) -> Tuple[List[int], List[int]]:
        rows, cols = [], []
        used_rows = set()
        used_cols = set()
        indices = []
        for i in range(cost_matrix.shape[0]):
            for j in range(cost_matrix.shape[1]):
                indices.append((cost_matrix[i, j], i, j))
        indices.sort()
        for cost, r, c in indices:
            if r not in used_rows and c not in used_cols and cost < 1e5:
                rows.append(r)
                cols.append(c)
                used_rows.add(r)
                used_cols.add(c)
        return rows, cols
    def get_tracked_ids(self) -> List[str]:
        return list(self._tracked.keys())
    def reset(self) -> None:
        self._tracked.clear()
        self._next_id = 0
