import math
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np
class FeatureExtractor:
    def __init__(self, hist_bins: int = 16):
        self.hist_bins = hist_bins
    def extract(        self,        frame_bgr: np.ndarray,        contour: Any,        bbox: Tuple[int, int, int, int]    ) -> Dict[str, Any]:
        features: Dict[str, Any] = {}
        x, y, w, h = bbox
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        features["aspect_ratio"] = float(w) / max(float(h), 1.0)
        features["circularity"] = (4.0 * math.pi * area) / (perimeter ** 2 + 1e-6)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        features["convexity"] = area / max(hull_area, 1.0)
        features["solidity"] = area / max(hull_area, 1.0)
        features["area"] = area
        features["perimeter"] = perimeter
        mask = np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(            [hsv], [0], mask,            [self.hist_bins], [0, 180]        )
        hist = hist.flatten()
        hist_sum = hist.sum()
        if hist_sum > 0:
            hist = hist / hist_sum
        features["color_histogram"] = hist
        mean_val = cv2.mean(hsv, mask=mask)
        features["mean_color_hsv"] = (mean_val[0], mean_val[1], mean_val[2])
        return features
    @staticmethod
    def histogram_similarity(hist1: np.ndarray, hist2: np.ndarray) -> float:
        if hist1 is None or hist2 is None:
            return 0.0
        h1 = hist1.astype(np.float32)
        h2 = hist2.astype(np.float32)
        score = cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA)
        return max(0.0, 1.0 - score)
    @staticmethod
    def shape_similarity(feat1: Dict[str, Any], feat2: Dict[str, Any]) -> float:
        keys = ["aspect_ratio", "circularity", "convexity"]
        total_diff = 0.0
        count = 0
        for key in keys:
            if key in feat1 and key in feat2:
                diff = abs(feat1[key] - feat2[key])
                total_diff += min(diff, 1.0)
                count += 1
        if count == 0:
            return 0.0
        avg_diff = total_diff / count
        return max(0.0, 1.0 - avg_diff)
