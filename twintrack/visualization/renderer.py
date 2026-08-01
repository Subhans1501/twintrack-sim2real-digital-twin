import math
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from twintrack.fusion.adaptive_fusion import TrackingMode
class DigitalTwinRenderer:
    COLOR_VISION = (0, 0, 255)             
    COLOR_FUSED = (255, 255, 0)             
    COLOR_PHYSICS = (255, 0, 255)              
    COLOR_REAL2SIM = (0, 255, 0)             
    COLOR_SIM2REAL = (255, 191, 0)           
    COLOR_RECOVERY = (0, 200, 255)            
    COLOR_GT = (255, 255, 255)               
    COLOR_HEADER_LEFT = (50, 50, 180)
    COLOR_HEADER_RIGHT = (0, 100, 200)
    def __init__(self, width: int = 1280, height: int = 720):
        self.width = width
        self.height = height
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.current_fps = 60.0
    def _update_fps(self) -> None:
        now = time.time()
        dt = now - self.last_fps_time
        self.fps_counter += 1
        if dt > 0.5:
            self.current_fps = self.fps_counter / dt
            self.fps_counter = 0
            self.last_fps_time = now
    def draw_panel(        self,        frame: np.ndarray,        is_digital_twin: bool,        vision_result: Dict[str, Any],        fusion_result: Dict[str, Any],        gt_pos: Tuple[float, float],        frame_idx: int    ) -> np.ndarray:
        canvas = frame.copy()
        gt_x, gt_y = gt_pos
        self._update_fps()
        if not is_digital_twin:
            canvas = self._draw_vision_panel(canvas, vision_result, gt_pos, frame_idx)
        else:
            canvas = self._draw_twin_panel(canvas, vision_result, fusion_result, gt_pos, frame_idx)
        return canvas
    def _draw_vision_panel(        self,        canvas: np.ndarray,        vision_result: Dict[str, Any],        gt_pos: Tuple[float, float],        frame_idx: int,        fusion_result: Optional[Dict[str, Any]] = None    ) -> np.ndarray:
        gt_x, gt_y = gt_pos
        self._draw_dashed_circle(canvas, (int(gt_x), int(gt_y)), 30, self.COLOR_GT, 1)
        history = []
        if fusion_result and "history_vision" in fusion_result:
            history = fusion_result["history_vision"]
        for i in range(1, len(history)):
            if history[i - 1] is not None and history[i] is not None:
                alpha = i / len(history)
                color = (0, 0, int(150 + 105 * alpha))
                cv2.line(canvas, history[i - 1], history[i], color, 2)
        if vision_result.get("valid", False):
            bbox = vision_result.get("bbox")
            center = vision_result.get("center", (0, 0))
            if bbox:
                x, y, w, h = bbox
                cv2.rectangle(canvas, (x, y), (x + w, y + h), self.COLOR_VISION, 2)
            cv2.circle(canvas, (int(center[0]), int(center[1])), 4, self.COLOR_VISION, -1)
            cv2.putText(                canvas, "VISION TRACKING",                (int(center[0]) - 50, int(center[1]) - 35),                cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.COLOR_VISION, 1, cv2.LINE_AA            )
            err = math.hypot(center[0] - gt_x, center[1] - gt_y)
            cv2.line(                canvas,                (int(center[0]), int(center[1])),                (int(gt_x), int(gt_y)),                (0, 0, 200), 1, cv2.LINE_AA            )
        else:
            bx1, by1 = 40, 100
            bx2, by2 = self.width - 40, 180
            if frame_idx % 10 < 6:
                overlay = canvas.copy()
                cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (0, 0, 160), -1)
                cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (0, 0, 255), 3)
                cv2.putText(                    canvas,                    "!!! TRACKING LOST - OCCLUSION DETECTED !!!",                    (bx1 + 40, by1 + 50),                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA                )
        self._draw_header(            canvas,            "VISION-ONLY TRACKING",            "OpenCV HSV Segmentation (FAILS on Occlusion)",            self.COLOR_HEADER_LEFT        )
        center = vision_result.get("center", None)
        if center and vision_result.get("valid", False):
            err = math.hypot(center[0] - gt_x, center[1] - gt_y)
        else:
            err = float("inf")
        self._draw_telemetry(canvas, gt_pos, center, err, frame_idx, "VISION", vision_result.get("valid", False))
        return canvas
    def _draw_twin_panel(        self,        canvas: np.ndarray,        vision_result: Dict[str, Any],        fusion_result: Dict[str, Any],        gt_pos: Tuple[float, float],        frame_idx: int    ) -> np.ndarray:
        gt_x, gt_y = gt_pos
        mode = fusion_result.get("mode", TrackingMode.INITIALIZING)
        self._draw_dashed_circle(canvas, (int(gt_x), int(gt_y)), 30, self.COLOR_GT, 1)
        history_fused = fusion_result.get("history_fused", [])
        history_physics = fusion_result.get("history_physics", [])
        history_mode = fusion_result.get("history_mode", [])
        for i in range(1, len(history_physics)):
            alpha = i / max(len(history_physics), 1)
            color = (int(120 * alpha), 0, int(120 * alpha))
            cv2.line(canvas, history_physics[i - 1], history_physics[i], color, 1)
        for i in range(1, len(history_fused)):
            if i < len(history_mode):
                m = history_mode[i]
                if m == TrackingMode.SIM2REAL_PREDICT:
                    color = self.COLOR_SIM2REAL
                elif m == TrackingMode.RECOVERY:
                    color = self.COLOR_RECOVERY
                else:
                    color = self.COLOR_FUSED
            else:
                color = self.COLOR_FUSED
            alpha = i / max(len(history_fused), 1)
            color = tuple(int(c * (0.3 + 0.7 * alpha)) for c in color)
            cv2.line(canvas, history_fused[i - 1], history_fused[i], color, 2)
        center = fusion_result.get("center", (0, 0))
        bbox = fusion_result.get("bbox", (0, 0, 54, 54))
        sim_center = fusion_result.get("sim_center", center)
        if mode == TrackingMode.SIM2REAL_PREDICT:
            box_color = self.COLOR_SIM2REAL
            status_txt = "SIM2REAL: PHYSICS PREDICTION"
        elif mode == TrackingMode.RECOVERY:
            box_color = self.COLOR_RECOVERY
            status_txt = "RECOVERY: RE-INTEGRATING VISION"
        else:
            box_color = self.COLOR_REAL2SIM
            status_txt = "REAL2SIM: VISION-PHYSICS SYNC"
        fx, fy, fw, fh = bbox
        cv2.rectangle(canvas, (fx, fy), (fx + fw, fy + fh), box_color, 2)
        corner_len = 10
        for cx, cy in [(fx, fy), (fx + fw, fy), (fx, fy + fh), (fx + fw, fy + fh)]:
            dx = corner_len if cx == fx else -corner_len
            dy = corner_len if cy == fy else -corner_len
            cv2.line(canvas, (cx, cy), (cx + dx, cy), box_color, 3)
            cv2.line(canvas, (cx, cy), (cx, cy + dy), box_color, 3)
        cv2.circle(canvas, (int(center[0]), int(center[1])), 5, box_color, -1)
        cv2.circle(canvas, (int(center[0]), int(center[1])), 8, box_color, 1)
        cv2.putText(            canvas, status_txt,            (fx - 30, fy - 12),            cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_color, 2, cv2.LINE_AA        )
        cv2.circle(canvas, (int(sim_center[0]), int(sim_center[1])), 6, self.COLOR_PHYSICS, 1)
        cv2.circle(canvas, (int(sim_center[0]), int(sim_center[1])), 2, self.COLOR_PHYSICS, -1)
        err = math.hypot(center[0] - gt_x, center[1] - gt_y)
        err_color = (0, 255, 0) if err < 25 else ((0, 165, 255) if err < 60 else (0, 0, 255))
        cv2.line(            canvas,            (int(center[0]), int(center[1])),            (int(gt_x), int(gt_y)),            err_color, 1, cv2.LINE_AA        )
        confidence = fusion_result.get("confidence", 0.0)
        bar_x, bar_y = self.width - 160, 80
        bar_w, bar_h = 130, 12
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 60), -1)
        fill_w = int(bar_w * confidence)
        bar_color = (0, 255, 0) if confidence > 0.7 else ((0, 200, 255) if confidence > 0.3 else (0, 0, 255))
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)
        cv2.putText(            canvas, f"Confidence: {confidence:.0%}",            (bar_x, bar_y - 5),            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 220), 1, cv2.LINE_AA        )
        self._draw_header(            canvas,            "DIGITAL TWIN: REAL2SIM & SIM2REAL",            "EKF + PyBullet Physics Prediction (SURVIVES Occlusion)",            self.COLOR_HEADER_RIGHT        )
        self._draw_telemetry(canvas, gt_pos, center, err, frame_idx, mode.value if hasattr(mode, 'value') else str(mode), True)
        return canvas
    def create_side_by_side(        self,        frame: np.ndarray,        vision_result: Dict[str, Any],        fusion_result: Dict[str, Any],        gt_pos: Tuple[float, float],        frame_idx: int    ) -> np.ndarray:
        left = self._draw_vision_panel(frame.copy(), vision_result, gt_pos, frame_idx, fusion_result)
        right = self._draw_twin_panel(frame.copy(), vision_result, fusion_result, gt_pos, frame_idx)
        composite = np.hstack((left, right))
        display = cv2.resize(composite, (1920, 540), interpolation=cv2.INTER_AREA)
        return display
    def _draw_header(        self,        canvas: np.ndarray,        title: str,        subtitle: str,        accent_color: Tuple[int, int, int]    ) -> None:
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (self.width, 65), (20, 20, 30), -1)
        cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
        cv2.line(canvas, (0, 65), (self.width, 65), accent_color, 2)
        cv2.putText(            canvas, title,            (20, 28),            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA        )
        cv2.putText(            canvas, subtitle,            (20, 52),            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 200), 1, cv2.LINE_AA        )
    def _draw_telemetry(        self,        canvas: np.ndarray,        gt_pos: Tuple[float, float],        track_pos: Optional[Tuple[float, float]],        error: float,        frame_idx: int,        mode_str: str,        is_tracking: bool    ) -> None:
        x1, y1 = 15, self.height - 135
        x2, y2 = 400, self.height - 15
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 15, 22), -1)
        cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (70, 70, 90), 1)
        line_y = y1 + 20
        line_h = 18
        gt_x, gt_y = gt_pos
        cv2.putText(            canvas, f"Frame: {frame_idx:04d}  |  FPS: {self.current_fps:.1f}  |  Mode: {mode_str}",            (x1 + 10, line_y),            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1        )
        line_y += line_h
        cv2.putText(            canvas, f"Ground Truth   : ({gt_x:.1f}, {gt_y:.1f})",            (x1 + 10, line_y),            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1        )
        line_y += line_h
        if track_pos:
            cv2.putText(                canvas, f"Tracked Pos    : ({track_pos[0]:.1f}, {track_pos[1]:.1f})",                (x1 + 10, line_y),                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1            )
        else:
            cv2.putText(                canvas, "Tracked Pos    : LOST",                (x1 + 10, line_y),                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 255), 1            )
        line_y += line_h + 5
        if is_tracking and error < 1e6:
            err_color = (0, 255, 0) if error < 25 else ((0, 165, 255) if error < 60 else (0, 0, 255))
            cv2.putText(                canvas, f"Tracking Error : {error:.1f} px",                (x1 + 10, line_y),                cv2.FONT_HERSHEY_SIMPLEX, 0.42, err_color, 2            )
        else:
            cv2.putText(                canvas, "Tracking Error : INF (LOST)",                (x1 + 10, line_y),                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 255), 2            )
        line_y += line_h + 8
        bar_w = x2 - x1 - 30
        bar_x = x1 + 15
        cv2.rectangle(canvas, (bar_x, line_y), (bar_x + bar_w, line_y + 8), (40, 40, 50), -1)
        if is_tracking and error < 200:
            fill = min(bar_w, int(bar_w * (1.0 - error / 200.0)))
            fill_color = (0, 255, 0) if error < 25 else ((0, 165, 255) if error < 60 else (0, 0, 255))
            cv2.rectangle(canvas, (bar_x, line_y), (bar_x + fill, line_y + 8), fill_color, -1)
    @staticmethod
    def _draw_dashed_circle(        img: np.ndarray,        center: Tuple[int, int],        radius: int,        color: Tuple[int, int, int],        thickness: int,        dash_length: int = 10    ) -> None:
        circumference = int(2 * math.pi * radius)
        n_dashes = circumference // (dash_length * 2)
        for i in range(n_dashes):
            angle_start = int(i * 360 / n_dashes)
            angle_end = int(angle_start + 360 / (n_dashes * 2))
            cv2.ellipse(img, center, (radius, radius), 0, angle_start, angle_end, color, thickness)
