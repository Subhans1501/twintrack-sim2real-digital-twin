import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
@dataclass
class FrameMetric:
    frame_idx: int
    gt_pos: Tuple[float, float]
    vision_pos: Optional[Tuple[float, float]]
    fused_pos: Tuple[float, float]
    physics_pos: Tuple[float, float]
    is_occluded: bool
    mode: str
    confidence: float
    vision_error: float
    fused_error: float
    physics_error: float
class TrackingMetrics:
    def __init__(self):
        self.frames: List[FrameMetric] = []
        self.recovery_events: List[int] = []                                      
        self._in_occlusion = False
        self._occlusion_start_frame = 0
        self._post_occlusion_errors: List[float] = []
        self._recovery_threshold = 30.0      
    def record_frame(        self,        frame_idx: int,        gt_pos: Tuple[float, float],        vision_pos: Optional[Tuple[float, float]],        fused_pos: Tuple[float, float],        physics_pos: Tuple[float, float],        is_occluded: bool,        mode: str,        confidence: float    ) -> FrameMetric:
        gt_x, gt_y = gt_pos
        if vision_pos is not None:
            vision_error = math.hypot(vision_pos[0] - gt_x, vision_pos[1] - gt_y)
        else:
            vision_error = float("inf")
        fused_error = math.hypot(fused_pos[0] - gt_x, fused_pos[1] - gt_y)
        physics_error = math.hypot(physics_pos[0] - gt_x, physics_pos[1] - gt_y)
        metric = FrameMetric(            frame_idx=frame_idx,            gt_pos=gt_pos,            vision_pos=vision_pos,            fused_pos=fused_pos,            physics_pos=physics_pos,            is_occluded=is_occluded,            mode=mode,            confidence=confidence,            vision_error=vision_error,            fused_error=fused_error,            physics_error=physics_error        )
        self.frames.append(metric)
        self._track_recovery(metric)
        return metric
    def _track_recovery(self, metric: FrameMetric) -> None:
        if metric.is_occluded and not self._in_occlusion:
            self._in_occlusion = True
            self._occlusion_start_frame = metric.frame_idx
        elif not metric.is_occluded and self._in_occlusion:
            self._in_occlusion = False
            self._post_occlusion_errors = []
        if not metric.is_occluded and self._occlusion_start_frame > 0:
            self._post_occlusion_errors.append(metric.fused_error)
            if metric.fused_error < self._recovery_threshold:
                recovery_frames = len(self._post_occlusion_errors)
                self.recovery_events.append(recovery_frames)
                self._occlusion_start_frame = 0
                self._post_occlusion_errors = []
    def compute_summary(self) -> Dict[str, float]:
        if not self.frames:
            return {}
        normal_frames = [f for f in self.frames if not f.is_occluded]
        occluded_frames = [f for f in self.frames if f.is_occluded]
        vision_errors = [f.vision_error for f in self.frames if f.vision_error < float("inf")]
        fused_errors = [f.fused_error for f in self.frames]
        physics_errors = [f.physics_error for f in self.frames]
        normal_fused = [f.fused_error for f in normal_frames]
        occluded_fused = [f.fused_error for f in occluded_frames]
        summary = {            "total_frames": len(self.frames),            "normal_frames": len(normal_frames),            "occluded_frames": len(occluded_frames),            "occlusion_ratio": len(occluded_frames) / max(len(self.frames), 1),            "vision_mte": np.mean(vision_errors) if vision_errors else float("inf"),            "fused_mte": np.mean(fused_errors),            "physics_mte": np.mean(physics_errors),            "vision_rmse": np.sqrt(np.mean([e**2 for e in vision_errors])) if vision_errors else float("inf"),            "fused_rmse": np.sqrt(np.mean([e**2 for e in fused_errors])),            "physics_rmse": np.sqrt(np.mean([e**2 for e in physics_errors])),            "fused_mte_normal": np.mean(normal_fused) if normal_fused else 0.0,            "fused_mte_occluded": np.mean(occluded_fused) if occluded_fused else 0.0,            "fused_max_error": max(fused_errors) if fused_errors else 0.0,            "vision_max_error": max(vision_errors) if vision_errors else float("inf"),            "mean_recovery_frames": np.mean(self.recovery_events) if self.recovery_events else 0.0,            "max_recovery_frames": max(self.recovery_events) if self.recovery_events else 0.0,            "num_recovery_events": len(self.recovery_events),            "success_rate_25px": sum(1 for e in fused_errors if e < 25) / max(len(fused_errors), 1),            "success_rate_50px": sum(1 for e in fused_errors if e < 50) / max(len(fused_errors), 1),            "success_rate_100px": sum(1 for e in fused_errors if e < 100) / max(len(fused_errors), 1),            "mode_real2sim_pct": sum(1 for f in self.frames if "SYNC" in f.mode) / max(len(self.frames), 1),            "mode_sim2real_pct": sum(1 for f in self.frames if "PREDICT" in f.mode) / max(len(self.frames), 1),            "mode_recovery_pct": sum(1 for f in self.frames if "RECOVERY" in f.mode) / max(len(self.frames), 1),            "effective_fps": self.current_fps if hasattr(self, "current_fps") else 0.0,        }
        return summary
    def get_error_timeseries(self) -> Dict[str, List[float]]:
        return {            "frame_indices": [f.frame_idx for f in self.frames],            "vision_errors": [f.vision_error if f.vision_error < 1e6 else None for f in self.frames],            "fused_errors": [f.fused_error for f in self.frames],            "physics_errors": [f.physics_error for f in self.frames],            "is_occluded": [f.is_occluded for f in self.frames],            "confidence": [f.confidence for f in self.frames],        }
    def print_summary(self, scenario_name: str = "Pipeline") -> None:
        s = self.compute_summary()
        if not s:
            print("[WARN] No metrics recorded.")
            return
        print()
        print("=" * 80)
        print(f"  DIGITAL TWIN TRACKING METRICS - {scenario_name}")
        print("=" * 80)
        print(f"  Total Frames          : {s['total_frames']}")
        print(f"  Normal / Occluded     : {s['normal_frames']} / {s['occluded_frames']} ({s['occlusion_ratio']:.1%} occluded)")
        print()
        print("  --- Mean Tracking Error (MTE) -------------------------")
        print(f"  Vision-Only MTE       : {s['vision_mte']:.2f} px  (valid frames only)")
        print(f"  Digital Twin MTE      : {s['fused_mte']:.2f} px  (ALL frames)")
        print(f"  Physics-Only MTE      : {s['physics_mte']:.2f} px")
        print()
        print("  --- RMSE -----------------------------------------------")
        print(f"  Vision-Only RMSE      : {s['vision_rmse']:.2f} px")
        print(f"  Digital Twin RMSE     : {s['fused_rmse']:.2f} px")
        print(f"  Physics-Only RMSE     : {s['physics_rmse']:.2f} px")
        print()
        print("  --- Per-Phase Errors -----------------------------------")
        print(f"  Fused MTE (Normal)    : {s['fused_mte_normal']:.2f} px")
        print(f"  Fused MTE (Occluded)  : {s['fused_mte_occluded']:.2f} px")
        print(f"  Max Error             : {s['fused_max_error']:.2f} px")
        print()
        print("  --- Occlusion Recovery ---------------------------------")
        print(f"  Recovery Events       : {s['num_recovery_events']}")
        print(f"  Mean Recovery Time    : {s['mean_recovery_frames']:.1f} frames")
        print(f"  Max Recovery Time     : {s['max_recovery_frames']:.0f} frames")
        print()
        print("  --- Success Rates --------------------------------------")
        print(f"  Success @ 25px        : {s['success_rate_25px']:.1%}")
        print(f"  Success @ 50px        : {s['success_rate_50px']:.1%}")
        print(f"  Success @ 100px       : {s['success_rate_100px']:.1%}")
        print()
        print("  --- Mode Distribution ----------------------------------")
        print(f"  Real2Sim Sync         : {s['mode_real2sim_pct']:.1%}")
        print(f"  Sim2Real Predict      : {s['mode_sim2real_pct']:.1%}")
        print(f"  Recovery              : {s['mode_recovery_pct']:.1%}")
        print("=" * 80)
