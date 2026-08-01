import enum
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from twintrack.fusion.ekf import ExtendedKalmanFilter
from twintrack.physics.engine import PhysicsEngine, ObjectState
from twintrack.physics.coordinate_transform import CoordinateTransform
class TrackingMode(enum.Enum):
    INITIALIZING = "INITIALIZING"
    REAL2SIM_SYNC = "REAL2SIM_SYNC"
    SIM2REAL_PREDICT = "SIM2REAL_PREDICT"
    RECOVERY = "RECOVERY"
@dataclass
class ObjectTrackState:
    obj_id: str
    ekf: ExtendedKalmanFilter
    mode: TrackingMode = TrackingMode.INITIALIZING
    frames_occluded: int = 0
    frames_since_recovery: int = 0
    recovery_blend_alpha: float = 0.0
    history_fused: List[Tuple[int, int]] = field(default_factory=list)
    history_vision: List[Optional[Tuple[int, int]]] = field(default_factory=list)
    history_physics: List[Tuple[int, int]] = field(default_factory=list)
    history_mode: List[TrackingMode] = field(default_factory=list)
    prev_velocity_py: float = 0.0
    bounce_detected: bool = False
    total_vision_frames: int = 0
    total_occluded_frames: int = 0
    cumulative_error: float = 0.0
    error_samples: int = 0
class AdaptiveFusionController:
    HISTORY_MAX_LEN = 150
    RECOVERY_FRAMES = 10                                      
    def __init__(        self,        physics_engine: PhysicsEngine,        coord_transform: CoordinateTransform,        dt: float = 1.0 / 60.0,        ekf_process_noise_pos: float = 1.0,        ekf_process_noise_vel: float = 5.0,        ekf_measurement_noise: float = 5.0    ):
        self.physics = physics_engine
        self.coords = coord_transform
        self.dt = dt
        self.ekf_config = {            "process_noise_pos": ekf_process_noise_pos,            "process_noise_vel": ekf_process_noise_vel,            "measurement_noise": ekf_measurement_noise,        }
        self._tracks: Dict[str, ObjectTrackState] = {}
    def _get_or_create_track(self, obj_id: str) -> ObjectTrackState:
        if obj_id not in self._tracks:
            ekf = ExtendedKalmanFilter(                dt=self.dt,                process_noise_pos=self.ekf_config["process_noise_pos"],                process_noise_vel=self.ekf_config["process_noise_vel"],                measurement_noise=self.ekf_config["measurement_noise"]            )
            self._tracks[obj_id] = ObjectTrackState(obj_id=obj_id, ekf=ekf)
        return self._tracks[obj_id]
    def update(        self,        vision_results: Dict[str, Dict[str, Any]]    ) -> Dict[str, Dict[str, Any]]:
        results: Dict[str, Dict[str, Any]] = {}
        for obj_id, vision_res in vision_results.items():
            track = self._get_or_create_track(obj_id)
            phys_state = self.physics.get_state(obj_id)
            self.physics.step(self.dt)
            phys_state_new = self.physics.get_state(obj_id)
            sim_px, sim_py = self.coords.world_to_pixel(phys_state_new.position)
            sim_vpx, sim_vpy = self.coords.world_velocity_to_pixel(                phys_state_new.linear_velocity            )
            if not vision_res["valid"]:
                result = self._handle_sim2real(                    track, sim_px, sim_py, sim_vpx, sim_vpy                )
            else:
                obs_x, obs_y = vision_res["center"]
                confidence = vision_res.get("confidence", 1.0)
                if not track.ekf.is_initialized:
                    result = self._handle_init(                        track, obj_id, obs_x, obs_y, sim_px, sim_py                    )
                elif track.mode == TrackingMode.SIM2REAL_PREDICT:
                    result = self._handle_recovery(                        track, obj_id, obs_x, obs_y,                        sim_px, sim_py, sim_vpx, sim_vpy, confidence                    )
                else:
                    result = self._handle_real2sim(                        track, obj_id, obs_x, obs_y,                        sim_px, sim_py, sim_vpx, sim_vpy, confidence                    )
            self._update_history(track, result, vision_res)
            box_w, box_h = 54, 54
            center = result["center"]
            bbox = (                int(center[0] - box_w / 2),                int(center[1] - box_h / 2),                box_w, box_h            )
            result["bbox"] = bbox
            result["obj_id"] = obj_id
            result["history_fused"] = track.history_fused
            result["history_vision"] = track.history_vision
            result["history_physics"] = track.history_physics
            result["history_mode"] = track.history_mode
            result["uncertainty"] = track.ekf.get_position_uncertainty()
            results[obj_id] = result
        return results
    def _handle_init(        self,        track: ObjectTrackState,        obj_id: str,        obs_x: float,        obs_y: float,        sim_px: float,        sim_py: float    ) -> Dict[str, Any]:
        track.ekf.initialize(obs_x, obs_y)
        track.mode = TrackingMode.REAL2SIM_SYNC
        track.total_vision_frames += 1
        pos_3d = self.coords.pixel_to_3d(obs_x, obs_y)
        self.physics.sync_real2sim(            obj_id,            observed_pos_3d=pos_3d,            observed_vel_3d=np.zeros(3),            alpha=0.9        )
        return {            "mode": TrackingMode.REAL2SIM_SYNC,            "center": (obs_x, obs_y),            "velocity": (0.0, 0.0),            "sim_center": (sim_px, sim_py),            "confidence": 1.0,        }
    def _handle_real2sim(        self,        track: ObjectTrackState,        obj_id: str,        obs_x: float,        obs_y: float,        sim_px: float,        sim_py: float,        sim_vpx: float,        sim_vpy: float,        confidence: float    ) -> Dict[str, Any]:
        track.mode = TrackingMode.REAL2SIM_SYNC
        track.frames_occluded = 0
        track.total_vision_frames += 1
        track.ekf.predict(            physics_prediction=(sim_px, sim_py),            physics_velocity=(sim_vpx, sim_vpy)        )
        state = track.ekf.update(            measurement=(obs_x, obs_y),            confidence=confidence        )
        fused_x, fused_y = state[0], state[1]
        fused_vx, fused_vy = state[2], state[3]
        self._detect_bounce(track, obj_id, fused_vy)
        pos_3d = self.coords.pixel_to_3d(fused_x, fused_y)
        vel_3d = self.coords.pixel_velocity_to_3d(fused_vx, fused_vy)
        self.physics.sync_real2sim(            obj_id,            observed_pos_3d=pos_3d,            observed_vel_3d=vel_3d,            alpha=0.45        )
        return {            "mode": TrackingMode.REAL2SIM_SYNC,            "center": (fused_x, fused_y),            "velocity": (fused_vx, fused_vy),            "sim_center": (sim_px, sim_py),            "confidence": confidence,        }
    def _handle_sim2real(        self,        track: ObjectTrackState,        sim_px: float,        sim_py: float,        sim_vpx: float,        sim_vpy: float    ) -> Dict[str, Any]:
        track.mode = TrackingMode.SIM2REAL_PREDICT
        track.frames_occluded += 1
        track.total_occluded_frames += 1
        state = track.ekf.predict(            physics_prediction=(sim_px, sim_py),            physics_velocity=(sim_vpx, sim_vpy)        )
        pred_x, pred_y = state[0], state[1]
        pred_vx, pred_vy = state[2], state[3]
        decay = max(0.1, 1.0 - track.frames_occluded * 0.03)
        return {            "mode": TrackingMode.SIM2REAL_PREDICT,            "center": (pred_x, pred_y),            "velocity": (pred_vx, pred_vy),            "sim_center": (sim_px, sim_py),            "confidence": decay,        }
    def _handle_recovery(        self,        track: ObjectTrackState,        obj_id: str,        obs_x: float,        obs_y: float,        sim_px: float,        sim_py: float,        sim_vpx: float,        sim_vpy: float,        confidence: float    ) -> Dict[str, Any]:
        track.mode = TrackingMode.RECOVERY
        track.frames_since_recovery += 1
        track.total_vision_frames += 1
        recovery_progress = min(1.0, track.frames_since_recovery / self.RECOVERY_FRAMES)
        blend_alpha = 0.3 + 0.7 * recovery_progress
        track.ekf.predict(            physics_prediction=(sim_px, sim_py),            physics_velocity=(sim_vpx, sim_vpy)        )
        effective_confidence = confidence * blend_alpha
        state = track.ekf.update(            measurement=(obs_x, obs_y),            confidence=effective_confidence        )
        fused_x, fused_y = state[0], state[1]
        fused_vx, fused_vy = state[2], state[3]
        pos_3d = self.coords.pixel_to_3d(fused_x, fused_y)
        vel_3d = self.coords.pixel_velocity_to_3d(fused_vx, fused_vy)
        self.physics.sync_real2sim(            obj_id,            observed_pos_3d=pos_3d,            observed_vel_3d=vel_3d,            alpha=0.3 + 0.4 * recovery_progress        )
        if track.frames_since_recovery >= self.RECOVERY_FRAMES:
            track.mode = TrackingMode.REAL2SIM_SYNC
            track.frames_occluded = 0
            track.frames_since_recovery = 0
        return {            "mode": track.mode,            "center": (fused_x, fused_y),            "velocity": (fused_vx, fused_vy),            "sim_center": (sim_px, sim_py),            "confidence": effective_confidence,        }
    def _detect_bounce(        self,        track: ObjectTrackState,        obj_id: str,        current_vy: float    ) -> None:
        prev_vy = track.prev_velocity_py
        if prev_vy > 50.0 and current_vy < -10.0:
            track.bounce_detected = True
            pre_vel_3d = self.coords.pixel_velocity_to_3d(0, prev_vy)
            post_vel_3d = self.coords.pixel_velocity_to_3d(0, current_vy)
            self.physics.record_bounce(obj_id, pre_vel_3d, post_vel_3d)
            self.physics.estimate_restitution(obj_id)
        else:
            track.bounce_detected = False
        track.prev_velocity_py = current_vy
    def _update_history(        self,        track: ObjectTrackState,        result: Dict[str, Any],        vision_res: Dict[str, Any]    ) -> None:
        center = result["center"]
        sim_center = result["sim_center"]
        track.history_fused.append((int(center[0]), int(center[1])))
        track.history_physics.append((int(sim_center[0]), int(sim_center[1])))
        track.history_mode.append(result["mode"])
        if vision_res["valid"]:
            vx, vy = vision_res["center"]
            track.history_vision.append((int(vx), int(vy)))
        else:
            track.history_vision.append(None)
        max_len = self.HISTORY_MAX_LEN
        if len(track.history_fused) > max_len:
            track.history_fused = track.history_fused[-max_len:]
            track.history_vision = track.history_vision[-max_len:]
            track.history_physics = track.history_physics[-max_len:]
            track.history_mode = track.history_mode[-max_len:]
    def get_track_state(self, obj_id: str) -> Optional[ObjectTrackState]:
        return self._tracks.get(obj_id)
    def get_all_track_ids(self) -> List[str]:
        return list(self._tracks.keys())
    def get_mode_statistics(self) -> Dict[str, int]:
        stats = {m.value: 0 for m in TrackingMode}
        for track in self._tracks.values():
            stats[track.mode.value] += 1
        return stats
