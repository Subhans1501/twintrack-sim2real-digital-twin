import math
from typing import Optional, Tuple
import cv2
import numpy as np
from twintrack.physics.engine import PhysicsEngine, ObjectParams, ObjectState, ObjectShape
from twintrack.physics.coordinate_transform import CoordinateTransform
class SingleBallScenario:
    def __init__(        self,        width: int = 1280,        height: int = 720,        fps: int = 60,        occlusion_start: int = 120,        occlusion_end: int = 210,        noise_std: float = 3.0    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.dt = 1.0 / fps
        self.occlusion_start = occlusion_start
        self.occlusion_end = occlusion_end
        self.noise_std = noise_std
        self.ball_radius_px = 25
        self.frame_idx = 0
        self.occluder_x1 = int(width * 0.42)
        self.occluder_x2 = int(width * 0.58)
        self.ground_y = height - 120.0
        self.gt_x = 100.0
        self.gt_y = 200.0
        self.gt_vx = 320.0         
        self.gt_vy = -180.0                           
        self.gravity_y = 650.0         
        self.restitution = 0.82
    @property
    def name(self) -> str:
        return "Single Ball Bounce"
    @property
    def description(self) -> str:
        return "Bouncing ball passing behind an occlusion barrier"
    def get_physics_config(self) -> Tuple[ObjectParams, ObjectState, CoordinateTransform]:
        coords = CoordinateTransform(            image_width=self.width,            image_height=self.height        )
        params = ObjectParams(            shape=ObjectShape.SPHERE,            mass=1.0,            radius=0.15,            restitution=self.restitution,            friction=0.3,            color_rgba=(1.0, 0.55, 0.0, 1.0)        )
        init_pos = coords.pixel_to_3d(self.gt_x, self.gt_y)
        init_vel = coords.pixel_velocity_to_3d(self.gt_vx, self.gt_vy)
        initial_state = ObjectState(            position=init_pos,            linear_velocity=init_vel        )
        return params, initial_state, coords
    def reset(self) -> None:
        self.frame_idx = 0
        self.gt_x = 100.0
        self.gt_y = 200.0
        self.gt_vx = 320.0
        self.gt_vy = -180.0
    def step_ground_truth(self) -> Tuple[float, float, float, float]:
        self.gt_vy += self.gravity_y * self.dt
        self.gt_x += self.gt_vx * self.dt
        self.gt_y += self.gt_vy * self.dt
        if self.gt_y >= (self.ground_y - self.ball_radius_px) and self.gt_vy > 0:
            self.gt_y = self.ground_y - self.ball_radius_px
            self.gt_vy = -self.gt_vy * self.restitution
            self.gt_vx *= 0.98
        if self.gt_x >= (self.width - self.ball_radius_px) and self.gt_vx > 0:
            self.gt_x = self.width - self.ball_radius_px
            self.gt_vx = -self.gt_vx * self.restitution
        elif self.gt_x <= self.ball_radius_px and self.gt_vx < 0:
            self.gt_x = self.ball_radius_px
            self.gt_vx = -self.gt_vx * self.restitution
        self.frame_idx += 1
        return self.gt_x, self.gt_y, self.gt_vx, self.gt_vy
    def render_frame(self) -> Tuple[np.ndarray, Tuple[float, float], bool]:
        gt_x, gt_y, _, _ = self.step_ground_truth()
        frame = np.full((self.height, self.width, 3), (25, 25, 32), dtype=np.uint8)
        for gx in range(0, self.width, 80):
            cv2.line(frame, (gx, 0), (gx, self.height), (35, 35, 45), 1)
        for gy in range(0, self.height, 80):
            cv2.line(frame, (0, gy), (self.width, gy), (35, 35, 45), 1)
        cv2.rectangle(frame, (0, int(self.ground_y)), (self.width, self.height), (45, 50, 60), -1)
        cv2.line(frame, (0, int(self.ground_y)), (self.width, int(self.ground_y)), (0, 200, 255), 2)
        obj_center = (int(gt_x), int(gt_y))
        cv2.circle(frame, obj_center, self.ball_radius_px + 8, (0, 60, 120), -1)
        cv2.circle(frame, obj_center, self.ball_radius_px, (0, 140, 255), -1)
        highlight = (obj_center[0] - 6, obj_center[1] - 6)
        cv2.circle(frame, highlight, int(self.ball_radius_px * 0.35), (200, 220, 255), -1)
        in_occlusion_zone = (self.occluder_x1 <= gt_x <= self.occluder_x2)
        frame_occluded = (self.occlusion_start <= self.frame_idx <= self.occlusion_end)
        is_occluded = in_occlusion_zone or frame_occluded
        cv2.rectangle(            frame,            (self.occluder_x1, 0),            (self.occluder_x2, int(self.ground_y)),            (15, 15, 20), -1        )
        cv2.rectangle(            frame,            (self.occluder_x1, 0),            (self.occluder_x2, int(self.ground_y)),            (60, 60, 80), 3        )
        label_x = self.occluder_x1 + 10
        label_y = int(self.ground_y / 2)
        cv2.putText(            frame, "VISUAL OCCLUSION",            (label_x, label_y - 10),            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 180), 1, cv2.LINE_AA        )
        cv2.putText(            frame, "BARRIER",            (label_x + 30, label_y + 15),            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 180), 1, cv2.LINE_AA        )
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std * 0.5, frame.shape).astype(np.float32)
            frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return frame, (gt_x, gt_y), is_occluded
    def get_total_frames(self) -> int:
        return 360                       
