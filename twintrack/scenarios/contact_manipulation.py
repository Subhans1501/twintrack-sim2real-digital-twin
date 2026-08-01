import math
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from twintrack.physics.engine import ObjectParams, ObjectState, ObjectShape
from twintrack.physics.coordinate_transform import CoordinateTransform
class ContactManipulationScenario:
    def __init__(        self,        width: int = 1280,        height: int = 720,        fps: int = 60,        noise_std: float = 3.0    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.dt = 1.0 / fps
        self.noise_std = noise_std
        self.frame_idx = 0
        self.ground_y = height - 140.0
        self.ball_radius_px = 22
        self.ball_x = 300.0
        self.ball_y = self.ground_y - self.ball_radius_px
        self.ball_vx = 0.0
        self.ball_vy = 0.0
        self.restitution = 0.7
        self.gravity_y = 650.0
        self.gripper_w = 120
        self.gripper_h = 80
        self.gripper_x = 100.0            
        self.gripper_y = self.ground_y - self.gripper_h / 2 - 5               
        self.gripper_phase = 0                                         
        self.push_force = 800.0                                 
    @property
    def name(self) -> str:
        return "Contact Manipulation"
    @property
    def description(self) -> str:
        return "Robotic gripper pushing a ball with contact-induced occlusion"
    def get_physics_config(self) -> Tuple[ObjectParams, ObjectState, CoordinateTransform]:
        coords = CoordinateTransform(            image_width=self.width,            image_height=self.height        )
        params = ObjectParams(            shape=ObjectShape.SPHERE,            mass=0.5,            radius=0.12,            restitution=self.restitution,            friction=0.5,            color_rgba=(1.0, 0.55, 0.0, 1.0)        )
        init_pos = coords.pixel_to_3d(self.ball_x, self.ball_y)
        initial_state = ObjectState(position=init_pos)
        return params, initial_state, coords
    def reset(self) -> None:
        self.frame_idx = 0
        self.ball_x = 300.0
        self.ball_y = self.ground_y - self.ball_radius_px
        self.ball_vx = 0.0
        self.ball_vy = 0.0
        self.gripper_x = 100.0
        self.gripper_y = self.ground_y - self.gripper_h / 2 - 5
        self.gripper_phase = 0
    def _step_gripper(self) -> None:
        t = self.frame_idx * self.dt
        if t < 1.5:
            self.gripper_phase = 0
            self.gripper_x = 100.0 + (200.0 * t / 1.5)
        elif t < 4.0:
            self.gripper_phase = 1
            self.gripper_x = 300.0 + (400.0 * (t - 1.5) / 2.5)
        elif t < 5.0:
            self.gripper_phase = 2
            progress = (t - 4.0) / 1.0
            self.gripper_y = (self.ground_y - self.gripper_h / 2 - 5) - 200.0 * progress
        else:
            self.gripper_phase = 3
            progress = min(1.0, (t - 5.0) / 2.0)
            self.gripper_x = 700.0 - 400.0 * progress
            self.gripper_y = (self.ground_y - self.gripper_h / 2 - 205) - 50.0 * progress
    def _check_contact(self) -> bool:
        gx1 = self.gripper_x - self.gripper_w / 2
        gx2 = self.gripper_x + self.gripper_w / 2
        gy1 = self.gripper_y - self.gripper_h / 2
        gy2 = self.gripper_y + self.gripper_h / 2
        closest_x = max(gx1, min(self.ball_x, gx2))
        closest_y = max(gy1, min(self.ball_y, gy2))
        dist = math.hypot(closest_x - self.ball_x, closest_y - self.ball_y)
        return dist < self.ball_radius_px
    def step_ground_truth(self) -> Tuple[float, float, float, float]:
        self._step_gripper()
        self.ball_vy += self.gravity_y * self.dt
        if self._check_contact() and self.gripper_phase == 1:
            self.ball_vx += self.push_force * self.dt
            if self.ball_y > self.gripper_y:
                self.ball_vy = max(0, self.ball_vy)
        self.ball_x += self.ball_vx * self.dt
        self.ball_y += self.ball_vy * self.dt
        if abs(self.ball_y - (self.ground_y - self.ball_radius_px)) < 2.0:
            self.ball_vx *= (1.0 - 0.8 * self.dt)
        if self.ball_y >= (self.ground_y - self.ball_radius_px) and self.ball_vy > 0:
            self.ball_y = self.ground_y - self.ball_radius_px
            self.ball_vy = -self.ball_vy * self.restitution
            if abs(self.ball_vy) < 20:
                self.ball_vy = 0
        if self.ball_x >= (self.width - self.ball_radius_px):
            self.ball_x = self.width - self.ball_radius_px
            self.ball_vx = -self.ball_vx * self.restitution
        elif self.ball_x <= self.ball_radius_px:
            self.ball_x = self.ball_radius_px
            self.ball_vx = -self.ball_vx * self.restitution
        self.frame_idx += 1
        return self.ball_x, self.ball_y, self.ball_vx, self.ball_vy
    def _is_occluded_by_gripper(self) -> bool:
        gx1 = self.gripper_x - self.gripper_w / 2 - 10
        gx2 = self.gripper_x + self.gripper_w / 2 + 10
        gy1 = self.gripper_y - self.gripper_h / 2 - 10
        gy2 = self.gripper_y + self.gripper_h / 2 + 10
        return (gx1 <= self.ball_x <= gx2) and (gy1 <= self.ball_y <= gy2)
    def render_frame(self) -> Tuple[np.ndarray, Tuple[float, float], bool]:
        gt_x, gt_y, _, _ = self.step_ground_truth()
        frame = np.full((self.height, self.width, 3), (25, 25, 32), dtype=np.uint8)
        for gx in range(0, self.width, 80):
            cv2.line(frame, (gx, 0), (gx, self.height), (35, 35, 45), 1)
        for gy in range(0, self.height, 80):
            cv2.line(frame, (0, gy), (self.width, gy), (35, 35, 45), 1)
        cv2.rectangle(frame, (0, int(self.ground_y)), (self.width, self.height), (45, 50, 60), -1)
        cv2.line(frame, (0, int(self.ground_y)), (self.width, int(self.ground_y)), (0, 200, 255), 2)
        ball_center = (int(gt_x), int(gt_y))
        cv2.circle(frame, ball_center, self.ball_radius_px + 6, (0, 60, 120), -1)
        cv2.circle(frame, ball_center, self.ball_radius_px, (0, 140, 255), -1)
        cv2.circle(            frame,            (ball_center[0] - 5, ball_center[1] - 5),            int(self.ball_radius_px * 0.3),            (200, 220, 255), -1        )
        if self._check_contact() and self.gripper_phase == 1:
            for _ in range(5):
                spark_x = int(self.ball_x + np.random.uniform(-15, 15))
                spark_y = int(self.ball_y + np.random.uniform(-15, 5))
                cv2.circle(frame, (spark_x, spark_y), 2, (0, 255, 255), -1)
        gx1 = int(self.gripper_x - self.gripper_w / 2)
        gy1 = int(self.gripper_y - self.gripper_h / 2)
        gx2 = int(self.gripper_x + self.gripper_w / 2)
        gy2 = int(self.gripper_y + self.gripper_h / 2)
        cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (60, 65, 75), -1)
        cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (120, 130, 150), 3)
        pad_h = self.gripper_h // 3
        cv2.rectangle(frame, (gx1, gy2 - pad_h), (gx1 + 20, gy2), (80, 90, 110), -1)
        cv2.rectangle(frame, (gx2 - 20, gy2 - pad_h), (gx2, gy2), (80, 90, 110), -1)
        cv2.putText(            frame, "GRIPPER",            (gx1 + 15, gy1 + 25),            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 200), 1, cv2.LINE_AA        )
        arm_top = max(0, gy1 - 80)
        arm_cx = int(self.gripper_x)
        cv2.line(frame, (arm_cx, arm_top), (arm_cx, gy1), (90, 95, 110), 8)
        cv2.circle(frame, (arm_cx, arm_top), 6, (100, 105, 120), -1)
        is_occluded = self._is_occluded_by_gripper()
        phase_names = ["APPROACH", "PUSH (CONTACT)", "LIFT", "RETREAT"]
        phase_colors = [(100, 200, 255), (0, 255, 255), (255, 200, 100), (200, 200, 200)]
        if self.gripper_phase < len(phase_names):
            cv2.putText(                frame,                f"Gripper: {phase_names[self.gripper_phase]}",                (20, 30),                cv2.FONT_HERSHEY_SIMPLEX, 0.6,                phase_colors[self.gripper_phase], 2, cv2.LINE_AA            )
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std * 0.5, frame.shape).astype(np.float32)
            frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return frame, (gt_x, gt_y), is_occluded
    def get_total_frames(self) -> int:
        return 420                       
