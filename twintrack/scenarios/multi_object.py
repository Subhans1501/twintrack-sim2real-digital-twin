import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from twintrack.physics.engine import ObjectParams, ObjectState, ObjectShape
from twintrack.physics.coordinate_transform import CoordinateTransform
@dataclass
class GTObject:
    name: str
    x: float
    y: float
    vx: float
    vy: float
    radius_px: int
    color_bgr: Tuple[int, int, int]
    highlight_bgr: Tuple[int, int, int]
    glow_bgr: Tuple[int, int, int]
    restitution: float
    shape: ObjectShape
    occluder_idx: int                                     
class MultiObjectScenario:
    def __init__(        self,        width: int = 1280,        height: int = 720,        fps: int = 60,        noise_std: float = 3.0    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.dt = 1.0 / fps
        self.noise_std = noise_std
        self.frame_idx = 0
        self.ground_y = height - 120.0
        self.occluders = [            (int(width * 0.28), int(width * 0.38)),            (int(width * 0.62), int(width * 0.72)),        ]
        self.gravity_y = 650.0
        self.gt_objects: List[GTObject] = []
        self.reset()
    @property
    def name(self) -> str:
        return "Multi-Object Tracking"
    @property
    def description(self) -> str:
        return "3 objects with different colors/shapes and staggered occlusions"
    def reset(self) -> None:
        self.frame_idx = 0
        self.gt_objects = [            GTObject(                name="orange_sphere",                x=80.0, y=250.0,                vx=280.0, vy=-120.0,                radius_px=22,                color_bgr=(0, 140, 255),                highlight_bgr=(200, 220, 255),                glow_bgr=(0, 60, 120),                restitution=0.85,                shape=ObjectShape.SPHERE,                occluder_idx=0            ),            GTObject(                name="green_cube",                x=1180.0, y=180.0,                vx=-200.0, vy=80.0,                radius_px=20,                color_bgr=(0, 200, 80),                highlight_bgr=(180, 255, 200),                glow_bgr=(0, 80, 30),                restitution=0.65,                shape=ObjectShape.CUBE,                occluder_idx=1            ),            GTObject(                name="blue_cylinder",                x=640.0, y=100.0,                vx=150.0, vy=60.0,                radius_px=18,                color_bgr=(255, 120, 0),                highlight_bgr=(255, 200, 180),                glow_bgr=(120, 50, 0),                restitution=0.75,                shape=ObjectShape.CYLINDER,                occluder_idx=0            ),        ]
    def get_physics_configs(self) -> List[Tuple[str, ObjectParams, ObjectState, CoordinateTransform]]:
        coords = CoordinateTransform(            image_width=self.width,            image_height=self.height        )
        configs = []
        for obj in self.gt_objects:
            params = ObjectParams(                shape=obj.shape,                mass=1.0,                radius=obj.radius_px * coords.scale_x,                restitution=obj.restitution,                friction=0.3,                color_rgba=(                    obj.color_bgr[2] / 255.0,                    obj.color_bgr[1] / 255.0,                    obj.color_bgr[0] / 255.0,                    1.0                )            )
            init_pos = coords.pixel_to_3d(obj.x, obj.y)
            init_vel = coords.pixel_velocity_to_3d(obj.vx, obj.vy)
            initial_state = ObjectState(                position=init_pos,                linear_velocity=init_vel            )
            configs.append((obj.name, params, initial_state, coords))
        return configs
    def step_ground_truth(self) -> List[Tuple[float, float]]:
        positions = []
        for obj in self.gt_objects:
            obj.vy += self.gravity_y * self.dt
            obj.x += obj.vx * self.dt
            obj.y += obj.vy * self.dt
            if obj.y >= (self.ground_y - obj.radius_px) and obj.vy > 0:
                obj.y = self.ground_y - obj.radius_px
                obj.vy = -obj.vy * obj.restitution
                obj.vx *= 0.97
            if obj.x >= (self.width - obj.radius_px) and obj.vx > 0:
                obj.x = self.width - obj.radius_px
                obj.vx = -obj.vx * obj.restitution
            elif obj.x <= obj.radius_px and obj.vx < 0:
                obj.x = obj.radius_px
                obj.vx = -obj.vx * obj.restitution
            if obj.y <= obj.radius_px and obj.vy < 0:
                obj.y = obj.radius_px
                obj.vy = -obj.vy * 0.5
            positions.append((obj.x, obj.y))
        self.frame_idx += 1
        return positions
    def render_frame(self) -> Tuple[np.ndarray, Dict[str, Tuple[float, float]], Dict[str, bool]]:
        positions = self.step_ground_truth()
        frame = np.full((self.height, self.width, 3), (25, 25, 32), dtype=np.uint8)
        for gx in range(0, self.width, 80):
            cv2.line(frame, (gx, 0), (gx, self.height), (35, 35, 45), 1)
        for gy in range(0, self.height, 80):
            cv2.line(frame, (0, gy), (self.width, gy), (35, 35, 45), 1)
        cv2.rectangle(frame, (0, int(self.ground_y)), (self.width, self.height), (45, 50, 60), -1)
        cv2.line(frame, (0, int(self.ground_y)), (self.width, int(self.ground_y)), (0, 200, 255), 2)
        gt_positions: Dict[str, Tuple[float, float]] = {}
        is_occluded: Dict[str, bool] = {}
        for i, obj in enumerate(self.gt_objects):
            center = (int(obj.x), int(obj.y))
            gt_positions[obj.name] = (obj.x, obj.y)
            cv2.circle(frame, center, obj.radius_px + 6, obj.glow_bgr, -1)
            if obj.shape == ObjectShape.SPHERE:
                cv2.circle(frame, center, obj.radius_px, obj.color_bgr, -1)
                hl = (center[0] - 4, center[1] - 4)
                cv2.circle(frame, hl, int(obj.radius_px * 0.3), obj.highlight_bgr, -1)
            elif obj.shape == ObjectShape.CUBE:
                half = obj.radius_px
                cv2.rectangle(                    frame,                    (center[0] - half, center[1] - half),                    (center[0] + half, center[1] + half),                    obj.color_bgr, -1                )
                cv2.rectangle(                    frame,                    (center[0] - half, center[1] - half),                    (center[0] + half, center[1] + half),                    obj.highlight_bgr, 2                )
            elif obj.shape == ObjectShape.CYLINDER:
                axes = (obj.radius_px, int(obj.radius_px * 0.7))
                cv2.ellipse(frame, center, axes, 0, 0, 360, obj.color_bgr, -1)
                cv2.ellipse(frame, center, axes, 0, 0, 360, obj.highlight_bgr, 2)
            occ_x1, occ_x2 = self.occluders[obj.occluder_idx]
            is_occluded[obj.name] = (occ_x1 <= obj.x <= occ_x2)
        for occ_x1, occ_x2 in self.occluders:
            cv2.rectangle(frame, (occ_x1, 0), (occ_x2, int(self.ground_y)), (15, 15, 20), -1)
            cv2.rectangle(frame, (occ_x1, 0), (occ_x2, int(self.ground_y)), (60, 60, 80), 3)
            mid_x = (occ_x1 + occ_x2) // 2
            cv2.putText(                frame, "OCCLUDER",                (occ_x1 + 8, int(self.ground_y / 2)),                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 140, 180), 1, cv2.LINE_AA            )
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std * 0.5, frame.shape).astype(np.float32)
            frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return frame, gt_positions, is_occluded
    def get_total_frames(self) -> int:
        return 420                       
    def get_object_names(self) -> List[str]:
        return [obj.name for obj in self.gt_objects]
