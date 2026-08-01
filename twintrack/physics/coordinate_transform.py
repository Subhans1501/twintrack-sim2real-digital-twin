import math
from dataclasses import dataclass
from typing import Tuple
import numpy as np
@dataclass
class CameraIntrinsics:
    image_width: int = 1280
    image_height: int = 720
    fx: float = 800.0
    fy: float = 800.0
    cx: float = 640.0                                    
    cy: float = 360.0                                    
class CoordinateTransform:
    def __init__(        self,        image_width: int = 1280,        image_height: int = 720,        world_x_range: Tuple[float, float] = (-4.0, 4.0),        world_z_range: Tuple[float, float] = (0.0, 4.5)    ):
        self.image_width = image_width
        self.image_height = image_height
        self.world_x_range = world_x_range
        self.world_z_range = world_z_range
        self.scale_x = (world_x_range[1] - world_x_range[0]) / float(image_width)
        self.scale_z = (world_z_range[1] - world_z_range[0]) / float(image_height)
    def pixel_to_3d(self, px: float, py: float) -> np.ndarray:
        X = self.world_x_range[0] + px * self.scale_x
        Z = self.world_z_range[1] - py * self.scale_z                 
        Y = 0.0
        return np.array([X, Y, Z], dtype=np.float64)
    def world_to_pixel(self, pos_3d: np.ndarray) -> Tuple[float, float]:
        px = (pos_3d[0] - self.world_x_range[0]) / self.scale_x
        py = (self.world_z_range[1] - pos_3d[2]) / self.scale_z
        return float(px), float(py)
    def pixel_velocity_to_3d(        self,        vpx: float,        vpy: float    ) -> np.ndarray:
        Vx = vpx * self.scale_x
        Vz = -vpy * self.scale_z                 
        return np.array([Vx, 0.0, Vz], dtype=np.float64)
    def world_velocity_to_pixel(        self,        vel_3d: np.ndarray    ) -> Tuple[float, float]:
        vpx = vel_3d[0] / self.scale_x
        vpy = -vel_3d[2] / self.scale_z            
        return float(vpx), float(vpy)
    def pixel_to_world_radius(self, radius_px: float) -> float:
        avg_scale = (self.scale_x + self.scale_z) / 2.0
        return radius_px * avg_scale
    def world_to_pixel_radius(self, radius_world: float) -> float:
        avg_scale = (self.scale_x + self.scale_z) / 2.0
        return radius_world / avg_scale
