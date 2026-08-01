import math
from typing import Optional, Tuple
import numpy as np
class ExtendedKalmanFilter:
    def __init__(        self,        dt: float = 1.0 / 60.0,        process_noise_pos: float = 1.0,        process_noise_vel: float = 5.0,        process_noise_acc: float = 20.0,        measurement_noise: float = 5.0,        initial_covariance: float = 100.0    ):
        self.dt = dt
        self.n_states = 6
        self.n_meas = 2
        self.x = np.zeros(self.n_states, dtype=np.float64)
        self.P = np.eye(self.n_states, dtype=np.float64) * initial_covariance
        self.Q = np.diag([            process_noise_pos, process_noise_pos,            process_noise_vel, process_noise_vel,            process_noise_acc, process_noise_acc        ]).astype(np.float64)
        self.R_base = np.diag([            measurement_noise, measurement_noise        ]).astype(np.float64)
        self.H = np.zeros((self.n_meas, self.n_states), dtype=np.float64)
        self.H[0, 0] = 1.0      
        self.H[1, 1] = 1.0      
        self.I = np.eye(self.n_states, dtype=np.float64)
        self.is_initialized = False
        self._consecutive_predictions = 0
    def initialize(self, px: float, py: float, vx: float = 0.0, vy: float = 0.0) -> None:
        self.x = np.array([px, py, vx, vy, 0.0, 0.0], dtype=np.float64)
        self.P = np.eye(self.n_states, dtype=np.float64) * 100.0
        self.is_initialized = True
        self._consecutive_predictions = 0
    def predict(        self,        physics_prediction: Optional[Tuple[float, float]] = None,        physics_velocity: Optional[Tuple[float, float]] = None    ) -> np.ndarray:
        dt = self.dt
        F = np.eye(self.n_states, dtype=np.float64)
        F[0, 2] = dt                         
        F[1, 3] = dt                         
        F[0, 4] = 0.5 * dt**2                        
        F[1, 5] = 0.5 * dt**2                        
        F[2, 4] = dt                          
        F[3, 5] = dt                          
        x_pred = F @ self.x
        if physics_prediction is not None:
            phys_px, phys_py = physics_prediction
            alpha = min(0.8, 0.3 + self._consecutive_predictions * 0.05)
            x_pred[0] = (1 - alpha) * x_pred[0] + alpha * phys_px
            x_pred[1] = (1 - alpha) * x_pred[1] + alpha * phys_py
            if physics_velocity is not None:
                phys_vx, phys_vy = physics_velocity
                x_pred[2] = (1 - alpha) * x_pred[2] + alpha * phys_vx
                x_pred[3] = (1 - alpha) * x_pred[3] + alpha * phys_vy
        self.x = x_pred
        self.P = F @ self.P @ F.T + self.Q
        self._consecutive_predictions += 1
        return self.x.copy()
    def update(        self,        measurement: Tuple[float, float],        confidence: float = 1.0    ) -> np.ndarray:
        z = np.array(measurement, dtype=np.float64)
        conf_factor = max(0.1, confidence)
        R = self.R_base / (conf_factor ** 2)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        try:
            K = self.P @ self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = self.P @ self.H.T @ np.linalg.pinv(S)
        self.x = self.x + K @ y
        IKH = self.I - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self._consecutive_predictions = 0
        return self.x.copy()
    def get_position(self) -> Tuple[float, float]:
        return (float(self.x[0]), float(self.x[1]))
    def get_velocity(self) -> Tuple[float, float]:
        return (float(self.x[2]), float(self.x[3]))
    def get_acceleration(self) -> Tuple[float, float]:
        return (float(self.x[4]), float(self.x[5]))
    def get_position_uncertainty(self) -> float:
        return float(math.sqrt(self.P[0, 0] + self.P[1, 1]))
    def get_state_vector(self) -> np.ndarray:
        return self.x.copy()
    @property
    def is_in_prediction_mode(self) -> bool:
        return self._consecutive_predictions > 0
    @property
    def prediction_duration(self) -> int:
        return self._consecutive_predictions
