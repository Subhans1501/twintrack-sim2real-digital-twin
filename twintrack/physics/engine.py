import enum
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
try:
    import pybullet as p
    import pybullet_data
    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False
    p = None
    pybullet_data = None
class ObjectShape(enum.Enum):
    SPHERE = "sphere"
    CUBE = "cube"
    CYLINDER = "cylinder"
@dataclass
class ObjectParams:
    shape: ObjectShape = ObjectShape.SPHERE
    mass: float = 1.0
    radius: float = 0.15
    half_extents: Tuple[float, float, float] = (0.12, 0.12, 0.12)
    restitution: float = 0.82
    friction: float = 0.3
    linear_damping: float = 0.01
    angular_damping: float = 0.01
    color_rgba: Tuple[float, float, float, float] = (1.0, 0.4, 0.0, 1.0)
@dataclass
class ObjectState:
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    orientation: np.ndarray = field(default_factory=lambda: np.array([0, 0, 0, 1.0]))
    linear_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
class FallbackRigidBody:
    def __init__(self, params: ObjectParams, initial_state: ObjectState):
        self.params = params
        self.pos = initial_state.position.copy().astype(np.float64)
        self.vel = initial_state.linear_velocity.copy().astype(np.float64)
        self.orientation = initial_state.orientation.copy().astype(np.float64)
        self.angular_vel = initial_state.angular_velocity.copy().astype(np.float64)
    @property
    def ground_clearance(self) -> float:
        if self.params.shape == ObjectShape.SPHERE:
            return self.params.radius
        elif self.params.shape == ObjectShape.CUBE:
            return self.params.half_extents[2]
        elif self.params.shape == ObjectShape.CYLINDER:
            return self.params.radius
        return self.params.radius
    def step(self, dt: float, gravity: np.ndarray) -> None:
        self.vel += gravity * dt
        self.vel *= (1.0 - self.params.linear_damping * dt)
        self.pos += self.vel * dt
        min_z = self.ground_clearance
        if self.pos[2] <= min_z and self.vel[2] < 0:
            self.pos[2] = min_z
            self.vel[2] = -self.vel[2] * self.params.restitution
            friction_factor = max(0, 1.0 - self.params.friction)
            self.vel[0] *= friction_factor
            self.vel[1] *= friction_factor
        for axis in [0, 1]:
            if abs(self.pos[axis]) > 5.0:
                self.pos[axis] = np.sign(self.pos[axis]) * 5.0
                self.vel[axis] = -self.vel[axis] * self.params.restitution * 0.9
    def get_state(self) -> ObjectState:
        return ObjectState(            position=self.pos.copy(),            orientation=self.orientation.copy(),            linear_velocity=self.vel.copy(),            angular_velocity=self.angular_vel.copy()        )
    def set_state(self, state: ObjectState) -> None:
        self.pos = state.position.copy().astype(np.float64)
        self.vel = state.linear_velocity.copy().astype(np.float64)
        self.orientation = state.orientation.copy().astype(np.float64)
        self.angular_vel = state.angular_velocity.copy().astype(np.float64)
class PhysicsEngine:
    def __init__(        self,        gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81),        use_gui: bool = False    ):
        self.gravity = np.array(gravity, dtype=np.float64)
        self.use_gui = use_gui
        self.physics_client: Optional[int] = None
        self._pybullet_ids: Dict[str, int] = {}
        self._fallback_bodies: Dict[str, FallbackRigidBody] = {}
        self._object_params: Dict[str, ObjectParams] = {}
        self._bounce_observations: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
        self._init_engine()
    def _init_engine(self) -> None:
        if PYBULLET_AVAILABLE:
            mode = p.GUI if self.use_gui else p.DIRECT
            self.physics_client = p.connect(mode)
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.setGravity(*self.gravity)
            self.plane_id = p.loadURDF("plane.urdf")
            p.changeDynamics(self.plane_id, -1, restitution=0.82, lateralFriction=0.3)
    def spawn_object(        self,        obj_id: str,        params: ObjectParams,        initial_state: Optional[ObjectState] = None    ) -> None:
        if initial_state is None:
            initial_state = ObjectState(position=np.array([0.0, 0.0, 1.0]))
        self._object_params[obj_id] = params
        self._bounce_observations[obj_id] = []
        if PYBULLET_AVAILABLE:
            if params.shape == ObjectShape.SPHERE:
                col = p.createCollisionShape(p.GEOM_SPHERE, radius=params.radius)
                vis = p.createVisualShape(                    p.GEOM_SPHERE, radius=params.radius,                    rgbaColor=list(params.color_rgba)                )
            elif params.shape == ObjectShape.CUBE:
                col = p.createCollisionShape(                    p.GEOM_BOX, halfExtents=list(params.half_extents)                )
                vis = p.createVisualShape(                    p.GEOM_BOX, halfExtents=list(params.half_extents),                    rgbaColor=list(params.color_rgba)                )
            elif params.shape == ObjectShape.CYLINDER:
                col = p.createCollisionShape(                    p.GEOM_CYLINDER, radius=params.radius, height=params.radius * 2                )
                vis = p.createVisualShape(                    p.GEOM_CYLINDER, radius=params.radius, length=params.radius * 2,                    rgbaColor=list(params.color_rgba)                )
            else:
                col = p.createCollisionShape(p.GEOM_SPHERE, radius=params.radius)
                vis = p.createVisualShape(                    p.GEOM_SPHERE, radius=params.radius,                    rgbaColor=list(params.color_rgba)                )
            body_id = p.createMultiBody(                baseMass=params.mass,                baseCollisionShapeIndex=col,                baseVisualShapeIndex=vis,                basePosition=initial_state.position.tolist(),                baseOrientation=initial_state.orientation.tolist()            )
            p.changeDynamics(                body_id, -1,                restitution=params.restitution,                lateralFriction=params.friction,                linearDamping=params.linear_damping,                angularDamping=params.angular_damping            )
            if np.linalg.norm(initial_state.linear_velocity) > 0:
                p.resetBaseVelocity(                    body_id,                    linearVelocity=initial_state.linear_velocity.tolist(),                    angularVelocity=initial_state.angular_velocity.tolist()                )
            self._pybullet_ids[obj_id] = body_id
        else:
            self._fallback_bodies[obj_id] = FallbackRigidBody(params, initial_state)
    def remove_object(self, obj_id: str) -> None:
        if PYBULLET_AVAILABLE and obj_id in self._pybullet_ids:
            p.removeBody(self._pybullet_ids.pop(obj_id))
        if obj_id in self._fallback_bodies:
            del self._fallback_bodies[obj_id]
        self._object_params.pop(obj_id, None)
        self._bounce_observations.pop(obj_id, None)
    def step(self, dt: float) -> None:
        if PYBULLET_AVAILABLE:
            p.setTimeStep(dt)
            p.stepSimulation()
        else:
            for body in self._fallback_bodies.values():
                body.step(dt, self.gravity)
    def get_state(self, obj_id: str) -> ObjectState:
        if PYBULLET_AVAILABLE and obj_id in self._pybullet_ids:
            body_id = self._pybullet_ids[obj_id]
            pos, orn = p.getBasePositionAndOrientation(body_id)
            lin_vel, ang_vel = p.getBaseVelocity(body_id)
            return ObjectState(                position=np.array(pos),                orientation=np.array(orn),                linear_velocity=np.array(lin_vel),                angular_velocity=np.array(ang_vel)            )
        elif obj_id in self._fallback_bodies:
            return self._fallback_bodies[obj_id].get_state()
        else:
            return ObjectState()
    def set_state(self, obj_id: str, state: ObjectState) -> None:
        if PYBULLET_AVAILABLE and obj_id in self._pybullet_ids:
            body_id = self._pybullet_ids[obj_id]
            p.resetBasePositionAndOrientation(                body_id,                state.position.tolist(),                state.orientation.tolist()            )
            p.resetBaseVelocity(                body_id,                linearVelocity=state.linear_velocity.tolist(),                angularVelocity=state.angular_velocity.tolist()            )
        elif obj_id in self._fallback_bodies:
            self._fallback_bodies[obj_id].set_state(state)
    def sync_real2sim(        self,        obj_id: str,        observed_pos_3d: np.ndarray,        observed_vel_3d: np.ndarray,        alpha: float = 0.45    ) -> None:
        current = self.get_state(obj_id)
        blended_pos = current.position + alpha * (observed_pos_3d - current.position)
        blended_vel = current.linear_velocity + alpha * (observed_vel_3d - current.linear_velocity)
        new_state = ObjectState(            position=blended_pos,            orientation=current.orientation,            linear_velocity=blended_vel,            angular_velocity=current.angular_velocity        )
        self.set_state(obj_id, new_state)
    def record_bounce(        self,        obj_id: str,        pre_vel: np.ndarray,        post_vel: np.ndarray    ) -> None:
        if obj_id in self._bounce_observations:
            self._bounce_observations[obj_id].append(                (pre_vel.copy(), post_vel.copy())            )
    def estimate_restitution(self, obj_id: str) -> Optional[float]:
        bounces = self._bounce_observations.get(obj_id, [])
        if len(bounces) < 2:
            return None
        cors = []
        for pre_v, post_v in bounces:
            if abs(pre_v[2]) > 0.5:                                
                cor = abs(post_v[2]) / abs(pre_v[2])
                if 0.1 < cor < 1.0:
                    cors.append(cor)
        if not cors:
            return None
        estimated = float(np.median(cors))
        if obj_id in self._object_params:
            self._object_params[obj_id].restitution = estimated
            if PYBULLET_AVAILABLE and obj_id in self._pybullet_ids:
                p.changeDynamics(                    self._pybullet_ids[obj_id], -1,                    restitution=estimated                )
        return estimated
    def get_all_object_ids(self) -> List[str]:
        if PYBULLET_AVAILABLE:
            return list(self._pybullet_ids.keys())
        return list(self._fallback_bodies.keys())
    def get_params(self, obj_id: str) -> Optional[ObjectParams]:
        return self._object_params.get(obj_id)
    def close(self) -> None:
        if PYBULLET_AVAILABLE and self.physics_client is not None:
            try:
                p.disconnect(self.physics_client)
            except Exception:
                pass
            self.physics_client = None
