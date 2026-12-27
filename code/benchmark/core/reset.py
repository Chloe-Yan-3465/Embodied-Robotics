from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import mujoco
import numpy as np

from .objects import ObjectSpawn
from .scene import BenchmarkScene


DEFAULT_SETTLE_SECONDS = 0.4


@dataclass(frozen=True)
class DynamicObjectState:
    position: np.ndarray
    quaternion_wxyz: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "position": self.position.tolist(),
            "quaternion_wxyz": self.quaternion_wxyz.tolist(),
            "linear_velocity": self.linear_velocity.tolist(),
            "angular_velocity": self.angular_velocity.tolist(),
        }


@dataclass(frozen=True)
class ResetResult:
    seed: int
    settle_seconds: float
    settle_steps: int
    configured_arm_qpos: np.ndarray
    configured_finger_qpos: np.ndarray
    configured_objects: dict[str, DynamicObjectState]
    settled_objects: dict[str, DynamicObjectState]

    def to_dict(self) -> dict[str, object]:
        return {
            "seed": self.seed,
            "settle_seconds": self.settle_seconds,
            "settle_steps": self.settle_steps,
            "configured_arm_qpos": self.configured_arm_qpos.tolist(),
            "configured_finger_qpos": self.configured_finger_qpos.tolist(),
            "configured_objects": {
                name: state.to_dict()
                for name, state in self.configured_objects.items()
            },
            "settled_objects": {
                name: state.to_dict()
                for name, state in self.settled_objects.items()
            },
        }


@dataclass(frozen=True)
class _FreeJointAddresses:
    qpos: int
    dof: int


class ResetManager:
    """Central deterministic reset for the frozen robot and active objects."""

    def __init__(
        self,
        scene: BenchmarkScene,
        spawns: Sequence[ObjectSpawn],
        *,
        seed: int = 0,
        settle_seconds: float = DEFAULT_SETTLE_SECONDS,
    ) -> None:
        if seed < 0:
            raise ValueError("Reset seed must be nonnegative")
        if settle_seconds < 0.0:
            raise ValueError("Settle duration must be nonnegative")
        timestep = float(scene.model.opt.timestep)
        settle_steps = int(round(settle_seconds / timestep))
        actual_settle_seconds = settle_steps * timestep
        if not np.isclose(
            settle_seconds, actual_settle_seconds, rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                "Settle duration must be an integer multiple of the physics timestep"
            )
        self.scene = scene
        self.spawns = tuple(spawns)
        self.seed = int(seed)
        self.settle_seconds = actual_settle_seconds
        self.settle_steps = settle_steps
        self.rng = np.random.default_rng(self.seed)
        self._addresses: dict[str, _FreeJointAddresses] = {}
        for spawn in self.spawns:
            if not spawn.dynamic:
                continue
            instance = spawn.resolved_instance_name
            joint_name = f"{instance}_freejoint"
            joint_id = mujoco.mj_name2id(
                scene.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
            )
            if joint_id < 0:
                raise KeyError(f"Missing dynamic object free joint: {joint_name}")
            if scene.model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_FREE:
                raise RuntimeError(f"Object joint is not free: {joint_name}")
            self._addresses[instance] = _FreeJointAddresses(
                qpos=int(scene.model.jnt_qposadr[joint_id]),
                dof=int(scene.model.jnt_dofadr[joint_id]),
            )
        self.last_result: ResetResult | None = None

    def dynamic_object_state(self, instance_name: str) -> DynamicObjectState:
        addresses = self._addresses.get(instance_name)
        if addresses is None:
            raise KeyError(f"No dynamic object named {instance_name!r}")
        qpos = self.scene.data.qpos[addresses.qpos : addresses.qpos + 7]
        qvel = self.scene.data.qvel[addresses.dof : addresses.dof + 6]
        return DynamicObjectState(
            position=qpos[:3].copy(),
            quaternion_wxyz=qpos[3:7].copy(),
            linear_velocity=qvel[:3].copy(),
            angular_velocity=qvel[3:6].copy(),
        )

    def all_dynamic_object_states(self) -> dict[str, DynamicObjectState]:
        return {
            instance: self.dynamic_object_state(instance)
            for instance in self._addresses
        }

    def reset(self, *, seed: int | None = None) -> ResetResult:
        if seed is not None:
            if seed < 0:
                raise ValueError("Reset seed must be nonnegative")
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        # mj_resetData clears all velocities, actuator state, contacts, and
        # solver warm-start state. BenchmarkScene.reset then restores the
        # accepted canonical arm/open-gripper qpos and synchronized controls.
        self.scene.reset()
        for spawn in self.spawns:
            if not spawn.dynamic:
                continue
            instance = spawn.resolved_instance_name
            addresses = self._addresses[instance]
            position = np.asarray(spawn.position, dtype=np.float64)
            quaternion = np.asarray(spawn.orientation_wxyz, dtype=np.float64)
            quaternion = quaternion / np.linalg.norm(quaternion)
            self.scene.data.qpos[addresses.qpos : addresses.qpos + 3] = position
            self.scene.data.qpos[addresses.qpos + 3 : addresses.qpos + 7] = quaternion
            self.scene.data.qvel[addresses.dof : addresses.dof + 6] = 0.0
        mujoco.mj_forward(self.scene.model, self.scene.data)
        configured_arm_qpos = self.scene.arm_qpos()
        configured_finger_qpos = self.scene.finger_qpos()
        configured = self.all_dynamic_object_states()

        # These are raw physics steps, not policy/controller actions.
        for _ in range(self.settle_steps):
            mujoco.mj_step(self.scene.model, self.scene.data)
        settled = self.all_dynamic_object_states()
        result = ResetResult(
            seed=self.seed,
            settle_seconds=self.settle_seconds,
            settle_steps=self.settle_steps,
            configured_arm_qpos=configured_arm_qpos,
            configured_finger_qpos=configured_finger_qpos,
            configured_objects=configured,
            settled_objects=settled,
        )
        self.last_result = result
        return result
