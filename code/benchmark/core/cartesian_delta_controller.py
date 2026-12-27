from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .scene import BenchmarkScene


POLICY_FREQUENCY_HZ = 20.0
POSITION_SCALE_METRES = 0.05
ROTATION_SCALE_RADIANS = 0.5

# Broad safety bounds around the accepted table workspace. The canonical EEF
# reset is approximately (-0.209, 0, 1.179), well inside these limits.
WORKSPACE_MIN = np.array([-0.50, -0.50, 0.95], dtype=np.float64)
WORKSPACE_MAX = np.array([0.45, 0.50, 1.55], dtype=np.float64)


def axis_angle_to_matrix(rotation_vector: np.ndarray) -> np.ndarray:
    rotation_vector = np.asarray(rotation_vector, dtype=np.float64)
    angle = float(np.linalg.norm(rotation_vector))
    if angle < 1e-12:
        skew = np.array(
            [
                [0.0, -rotation_vector[2], rotation_vector[1]],
                [rotation_vector[2], 0.0, -rotation_vector[0]],
                [-rotation_vector[1], rotation_vector[0], 0.0],
            ]
        )
        return np.eye(3) + skew
    axis = rotation_vector / angle
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return (
        np.eye(3) * np.cos(angle)
        + (1.0 - np.cos(angle)) * np.outer(axis, axis)
        + np.sin(angle) * skew
    )


def rotation_error_world(
    target_rotation: np.ndarray, current_rotation: np.ndarray
) -> np.ndarray:
    """Return log(R_target R_current^T) as a WORLD-frame rotation vector."""
    relative = target_rotation @ current_rotation.T
    cosine = float(np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))
    vector = 0.5 * np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ]
    )
    sine = float(np.linalg.norm(vector))
    if sine < 1e-12:
        return vector
    angle = float(np.arctan2(sine, cosine))
    return vector * (angle / sine)


def matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    quaternion = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation).reshape(-1))
    return quaternion


@dataclass(frozen=True)
class Pose:
    position: np.ndarray
    rotation: np.ndarray

    @property
    def quaternion(self) -> np.ndarray:
        return matrix_to_quaternion(self.rotation)

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "position": self.position.tolist(),
            "quaternion_wxyz": self.quaternion.tolist(),
        }


@dataclass(frozen=True)
class IKResult:
    joint_targets: np.ndarray
    iterations: int
    converged: bool
    scratch_position_error: float
    scratch_orientation_error: float

    def to_dict(self) -> dict[str, object]:
        return {
            "joint_targets": self.joint_targets.tolist(),
            "iterations": self.iterations,
            "converged": self.converged,
            "scratch_position_error": self.scratch_position_error,
            "scratch_orientation_error": self.scratch_orientation_error,
        }


@dataclass(frozen=True)
class ControlStepResult:
    requested_action: np.ndarray
    clipped_action: np.ndarray
    desired_pose: Pose
    before_pose: Pose
    after_pose: Pose
    actual_position_delta: np.ndarray
    actual_rotation_delta_world: np.ndarray
    position_error: float
    orientation_error: float
    arm_qpos: np.ndarray
    finger_qpos: np.ndarray
    gripper_control_target: float
    ik: IKResult
    finite: bool
    joint_limits_respected: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "requested_action": self.requested_action.tolist(),
            "clipped_action": self.clipped_action.tolist(),
            "desired_eef_pose": self.desired_pose.to_dict(),
            "actual_eef_pose_before": self.before_pose.to_dict(),
            "actual_eef_pose_after": self.after_pose.to_dict(),
            "actual_position_delta": self.actual_position_delta.tolist(),
            "actual_rotation_delta_world": self.actual_rotation_delta_world.tolist(),
            "position_error": self.position_error,
            "orientation_error": self.orientation_error,
            "arm_qpos": self.arm_qpos.tolist(),
            "finger_qpos": self.finger_qpos.tolist(),
            "gripper_control_target": self.gripper_control_target,
            "ik": self.ik.to_dict(),
            "finite": self.finite,
            "joint_limits_respected": self.joint_limits_respected,
        }


class CartesianDeltaController:
    """OSC-like world-frame Cartesian deltas implemented through DLS IK.

    This is deliberately not a torque-level operational-space controller.
    IK is solved on scratch MjData, and the live simulation moves only through
    the Menagerie joint-position actuators during normal physics steps.
    """

    def __init__(
        self,
        scene: BenchmarkScene,
        *,
        damping: float = 0.05,
        max_ik_iterations: int = 80,
        max_joint_update: float = 0.15,
        position_tolerance: float = 1e-5,
        orientation_tolerance: float = 1e-4,
    ) -> None:
        if damping <= 0.0 or max_ik_iterations <= 0 or max_joint_update <= 0.0:
            raise ValueError("IK damping, iterations, and joint update must be positive")
        self.scene = scene
        self.damping = float(damping)
        self.max_ik_iterations = int(max_ik_iterations)
        self.max_joint_update = float(max_joint_update)
        self.position_tolerance = float(position_tolerance)
        self.orientation_tolerance = float(orientation_tolerance)
        self.policy_frequency_hz = POLICY_FREQUENCY_HZ
        self.policy_dt = 1.0 / self.policy_frequency_hz
        ratio = self.policy_dt / float(scene.model.opt.timestep)
        self.physics_substeps = int(round(ratio))
        self.actual_policy_dt = self.physics_substeps * float(scene.model.opt.timestep)
        if self.physics_substeps <= 0 or not np.isclose(
            self.actual_policy_dt, self.policy_dt, rtol=0.0, atol=1e-12
        ):
            raise RuntimeError(
                "20 Hz is not an integer multiple of the model timestep: "
                f"policy_dt={self.policy_dt}, timestep={scene.model.opt.timestep}"
            )
        self._ik_data = mujoco.MjData(scene.model)
        self._jacobian_position = np.zeros((3, scene.model.nv), dtype=np.float64)
        self._jacobian_rotation = np.zeros((3, scene.model.nv), dtype=np.float64)
        self._gripper_control_target = scene.gripper_open_control
        self.reset_target()

    def reset_target(self) -> None:
        position, rotation = self.scene.eef_pose()
        self.target_position = position
        self.target_rotation = rotation
        self._gripper_control_target = self.scene.gripper_open_control

    @property
    def desired_pose(self) -> Pose:
        return Pose(self.target_position.copy(), self.target_rotation.copy())

    def _scratch_pose(self) -> Pose:
        return Pose(
            self._ik_data.site_xpos[self.scene.eef_site_id].copy(),
            self._ik_data.site_xmat[self.scene.eef_site_id]
            .reshape(3, 3)
            .copy(),
        )

    def _solve_ik(self) -> IKResult:
        model = self.scene.model
        self._ik_data.qpos[:] = self.scene.data.qpos
        self._ik_data.qvel[:] = 0.0
        mujoco.mj_forward(model, self._ik_data)
        converged = False
        position_error_norm = float("inf")
        orientation_error_norm = float("inf")
        iterations = 0

        for iterations in range(1, self.max_ik_iterations + 1):
            pose = self._scratch_pose()
            position_error = self.target_position - pose.position
            orientation_error = rotation_error_world(
                self.target_rotation, pose.rotation
            )
            position_error_norm = float(np.linalg.norm(position_error))
            orientation_error_norm = float(np.linalg.norm(orientation_error))
            if (
                position_error_norm <= self.position_tolerance
                and orientation_error_norm <= self.orientation_tolerance
            ):
                converged = True
                break

            self._jacobian_position.fill(0.0)
            self._jacobian_rotation.fill(0.0)
            mujoco.mj_jacSite(
                model,
                self._ik_data,
                self._jacobian_position,
                self._jacobian_rotation,
                self.scene.eef_site_id,
            )
            jacobian = np.vstack(
                [
                    self._jacobian_position[:, self.scene.arm_dof_addresses],
                    self._jacobian_rotation[:, self.scene.arm_dof_addresses],
                ]
            )
            error = np.concatenate([position_error, orientation_error])
            regularized = (
                jacobian @ jacobian.T
                + (self.damping**2) * np.eye(6, dtype=np.float64)
            )
            joint_update = jacobian.T @ np.linalg.solve(regularized, error)
            largest = float(np.max(np.abs(joint_update)))
            if largest > self.max_joint_update:
                joint_update *= self.max_joint_update / largest
            qpos = (
                self._ik_data.qpos[self.scene.arm_qpos_addresses]
                + joint_update
            )
            self._ik_data.qpos[self.scene.arm_qpos_addresses] = np.clip(
                qpos,
                self.scene.arm_joint_limits[:, 0],
                self.scene.arm_joint_limits[:, 1],
            )
            mujoco.mj_forward(model, self._ik_data)

        final_pose = self._scratch_pose()
        position_error_norm = float(
            np.linalg.norm(self.target_position - final_pose.position)
        )
        orientation_error_norm = float(
            np.linalg.norm(
                rotation_error_world(self.target_rotation, final_pose.rotation)
            )
        )
        converged = converged or (
            position_error_norm <= self.position_tolerance
            and orientation_error_norm <= self.orientation_tolerance
        )
        targets = self._ik_data.qpos[self.scene.arm_qpos_addresses].copy()
        if not np.isfinite(targets).all():
            raise FloatingPointError("IK produced non-finite joint targets")
        return IKResult(
            joint_targets=targets,
            iterations=iterations,
            converged=converged,
            scratch_position_error=position_error_norm,
            scratch_orientation_error=orientation_error_norm,
        )

    def step(self, action: np.ndarray) -> ControlStepResult:
        requested = np.asarray(action, dtype=np.float64)
        if requested.shape != (7,):
            raise ValueError(f"Expected action shape (7,), got {requested.shape}")
        if not np.isfinite(requested).all():
            raise ValueError("Action must be finite")
        clipped = np.clip(requested, -1.0, 1.0)
        before_position, before_rotation = self.scene.eef_pose()
        before_pose = Pose(before_position, before_rotation)

        self.target_position = np.clip(
            self.target_position
            + clipped[:3] * POSITION_SCALE_METRES,
            WORKSPACE_MIN,
            WORKSPACE_MAX,
        )
        world_rotation_increment = axis_angle_to_matrix(
            clipped[3:6] * ROTATION_SCALE_RADIANS
        )
        # Pre-multiplication makes the axis-angle increment WORLD-frame, which
        # is the intended OSC_POSE-like policy semantics.
        self.target_rotation = world_rotation_increment @ self.target_rotation

        # Prove the iterative IK solve never teleports the live simulation.
        # Only the separate scratch MjData may change before actuator commands.
        live_qpos_before_ik = self.scene.data.qpos.copy()
        ik_result = self._solve_ik()
        if not np.array_equal(self.scene.data.qpos, live_qpos_before_ik):
            raise RuntimeError("IK mutated live qpos instead of scratch data")
        self.scene.set_arm_control_targets(ik_result.joint_targets)
        if clipped[6] < 0.0:
            self._gripper_control_target = self.scene.gripper_open_control
        elif clipped[6] > 0.0:
            self._gripper_control_target = self.scene.gripper_close_control
        # Exactly zero is a neutral hold, avoiding an unintended gripper change.
        self.scene.set_gripper_control(self._gripper_control_target)

        for _ in range(self.physics_substeps):
            mujoco.mj_step(self.scene.model, self.scene.data)

        after_position, after_rotation = self.scene.eef_pose()
        after_pose = Pose(after_position, after_rotation)
        actual_position_delta = after_position - before_position
        actual_rotation_delta = rotation_error_world(
            after_rotation, before_rotation
        )
        position_error = float(
            np.linalg.norm(self.target_position - after_position)
        )
        orientation_error = float(
            np.linalg.norm(
                rotation_error_world(self.target_rotation, after_rotation)
            )
        )
        arm_qpos = self.scene.arm_qpos()
        finger_qpos = self.scene.finger_qpos()
        finite_arrays = (
            requested,
            clipped,
            self.target_position,
            self.target_rotation,
            before_position,
            before_rotation,
            after_position,
            after_rotation,
            actual_position_delta,
            actual_rotation_delta,
            arm_qpos,
            finger_qpos,
        )
        finite = bool(
            all(np.isfinite(array).all() for array in finite_arrays)
            and np.isfinite(position_error)
            and np.isfinite(orientation_error)
        )
        return ControlStepResult(
            requested_action=requested.copy(),
            clipped_action=clipped.copy(),
            desired_pose=self.desired_pose,
            before_pose=before_pose,
            after_pose=after_pose,
            actual_position_delta=actual_position_delta,
            actual_rotation_delta_world=actual_rotation_delta,
            position_error=position_error,
            orientation_error=orientation_error,
            arm_qpos=arm_qpos,
            finger_qpos=finger_qpos,
            gripper_control_target=self._gripper_control_target,
            ik=ik_result,
            finite=finite,
            joint_limits_respected=self.scene.joint_limits_respected(),
        )
