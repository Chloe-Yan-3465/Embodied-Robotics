from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

try:
    from .. import libero_alignment_preview as alignment
except ImportError:  # Direct execution: python benchmark/control_smoke_test.py
    import libero_alignment_preview as alignment


ARM_JOINT_NAMES = tuple(f"joint{index}" for index in range(1, 8))
FINGER_JOINT_NAMES = ("finger_joint1", "finger_joint2")
ARM_ACTUATOR_NAMES = tuple(f"actuator{index}" for index in range(1, 8))
GRIPPER_ACTUATOR_NAME = "actuator8"

# The hand origin is at the palm. The finger bodies begin at local z=0.0584 m
# and their meshes extend about another 0.0539 m. This invisible site therefore
# represents the central pinch region near the fingertips, not link7/palm.
EEF_SITE_NAME = "benchmark_eef_site"
EEF_SITE_PARENT = "hand"
EEF_SITE_LOCAL_POS = np.array([0.0, 0.0, 0.1034], dtype=np.float64)


def _name_id(model: mujoco.MjModel, object_type: mujoco.mjtObj, name: str) -> int:
    identifier = mujoco.mj_name2id(model, object_type, name)
    if identifier < 0:
        raise KeyError(f"Missing {object_type.name}: {name}")
    return identifier


def build_control_scene_xml() -> str:
    """Extend the frozen Benchmark v1 scene in memory with one invisible site."""
    frozen_xml, _ = alignment.build_scene_xml()
    root = ET.fromstring(frozen_xml)
    hand = root.find(f".//body[@name='{EEF_SITE_PARENT}']")
    if hand is None:
        raise RuntimeError(f"Frozen scene is missing body {EEF_SITE_PARENT!r}")
    if root.find(f".//site[@name='{EEF_SITE_NAME}']") is not None:
        raise RuntimeError(f"Frozen scene already contains site {EEF_SITE_NAME!r}")
    ET.SubElement(
        hand,
        "site",
        {
            "name": EEF_SITE_NAME,
            "pos": alignment.vector_text(EEF_SITE_LOCAL_POS),
            "quat": "1 0 0 0",
            "type": "sphere",
            "size": "0.003",
            "rgba": "0 0 0 0",
            "group": "5",
        },
    )
    return ET.tostring(root, encoding="unicode")


class BenchmarkScene:
    """Frozen scene plus named state, control, and raw-observation helpers."""

    def __init__(self, *, scene_xml: str | None = None) -> None:
        xml = build_control_scene_xml() if scene_xml is None else scene_xml
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.eef_site_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, EEF_SITE_NAME
        )
        self.arm_joint_ids = np.array(
            [
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in ARM_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self.finger_joint_ids = np.array(
            [
                _name_id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                for name in FINGER_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self.arm_qpos_addresses = self.model.jnt_qposadr[
            self.arm_joint_ids
        ].astype(np.int32)
        self.arm_dof_addresses = self.model.jnt_dofadr[
            self.arm_joint_ids
        ].astype(np.int32)
        self.finger_qpos_addresses = self.model.jnt_qposadr[
            self.finger_joint_ids
        ].astype(np.int32)
        self.arm_joint_limits = self.model.jnt_range[
            self.arm_joint_ids
        ].copy()
        self.arm_actuator_ids = np.array(
            [
                _name_id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                for name in ARM_ACTUATOR_NAMES
            ],
            dtype=np.int32,
        )
        self.gripper_actuator_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, GRIPPER_ACTUATOR_NAME
        )
        self.gripper_close_control = float(
            self.model.actuator_ctrlrange[self.gripper_actuator_id, 0]
        )
        self.gripper_open_control = float(
            self.model.actuator_ctrlrange[self.gripper_actuator_id, 1]
        )
        self._renderer: mujoco.Renderer | None = None
        self.scene_option = mujoco.MjvOption()
        self.scene_option.geomgroup[:] = 0
        self.scene_option.geomgroup[0] = 1
        self.scene_option.geomgroup[1] = 1
        self.scene_option.geomgroup[2] = 1
        self.scene_option.sitegroup[5] = 0
        self._validate_model_contract()
        self.reset()

    def _validate_model_contract(self) -> None:
        if not np.isclose(self.model.opt.timestep, 0.002):
            raise RuntimeError(
                f"Unexpected Menagerie timestep: {self.model.opt.timestep}"
            )
        for joint_id, actuator_id in zip(
            self.arm_joint_ids, self.arm_actuator_ids, strict=True
        ):
            if self.model.actuator_trntype[actuator_id] != mujoco.mjtTrn.mjTRN_JOINT:
                raise RuntimeError("Arm actuator is not a joint transmission")
            if int(self.model.actuator_trnid[actuator_id, 0]) != int(joint_id):
                raise RuntimeError("Arm actuator/joint mapping mismatch")
        if self.model.actuator_trntype[
            self.gripper_actuator_id
        ] != mujoco.mjtTrn.mjTRN_TENDON:
            raise RuntimeError("Gripper actuator is not the Menagerie tendon actuator")
        if not np.array_equal(
            self.model.actuator_ctrlrange[self.gripper_actuator_id],
            np.array([0.0, 255.0]),
        ):
            raise RuntimeError("Unexpected Menagerie gripper control range")
        if self.scene_option.geomgroup[3] != 0:
            raise RuntimeError("Panda collision group 3 must remain hidden")

        agent_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, "agentview"
        )
        wrist_id = _name_id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, "eye_in_hand"
        )
        expected_agent_quat = alignment.AGENTVIEW_QUAT / np.linalg.norm(
            alignment.AGENTVIEW_QUAT
        )
        if not np.allclose(
            self.model.cam_pos[agent_id], alignment.AGENTVIEW_POS, atol=1e-12
        ) or not np.allclose(
            self.model.cam_quat[agent_id], expected_agent_quat, atol=1e-12
        ):
            raise RuntimeError("Frozen agentview camera changed")
        if not np.allclose(
            self.model.cam_pos[wrist_id], alignment.WRIST_CAMERA_POS, atol=1e-12
        ) or not np.allclose(
            self.model.cam_quat[wrist_id], alignment.WRIST_CAMERA_QUAT, atol=1e-12
        ):
            raise RuntimeError("Frozen eye-in-hand camera changed")

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos_addresses] = alignment.PANDA_ARM_QPOS
        self.data.qpos[self.finger_qpos_addresses] = alignment.OPEN_FINGER_QPOS
        self.data.ctrl[self.arm_actuator_ids] = alignment.PANDA_ARM_QPOS
        self.data.ctrl[self.gripper_actuator_id] = self.gripper_open_control
        mujoco.mj_forward(self.model, self.data)

    def arm_qpos(self) -> np.ndarray:
        return self.data.qpos[self.arm_qpos_addresses].copy()

    def finger_qpos(self) -> np.ndarray:
        return self.data.qpos[self.finger_qpos_addresses].copy()

    def proprio_state(self) -> np.ndarray:
        state = np.concatenate([self.arm_qpos(), self.finger_qpos()]).astype(
            np.float64, copy=False
        )
        if state.shape != (9,):
            raise RuntimeError(f"Expected 9D proprio state, got {state.shape}")
        return state

    def eef_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            self.data.site_xpos[self.eef_site_id].copy(),
            self.data.site_xmat[self.eef_site_id].reshape(3, 3).copy(),
        )

    def set_arm_control_targets(self, targets: np.ndarray) -> None:
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (7,) or not np.isfinite(targets).all():
            raise ValueError("Arm targets must be finite with shape (7,)")
        clipped = np.clip(
            targets,
            self.arm_joint_limits[:, 0],
            self.arm_joint_limits[:, 1],
        )
        self.data.ctrl[self.arm_actuator_ids] = clipped

    def set_gripper_control(self, target: float) -> None:
        self.data.ctrl[self.gripper_actuator_id] = np.clip(
            target, self.gripper_close_control, self.gripper_open_control
        )

    def observe(self) -> dict[str, np.ndarray]:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model,
                height=alignment.IMAGE_SIZE,
                width=alignment.IMAGE_SIZE,
            )
        base_rgb = alignment.render_camera(
            self._renderer,
            self.data,
            "agentview",
            self.scene_option,
        )
        wrist_rgb = alignment.render_camera(
            self._renderer,
            self.data,
            "eye_in_hand",
            self.scene_option,
        )
        observation = {
            "base_rgb": base_rgb,
            "wrist_rgb": wrist_rgb,
            "state": self.proprio_state(),
        }
        if base_rgb.dtype != np.uint8 or wrist_rgb.dtype != np.uint8:
            raise RuntimeError("Observation cameras must return uint8 RGB")
        return observation

    def joint_limits_respected(self, tolerance: float = 1e-8) -> bool:
        qpos = self.arm_qpos()
        return bool(
            np.all(qpos >= self.arm_joint_limits[:, 0] - tolerance)
            and np.all(qpos <= self.arm_joint_limits[:, 1] + tolerance)
        )

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self) -> "BenchmarkScene":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
