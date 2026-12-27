from __future__ import annotations

import mujoco
import numpy as np
from dm_control import mjcf

from ocbench import lie
from ocbench.envs.block_env import BlockEnv
from ocbench.envs.manipulation_env import ManipulationEnv


def _initialize_arm_at(env, effector_pos, yaw):
    effector_orientation = lie.SO3.from_z_radians(yaw) @ env._effector_down_rotation
    pinch_pose = lie.SE3.from_rotation_and_translation(effector_orientation, np.asarray(effector_pos))
    attachment_pose = pinch_pose @ env._T_pa
    qpos = env._ik.solve(
        pos=attachment_pose.translation(),
        quat=attachment_pose.rotation().wxyz,
        curr_qpos=env._home_qpos,
    )
    env._data.qpos[env._arm_joint_ids] = qpos
    mujoco.mj_forward(env._model, env._data)


class BlueBlockRelocationEnv(BlockEnv):
    """Single-block relocation with a visible target and mild reset jitter."""

    def __init__(self, **kwargs):
        # This center is 22.7 cm from the fixed target (the previous fixed
        # scene was 18.6 cm away), while retaining a clear view in all three
        # policy cameras.  The ranges are deliberately much smaller than the
        # upstream OCBench workspace randomization.
        self._block_center = np.array([0.30, -0.19, 0.03])
        self._block_xy_jitter = np.array([0.008, 0.008])
        self._block_yaw_jitter = np.deg2rad(5.0)
        self._arm_center = np.array([0.39, -0.08, 0.30])
        self._arm_position_jitter = np.array([0.003, 0.003, 0.002])
        self._arm_yaw_jitter = np.deg2rad(1.0)
        super().__init__(
            env_type="single",
            task_id=1,
            ob_type="pixels",
            control_timestep=0.02,
            visualize_info=False,
            lite=False,
            terminate_at_success=True,
            **kwargs,
        )

    def initialize_arm(self):
        position = self._arm_center + self.np_random.uniform(
            -self._arm_position_jitter, self._arm_position_jitter
        )
        yaw = self.np_random.uniform(-self._arm_yaw_jitter, self._arm_yaw_jitter)
        _initialize_arm_at(self, position, yaw)

    def _randomize_blocks(self):
        position = self._block_center.copy()
        position[:2] += self.np_random.uniform(-self._block_xy_jitter, self._block_xy_jitter)
        yaw = self.np_random.uniform(-self._block_yaw_jitter, self._block_yaw_jitter)
        self._data.joint("object_joint_0").qpos[:3] = position
        self._data.joint("object_joint_0").qpos[3:] = lie.SO3.from_z_radians(yaw).wxyz

    def post_step(self):
        super().post_step()
        if not self.cur_task_info.get("hide_targets", False):
            for geom_id in self._cube_target_geom_ids_list[0]:
                self._model.geom(geom_id).rgba[:3] = np.array([0.15, 0.85, 0.25])
                self._model.geom(geom_id).rgba[3] = 0.42


class DrawerOpeningEnv(ManipulationEnv):
    """Independent, unlocked drawer-opening task with pixel observations."""

    def __init__(self, **kwargs):
        self._drawer_slide_min = -0.16
        self._drawer_slide_max = 0.0
        self._drawer_open_threshold = -0.12
        self._drawer_base_jitter = np.array([0.005, 0.005, 0.0])
        self._arm_center = np.array([0.43, -0.20, 0.30])
        self._arm_position_jitter = np.array([0.003, 0.003, 0.002])
        self._arm_yaw_jitter = np.deg2rad(1.0)
        super().__init__(
            ob_type="pixels",
            task_id=1,
            control_timestep=0.02,
            visualize_info=False,
            lite=True,
            terminate_at_success=True,
            **kwargs,
        )
        self._arm_sampling_bounds = np.array([[0.27, -0.28, 0.22], [0.52, 0.12, 0.33]])

    def initialize_arm(self):
        position = self._arm_center + self.np_random.uniform(
            -self._arm_position_jitter, self._arm_position_jitter
        )
        yaw = self.np_random.uniform(-self._arm_yaw_jitter, self._arm_yaw_jitter)
        _initialize_arm_at(self, position, yaw)

    def set_tasks(self):
        self.task_infos = [dict(task_name="drawer_open", goal=dict(drawer_pos=self._drawer_slide_min))]

    def add_objects(self, arena_mjcf):
        drawer_mjcf = mjcf.from_path((self._desc_dir / "drawer.xml").as_posix())
        arena_mjcf.include_copy(drawer_mjcf)
        cameras = {
            "front": dict(
                pos=(1.447, 0.0, 1.069),
                xyaxes=(0.0, 1.0, 0.0, -0.627, 0.0, 0.779),
            ),
            "front_pixels": dict(
                pos=(0.905, 0.0, 0.762),
                xyaxes=(0.0, 1.0, 0.0, -0.771, 0.0, 0.637),
            ),
            "side": dict(
                pos=(1.294, 0.572, 1.069),
                xyaxes=(-0.5, 0.866, 0.0, -0.543, -0.314, 0.779),
            ),
        }
        for name, camera_kwargs in cameras.items():
            arena_mjcf.worldbody.add("camera", name=name, **camera_kwargs)

    def post_compilation_objects(self):
        self._drawer_site_id = self._model.site("drawer_handle_center").id
        self._drawer_target_site_id = self._model.site("drawer_handle_center_target").id
        self._drawer_base_body_id = self._model.body("drawer_base").id
        self._drawer_base_mocap_id = self._model.body_mocapid[self._drawer_base_body_id]
        self._nominal_drawer_base_pos = self._model.body_pos[self._drawer_base_body_id].copy()
        self._nominal_drawer_base_quat = self._model.body_quat[self._drawer_base_body_id].copy()

    def initialize_episode(self):
        self._data.qpos[self._arm_joint_ids] = self._home_qpos
        mujoco.mj_kinematics(self._model, self._data)

        jitter = self.np_random.uniform(-self._drawer_base_jitter, self._drawer_base_jitter)
        self._data.mocap_pos[self._drawer_base_mocap_id] = self._nominal_drawer_base_pos + jitter
        self._data.mocap_quat[self._drawer_base_mocap_id] = self._nominal_drawer_base_quat
        initial_slide = 0.0
        self._data.joint("drawer_slide").qpos[0] = initial_slide
        self._model.site("drawer_handle_center_target").pos[1] = self._drawer_slide_min
        mujoco.mj_forward(self._model, self._data)

        self.initialize_arm()
        self._data.joint("drawer_slide").qpos[0] = initial_slide
        self.pre_step()
        mujoco.mj_forward(self._model, self._data)
        self.post_step()
        self._success = False

    def post_step(self):
        drawer_pos = float(self._data.joint("drawer_slide").qpos[0])
        finite = np.isfinite(self._data.qpos).all() and np.isfinite(self._data.qvel).all()
        self._healthy = bool(finite and self._drawer_slide_min - 0.03 <= drawer_pos <= self._drawer_slide_max + 0.03)
        self._success = bool(self._healthy and drawer_pos <= self._drawer_open_threshold)

    def add_object_info(self, ob_info):
        handle_rotation = lie.SO3.from_matrix(self._data.site_xmat[self._drawer_site_id].reshape(3, 3))
        ob_info["privileged/drawer_pos"] = self._data.joint("drawer_slide").qpos.copy()
        ob_info["privileged/drawer_vel"] = self._data.joint("drawer_slide").qvel.copy()
        ob_info["privileged/drawer_handle_pos"] = self._data.site_xpos[self._drawer_site_id].copy()
        ob_info["privileged/drawer_handle_yaw"] = np.array([handle_rotation.compute_yaw_radians()])
        ob_info["privileged/drawer_target_handle_pos"] = self._data.site_xpos[self._drawer_target_site_id].copy()
