from __future__ import annotations

import numpy as np

from ocbench.oracles.controllers.block import BlockController
from ocbench.oracles.primitives.cube import CubePrimitive
from ocbench.oracles.primitives.drawer import DrawerPrimitive


class CanonicalCubePrimitive(CubePrimitive):
    """A fixed vertical pick-and-place trajectory without retries or path noise."""

    def __init__(self, env, segment_dt=1.0):
        super().__init__(env=env, segment_dt=segment_dt, target_peak_xyz_speed=0.22)
        self._max_pick_retries = 0
        self._tilt_randomization = False

    def compute_keyframes(self, plan_input):
        block_initial = self.shortest_yaw(
            eff_yaw=self.get_yaw(plan_input["effector_initial"]),
            obj_yaw=self.get_yaw(plan_input["block_initial"]),
            translation=plan_input["block_initial"].translation(),
        )
        grasp_yaw = self.get_yaw(block_initial)
        source = block_initial.translation().copy()
        goal = plan_input["block_goal"].translation().copy()
        grasp = self.to_pose(source + np.array([0.0, 0.0, -0.002]), grasp_yaw)
        place = self.to_pose(goal + np.array([0.0, 0.0, 0.002]), grasp_yaw)
        lift_height = max(source[2], goal[2]) + 0.16
        midpoint = 0.5 * (source + goal)
        midpoint[2] = lift_height + 0.03

        poses = {
            "initial": plan_input["effector_initial"],
            "prepick": self.to_pose(np.array([source[0], source[1], lift_height]), grasp_yaw),
            "pick_start": grasp,
            "pick_end": grasp,
            "pick_hold": grasp,
            "postpick": self.to_pose(np.array([source[0], source[1], lift_height]), grasp_yaw),
            "carry": self.to_pose(midpoint, grasp_yaw),
            "preplace": self.to_pose(np.array([goal[0], goal[1], lift_height]), grasp_yaw),
            "place_start": place,
            "place_end": place,
            "postplace": self.to_pose(np.array([goal[0], goal[1], lift_height]), grasp_yaw),
            "final": plan_input["effector_initial"],
        }
        dt = self._dt
        times = {
            "initial": 0.0,
            "prepick": 1.0 * dt,
            "pick_start": 2.0 * dt,
            "pick_end": 2.6 * dt,
            "pick_hold": 2.9 * dt,
            "postpick": 3.9 * dt,
            "carry": 4.9 * dt,
            "preplace": 5.9 * dt,
            "place_start": 6.9 * dt,
            "place_end": 7.5 * dt,
            "postplace": 8.5 * dt,
            "final": 9.5 * dt,
        }
        grasps = {name: 0.0 for name in times}
        for name in ("pick_end", "pick_hold", "postpick", "carry", "preplace", "place_start"):
            grasps[name] = 1.0
        times = self._smooth_keyframe_times(times, poses)
        self._gates = [
            self.gate(times["prepick"], poses["prepick"], pos_tol=0.025),
            self.gate(times["pick_start"], poses["pick_start"], pos_tol=0.018),
            self.gate(times["preplace"], poses["preplace"], pos_tol=0.025),
        ]
        self._vertical_phases = [
            dict(start=times[start], end=times[end], xy_curve=np.zeros((2, 2)))
            for start, end in (
                ("prepick", "pick_start"),
                ("pick_hold", "postpick"),
                ("preplace", "place_start"),
                ("place_end", "postplace"),
            )
        ]
        return times, poses, grasps


class StableBlockController(BlockController):
    """Upstream block expert without mistakes, speed variation, or tilt variation."""

    def __init__(self, env):
        super().__init__(env=env, p_mistake=0.0, speed_profile=(1.0,), max_subgoal_steps=1250)

    def reset(self, ob, info, transition_idx=0):
        self._reset_episode_state(transition_idx)
        self._stack_anywhere_goal_xyzs = None
        self._agent = CanonicalCubePrimitive(env=self._env, segment_dt=self._segment_dt)
        self._goal_order = np.arange(self._env.unwrapped._num_cubes)
        self._reset_active(ob, info, transition_idx)
        self._quality_source_z = float(info["privileged/block_0_pos"][2])
        self._quality_lifted = False
        self._quality_dropped = False

    def update_quality(self, info, success):
        block_z = float(info["privileged/block_0_pos"][2])
        if block_z >= self._quality_source_z + 0.025:
            self._quality_lifted = True
        if self._quality_lifted and not success and block_z < self._quality_source_z + 0.015:
            self._quality_dropped = True

    def quality_report(self, success):
        retries = 0 if self._agent is None else self._agent._num_pick_retries
        clean = bool(success and self._quality_lifted and not self._quality_dropped and retries == 0)
        return {
            "clean": clean,
            "lifted": self._quality_lifted,
            "premature_drop": self._quality_dropped,
            "pick_retries": retries,
        }


class CanonicalDrawerPrimitive(DrawerPrimitive):
    """A fixed approach, grasp, and straight pull using the upstream primitive machinery."""

    def __init__(self, env, segment_dt=1.0):
        super().__init__(env=env, segment_dt=segment_dt, target_peak_xyz_speed=0.20)
        self._tilt_randomization = False

    def compute_keyframes(self, plan_input):
        initial = self.shortest_yaw(
            eff_yaw=self.get_yaw(plan_input["effector_initial"]),
            obj_yaw=self.get_yaw(plan_input["drawer_initial"]),
            translation=plan_input["drawer_initial"].translation(),
            n=2,
        )
        yaw = self.get_yaw(initial)
        start = initial.translation().copy()
        goal = plan_input["drawer_goal"].translation().copy()
        midpoint = 0.5 * (start + goal)
        poses = {
            "initial": plan_input["effector_initial"],
            "approach": self.to_pose(start + np.array([0.0, 0.0, 0.11]), yaw),
            "grasp_start": self.to_pose(start, yaw),
            "grasp_end": self.to_pose(start, yaw),
            "pull_midpoint": self.to_pose(midpoint, yaw),
            "move": self.to_pose(goal, yaw),
            "release": self.to_pose(goal, yaw),
            "clearance": self.to_pose(goal + np.array([0.0, 0.0, 0.11]), yaw),
            "final": plan_input["effector_initial"],
        }
        dt = self._dt
        times = {
            "initial": 0.0,
            "approach": 1.0 * dt,
            "grasp_start": 1.8 * dt,
            "grasp_end": 2.4 * dt,
            "pull_midpoint": 3.2 * dt,
            "move": 4.0 * dt,
            "release": 4.4 * dt,
            "clearance": 5.2 * dt,
            "final": 6.2 * dt,
        }
        grasps = {name: 0.0 for name in times}
        for name in ("grasp_end", "pull_midpoint", "move"):
            grasps[name] = 1.0
        times = self._smooth_keyframe_times(times, poses)
        self._gates = [
            self.gate(times["approach"], poses["approach"], pos_tol=0.025),
            self.gate(times["grasp_start"], poses["grasp_start"], pos_tol=0.018),
        ]
        return times, poses, grasps


class DrawerOpeningController:
    """A single-subtask controller that delegates motion to OCBench DrawerPrimitive."""

    def __init__(self, env):
        self._env = env
        self._agent = None

    @property
    def done(self):
        return self._agent is None or self._agent.done

    def reset(self, ob, info, transition_idx=0):
        del transition_idx
        self._agent = CanonicalDrawerPrimitive(env=self._env, segment_dt=1.0)
        target = {"drawer_handle_pos": info["privileged/drawer_target_handle_pos"].copy()}
        self._agent.reset(ob, info, target)
        self._quality_initial_pos = float(info["privileged/drawer_pos"][0])
        self._quality_min_pos = self._quality_initial_pos
        self._quality_progressed = False
        self._quality_reversed = False

    def select_action(self, ob, info, transition_idx=None):
        del transition_idx
        if self._agent is None or self._agent.done:
            return np.zeros(self._env.action_space.shape, dtype=np.float32)
        return self._agent.select_action(ob, info)

    def finish_episode(self, end_idx, info):
        del end_idx, info

    def update_quality(self, info, success):
        del success
        position = float(info["privileged/drawer_pos"][0])
        self._quality_min_pos = min(self._quality_min_pos, position)
        if position <= self._quality_initial_pos - 0.02:
            self._quality_progressed = True
        if self._quality_progressed and position > self._quality_min_pos + 0.01:
            self._quality_reversed = True

    def quality_report(self, success):
        return {
            "clean": bool(success and self._quality_progressed and not self._quality_reversed),
            "drawer_progressed": self._quality_progressed,
            "drawer_reversed": self._quality_reversed,
        }
