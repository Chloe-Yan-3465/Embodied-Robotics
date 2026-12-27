"""MuJoCo scene setup, joint servo commands, and the pick/place state machine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np

from .kinematics import GeometricIK


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda" / "stack_scene.xml"
)


@dataclass(frozen=True)
class StackConfig:
    cube_size: float = 0.040
    target_xy: tuple[float, float] = (0.500, 0.170)
    source_x: tuple[float, float] = (0.340, 0.520)
    source_y: tuple[float, float] = (-0.200, -0.060)
    minimum_cube_separation: float = 0.070
    open_width: float = 0.040
    # Command full closure. Contact with the 4 cm cube stops each finger near
    # 2 cm, and the remaining servo error supplies the physical pinch force.
    closed_width: float = 0.000
    approach_height: float = 0.200
    target_inner_half_extent: float = 0.035
    minimum_stacked_height_gap: float = 0.030
    stable_seconds: float = 0.60


@dataclass(frozen=True)
class TrialResult:
    seed: int
    success: bool
    projection_margin: float
    height_gap: float
    max_speed: float
    simulated_seconds: float
    reason: str


class StackExperiment:
    def __init__(
        self,
        config: StackConfig | None = None,
        render: bool = False,
        video_path: Path | None = None,
        camera: str = "overview",
        video_fps: int = 30,
    ):
        self.config = config or StackConfig()
        self.model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.data = mujoco.MjData(self.model)
        self.ik = GeometricIK()
        self.rotation = self.ik.top_down_rotation()
        self.render = render
        self.video_path = video_path
        self.camera = camera
        self.video_fps = video_fps
        self.viewer: Any = None
        self.renderer: Any = None
        self.video_writer: Any = None
        self.next_frame_time = 0.0

        self.arm_joints = [self.model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
        self.arm_dofs = [self.model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
        self.finger_joints = [
            self.model.joint("finger_joint1").qposadr[0],
            self.model.joint("finger_joint2").qposadr[0],
        ]
        self.cube_joints = [self.model.joint(f"cube{i}_free").qposadr[0] for i in range(2)]
        self.cube_dofs = [self.model.joint(f"cube{i}_free").dofadr[0] for i in range(2)]
        self.cube_bodies = [self.model.body(f"cube{i}").id for i in range(2)]
        self.hand_body = self.model.body("hand").id

        # Compensate robot-link gravity, but never cube gravity.  Increase pad
        # friction without changing the downloaded official mesh geometry.
        for name in [*(f"link{i}" for i in range(1, 8)), "hand", "left_finger", "right_finger"]:
            self.model.body_gravcomp[self.model.body(name).id] = 1.0
        finger_bodies = {self.model.body("left_finger").id, self.model.body("right_finger").id}
        for geom_id, body_id in enumerate(self.model.geom_bodyid):
            if int(body_id) in finger_bodies:
                self.model.geom_friction[geom_id] = (2.5, 0.03, 0.002)

        if self.video_path is not None:
            self._ensure_video()

    def reset(self, seed: int) -> list[np.ndarray]:
        mujoco.mj_resetData(self.model, self.data)
        rng = np.random.default_rng(seed)
        positions: list[np.ndarray] = []
        while len(positions) < 2:
            candidate = np.array(
                (
                    rng.uniform(*self.config.source_x),
                    rng.uniform(*self.config.source_y),
                    self.config.cube_size / 2.0 + 0.001,
                )
            )
            if all(np.linalg.norm(candidate[:2] - p[:2]) >= self.config.minimum_cube_separation for p in positions):
                positions.append(candidate)

        for i, position in enumerate(positions):
            adr = self.cube_joints[i]
            self.data.qpos[adr : adr + 3] = position
            self.data.qpos[adr + 3 : adr + 7] = (1.0, 0.0, 0.0, 0.0)

        home_tool = np.array((0.43, 0.0, 0.30))
        home_q = self.ik.solve(home_tool, self.rotation)
        self.data.qpos[self.arm_joints] = home_q
        self.data.qpos[self.finger_joints] = self.config.open_width
        self.data.ctrl[:7] = home_q
        self.data.ctrl[7] = self._grip_ctrl(self.config.open_width)
        mujoco.mj_forward(self.model, self.data)
        self.next_frame_time = 0.0
        self._ensure_viewer()
        self._hold(0.35, home_q, self.config.open_width)
        return [self.cube_position(i).copy() for i in range(2)]

    def run_trial(self, seed: int) -> TrialResult:
        self.reset(seed)
        started = float(self.data.time)
        q = self.arm_q.copy()

        # First cube becomes the base, second cube is placed one cube-height above it.
        for cube_index, level in ((0, 0), (1, 1)):
            cube = self.cube_position(cube_index).copy()
            grasp_z = self.config.cube_size / 2.0 + 0.003
            above_pick = np.array((cube[0], cube[1], self.config.approach_height))
            grasp = np.array((cube[0], cube[1], grasp_z))
            target_z = self.config.cube_size / 2.0 + level * self.config.cube_size + 0.002
            above_place = np.array((*self.config.target_xy, self.config.approach_height + level * 0.025))
            place = np.array((*self.config.target_xy, target_z))

            q = self._move_tool(q, above_pick, 1.15, self.config.open_width)
            q = self._move_tool(q, grasp, 0.85, self.config.open_width)
            self._hold(0.80, q, self.config.closed_width)
            q = self._move_tool(q, above_pick, 1.30, self.config.closed_width)
            q = self._move_tool(q, above_place, 1.60, self.config.closed_width)
            q = self._move_tool(q, place, 0.95, self.config.closed_width)
            self._hold(0.55, q, self.config.open_width)
            q = self._move_tool(q, above_place, 0.85, self.config.open_width)

        stable = self._hold(self.config.stable_seconds, q, self.config.open_width, check_stack=True)
        metrics = self._stack_metrics()
        success = stable and metrics[0] >= 0.0
        success = success and metrics[1] >= self.config.minimum_stacked_height_gap
        reason = "stack stable inside target" if success else self._failure_reason(stable, metrics)
        return TrialResult(
            seed=seed,
            success=success,
            projection_margin=metrics[0],
            height_gap=metrics[1],
            max_speed=metrics[2],
            simulated_seconds=float(self.data.time) - started,
            reason=reason,
        )

    @property
    def arm_q(self) -> np.ndarray:
        return self.data.qpos[self.arm_joints].copy()

    def cube_position(self, index: int) -> np.ndarray:
        return self.data.xpos[self.cube_bodies[index]]

    @property
    def tool_position(self) -> np.ndarray:
        hand_rotation = self.data.xmat[self.hand_body].reshape(3, 3)
        return self.data.xpos[self.hand_body] + hand_rotation @ np.array((0.0, 0.0, 0.1034))

    def _move_tool(self, start_q: np.ndarray, target: np.ndarray, duration: float, grip: float) -> np.ndarray:
        target_q = self.ik.solve(target, self.rotation, seed=start_q)
        steps = max(1, int(duration / self.model.opt.timestep))
        for step in range(steps):
            u = (step + 1) / steps
            blend = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            command = start_q + blend * (target_q - start_q)
            self._step(command, grip)
        return target_q

    def _hold(self, duration: float, q: np.ndarray, grip: float, check_stack: bool = False) -> bool:
        steps = max(1, int(duration / self.model.opt.timestep))
        stable = True
        for _ in range(steps):
            self._step(q, grip)
            if check_stack:
                metrics = self._stack_metrics()
                stable = stable and metrics[0] >= 0.0
                stable = stable and metrics[1] >= self.config.minimum_stacked_height_gap
        return stable

    def _step(self, q: np.ndarray, grip: float) -> None:
        self.data.ctrl[:7] = q
        self.data.ctrl[7] = self._grip_ctrl(grip)
        mujoco.mj_step(self.model, self.data)
        self._capture_video_frame()
        if self.viewer is not None:
            self.viewer.sync()
            time.sleep(float(self.model.opt.timestep))

    def _stack_metrics(self) -> tuple[float, float, float]:
        p0, p1 = self.cube_position(0).copy(), self.cube_position(1).copy()
        if p0[2] <= p1[2]:
            bottom, top = p0, p1
            order = (0, 1)
        else:
            bottom, top = p1, p0
            order = (1, 0)
        target = np.asarray(self.config.target_xy)
        half = self.config.cube_size / 2.0
        projection_margins = []
        for index in range(2):
            position = self.cube_position(index)
            rotation = self.data.xmat[self.cube_bodies[index]].reshape(3, 3)
            # Axis-aligned half extent of the complete 3-D cube projection.
            extent_xy = half * np.sum(np.abs(rotation[:2, :]), axis=1)
            boundary_use = np.abs(position[:2] - target) + extent_xy
            projection_margins.append(
                float(self.config.target_inner_half_extent - np.max(boundary_use))
            )
        projection_margin = min(projection_margins)
        height_gap = float(top[2] - bottom[2])
        speeds = []
        for index in order:
            adr = self.cube_dofs[index]
            speeds.append(float(np.linalg.norm(self.data.qvel[adr : adr + 3])))
        return projection_margin, height_gap, max(speeds)

    def _failure_reason(self, stable: bool, metrics: tuple[float, float, float]) -> str:
        if metrics[0] < 0.0:
            return "a cube projection crosses the target border"
        if metrics[1] < self.config.minimum_stacked_height_gap:
            return "top cube fell from the stack"
        if not stable:
            return "projection/stack stability was not maintained"
        return "success thresholds not met"

    def _ensure_viewer(self) -> None:
        if self.render and self.viewer is None:
            import mujoco.viewer

            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            self.viewer.cam.fixedcamid = self.model.camera(self.camera).id

    @staticmethod
    def _grip_ctrl(width: float) -> float:
        """Map one finger's 0--4 cm travel to the official 0--255 command."""
        return float(np.clip(width / 0.040 * 255.0, 0.0, 255.0))

    def _ensure_video(self) -> None:
        import imageio.v2 as imageio

        if self.camera not in ("overview", "front"):
            raise ValueError("camera must be 'overview' or 'front'")
        self.renderer = mujoco.Renderer(self.model, height=720, width=960)
        self.video_writer = imageio.get_writer(
            str(self.video_path), fps=self.video_fps, codec="libx264", quality=8,
            macro_block_size=1,
        )

    def _capture_video_frame(self) -> None:
        if self.renderer is None or self.data.time + 1e-9 < self.next_frame_time:
            return
        self.renderer.update_scene(self.data, camera=self.camera)
        self.video_writer.append_data(self.renderer.render())
        self.next_frame_time += 1.0 / self.video_fps

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self.video_writer is not None:
            self.video_writer.close()
            self.video_writer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
