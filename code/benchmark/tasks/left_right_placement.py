from __future__ import annotations

from typing import Any

import numpy as np

try:
    from ..core.env import BenchmarkEnv
    from ..core.objects import rectangular_frame_target, spawn_object
    from ..core.scene import alignment
    from .base import BenchmarkTask, STABLE_STEPS_REQUIRED
except ImportError:
    from core.env import BenchmarkEnv
    from core.objects import rectangular_frame_target, spawn_object
    from core.scene import alignment
    from tasks.base import BenchmarkTask, STABLE_STEPS_REQUIRED


CANONICAL_CAN_XY = (-0.18, 0.0)
TARGET_CENTERS_XY = {
    "left": (-0.02, -0.16),
    "right": (-0.02, 0.16),
}
TARGET_FULL_SIZE_XY = (0.12, 0.12)
TARGET_FRAME_WIDTH = 0.008
XY_PERTURBATION_METRES = 0.008
YAW_PERTURBATION_DEGREES = 5.0


def _yaw_quaternion(degrees: float) -> tuple[float, float, float, float]:
    half = np.deg2rad(degrees) / 2.0
    return (float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))


def _agentview_pixel_x(env: BenchmarkEnv, world_xy: tuple[float, float]) -> float:
    _, camera_position, _, camera_rotation = alignment.camera_world_pose(
        env.scene.model, env.scene.data, "agentview"
    )
    point = np.array([world_xy[0], world_xy[1], alignment.TABLE_TOP_Z])
    camera_point = camera_rotation.T @ (point - camera_position)
    if camera_point[2] >= 0.0:
        raise RuntimeError("Target lies behind agentview")
    horizontal_tangent = float(np.tan(np.deg2rad(alignment.AGENTVIEW_FOVY_DEG) / 2.0))
    normalized_x = float(camera_point[0] / (-camera_point[2]) / horizontal_tangent)
    return (normalized_x + 1.0) * 0.5 * (alignment.IMAGE_SIZE - 1)


class LeftRightPlacementTask(BenchmarkTask):
    suite_name = "Left Right Placement"
    variants = ("left", "right")

    def __init__(self) -> None:
        super().__init__()
        self.layout: dict[str, Any] = {}
        self.agentview_target_pixel_x: dict[str, float] = {}

    def _build_environment(
        self, seed: int, variant: str, perturbed: bool
    ) -> BenchmarkEnv:
        rng = np.random.default_rng(seed)
        offset = (
            rng.uniform(-XY_PERTURBATION_METRES, XY_PERTURBATION_METRES, size=2)
            if perturbed
            else np.zeros(2)
        )
        yaw = (
            float(rng.uniform(-YAW_PERTURBATION_DEGREES, YAW_PERTURBATION_DEGREES))
            if perturbed
            else 0.0
        )
        xy = np.asarray(CANONICAL_CAN_XY) + offset
        position = (float(xy[0]), float(xy[1]), alignment.TABLE_TOP_Z + 0.001)
        can = spawn_object(
            "tomato_soup_can",
            position,
            _yaw_quaternion(yaw),
            instance_name="tomato_soup_can",
        )
        marker_color = (0.55, 0.48, 0.78, 0.90)
        markers = tuple(
            rectangular_frame_target(
                f"{side}_placement",
                center,
                TARGET_FULL_SIZE_XY,
                frame_width=TARGET_FRAME_WIDTH,
                color_rgba=marker_color,
            )
            for side, center in TARGET_CENTERS_XY.items()
        )
        self.layout = {
            "tomato_soup_can": {"position": list(position), "yaw_degrees": yaw},
            "targets": {
                side: {"center_xy": list(center), "fixed": True}
                for side, center in TARGET_CENTERS_XY.items()
            },
        }
        return BenchmarkEnv(
            objects=(can,),
            markers=markers,
            language=f"place the tomato soup can on the {variant} target",
            seed=seed,
        )

    def _after_reset(self) -> None:
        self.agentview_target_pixel_x = {
            side: _agentview_pixel_x(self.environment, center)
            for side, center in TARGET_CENTERS_XY.items()
        }
        if not (
            self.agentview_target_pixel_x["left"]
            < self.agentview_target_pixel_x["right"]
        ):
            raise RuntimeError("World target labels do not match rendered left/right")

    def _inside_target(self, side: str) -> bool:
        state = self.environment.dynamic_object_state("tomato_soup_can")
        dimensions = self.environment.object_registry[
            "tomato_soup_can"
        ].nominal_dimensions
        radius = float(max(dimensions[0], dimensions[1]) / 2.0)
        tolerance = np.asarray(TARGET_FULL_SIZE_XY) / 2.0 - radius - 0.003
        return bool(
            np.all(np.abs(state.position[:2] - TARGET_CENTERS_XY[side]) <= tolerance)
        )

    def _evaluate_running_status(self) -> None:
        state = self.environment.dynamic_object_state("tomato_soup_can")
        released = bool(np.min(self.environment.scene.finger_qpos()) >= 0.03)
        stable = bool(
            abs(float(state.position[2]) - alignment.TABLE_TOP_Z) <= 0.015
            and np.linalg.norm(state.linear_velocity) <= 0.03
            and np.linalg.norm(state.angular_velocity) <= 0.30
        )
        # Placement success only requires the can to land and rest inside the
        # instructed target; the arm does not have to retreat afterwards.
        self._stable_window(
            self._inside_target(str(self.current_variant)) and released and stable,
            f"can landed and stable on instructed target for {STABLE_STEPS_REQUIRED} steps",
        )

    def _task_state(self) -> dict[str, Any]:
        return {
            "requested_side": self.current_variant,
            "target_centers_xy": {
                side: list(center) for side, center in TARGET_CENTERS_XY.items()
            },
            "target_full_size_xy": list(TARGET_FULL_SIZE_XY),
            "agentview_target_pixel_x": self.agentview_target_pixel_x,
            "stable_step_count": self.stable_step_count,
            "eef_clear_of_can": bool(
                self.environment.scene.eef_pose()[0][2]
                >= self.environment.dynamic_object_state(
                    "tomato_soup_can"
                ).position[2]
                + self.environment.object_registry[
                    "tomato_soup_can"
                ].nominal_dimensions[2]
                + 0.025
            ),
            "tomato_soup_can": self.environment.dynamic_object_state(
                "tomato_soup_can"
            ).to_dict(),
            "layout": self.layout,
        }
