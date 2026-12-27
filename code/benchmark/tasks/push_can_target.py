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
TARGET_CENTER_XY = (-0.02, 0.0)
TARGET_FULL_SIZE_XY = (0.12, 0.12)
TARGET_FRAME_WIDTH = 0.008
XY_PERTURBATION_METRES = 0.008
MAX_SUCCESS_TILT_DEGREES = 15.0


class PushCanTargetTask(BenchmarkTask):
    suite_name = "Push Can Target"
    variants = ("tomato_soup_can",)

    def __init__(self) -> None:
        super().__init__()
        self.layout: dict[str, Any] = {}

    def _build_environment(
        self, seed: int, variant: str, perturbed: bool
    ) -> BenchmarkEnv:
        rng = np.random.default_rng(seed)
        offset = (
            rng.uniform(-XY_PERTURBATION_METRES, XY_PERTURBATION_METRES, size=2)
            if perturbed
            else np.zeros(2)
        )
        source_xy = np.asarray(CANONICAL_CAN_XY, dtype=np.float64) + offset
        position = (
            float(source_xy[0]),
            float(source_xy[1]),
            alignment.TABLE_TOP_Z + 0.001,
        )
        self.layout = {
            "tomato_soup_can": {
                "position": list(position),
                "upright": True,
                "source_offset_xy": offset.tolist(),
            },
            "target": {
                "center_xy": list(TARGET_CENTER_XY),
                "full_size_xy": list(TARGET_FULL_SIZE_XY),
                "fixed": True,
                "noncolliding": True,
            },
        }
        can = spawn_object(
            "tomato_soup_can",
            position,
            instance_name="tomato_soup_can",
        )
        target = rectangular_frame_target(
            "push_destination",
            TARGET_CENTER_XY,
            TARGET_FULL_SIZE_XY,
            frame_width=TARGET_FRAME_WIDTH,
            color_rgba=(0.20, 0.55, 0.70, 0.82),
        )
        return BenchmarkEnv(
            objects=(can,),
            markers=(target,),
            language="push the tomato soup can to the target",
            seed=seed,
        )

    def _inside_target(self) -> bool:
        state = self.environment.dynamic_object_state("tomato_soup_can")
        dimensions = self.environment.object_registry[
            "tomato_soup_can"
        ].nominal_dimensions
        radius = float(max(dimensions[0], dimensions[1]) / 2.0)
        tolerance = np.asarray(TARGET_FULL_SIZE_XY) / 2.0 - radius - 0.003
        return bool(
            np.all(tolerance > 0.0)
            and np.all(np.abs(state.position[:2] - TARGET_CENTER_XY) <= tolerance)
        )

    def _upright(self) -> bool:
        quaternion = self.environment.dynamic_object_state(
            "tomato_soup_can"
        ).quaternion_wxyz
        vertical_alignment = float(
            1.0 - 2.0 * (quaternion[1] ** 2 + quaternion[2] ** 2)
        )
        return vertical_alignment >= float(np.cos(np.deg2rad(MAX_SUCCESS_TILT_DEGREES)))

    def _evaluate_running_status(self) -> None:
        state = self.environment.dynamic_object_state("tomato_soup_can")
        fingers_open = bool(np.min(self.environment.scene.finger_qpos()) >= 0.03)
        stable_on_table = bool(
            abs(float(state.position[2]) - alignment.TABLE_TOP_Z) <= 0.015
            and np.linalg.norm(state.linear_velocity) <= 0.03
            and np.linalg.norm(state.angular_velocity) <= 0.30
        )
        self._stable_window(
            self._inside_target()
            and self._upright()
            and stable_on_table
            and fingers_open,
            f"upright open-gripper push stable in target for {STABLE_STEPS_REQUIRED} steps",
        )

    def _task_state(self) -> dict[str, Any]:
        return {
            "target_center_xy": list(TARGET_CENTER_XY),
            "target_full_size_xy": list(TARGET_FULL_SIZE_XY),
            "stable_step_count": self.stable_step_count,
            "inside_target": self._inside_target(),
            "upright": self._upright(),
            "tomato_soup_can": self.environment.dynamic_object_state(
                "tomato_soup_can"
            ).to_dict(),
            "layout": self.layout,
        }
