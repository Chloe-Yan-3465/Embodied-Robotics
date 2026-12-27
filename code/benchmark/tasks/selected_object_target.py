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


OBJECT_DISPLAY_NAMES = {
    "tomato_soup_can": "tomato soup can",
    "mustard_bottle": "mustard bottle",
}
CANONICAL_OBJECT_XY = {
    "tomato_soup_can": (-0.18, -0.12),
    "mustard_bottle": (-0.18, 0.12),
}
TARGET_CENTER_XY = (0.00, 0.0)
TARGET_FULL_SIZE_XY = (0.14, 0.14)
TARGET_FRAME_WIDTH = 0.008
XY_PERTURBATION_METRES = 0.008
YAW_PERTURBATION_DEGREES = {
    "tomato_soup_can": 5.0,
    "mustard_bottle": 5.0,
}


def _yaw_quaternion(degrees: float) -> tuple[float, float, float, float]:
    half = np.deg2rad(degrees) / 2.0
    return (float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))


class SelectedObjectTargetTask(BenchmarkTask):
    suite_name = "Selected Object Target"
    variants = tuple(OBJECT_DISPLAY_NAMES)

    def __init__(self) -> None:
        super().__init__()
        self.layout: dict[str, dict[str, Any]] = {}

    def _build_environment(
        self, seed: int, variant: str, perturbed: bool
    ) -> BenchmarkEnv:
        rng = np.random.default_rng(seed)
        spawns = []
        self.layout = {}
        for object_name, canonical_xy in CANONICAL_OBJECT_XY.items():
            if perturbed:
                offset = rng.uniform(
                    -XY_PERTURBATION_METRES,
                    XY_PERTURBATION_METRES,
                    size=2,
                )
                yaw = float(
                    rng.uniform(
                        -YAW_PERTURBATION_DEGREES[object_name],
                        YAW_PERTURBATION_DEGREES[object_name],
                    )
                )
            else:
                offset = np.zeros(2)
                yaw = 0.0
            xy = np.asarray(canonical_xy) + offset
            if object_name == "tomato_soup_can" and not (-0.18 < xy[1] < -0.06):
                raise RuntimeError("Soup semantic left slot changed")
            if object_name == "mustard_bottle" and not (0.06 < xy[1] < 0.18):
                raise RuntimeError("Mustard semantic right slot changed")
            position = (float(xy[0]), float(xy[1]), alignment.TABLE_TOP_Z + 0.001)
            spawns.append(
                spawn_object(
                    object_name,
                    position,
                    _yaw_quaternion(yaw),
                    instance_name=object_name,
                )
            )
            self.layout[object_name] = {
                "position": list(position),
                "yaw_degrees": yaw,
                "semantic_slot": "left" if object_name == "tomato_soup_can" else "right",
            }
        marker = rectangular_frame_target(
            "placement",
            TARGET_CENTER_XY,
            TARGET_FULL_SIZE_XY,
            frame_width=TARGET_FRAME_WIDTH,
        )
        return BenchmarkEnv(
            objects=tuple(spawns),
            markers=(marker,),
            language=f"place the {OBJECT_DISPLAY_NAMES[variant]} on the target",
            seed=seed,
        )

    def _inside_target(self, object_name: str) -> bool:
        state = self.environment.dynamic_object_state(object_name)
        dimensions = self.environment.object_registry[object_name].nominal_dimensions
        if object_name == "tomato_soup_can":
            radius = float(max(dimensions[:2]) / 2.0)
            footprint_half_extents = np.full(2, radius, dtype=np.float64)
        else:
            w, x, y, z = state.quaternion_wxyz
            planar_rotation = np.array(
                [
                    [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z)],
                    [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z)],
                ]
            )
            footprint_half_extents = np.abs(planar_rotation) @ (
                dimensions[:2] / 2.0
            )
        tolerance = (
            np.asarray(TARGET_FULL_SIZE_XY) / 2.0
            - footprint_half_extents
            - 0.003
        )
        return bool(
            np.all(tolerance > 0.0)
            and np.all(np.abs(state.position[:2] - TARGET_CENTER_XY) <= tolerance)
        )

    def _stable_on_table(self, object_name: str) -> bool:
        state = self.environment.dynamic_object_state(object_name)
        return bool(
            abs(float(state.position[2]) - alignment.TABLE_TOP_Z) <= 0.015
            and np.linalg.norm(state.linear_velocity) <= 0.03
            and np.linalg.norm(state.angular_velocity) <= 0.30
        )

    def _evaluate_running_status(self) -> None:
        requested = str(self.current_variant)
        requested_state = self.environment.dynamic_object_state(requested)
        distractors_clear = all(
            not (self._inside_target(name) and self._stable_on_table(name))
            for name in self.variants
            if name != requested
        )
        released = bool(np.min(self.environment.scene.finger_qpos()) >= 0.03)
        # Only the final lift is excluded: the arm need not retreat after release.
        condition = bool(
            self._inside_target(requested)
            and self._stable_on_table(requested)
            and released
            and distractors_clear
        )
        self._stable_window(
            condition,
            f"requested object released and stable in target for {STABLE_STEPS_REQUIRED} steps",
        )

    def _task_state(self) -> dict[str, Any]:
        states = self.environment.all_dynamic_object_states()
        return {
            "requested_object": self.current_variant,
            "target_center_xy": list(TARGET_CENTER_XY),
            "target_full_size_xy": list(TARGET_FULL_SIZE_XY),
            "stable_step_count": self.stable_step_count,
            "eef_clear_of_requested_object": bool(
                self.environment.scene.eef_pose()[0][2]
                >= states[str(self.current_variant)].position[2]
                + self.environment.object_registry[
                    str(self.current_variant)
                ].nominal_dimensions[2]
                + 0.025
            ),
            "objects": {name: state.to_dict() for name, state in states.items()},
            "layout": self.layout,
        }
