from __future__ import annotations

from typing import Any

import numpy as np

try:
    from ..core.env import BenchmarkEnv
    from ..core.objects import spawn_object
    from ..core.scene import alignment
    from ..fixtures.bowl import BOWL_COLLISION, add_bowl_collision
    from .base import BenchmarkTask, STABLE_STEPS_REQUIRED
except ImportError:
    from core.env import BenchmarkEnv
    from core.objects import spawn_object
    from core.scene import alignment
    from fixtures.bowl import BOWL_COLLISION, add_bowl_collision
    from tasks.base import BenchmarkTask, STABLE_STEPS_REQUIRED


CANONICAL_FRUIT_XY = {
    "apple": (-0.18, -0.11),
    "orange": (-0.18, 0.11),
}
BOWL_CENTER_XY = (0.02, 0.0)
XY_PERTURBATION_METRES = 0.02
FRUIT_CENTER_TOLERANCE_METRES = 0.045


def _yaw_quaternion(degrees: float) -> tuple[float, float, float, float]:
    half = np.deg2rad(degrees) / 2.0
    return (float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))


class FruitToBowlTask(BenchmarkTask):
    suite_name = "Fruit To Bowl"
    variants = ("apple", "orange")

    def __init__(self) -> None:
        super().__init__()
        self.layout: dict[str, dict[str, Any]] = {}

    def _build_environment(
        self, seed: int, variant: str, perturbed: bool
    ) -> BenchmarkEnv:
        rng = np.random.default_rng(seed)
        spawns = []
        self.layout = {}
        for fruit, canonical_xy in CANONICAL_FRUIT_XY.items():
            offset = (
                rng.uniform(-XY_PERTURBATION_METRES, XY_PERTURBATION_METRES, size=2)
                if perturbed
                else np.zeros(2)
            )
            yaw = float(rng.uniform(-180.0, 180.0)) if perturbed else 0.0
            xy = np.asarray(canonical_xy) + offset
            if fruit == "apple" and xy[1] >= -0.06:
                raise RuntimeError("Apple canonical relative slot changed")
            if fruit == "orange" and xy[1] <= 0.06:
                raise RuntimeError("Orange canonical relative slot changed")
            position = (float(xy[0]), float(xy[1]), alignment.TABLE_TOP_Z + 0.001)
            spawns.append(
                spawn_object(
                    fruit,
                    position,
                    _yaw_quaternion(yaw),
                    instance_name=fruit,
                )
            )
            self.layout[fruit] = {
                "position": list(position),
                "yaw_degrees": yaw,
            }
        bowl_position = (BOWL_CENTER_XY[0], BOWL_CENTER_XY[1], alignment.TABLE_TOP_Z)
        spawns.append(spawn_object("bowl", bowl_position, dynamic=False, instance_name="bowl"))
        self.layout["bowl"] = {"position": list(bowl_position), "fixed": True}
        return BenchmarkEnv(
            objects=tuple(spawns),
            language=f"put the {variant} in the bowl",
            seed=seed,
            scene_xml_transform=add_bowl_collision,
        )

    def _fruit_center(self, fruit: str) -> np.ndarray:
        state = self.environment.dynamic_object_state(fruit)
        radius = float(
            np.max(self.environment.object_registry[fruit].nominal_dimensions) / 2.0
        )
        return state.position + np.array([0.0, 0.0, radius])

    def _inside_bowl(self, fruit: str) -> bool:
        center = self._fruit_center(fruit)
        horizontal_distance = float(np.linalg.norm(center[:2] - BOWL_CENTER_XY))
        rim_height = alignment.TABLE_TOP_Z + BOWL_COLLISION.rim_height_m
        return bool(
            horizontal_distance <= FRUIT_CENTER_TOLERANCE_METRES
            and center[2] <= rim_height + 0.005
            and center[2] >= alignment.TABLE_TOP_Z
        )

    def _stable(self, fruit: str) -> bool:
        state = self.environment.dynamic_object_state(fruit)
        return bool(
            np.linalg.norm(state.linear_velocity) <= 0.03
            and np.linalg.norm(state.angular_velocity) <= 0.30
        )

    def _evaluate_running_status(self) -> None:
        requested = str(self.current_variant)
        other = "orange" if requested == "apple" else "apple"
        released = bool(np.min(self.environment.scene.finger_qpos()) >= 0.03)
        condition = bool(
            self._inside_bowl(requested)
            and self._stable(requested)
            and released
            and not (self._inside_bowl(other) and self._stable(other))
        )
        self._stable_window(
            condition,
            f"requested fruit released and stable inside open bowl for {STABLE_STEPS_REQUIRED} steps",
        )

    def _task_state(self) -> dict[str, Any]:
        states = self.environment.all_dynamic_object_states()
        return {
            "requested_fruit": self.current_variant,
            "bowl_center_xy": list(BOWL_CENTER_XY),
            "bowl_collision": BOWL_COLLISION.to_dict(),
            "fruit_center_tolerance_m": FRUIT_CENTER_TOLERANCE_METRES,
            "stable_step_count": self.stable_step_count,
            "fruits": {name: state.to_dict() for name, state in states.items()},
            "layout": self.layout,
        }
