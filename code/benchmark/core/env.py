from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np

from .cartesian_delta_controller import CartesianDeltaController, ControlStepResult
from .objects import ObjectSpawn, TargetMarker, build_benchmark_scene_xml
from .reset import DEFAULT_SETTLE_SECONDS, DynamicObjectState, ResetManager
from .scene import BenchmarkScene


Observation = dict[str, np.ndarray | str]


class BenchmarkEnv:
    """Task-neutral Benchmark Core environment.

    Future tasks supply only scene components, language, and their own success
    logic. This wrapper owns the shared scene, frozen controller, observations,
    and deterministic reset sequence.
    """

    def __init__(
        self,
        *,
        objects: Sequence[ObjectSpawn] = (),
        markers: Sequence[TargetMarker] = (),
        language: str = "",
        seed: int = 0,
        settle_seconds: float = DEFAULT_SETTLE_SECONDS,
        object_scale_overrides: Mapping[str, float] | None = None,
        mass_multiplier_overrides: Mapping[str, float] | None = None,
        grasp_friction_overrides: Mapping[str, float] | None = None,
        scene_xml_transform: Callable[[str], str] | None = None,
    ) -> None:
        if not isinstance(language, str):
            raise TypeError("Language instruction must be a string")
        self.objects = tuple(objects)
        self.markers = tuple(markers)
        self.language = language
        xml, self.object_registry = build_benchmark_scene_xml(
            self.objects,
            self.markers,
            scale_overrides=object_scale_overrides,
            mass_multiplier_overrides=mass_multiplier_overrides,
            grasp_friction_overrides=grasp_friction_overrides,
        )
        if scene_xml_transform is not None:
            xml = scene_xml_transform(xml)
        self.scene = BenchmarkScene(scene_xml=xml)
        self.controller = CartesianDeltaController(self.scene)
        self.reset_manager = ResetManager(
            self.scene,
            self.objects,
            seed=seed,
            settle_seconds=settle_seconds,
        )
        self.last_control_result: ControlStepResult | None = None

    def reset(
        self, *, seed: int | None = None, language: str | None = None
    ) -> Observation:
        if language is not None:
            if not isinstance(language, str):
                raise TypeError("Language instruction must be a string")
            self.language = language
        self.reset_manager.reset(seed=seed)
        self.controller.reset_target()
        self.last_control_result = None
        return self.get_observation()

    def step(self, action: np.ndarray) -> tuple[Observation, ControlStepResult]:
        result = self.step_physics(action)
        return self.get_observation(), result

    def step_physics(self, action: np.ndarray) -> ControlStepResult:
        """Advance one policy step without rendering an observation."""
        result = self.controller.step(action)
        self.last_control_result = result
        return result

    def get_observation(self) -> Observation:
        camera_and_state = self.scene.observe()
        observation: Observation = {
            "base_rgb": camera_and_state["base_rgb"],
            "wrist_rgb": camera_and_state["wrist_rgb"],
            "state": camera_and_state["state"],
            "language": self.language,
        }
        if tuple(observation) != ("base_rgb", "wrist_rgb", "state", "language"):
            raise RuntimeError("Benchmark observation keys changed")
        return observation

    def dynamic_object_state(self, instance_name: str) -> DynamicObjectState:
        return self.reset_manager.dynamic_object_state(instance_name)

    def all_dynamic_object_states(self) -> dict[str, DynamicObjectState]:
        return self.reset_manager.all_dynamic_object_states()

    def close(self) -> None:
        self.scene.close()

    def __enter__(self) -> "BenchmarkEnv":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
