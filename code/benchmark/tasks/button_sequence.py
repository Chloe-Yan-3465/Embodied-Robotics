from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

try:
    from ..core.env import BenchmarkEnv
    from ..fixtures.button_panel import (
        BUTTON_COLORS,
        BUTTON_PANEL,
        BUTTON_RGBA,
        add_button_panel,
        button_cap_geom_name,
        button_joint_name,
    )
    from .base import BenchmarkTask
except ImportError:
    from core.env import BenchmarkEnv
    from fixtures.button_panel import (
        BUTTON_COLORS,
        BUTTON_PANEL,
        BUTTON_RGBA,
        add_button_panel,
        button_cap_geom_name,
        button_joint_name,
    )
    from tasks.base import BenchmarkTask


ALL_ORDERED_BUTTON_SEQUENCES = tuple(
    (first, second)
    for first in BUTTON_COLORS
    for second in BUTTON_COLORS
    if first != second
)


class ButtonSequenceTask(BenchmarkTask):
    suite_name = "Button Sequence"
    variants = ALL_ORDERED_BUTTON_SEQUENCES

    def __init__(self) -> None:
        super().__init__()
        self.joint_qpos_addresses: dict[str, int] = {}
        self.cap_geom_ids: dict[str, int] = {}
        self.armed: dict[str, bool] = {}
        self.persistent_dark: set[str] = set()
        self.press_history: list[dict[str, Any]] = []
        self.events_this_step: list[str] = []
        self.sequence_progress = 0

    def _build_environment(
        self, seed: int, variant: tuple[str, str], perturbed: bool
    ) -> BenchmarkEnv:
        if perturbed:
            raise ValueError("Button panel is fixed and does not accept perturbations")
        first, second = variant
        return BenchmarkEnv(
            language=f"press the {first} button then the {second} button",
            seed=seed,
            scene_xml_transform=add_button_panel,
        )

    def _after_reset(self) -> None:
        self.joint_qpos_addresses = {}
        self.cap_geom_ids = {}
        self.armed = {color: True for color in BUTTON_COLORS}
        self.persistent_dark = set()
        self.press_history = []
        self.events_this_step = []
        self.sequence_progress = 0
        model = self.environment.scene.model
        for color in BUTTON_COLORS:
            joint_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_JOINT, button_joint_name(color)
            )
            geom_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, button_cap_geom_name(color)
            )
            if joint_id < 0 or geom_id < 0:
                raise RuntimeError(f"Button fixture is incomplete: {color}")
            self.joint_qpos_addresses[color] = int(model.jnt_qposadr[joint_id])
            self.cap_geom_ids[color] = int(geom_id)
            model.geom_rgba[geom_id] = BUTTON_RGBA[color]

    def depression(self, color: str) -> float:
        address = self.joint_qpos_addresses[color]
        return max(0.0, -float(self.environment.scene.data.qpos[address]))

    def _update_cap_color(self, color: str, depression: float) -> None:
        if color in self.persistent_dark:
            factor = BUTTON_PANEL.persistent_darkening_factor
        else:
            fraction = np.clip(depression / BUTTON_PANEL.travel_m, 0.0, 1.0)
            factor = float(1.0 - 0.45 * fraction)
        rgba = BUTTON_RGBA[color].copy()
        rgba[:3] *= factor
        self.environment.scene.model.geom_rgba[self.cap_geom_ids[color]] = rgba

    def _handle_event(self, color: str, depression: float) -> None:
        self.press_history.append(
            {
                "color": color,
                "step": self.step_count,
                "depression_m": depression,
            }
        )
        self.events_this_step.append(color)
        self.persistent_dark.add(color)
        if self.logical_status != "running":
            return
        expected = self.current_variant[self.sequence_progress]
        if color != expected:
            self._latch_failure(
                f"wrong_button: expected {expected}, received {color}"
            )
            return
        self.sequence_progress += 1
        if self.sequence_progress == 2:
            self._latch_success("ordered button sequence completed")

    def _after_physics_step(self) -> None:
        self.events_this_step = []
        depressions = {color: self.depression(color) for color in BUTTON_COLORS}
        for color in BUTTON_COLORS:
            depression = depressions[color]
            if not self.armed[color] and depression <= BUTTON_PANEL.release_threshold_m:
                self.armed[color] = True
            if self.armed[color] and depression >= BUTTON_PANEL.activation_threshold_m:
                self.armed[color] = False
                self._handle_event(color, depression)
            self._update_cap_color(color, depression)

    def _evaluate_running_status(self) -> None:
        # Sequence transitions occur atomically in _after_physics_step.
        pass

    def _task_state(self) -> dict[str, Any]:
        return {
            "expected_sequence": list(self.current_variant),
            "sequence_progress": self.sequence_progress,
            "press_history": list(self.press_history),
            "events_this_step": list(self.events_this_step),
            "depressions_m": {
                color: self.depression(color) for color in BUTTON_COLORS
            },
            "armed": dict(self.armed),
            "persistent_dark": sorted(self.persistent_dark),
            "panel": BUTTON_PANEL.to_dict(),
        }
