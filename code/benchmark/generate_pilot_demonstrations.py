from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.demonstration_recorder import (
    DemonstrationRecorder,
    EpisodeData,
    observation_max_differences,
    write_episode_group,
)
from benchmark.experts import (
    run_button_expert,
    run_pick_place_expert,
    run_push_can_expert,
)
from benchmark.tasks import (
    ALL_ORDERED_BUTTON_SEQUENCES,
    MAX_STEPS,
    ButtonSequenceTask,
    LeftRightPlacementTask,
    PushCanTargetTask,
    SelectedObjectTargetTask,
)
from benchmark.tasks.left_right_placement import TARGET_CENTERS_XY
from benchmark.tasks.selected_object_target import (
    OBJECT_DISPLAY_NAMES,
    TARGET_CENTER_XY,
)


POLICY_HZ = 20.0
DEFAULT_HDF5_PATH = PROJECT_ROOT / "data" / "pilot_demonstrations.hdf5"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "data" / "pilot_manifest.json"

EXPECTED_FROZEN_HASHES = {
    "benchmark/experts/scripted.py": (
        "6fe3ffe2c40f6248dee83179391f2ede7252f588514c8b5e0e079cebe825ae52"
    ),
    "benchmark/core/cartesian_delta_controller.py": (
        "861ac9507aadc0d02111f31fbe6abf831166aee256c64cc1debb1d4ea35c471e"
    ),
    "benchmark/core/scene.py": (
        "99fb0e5eafad1e7e2cb9659368a92ccdd73b54bb316c9a10e414060e57f86b95"
    ),
    "benchmark/core/objects.py": (
        "1f1a58e164430d0e08dc8502dfbc4ca43536d9f074a9f9f0ebe2d0490731f214"
    ),
    "benchmark/core/env.py": (
        "61edf0babd3bf45b391904be86186b0e22305c79e232d793cef6298a2b0e2ab5"
    ),
    "benchmark/tasks/base.py": (
        "32ce4161631f3119b4b5e7f751ce38b4c1059fa7a77c8ec12db0a0298608e896"
    ),
    "benchmark/tasks/selected_object_target.py": (
        "2e6f86a7a75422fc7b3b9d41aef9dfbcefba1ecb09413ad5428050ec7d78b3f2"
    ),
    "benchmark/tasks/push_can_target.py": (
        "b51db78f12920bc85cbe2fca7d9183bfb1b23af823a996906a5f3f2df47c8189"
    ),
    "benchmark/tasks/left_right_placement.py": (
        "233097abca0db0f0d1acc5fa6a6eacfaab355921c974c5f643fb0007a576d14c"
    ),
    "benchmark/tasks/button_sequence.py": (
        "a9a4823db389576cfa11d734d70d607be7b183f71ab0ab69f633efb63d9a6fc1"
    ),
}


@dataclass(frozen=True)
class EpisodePlan:
    suite: str
    task_name: str
    variant: str | tuple[str, str]
    semantic_variant: str
    seeds: tuple[int, int]
    perturbed: bool

    def instruction(self) -> str:
        if self.suite == "selected_object":
            return f"place the {OBJECT_DISPLAY_NAMES[str(self.variant)]} on the target"
        if self.suite == "push_can":
            return "push the tomato soup can to the target"
        if self.suite == "left_right":
            return f"place the tomato soup can on the {self.variant} target"
        first, second = self.variant
        return f"press the {first} button then the {second} button"

    def episode_id(self, seed: int) -> str:
        if self.suite == "selected_object":
            prefix = f"selected_object_{self.semantic_variant}"
        elif self.suite == "push_can":
            prefix = "push_can"
        elif self.suite == "left_right":
            prefix = f"left_right_{self.semantic_variant}"
        else:
            first, second = self.variant
            prefix = f"button_{first}_then_{second}"
        return f"{prefix}_seed_{seed}"


def pilot_plans() -> tuple[EpisodePlan, ...]:
    plans: list[EpisodePlan] = [
        EpisodePlan(
            "selected_object",
            "Selected Object -> Target",
            "tomato_soup_can",
            "tomato_soup_can",
            (110, 120),
            True,
        ),
        EpisodePlan(
            "selected_object",
            "Selected Object -> Target",
            "mustard_bottle",
            "mustard_bottle",
            (111, 121),
            True,
        ),
        EpisodePlan(
            "push_can",
            "Push Can -> Target",
            "tomato_soup_can",
            "tomato_soup_can",
            (2, 4),
            True,
        ),
        EpisodePlan(
            "left_right",
            "Left / Right Placement",
            "left",
            "left",
            (210, 220),
            True,
        ),
        EpisodePlan(
            "left_right",
            "Left / Right Placement",
            "right",
            "right",
            (211, 221),
            True,
        ),
    ]
    for index, pair in enumerate(ALL_ORDERED_BUTTON_SEQUENCES):
        first, second = pair
        plans.append(
            EpisodePlan(
                "button_sequence",
                "Button Sequence",
                pair,
                f"{first}_then_{second}",
                (300 + index, 500 + index),
                False,
            )
        )
    result = tuple(plans)
    if len(result) != 17:
        raise RuntimeError(f"Expected 17 semantic variants, got {len(result)}")
    return result


def expected_episode_ids() -> tuple[str, ...]:
    return tuple(
        plan.episode_id(seed)
        for plan in pilot_plans()
        for seed in plan.seeds
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frozen_hash_audit() -> dict[str, Any]:
    actual = {
        relative: _sha256(PROJECT_ROOT / relative)
        for relative in EXPECTED_FROZEN_HASHES
    }
    matches = {
        relative: actual[relative] == expected
        for relative, expected in EXPECTED_FROZEN_HASHES.items()
    }
    return {
        "expected": dict(EXPECTED_FROZEN_HASHES),
        "actual": actual,
        "matches": matches,
        "all_match": all(matches.values()),
    }


def build_task(plan: EpisodePlan):
    if plan.suite == "selected_object":
        return SelectedObjectTargetTask()
    if plan.suite == "push_can":
        return PushCanTargetTask()
    if plan.suite == "left_right":
        return LeftRightPlacementTask()
    if plan.suite == "button_sequence":
        return ButtonSequenceTask()
    raise KeyError(plan.suite)


def _zero_difference_summary() -> dict[str, float]:
    return {"base_rgb": 0.0, "wrist_rgb": 0.0, "state": 0.0}


def _merge_maximum(target: dict[str, float], values: dict[str, float]) -> None:
    for name, value in values.items():
        target[name] = max(target[name], float(value))


class RecordingTaskProxy:
    """Forward a task while recording the exact clipped float32 public action."""

    def __init__(
        self,
        task: Any,
        recorder: DemonstrationRecorder,
        *,
        audit_live_alignment: bool,
    ) -> None:
        self._task = task
        self._recorder = recorder
        self._audit_live_alignment = audit_live_alignment
        self.maximum_preexecution_clip_delta = 0.0
        self.maximum_controller_requested_action_difference = 0.0
        self.maximum_controller_clipped_action_difference = 0.0
        self.alignment = {
            "transitions_checked": 0,
            "live_before_vs_saved_observation": _zero_difference_summary(),
            "returned_after_vs_saved_observation": _zero_difference_summary(),
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._task, name)

    def step(self, action: np.ndarray):
        requested = np.asarray(action, dtype=np.float64)
        if requested.shape != (7,) or not np.isfinite(requested).all():
            raise ValueError("Expert emitted an invalid public action")
        clipped = np.clip(requested, -1.0, 1.0)
        self.maximum_preexecution_clip_delta = max(
            self.maximum_preexecution_clip_delta,
            float(np.max(np.abs(clipped - requested))),
        )
        executed_action = np.ascontiguousarray(clipped, dtype=np.float32)
        if self._audit_live_alignment:
            live_before = self._task.get_observation()
            _merge_maximum(
                self.alignment["live_before_vs_saved_observation"],
                observation_max_differences(
                    live_before, self._recorder.current_observation
                ),
            )
        next_observation, metadata = self._task.step(executed_action)
        control = self._task.environment.last_control_result
        if control is None:
            raise RuntimeError("Controller did not expose its executed action")
        expected_float64 = executed_action.astype(np.float64)
        self.maximum_controller_requested_action_difference = max(
            self.maximum_controller_requested_action_difference,
            float(np.max(np.abs(control.requested_action - expected_float64))),
        )
        self.maximum_controller_clipped_action_difference = max(
            self.maximum_controller_clipped_action_difference,
            float(np.max(np.abs(control.clipped_action - expected_float64))),
        )
        self._recorder.record_transition(executed_action, next_observation)
        if self._audit_live_alignment:
            _merge_maximum(
                self.alignment["returned_after_vs_saved_observation"],
                observation_max_differences(
                    next_observation, self._recorder.current_observation
                ),
            )
            self.alignment["transitions_checked"] += 1
        return next_observation, metadata


def run_accepted_expert(plan: EpisodePlan, proxy: RecordingTaskProxy) -> dict[str, Any]:
    if plan.suite == "selected_object":
        return run_pick_place_expert(
            proxy,
            object_name=str(plan.variant),
            destination_xy=TARGET_CENTER_XY,
        )
    if plan.suite == "push_can":
        return run_push_can_expert(proxy)
    if plan.suite == "left_right":
        return run_pick_place_expert(
            proxy,
            object_name="tomato_soup_can",
            destination_xy=TARGET_CENTERS_XY[str(plan.variant)],
        )
    return run_button_expert(proxy)


def _persisted_differences(
    group: h5py.Group, episode: EpisodeData
) -> dict[str, float]:
    return {
        "base_rgb": float(
            np.max(
                np.abs(
                    group["base_rgb"][...].astype(np.int16)
                    - episode.base_rgb.astype(np.int16)
                )
            )
        ),
        "wrist_rgb": float(
            np.max(
                np.abs(
                    group["wrist_rgb"][...].astype(np.int16)
                    - episode.wrist_rgb.astype(np.int16)
                )
            )
        ),
        "state": float(
            np.max(
                np.abs(
                    group["state"][...].astype(np.float64)
                    - episode.state.astype(np.float64)
                )
            )
        ),
        "action": float(
            np.max(
                np.abs(
                    group["action"][...].astype(np.float64)
                    - episode.action.astype(np.float64)
                )
            )
        ),
    }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def generate_pilot(
    hdf5_path: Path,
    manifest_path: Path,
    *,
    overwrite: bool,
) -> dict[str, Any]:
    if hdf5_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing pilot: {hdf5_path}")
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing manifest: {manifest_path}"
        )
    frozen_before = frozen_hash_audit()
    if not frozen_before["all_match"]:
        raise RuntimeError(f"Frozen benchmark hash mismatch: {frozen_before}")
    hdf5_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_hdf5 = hdf5_path.with_suffix(hdf5_path.suffix + ".tmp")
    if temporary_hdf5.exists():
        temporary_hdf5.unlink()
    manifest_entries: list[dict[str, Any]] = []
    alignment_audits: dict[str, Any] = {}
    audited_suites: set[str] = set()
    try:
        with h5py.File(temporary_hdf5, "w", libver="latest") as handle:
            handle.attrs["format"] = "embodied-robotics-pilot-demonstrations"
            handle.attrs["transition_convention"] = (
                "observation[t] -- action[t] --> observation[t+1]"
            )
            handle.attrs["observation_action_lengths"] = "T+1 observations, T actions"
            handle.attrs["policy_hz"] = POLICY_HZ
            handle.attrs["max_steps"] = MAX_STEPS
            handle.attrs["camera_orientation"] = "native MuJoCo raw RGB; no rotation"
            handle.attrs["camera_shape"] = json.dumps([128, 128, 3])
            handle.attrs["state_shape"] = json.dumps([9])
            handle.attrs["action_shape"] = json.dumps([7])
            handle.attrs["action_semantics"] = (
                "normalized public [dx,dy,dz,drx,dry,drz,gripper]"
            )
            handle.attrs["created_at_utc"] = datetime.now(timezone.utc).isoformat()
            episodes_group = handle.create_group("episodes", track_order=True)
            episode_index = 0
            for plan in pilot_plans():
                for seed in plan.seeds:
                    episode_index += 1
                    episode_id = plan.episode_id(seed)
                    audit_alignment = plan.suite not in audited_suites
                    task = build_task(plan)
                    try:
                        task.reset(
                            seed=seed,
                            variant=plan.variant,
                            perturbed=plan.perturbed,
                        )
                        initial_observation = task.get_observation()
                        metadata = {
                            "episode_id": episode_id,
                            "task_name": plan.task_name,
                            "benchmark_suite_name": task.suite_name,
                            "suite": plan.suite,
                            "variant": (
                                list(plan.variant)
                                if isinstance(plan.variant, tuple)
                                else plan.variant
                            ),
                            "semantic_variant": plan.semantic_variant,
                            "language": plan.instruction(),
                            "seed": seed,
                            "perturbed": plan.perturbed,
                            "policy_hz": POLICY_HZ,
                            "max_steps": MAX_STEPS,
                            "reset_determinism": (
                                "task class + variant + seed + perturbed flag"
                            ),
                            "camera_orientation": (
                                "native MuJoCo raw RGB; no rotation"
                            ),
                            "action_semantics": (
                                "normalized public [dx,dy,dz,drx,dry,drz,gripper]"
                            ),
                        }
                        recorder = DemonstrationRecorder()
                        recorder.begin_episode(initial_observation, metadata)
                        proxy = RecordingTaskProxy(
                            task,
                            recorder,
                            audit_live_alignment=audit_alignment,
                        )
                        result = run_accepted_expert(plan, proxy)
                        if result["logical_status"] != "success":
                            raise RuntimeError(
                                f"Expert failed for {episode_id}: {result['failure_reason']}"
                            )
                        if result["success_step"] != task.step_count:
                            raise RuntimeError(
                                f"Success did not terminate immediately for {episode_id}"
                            )
                        episode = recorder.finalize_episode(
                            success=True,
                            success_step=result["success_step"],
                            success_reason=result["success_reason"],
                        )
                        group = write_episode_group(episodes_group, episode)
                        handle.flush()
                        terminal_differences = observation_max_differences(
                            recorder.current_observation,
                            result["snapshots"]["status"],
                        )
                        if (
                            terminal_differences["base_rgb"] != 0.0
                            or terminal_differences["wrist_rgb"] != 0.0
                            or terminal_differences["state"] > 1e-6
                        ):
                            raise RuntimeError(
                                f"Terminal status observation mismatch: {terminal_differences}"
                            )
                        manifest_entry = {
                            "episode_id": episode_id,
                            "task": plan.task_name,
                            "suite": plan.suite,
                            "variant": metadata["variant"],
                            "semantic_variant": plan.semantic_variant,
                            "instruction": plan.instruction(),
                            "seed": seed,
                            "perturbed": plan.perturbed,
                            "success": True,
                            "success_step": episode.metadata["success_step"],
                            "num_actions": episode.metadata["num_actions"],
                            "num_observations": episode.metadata["num_observations"],
                            "hdf5_group": f"/episodes/{episode_id}",
                        }
                        manifest_entries.append(manifest_entry)
                        if audit_alignment:
                            audited_suites.add(plan.suite)
                            alignment_audits[plan.suite] = {
                                "episode_id": episode_id,
                                **proxy.alignment,
                                "persisted_hdf5_vs_recorder": _persisted_differences(
                                    group, episode
                                ),
                                "terminal_status_vs_saved_observation": (
                                    terminal_differences
                                ),
                                "maximum_preexecution_clip_delta": (
                                    proxy.maximum_preexecution_clip_delta
                                ),
                                "maximum_controller_requested_action_difference": (
                                    proxy.maximum_controller_requested_action_difference
                                ),
                                "maximum_controller_clipped_action_difference": (
                                    proxy.maximum_controller_clipped_action_difference
                                ),
                            }
                        print(
                            f"[{episode_index:02d}/34] {episode_id}: "
                            f"success_step={episode.metadata['success_step']} "
                            f"observations={episode.metadata['num_observations']}",
                            flush=True,
                        )
                    finally:
                        task.close()
            handle.attrs["episode_count"] = len(manifest_entries)
            if len(manifest_entries) != 34:
                raise RuntimeError(
                    f"Expected exactly 34 episodes, got {len(manifest_entries)}"
                )
        os.replace(temporary_hdf5, hdf5_path)
    except BaseException:
        if temporary_hdf5.exists():
            temporary_hdf5.unlink()
        raise
    frozen_after = frozen_hash_audit()
    if not frozen_after["all_match"] or frozen_after["actual"] != frozen_before["actual"]:
        raise RuntimeError("Frozen benchmark files changed during pilot generation")
    suite_counts = Counter(entry["suite"] for entry in manifest_entries)
    semantic_counts = Counter(
        f"{entry['suite']}/{entry['semantic_variant']}"
        for entry in manifest_entries
    )
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(hdf5_path.resolve()),
        "format": "HDF5",
        "schema": "/episodes/<episode_id>/{base_rgb,wrist_rgb,state,action}",
        "transition_convention": (
            "observation[t] -- action[t] --> observation[t+1]"
        ),
        "success_step_convention": (
            "one-based executed policy-step count; equals num_actions"
        ),
        "pilot_only": True,
        "episode_count": len(manifest_entries),
        "semantic_variant_count": len(semantic_counts),
        "counts_by_suite": dict(sorted(suite_counts.items())),
        "counts_by_semantic_variant": dict(sorted(semantic_counts.items())),
        "alignment_audits": alignment_audits,
        "frozen_hash_audit_before": frozen_before,
        "frozen_hash_audit_after": frozen_after,
        "episodes": manifest_entries,
    }
    _atomic_json(manifest_path, manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the 34-episode pilot dataset")
    parser.add_argument("--hdf5", type=Path, default=DEFAULT_HDF5_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = generate_pilot(
        args.hdf5.resolve(),
        args.manifest.resolve(),
        overwrite=args.overwrite,
    )
    print(
        f"Pilot generation complete: {manifest['episode_count']} episodes",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
