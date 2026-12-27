from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import benchmark.tasks as official_tasks
from benchmark.core.cartesian_delta_controller import POLICY_FREQUENCY_HZ
from benchmark.core.objects import DEFAULT_GRASP_FRICTION, load_object_registry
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
from benchmark.tasks.left_right_placement import (
    TARGET_CENTERS_XY,
    TARGET_FULL_SIZE_XY as LEFT_RIGHT_TARGET_FULL_SIZE_XY,
)
from benchmark.tasks.push_can_target import (
    CANONICAL_CAN_XY as PUSH_CANONICAL_CAN_XY,
    TARGET_CENTER_XY as PUSH_TARGET_CENTER_XY,
    TARGET_FULL_SIZE_XY as PUSH_TARGET_FULL_SIZE_XY,
)
from benchmark.tasks.selected_object_target import (
    CANONICAL_OBJECT_XY,
    OBJECT_DISPLAY_NAMES,
    TARGET_CENTER_XY as SELECTED_TARGET_CENTER_XY,
    TARGET_FULL_SIZE_XY as SELECTED_TARGET_FULL_SIZE_XY,
)


OUTPUT_DIR = PROJECT_ROOT / "benchmark" / "task_output"
REPORT_PATH = OUTPUT_DIR / "official_task_report.json"
EXPECTED_CONTROLLER_SHA256 = (
    "861ac9507aadc0d02111f31fbe6abf831166aee256c64cc1debb1d4ea35c471e"
)
EXPECTED_SCENE_SHA256 = (
    "99fb0e5eafad1e7e2cb9659368a92ccdd73b54bb316c9a10e414060e57f86b95"
)
EXPECTED_OBJECTS_SHA256 = (
    "1f1a58e164430d0e08dc8502dfbc4ca43536d9f074a9f9f0ebe2d0490731f214"
)
OFFICIAL_SUITES = (
    "Selected Object -> Target",
    "Push Can -> Target",
    "Left / Right Placement",
    "Button Sequence",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _observation_contract(observation: dict[str, Any], instruction: str) -> dict[str, Any]:
    base = np.asarray(observation["base_rgb"])
    wrist = np.asarray(observation["wrist_rgb"])
    state = np.asarray(observation["state"])
    return {
        "keys": list(observation),
        "base_rgb_shape": list(base.shape),
        "wrist_rgb_shape": list(wrist.shape),
        "state_shape": list(state.shape),
        "language": observation["language"],
        "base_rgb_uint8": base.dtype == np.uint8,
        "wrist_rgb_uint8": wrist.dtype == np.uint8,
        "finite": bool(
            np.isfinite(base).all()
            and np.isfinite(wrist).all()
            and np.isfinite(state).all()
        ),
        "pass": bool(
            list(observation) == ["base_rgb", "wrist_rgb", "state", "language"]
            and base.shape == (128, 128, 3)
            and wrist.shape == (128, 128, 3)
            and state.shape == (9,)
            and observation["language"] == instruction
            and base.dtype == np.uint8
            and wrist.dtype == np.uint8
        ),
    }


def _save_observation(prefix: str, observation: dict[str, Any]) -> dict[str, str]:
    paths = {}
    for observation_key, suffix in (
        ("base_rgb", "agentview"),
        ("wrist_rgb", "wrist"),
    ):
        path = OUTPUT_DIR / f"{prefix}_{suffix}.png"
        Image.fromarray(np.asarray(observation[observation_key], dtype=np.uint8)).save(path)
        paths[observation_key] = str(path.relative_to(PROJECT_ROOT))
    return paths


def _compact_result(result: dict[str, Any]) -> dict[str, Any]:
    compact = dict(result)
    compact.pop("snapshots", None)
    return compact


def _rollout_contract(result: dict[str, Any]) -> dict[str, bool]:
    success_terminated_immediately = bool(
        result["logical_status"] != "success"
        or (
            result["rollout_done"]
            and result["status_step"] == result["final_step"]
            and result["success_step"] == result["final_step"]
            and result["actions_sent"] == result["final_step"]
        )
    )
    failure_reached_horizon = bool(
        result["logical_status"] != "failure"
        or (
            result["rollout_done"]
            and result["final_step"] == MAX_STEPS
            and result["actions_sent"] == MAX_STEPS
        )
    )
    return {
        "success_terminated_immediately": success_terminated_immediately,
        "failure_reached_horizon": failure_reached_horizon,
        "public_actions_are_7d": bool(result["all_actions_7d"]),
        "finite": bool(result["all_finite"]),
        "joint_limits_respected": bool(result["joint_limits_respected"]),
    }


def _pick_place_quality_contract(result: dict[str, Any]) -> dict[str, bool]:
    quality = result["trajectory_quality"]
    gap = float(quality["object_bottom_gap_before_gripper_opening_m"])
    return {
        "object_at_gentle_release_height": -0.003 <= gap <= 0.005,
        "eef_nearly_stationary_before_release": bool(
            quality["eef_vertical_speed_before_release_m_per_s"] <= 0.01
            and quality["eef_horizontal_speed_before_release_m_per_s"] <= 0.01
        ),
        "eef_nearly_stationary_during_release": bool(
            quality["maximum_eef_vertical_speed_during_release_m_per_s"] <= 0.01
            and quality["maximum_eef_horizontal_speed_during_release_m_per_s"]
            <= 0.01
        ),
        "object_nearly_stationary_before_release": bool(
            quality["object_vertical_speed_immediately_before_release_m_per_s"]
            <= 0.01
        ),
        "post_release_drop_is_gentle": bool(
            quality["maximum_object_drop_after_gripper_opening_m"] <= 0.005
        ),
        "one_grasp": quality["grasp_events"] == 1,
        "one_release": quality["release_events"] == 1,
        "carried_to_destination": bool(quality["carried_object_to_destination"]),
        "no_post_release_correction": bool(
            not quality["post_release_correction"]
            and quality["maximum_commanded_post_release_lateral_delta_m"] <= 1e-9
        ),
    }


def _validated_result(
    result: dict[str, Any],
    *,
    expected_status: str,
) -> dict[str, Any]:
    compact = _compact_result(result)
    compact["rollout_contract"] = _rollout_contract(result)
    compact["expected_status"] = expected_status
    compact["pass"] = bool(
        result["logical_status"] == expected_status
        and all(compact["rollout_contract"].values())
    )
    return compact


def _print_result(label: str, result: dict[str, Any]) -> None:
    print(
        f"{label}: status={result['logical_status']} "
        f"status_step={result['status_step']} final_step={result['final_step']}",
        flush=True,
    )


def _run_selected(
    *, seed: int, object_name: str, perturbed: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    task = SelectedObjectTargetTask()
    try:
        reset_observation = task.reset(
            seed=seed,
            variant=object_name,
            perturbed=perturbed,
        )
        observation_check = _observation_contract(
            reset_observation,
            f"place the {OBJECT_DISPLAY_NAMES[object_name]} on the target",
        )
        result = run_pick_place_expert(
            task,
            object_name=object_name,
            destination_xy=SELECTED_TARGET_CENTER_XY,
        )
        _print_result(
            f"Selected Object {object_name} perturbed={perturbed}", result
        )
        compact = _validated_result(result, expected_status="success")
        compact["seed"] = seed
        compact["perturbed"] = perturbed
        compact["observation_contract"] = observation_check
        compact["layout"] = task.layout
        compact["trajectory_quality_contract"] = _pick_place_quality_contract(
            result
        )
        compact["pass"] = bool(
            compact["pass"]
            and observation_check["pass"]
            and all(compact["trajectory_quality_contract"].values())
        )
        return compact, result
    finally:
        task.close()


def _run_push(
    *, seed: int, perturbed: bool, save_images: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    task = PushCanTargetTask()
    try:
        reset_observation = task.reset(
            seed=seed,
            variant="tomato_soup_can",
            perturbed=perturbed,
        )
        observation_check = _observation_contract(
            reset_observation,
            "push the tomato soup can to the target",
        )
        result = run_push_can_expert(task)
        final_observation = task.get_observation()
        _print_result(f"Push Can perturbed={perturbed} seed={seed}", result)
        compact = _validated_result(result, expected_status="success")
        compact["seed"] = seed
        compact["perturbed"] = perturbed
        compact["observation_contract"] = observation_check
        compact["source_offset_xy_m"] = task.layout["tomato_soup_can"][
            "source_offset_xy"
        ]
        compact["target_full_size_xy_m"] = list(PUSH_TARGET_FULL_SIZE_XY)
        compact["remained_generally_upright"] = bool(
            result["maximum_can_tilt_degrees"] <= 15.0
        )
        compact["not_lifted"] = bool(result["maximum_can_lift_m"] <= 0.015)
        compact["gripper_remained_open"] = bool(
            result["minimum_finger_opening_m"] >= 0.03
        )
        compact["one_continuous_push_episode"] = bool(
            result["completed_push_strokes"] == 1
            and result["contact_interval_count"] == 1
            and not result["deliberate_recontact_strokes"]
        )
        compact["pass"] = bool(
            compact["pass"]
            and observation_check["pass"]
            and compact["remained_generally_upright"]
            and compact["not_lifted"]
            and compact["gripper_remained_open"]
            and compact["one_continuous_push_episode"]
            and result["instruction"] == "push the tomato soup can to the target"
        )
        if save_images:
            status_observation = result["snapshots"].get(
                "status", final_observation
            )
            compact["images"] = {
                "reset": _save_observation(
                    "push_can_compact_target_reset", reset_observation
                ),
                "success": _save_observation(
                    "push_can_compact_target_success", status_observation
                ),
                "final": _save_observation(
                    "push_can_compact_target_final", final_observation
                ),
            }
        return compact, result
    finally:
        task.close()


def _run_left_right(
    *, seed: int, side: str, perturbed: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    task = LeftRightPlacementTask()
    try:
        reset_observation = task.reset(seed=seed, variant=side, perturbed=perturbed)
        observation_check = _observation_contract(
            reset_observation,
            f"place the tomato soup can on the {side} target",
        )
        result = run_pick_place_expert(
            task,
            object_name="tomato_soup_can",
            destination_xy=TARGET_CENTERS_XY[side],
        )
        _print_result(f"Left / Right {side} perturbed={perturbed}", result)
        compact = _validated_result(result, expected_status="success")
        compact["seed"] = seed
        compact["perturbed"] = perturbed
        compact["observation_contract"] = observation_check
        compact["target_center_xy_m"] = list(TARGET_CENTERS_XY[side])
        compact["agentview_target_pixel_x"] = task.agentview_target_pixel_x
        compact["trajectory_quality_contract"] = _pick_place_quality_contract(
            result
        )
        compact["pass"] = bool(
            compact["pass"]
            and observation_check["pass"]
            and all(compact["trajectory_quality_contract"].values())
        )
        return compact, result
    finally:
        task.close()


def _run_button(
    *,
    seed: int,
    variant: tuple[str, str],
    physical_sequence: tuple[str, ...] | None = None,
    expected_status: str = "success",
) -> tuple[dict[str, Any], dict[str, Any]]:
    task = ButtonSequenceTask()
    try:
        reset_observation = task.reset(seed=seed, variant=variant, perturbed=False)
        first, second = variant
        observation_check = _observation_contract(
            reset_observation,
            f"press the {first} button then the {second} button",
        )
        result = run_button_expert(task, physical_sequence=physical_sequence)
        label = f"Button Sequence {first}->{second}"
        if physical_sequence is not None:
            label += f" physical={list(physical_sequence)}"
        _print_result(label, result)
        compact = _validated_result(result, expected_status=expected_status)
        compact["seed"] = seed
        compact["perturbed"] = False
        compact["observation_contract"] = observation_check
        compact["pass"] = bool(compact["pass"] and observation_check["pass"])
        return compact, result
    finally:
        task.close()


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    canonical_selected = []
    perturbed_selected = []
    canonical_push = []
    perturbed_push = []
    canonical_left_right = []
    perturbed_left_right = []
    canonical_buttons = []
    button_failures = []
    raw_canonical_results = []
    all_results = []

    for index, object_name in enumerate(SelectedObjectTargetTask.variants):
        compact, raw = _run_selected(
            seed=100 + index,
            object_name=object_name,
            perturbed=False,
        )
        canonical_selected.append(compact)
        raw_canonical_results.append(raw)
        all_results.append(compact)
    for index, object_name in enumerate(SelectedObjectTargetTask.variants):
        compact, _ = _run_selected(
            seed=110 + index,
            object_name=object_name,
            perturbed=True,
        )
        perturbed_selected.append(compact)
        all_results.append(compact)

    compact, raw = _run_push(seed=0, perturbed=False, save_images=True)
    canonical_push.append(compact)
    raw_canonical_results.append(raw)
    all_results.append(compact)
    for seed in (2, 4, 10):
        compact, _ = _run_push(seed=seed, perturbed=True)
        perturbed_push.append(compact)
        all_results.append(compact)

    for index, side in enumerate(LeftRightPlacementTask.variants):
        compact, raw = _run_left_right(
            seed=200 + index,
            side=side,
            perturbed=False,
        )
        canonical_left_right.append(compact)
        raw_canonical_results.append(raw)
        all_results.append(compact)
    for index, side in enumerate(LeftRightPlacementTask.variants):
        compact, _ = _run_left_right(
            seed=210 + index,
            side=side,
            perturbed=True,
        )
        perturbed_left_right.append(compact)
        all_results.append(compact)

    for index, variant in enumerate(ALL_ORDERED_BUTTON_SEQUENCES):
        compact, raw = _run_button(seed=300 + index, variant=variant)
        canonical_buttons.append(compact)
        raw_canonical_results.append(raw)
        all_results.append(compact)

    failure_cases = (
        (("red", "yellow"), ("yellow",), "wrong first button"),
        (("blue", "green"), ("blue", "blue"), "repeated first button"),
        (("green", "red"), ("green",), "incomplete sequence timeout"),
    )
    for index, (variant, physical_sequence, label) in enumerate(failure_cases):
        compact, _ = _run_button(
            seed=400 + index,
            variant=variant,
            physical_sequence=physical_sequence,
            expected_status="failure",
        )
        compact["failure_test"] = label
        button_failures.append(compact)
        all_results.append(compact)

    registry = load_object_registry()
    object_physics = {
        name: {
            "scale": spec.scale,
            "collision": spec.collision_kind,
            "mass_kg": spec.mass,
            "fingertip_pair_friction": DEFAULT_GRASP_FRICTION[name],
        }
        for name, spec in registry.items()
        if name in ("tomato_soup_can", "mustard_bottle")
    }
    success_steps = [int(result["status_step"]) for result in raw_canonical_results]
    can_spec = registry["tomato_soup_can"]
    can_diameter = float(max(can_spec.nominal_dimensions[:2]))
    can_radius = can_diameter / 2.0
    push_target_half_size = np.asarray(PUSH_TARGET_FULL_SIZE_XY) / 2.0
    canonical_center_delta = np.abs(
        np.asarray(PUSH_TARGET_CENTER_XY) - np.asarray(PUSH_CANONICAL_CAN_XY)
    )
    minimum_center_delta = np.maximum(canonical_center_delta - 0.02, 0.0)
    minimum_center_separation = float(np.linalg.norm(minimum_center_delta))
    closest_footprint_distance = float(
        np.linalg.norm(np.maximum(minimum_center_delta - push_target_half_size, 0.0))
    )
    minimum_footprint_clearance = closest_footprint_distance - can_radius
    initial_overlap_possible = minimum_footprint_clearance <= 0.0
    push_success_half_extent = push_target_half_size - can_radius - 0.003
    left_right_target_ratio = float(
        LEFT_RIGHT_TARGET_FULL_SIZE_XY[0] / can_diameter
    )
    left_right_success_half_extent = float(
        LEFT_RIGHT_TARGET_FULL_SIZE_XY[0] / 2.0 - can_radius - 0.003
    )
    selected_target_ratios = {}
    for name in SelectedObjectTargetTask.variants:
        footprint = registry[name].nominal_dimensions[:2]
        selected_target_ratios[name] = {
            "object_footprint_xy_m": footprint.tolist(),
            "target_full_size_xy_m": list(SELECTED_TARGET_FULL_SIZE_XY),
            "target_to_object_axis_ratios": (
                np.asarray(SELECTED_TARGET_FULL_SIZE_XY) / footprint
            ).tolist(),
            "target_to_max_footprint_dimension_ratio": float(
                SELECTED_TARGET_FULL_SIZE_XY[0] / np.max(footprint)
            ),
            "target_area_to_object_footprint_area_ratio": float(
                np.prod(SELECTED_TARGET_FULL_SIZE_XY) / np.prod(footprint)
            ),
        }
    controller_path = PROJECT_ROOT / "benchmark" / "core" / "cartesian_delta_controller.py"
    controller_sha256 = _sha256(controller_path)
    scene_sha256 = _sha256(PROJECT_ROOT / "benchmark" / "core" / "scene.py")
    objects_sha256 = _sha256(PROJECT_ROOT / "benchmark" / "core" / "objects.py")
    registered_names = list(official_tasks.__all__)
    fruit_absent = "FruitToBowlTask" not in registered_names
    selected_variants_exact = (
        SelectedObjectTargetTask.variants
        == ("tomato_soup_can", "mustard_bottle")
    )
    cracker_not_official = "cracker_box" not in SelectedObjectTargetTask.variants
    successful_results = [
        result for result in all_results if result["logical_status"] == "success"
    ]
    failed_results = [
        result for result in all_results if result["logical_status"] == "failure"
    ]
    every_success_terminated_immediately = all(
        result["rollout_contract"]["success_terminated_immediately"]
        for result in successful_results
    )
    every_failure_reached_horizon = all(
        result["rollout_contract"]["failure_reached_horizon"]
        for result in failed_results
    )
    all_passed = bool(
        all(result["pass"] for result in all_results)
        and len(canonical_buttons) == 12
        and len(ALL_ORDERED_BUTTON_SEQUENCES) == 12
        and fruit_absent
        and selected_variants_exact
        and cracker_not_official
        and SELECTED_TARGET_FULL_SIZE_XY == (0.14, 0.14)
        and CANONICAL_OBJECT_XY
        == {
            "tomato_soup_can": (-0.18, -0.12),
            "mustard_bottle": (-0.18, 0.12),
        }
        and controller_sha256 == EXPECTED_CONTROLLER_SHA256
        and scene_sha256 == EXPECTED_SCENE_SHA256
        and objects_sha256 == EXPECTED_OBJECTS_SHA256
        and MAX_STEPS == 600
        and POLICY_FREQUENCY_HZ == 20.0
        and not initial_overlap_possible
        and np.all(push_success_half_extent > 0.0)
        and every_success_terminated_immediately
        and every_failure_reached_horizon
    )
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": "PASS" if all_passed else "FAIL",
        "official_suites": list(OFFICIAL_SUITES),
        "official_task_exports": registered_names,
        "official_selected_object_variants": list(
            SelectedObjectTargetTask.variants
        ),
        "cracker_box_officially_registered": not cracker_not_official,
        "fruit_to_bowl_officially_registered": not fruit_absent,
        "shared_contract": {
            "max_steps": MAX_STEPS,
            "policy_frequency_hz": POLICY_FREQUENCY_HZ,
            "maximum_episode_duration_seconds": MAX_STEPS / POLICY_FREQUENCY_HZ,
            "success_terminates_immediately": True,
            "placement_and_push_timeout_at_max_steps": True,
            "button_irreversible_failure_latches_but_continues_to_max_steps": True,
            "action_dimensions": 7,
            "state_dimensions": 9,
            "camera_resolution": [128, 128],
            "camera_orientation": "native MuJoCo raw RGB",
            "controller_sha256": controller_sha256,
            "controller_matches_frozen_hash": controller_sha256
            == EXPECTED_CONTROLLER_SHA256,
            "scene_sha256": scene_sha256,
            "scene_matches_frozen_hash": scene_sha256 == EXPECTED_SCENE_SHA256,
            "objects_sha256": objects_sha256,
            "objects_match_frozen_hash": (
                objects_sha256 == EXPECTED_OBJECTS_SHA256
            ),
            "every_success_terminated_at_status_step": (
                every_success_terminated_immediately
            ),
            "every_failed_validation_reached_step_600": (
                every_failure_reached_horizon
            ),
        },
        "accepted_object_physics": object_physics,
        "push_can_configuration": {
            "instruction": "push the tomato soup can to the target",
            "canonical_source_xy_m": list(PUSH_CANONICAL_CAN_XY),
            "target_center_xy_m": list(PUSH_TARGET_CENTER_XY),
            "source_target_distance_m": float(
                np.linalg.norm(
                    np.asarray(PUSH_TARGET_CENTER_XY)
                    - np.asarray(PUSH_CANONICAL_CAN_XY)
                )
            ),
            "target_full_size_xy_m": list(PUSH_TARGET_FULL_SIZE_XY),
            "can_diameter_m": can_diameter,
            "can_radius_m": can_radius,
            "target_half_size_xy_m": push_target_half_size.tolist(),
            "target_to_can_diameter_ratio": float(
                PUSH_TARGET_FULL_SIZE_XY[0] / can_diameter
            ),
            "minimum_center_separation_under_xy_perturbation_m": (
                minimum_center_separation
            ),
            "minimum_footprint_clearance_under_xy_perturbation_m": (
                minimum_footprint_clearance
            ),
            "initial_footprint_overlap_possible": initial_overlap_possible,
            "success_center_half_extent_xy_m": push_success_half_extent.tolist(),
            "success_containment_margin_m": 0.003,
            "target_kind": "noncolliding rectangular frame",
            "contact_height_above_table_m": 0.050,
            "gripper_roll_degrees": 10.0,
            "expert_strategy": (
                "open gripper; horizontal wrist with closing axis transverse to "
                "motion; approach once behind the can; establish low contact; use "
                "one continuous feedback-controlled push with distance-dependent "
                "speed; stop immediately when the stable success window completes"
            ),
        },
        "other_target_size_review": {
            "left_right_placement": {
                "target_full_size_xy_m": list(LEFT_RIGHT_TARGET_FULL_SIZE_XY),
                "can_diameter_m": can_diameter,
                "target_to_can_diameter_ratio": left_right_target_ratio,
                "success_center_half_extent_xy_m": [
                    left_right_success_half_extent,
                    left_right_success_half_extent,
                ],
                "success_containment_margin_m": 0.003,
                "changed": True,
                "recommendation": (
                    "The 0.12 m frame is about 1.77 can diameters wide and is "
                    "appropriately forgiving while requiring contained placement."
                ),
            },
            "selected_object_target": {
                "ratios": selected_target_ratios,
                "target_full_size_xy_m": list(SELECTED_TARGET_FULL_SIZE_XY),
                "success_containment_margin_m": 0.003,
                "footprint_method": (
                    "circular radius for soup can; quaternion-oriented rectangular "
                    "footprint extents for mustard bottle"
                ),
                "canonical_object_xy_m": {
                    name: list(position)
                    for name, position in CANONICAL_OBJECT_XY.items()
                },
                "changed": True,
                "recommendation": (
                    "Accepted compact square target for the two official objects."
                ),
            },
        },
        "canonical_results": {
            "selected_object_target": canonical_selected,
            "push_can_target": canonical_push,
            "left_right_placement": canonical_left_right,
            "button_sequence": canonical_buttons,
        },
        "perturbation_results": {
            "selected_object_target": perturbed_selected,
            "push_can_target": perturbed_push,
            "left_right_placement": perturbed_left_right,
            "button_sequence": {
                "applicable": False,
                "reason": "fixed button panel has no movable object layout",
            },
        },
        "button_sequence_deliberate_failures": button_failures,
        "canonical_success_steps": {
            "values": success_steps,
            "minimum": min(success_steps),
            "maximum": max(success_steps),
            "mean": float(np.mean(success_steps)),
            "selected_by_object": {
                result["variant"]: result["status_step"]
                for result in canonical_selected
            },
            "selected_horizon_margins": {
                result["variant"]: MAX_STEPS - int(result["status_step"])
                for result in canonical_selected
            },
        },
        "validation_counts": {
            "canonical": len(raw_canonical_results),
            "perturbed": (
                len(perturbed_selected)
                + len(perturbed_push)
                + len(perturbed_left_right)
            ),
            "deliberate_failure": len(button_failures),
            "total": len(all_results),
        },
        "no_demonstrations_or_fine_tuning_started": True,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Official task report: {REPORT_PATH}", flush=True)
    print(f"Overall status: {report['overall_status']}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
