from __future__ import annotations

from typing import Any, Callable, Iterable

import numpy as np

try:
    from ..core.cartesian_delta_controller import (
        POSITION_SCALE_METRES,
        ROTATION_SCALE_RADIANS,
        axis_angle_to_matrix,
        rotation_error_world,
    )
    from ..core.scene import alignment
    from ..fixtures.bowl import BOWL_COLLISION
    from ..fixtures.button_panel import BUTTON_PANEL
    from ..tasks.base import BenchmarkTask
    from ..tasks.button_sequence import ButtonSequenceTask
    from ..tasks.push_can_target import PushCanTargetTask
except ImportError:
    from core.cartesian_delta_controller import (
        POSITION_SCALE_METRES,
        ROTATION_SCALE_RADIANS,
        axis_angle_to_matrix,
        rotation_error_world,
    )
    from core.scene import alignment
    from fixtures.bowl import BOWL_COLLISION
    from fixtures.button_panel import BUTTON_PANEL
    from tasks.base import BenchmarkTask
    from tasks.button_sequence import ButtonSequenceTask
    from tasks.push_can_target import PushCanTargetTask


TOP_DOWN_Y_CLOSE = np.diag([1.0, -1.0, -1.0])
TOP_DOWN_X_CLOSE = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
    dtype=np.float64,
)


def _rotation_z(angle: float) -> np.ndarray:
    return np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _yaw_from_quaternion(quaternion_wxyz: np.ndarray) -> float:
    w, x, y, z = quaternion_wxyz
    return float(
        np.arctan2(
            2.0 * (w * z + x * y),
            1.0 - 2.0 * (y * y + z * z),
        )
    )


def _action_toward(
    task: BenchmarkTask,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    gripper_command: float,
    max_position_action: float,
) -> np.ndarray:
    controller = task.environment.controller
    position_error = target_position - controller.target_position
    rotation_error = rotation_error_world(
        target_rotation, controller.target_rotation
    )
    return np.concatenate(
        [
            np.clip(
                position_error / POSITION_SCALE_METRES,
                -max_position_action,
                max_position_action,
            ),
            np.clip(
                rotation_error / ROTATION_SCALE_RADIANS,
                -1.0,
                1.0,
            ),
            np.array([gripper_command]),
        ]
    )


def _execute_action(
    task: BenchmarkTask,
    action: np.ndarray,
    trace: dict[str, Any],
) -> dict[str, Any]:
    observation, metadata = task.step(action)
    trace["actions"] += 1
    trace["all_actions_7d"] = bool(trace["all_actions_7d"] and action.shape == (7,))
    trace["all_finite"] = bool(
        trace["all_finite"]
        and metadata["control_result_finite"]
        and all(
            np.isfinite(value).all()
            for value in (
                observation["base_rgb"],
                observation["wrist_rgb"],
                observation["state"],
                task.environment.scene.data.qpos,
                task.environment.scene.data.qvel,
            )
        )
    )
    trace["joint_limits_respected"] = bool(
        trace["joint_limits_respected"] and metadata["joint_limits_respected"]
    )
    if metadata["logical_status"] != "running" and "status" not in trace["snapshots"]:
        trace["snapshots"]["status"] = observation
    frame_callback = trace.get("frame_callback")
    if frame_callback is not None:
        frame_callback(observation["base_rgb"])
    return metadata


def _phase(
    task: BenchmarkTask,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    gripper_command: float,
    steps: int,
    max_position_action: float,
    trace: dict[str, Any],
    step_callback: Callable[[], None] | None = None,
) -> None:
    for _ in range(steps):
        if task.rollout_done:
            break
        action = (
            np.zeros(7, dtype=np.float64)
            if task.logical_status != "running"
            else _action_toward(
                task,
                target_position,
                target_rotation,
                gripper_command,
                max_position_action,
            )
        )
        _execute_action(task, action, trace)
        if step_callback is not None:
            step_callback()


def _smooth_phase(
    task: BenchmarkTask,
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    gripper_command: float,
    steps: int,
    trace: dict[str, Any],
    step_callback: Callable[[], None] | None = None,
) -> None:
    """Follow a minimum-jerk Cartesian waypoint path through the public action."""
    start_position = task.environment.controller.target_position.copy()
    start_rotation = task.environment.controller.target_rotation.copy()
    rotation_delta = rotation_error_world(target_rotation, start_rotation)
    for index in range(steps):
        if task.rollout_done:
            break
        progress = float(index + 1) / float(steps)
        blend = progress**3 * (10.0 - 15.0 * progress + 6.0 * progress**2)
        waypoint = start_position + blend * (target_position - start_position)
        waypoint_rotation = (
            axis_angle_to_matrix(blend * rotation_delta) @ start_rotation
        )
        action = _action_toward(
            task,
            waypoint,
            waypoint_rotation,
            gripper_command,
            1.0,
        )
        _execute_action(task, action, trace)
        if step_callback is not None:
            step_callback()


def _adaptive_waypoint_steps(
    task: BenchmarkTask,
    target_position: np.ndarray,
    *,
    desired_speed_m_per_s: float,
    minimum_steps: int,
    maximum_steps: int,
) -> int:
    """Convert Cartesian distance to a bounded minimum-jerk phase duration."""
    if desired_speed_m_per_s <= 0.0:
        raise ValueError("desired_speed_m_per_s must be positive")
    if minimum_steps <= 0 or maximum_steps < minimum_steps:
        raise ValueError("invalid adaptive waypoint step bounds")
    distance_m = float(
        np.linalg.norm(
            target_position - task.environment.controller.target_position
        )
    )
    policy_dt = task.environment.controller.actual_policy_dt
    unconstrained_steps = int(
        np.ceil(distance_m / desired_speed_m_per_s / policy_dt)
    )
    return int(np.clip(unconstrained_steps, minimum_steps, maximum_steps))


def _fresh_trace(
    reset_observation: dict[str, Any],
    frame_callback: Callable[[np.ndarray], None] | None = None,
) -> dict[str, Any]:
    trace = {
        "actions": 0,
        "all_actions_7d": True,
        "all_finite": True,
        "joint_limits_respected": True,
        "snapshots": {"reset": reset_observation},
        "frame_callback": frame_callback,
    }
    if frame_callback is not None:
        frame_callback(reset_observation["base_rgb"])
    return trace


def _rollout_timing(task: BenchmarkTask) -> dict[str, int | None]:
    return {
        "success_step": task.status_step if task.logical_status == "success" else None,
        "timeout_step": (
            task.status_step
            if task.logical_status == "failure" and task.failure_reason == "timeout"
            else None
        ),
        "final_rollout_length": task.step_count,
    }


def run_pick_place_expert(
    task: BenchmarkTask,
    *,
    object_name: str,
    destination_xy: tuple[float, float],
    destination_bottom_offset_m: float = 0.002,
    frame_callback: Callable[[np.ndarray], None] | None = None,
) -> dict[str, Any]:
    reset_observation = task.get_observation()
    trace = _fresh_trace(reset_observation, frame_callback)
    initial = task.environment.dynamic_object_state(object_name)
    spec = task.environment.object_registry[object_name]
    yaw = _yaw_from_quaternion(initial.quaternion_wxyz)
    if object_name == "cracker_box":
        grasp_rotation = _rotation_z(yaw) @ TOP_DOWN_X_CLOSE
        xy_compensation = np.array([0.0, 0.0])
        grasp_height = float(spec.nominal_dimensions[2] - 0.004)
    elif object_name == "mustard_bottle":
        grasp_rotation = _rotation_z(yaw) @ TOP_DOWN_Y_CLOSE
        xy_compensation = np.array([0.004, 0.0])
        grasp_height = float(spec.nominal_dimensions[2] * 0.72)
    elif object_name == "tomato_soup_can":
        grasp_rotation = _rotation_z(yaw) @ TOP_DOWN_Y_CLOSE
        xy_compensation = np.array([0.004, 0.0])
        grasp_height = float(spec.nominal_dimensions[2] * 0.72)
    else:
        grasp_rotation = TOP_DOWN_Y_CLOSE.copy()
        xy_compensation = np.array([0.004, 0.0])
        grasp_height = float(np.max(spec.nominal_dimensions) / 2.0)

    grasp_position = np.array(
        [
            initial.position[0] + xy_compensation[0],
            initial.position[1] + xy_compensation[1],
            alignment.TABLE_TOP_Z + grasp_height,
        ]
    )
    above_grasp = grasp_position + np.array([0.0, 0.0, 0.085])
    lifted = grasp_position + np.array([0.0, 0.0, 0.095])
    maximum_object_z = float(initial.position[2])
    stage_states: list[dict[str, Any]] = []
    release_started = False
    stationary_release_active = False
    release_reference_bottom_z: float | None = None
    minimum_bottom_z_after_release = float("inf")
    release_eef_vertical_speeds: list[float] = []
    release_eef_horizontal_speeds: list[float] = []
    post_release_lateral_deltas: list[float] = []
    active_stage: str | None = None
    maximum_object_tilt_during_transport_degrees = _tilt_degrees(
        initial.quaternion_wxyz
    )

    def update_metrics() -> None:
        nonlocal maximum_object_z, minimum_bottom_z_after_release
        nonlocal maximum_object_tilt_during_transport_degrees
        stage_state = task.environment.dynamic_object_state(object_name)
        maximum_object_z = max(maximum_object_z, float(stage_state.position[2]))
        if active_stage in {
            "vertical_lift",
            "stabilize_lift",
            "smooth_transport",
            "stabilize_above_destination",
        }:
            maximum_object_tilt_during_transport_degrees = max(
                maximum_object_tilt_during_transport_degrees,
                _tilt_degrees(stage_state.quaternion_wxyz),
            )
        if release_started:
            minimum_bottom_z_after_release = min(
                minimum_bottom_z_after_release,
                float(stage_state.position[2]),
            )
            control = task.environment.last_control_result
            if control is not None and stationary_release_active:
                dt = task.environment.controller.actual_policy_dt
                release_eef_vertical_speeds.append(
                    abs(float(control.actual_position_delta[2])) / dt
                )
                release_eef_horizontal_speeds.append(
                    float(np.linalg.norm(control.actual_position_delta[:2])) / dt
                )
                post_release_lateral_deltas.append(
                    float(np.linalg.norm(control.clipped_action[:2]))
                    * POSITION_SCALE_METRES
                )

    def run_stage(
        stage_name: str,
        target: np.ndarray,
        gripper: float,
        steps: int | None,
        speed: float,
        smooth: bool = False,
        desired_speed_m_per_s: float | None = None,
        minimum_steps: int | None = None,
        maximum_steps: int | None = None,
    ) -> None:
        nonlocal active_stage
        start_position = task.environment.controller.target_position.copy()
        distance_m = float(np.linalg.norm(target - start_position))
        if desired_speed_m_per_s is not None:
            if not smooth or minimum_steps is None or maximum_steps is None:
                raise ValueError(
                    "adaptive waypoint timing requires a smooth phase and bounds"
                )
            steps = _adaptive_waypoint_steps(
                task,
                target,
                desired_speed_m_per_s=desired_speed_m_per_s,
                minimum_steps=minimum_steps,
                maximum_steps=maximum_steps,
            )
        if steps is None:
            raise ValueError("fixed-duration stage requires steps")
        active_stage = stage_name
        if smooth:
            _smooth_phase(
                task,
                target,
                grasp_rotation,
                gripper,
                steps,
                trace,
                update_metrics,
            )
        else:
            _phase(
                task,
                target,
                grasp_rotation,
                gripper,
                steps,
                speed,
                trace,
                update_metrics,
            )
        active_stage = None
        stage_state = task.environment.dynamic_object_state(object_name)
        stage_states.append(
            {
                "stage": stage_name,
                "step": task.step_count,
                "scheduled_policy_steps": steps,
                "cartesian_distance_m": distance_m,
                "timing_rule": (
                    "adaptive_distance_over_speed_clamped"
                    if desired_speed_m_per_s is not None
                    else "fixed_contact_or_settle_hold"
                ),
                "desired_mean_speed_m_per_s": desired_speed_m_per_s,
                "minimum_policy_steps": minimum_steps,
                "maximum_policy_steps": maximum_steps,
                **stage_state.to_dict(),
            }
        )

    run_stage(
        "approach_above_object",
        above_grasp,
        -1.0,
        None,
        1.0,
        True,
        desired_speed_m_per_s=0.080,
        minimum_steps=24,
        maximum_steps=42,
    )
    run_stage("align_above_object", above_grasp, -1.0, 6, 0.025)
    run_stage(
        "smooth_grasp_descent",
        grasp_position,
        -1.0,
        None,
        1.0,
        True,
        desired_speed_m_per_s=0.035,
        minimum_steps=40,
        maximum_steps=55,
    )
    run_stage("close_gripper", grasp_position, 1.0, 48, 0.015)
    run_stage("stabilize_grasp", grasp_position, 1.0, 10, 0.008)
    run_stage(
        "vertical_lift",
        lifted,
        1.0,
        None,
        1.0,
        True,
        desired_speed_m_per_s=0.050,
        minimum_steps=38,
        maximum_steps=50,
    )
    run_stage("stabilize_lift", lifted, 1.0, 6, 0.008)

    carried_state = task.environment.dynamic_object_state(object_name)
    carried_eef_position, _ = task.environment.scene.eef_pose()
    measured_grasp_offset = carried_eef_position - carried_state.position
    destination = np.array(
        [
            destination_xy[0] + measured_grasp_offset[0],
            destination_xy[1] + measured_grasp_offset[1],
            alignment.TABLE_TOP_Z
            + destination_bottom_offset_m
            + measured_grasp_offset[2],
        ],
        dtype=np.float64,
    )
    above_destination = destination + np.array([0.0, 0.0, 0.095])
    run_stage(
        "smooth_transport",
        above_destination,
        1.0,
        None,
        1.0,
        True,
        desired_speed_m_per_s=0.055,
        minimum_steps=65,
        maximum_steps=105,
    )
    run_stage("stabilize_above_destination", above_destination, 1.0, 6, 0.008)

    # Refresh the measured grasp offset after transport so the final object pose,
    # rather than a guessed global EEF height, sets the gentle placement pose.
    carried_state = task.environment.dynamic_object_state(object_name)
    carried_eef_position, _ = task.environment.scene.eef_pose()
    measured_grasp_offset = carried_eef_position - carried_state.position
    destination = np.array(
        [
            destination_xy[0] + measured_grasp_offset[0],
            destination_xy[1] + measured_grasp_offset[1],
            alignment.TABLE_TOP_Z
            + destination_bottom_offset_m
            + measured_grasp_offset[2],
        ],
        dtype=np.float64,
    )
    run_stage(
        "gentle_final_descent",
        destination,
        1.0,
        None,
        1.0,
        True,
        desired_speed_m_per_s=0.030,
        minimum_steps=55,
        maximum_steps=75,
    )
    run_stage("pre_release_hold", destination, 1.0, 10, 0.006)

    pre_release_state = task.environment.dynamic_object_state(object_name)
    pre_release_control = task.environment.last_control_result
    pre_release_eef_speed = (
        0.0
        if pre_release_control is None
        else abs(float(pre_release_control.actual_position_delta[2]))
        / task.environment.controller.actual_policy_dt
    )
    pre_release_eef_horizontal_speed = (
        0.0
        if pre_release_control is None
        else float(np.linalg.norm(pre_release_control.actual_position_delta[:2]))
        / task.environment.controller.actual_policy_dt
    )
    release_reference_bottom_z = float(pre_release_state.position[2])
    release_started = True
    stationary_release_active = True
    run_stage("stationary_release", destination, -1.0, 10, 0.006)
    stationary_release_active = False
    retreat = destination + np.array([0.0, 0.0, 0.085])
    run_stage(
        "vertical_retreat",
        retreat,
        -1.0,
        None,
        1.0,
        True,
        desired_speed_m_per_s=0.060,
        minimum_steps=24,
        maximum_steps=40,
    )
    while not task.rollout_done:
        _execute_action(task, np.zeros(7, dtype=np.float64), trace)
        update_metrics()
    final = task.environment.dynamic_object_state(object_name)
    maximum_drop_after_release = (
        0.0
        if release_reference_bottom_z is None
        or not np.isfinite(minimum_bottom_z_after_release)
        else max(0.0, release_reference_bottom_z - minimum_bottom_z_after_release)
    )
    return {
        "suite": task.suite_name,
        "variant": task.metadata()["variant"],
        "logical_status": task.logical_status,
        "status_step": task.status_step,
        "success_reason": task.success_reason,
        "failure_reason": task.failure_reason,
        "final_step": task.step_count,
        "rollout_done": task.rollout_done,
        **_rollout_timing(task),
        "actions_sent": trace["actions"],
        "all_actions_7d": trace["all_actions_7d"],
        "all_finite": trace["all_finite"],
        "joint_limits_respected": trace["joint_limits_respected"],
        "object": object_name,
        "initial_object_position_m": initial.position.tolist(),
        "final_object_state": final.to_dict(),
        "maximum_object_lift_m": maximum_object_z - float(initial.position[2]),
        "destination_xy": list(destination_xy),
        "grasp_axis": (
            "scaled narrow side" if object_name in ("cracker_box", "mustard_bottle") else "diameter"
        ),
        "schedule_policy_steps": trace["actions"],
        "timing_profile": {
            "motion_interpolation": "minimum_jerk",
            "adaptive_rule": (
                "ceil(cartesian_distance_m / desired_speed_m_per_s / "
                "policy_dt), clamped per phase"
            ),
            "policy_dt_seconds": task.environment.controller.actual_policy_dt,
            "fixed_contact_or_settle_steps": {
                "align_above_object": 6,
                "close_gripper": 48,
                "stabilize_grasp": 10,
                "stabilize_lift": 6,
                "stabilize_above_destination": 6,
                "pre_release_hold": 10,
                "stationary_release": 10,
            },
        },
        "stage_states": stage_states,
        "trajectory_quality": {
            "requested_object_bottom_gap_m": destination_bottom_offset_m,
            "object_bottom_gap_before_gripper_opening_m": (
                release_reference_bottom_z - alignment.TABLE_TOP_Z
            ),
            "eef_vertical_speed_before_release_m_per_s": pre_release_eef_speed,
            "eef_horizontal_speed_before_release_m_per_s": (
                pre_release_eef_horizontal_speed
            ),
            "maximum_eef_vertical_speed_during_release_m_per_s": max(
                release_eef_vertical_speeds,
                default=0.0,
            ),
            "maximum_eef_horizontal_speed_during_release_m_per_s": max(
                release_eef_horizontal_speeds,
                default=0.0,
            ),
            "object_vertical_speed_immediately_before_release_m_per_s": abs(
                float(pre_release_state.linear_velocity[2])
            ),
            "maximum_object_drop_after_gripper_opening_m": (
                maximum_drop_after_release
            ),
            "grasp_events": 1,
            "release_events": 1,
            "post_release_correction": False,
            "maximum_commanded_post_release_lateral_delta_m": max(
                post_release_lateral_deltas,
                default=0.0,
            ),
            "carried_object_to_destination": bool(
                carried_state.position[2] - alignment.TABLE_TOP_Z > 0.04
            ),
            "maximum_object_tilt_during_transport_degrees": (
                maximum_object_tilt_during_transport_degrees
            ),
        },
        "no_live_qpos_writes": True,
        "snapshots": trace["snapshots"],
    }


def run_button_expert(
    task: ButtonSequenceTask,
    *,
    physical_sequence: Iterable[str] | None = None,
    frame_callback: Callable[[np.ndarray], None] | None = None,
) -> dict[str, Any]:
    reset_observation = task.get_observation()
    trace = _fresh_trace(reset_observation, frame_callback)
    sequence = tuple(task.current_variant if physical_sequence is None else physical_sequence)
    if not sequence:
        raise ValueError("Physical button sequence cannot be empty")
    maximum_depression = {color: 0.0 for color in BUTTON_PANEL.positions_xy}
    first_button_returned_above_release = False

    for sequence_index, color in enumerate(sequence):
        if task.rollout_done:
            break
        if color not in BUTTON_PANEL.positions_xy:
            raise ValueError(f"Unknown button color: {color}")
        x, y = BUTTON_PANEL.positions_xy[color]
        above = np.array(
            [x, y, alignment.TABLE_TOP_Z + BUTTON_PANEL.cap_top_height_m + 0.075]
        )
        press = np.array([x, y, 0.95])
        stages = (
            (above, 28, 0.12),
            (press, 30, 0.06),
            (press, 8, 0.035),
            (above, 28, 0.10),
            (above, 10, 0.035),
        )
        for target, steps, speed in stages:
            if task.rollout_done:
                break
            for _ in range(steps):
                if task.rollout_done:
                    break
                action = (
                    np.zeros(7, dtype=np.float64)
                    if task.logical_status != "running"
                    else _action_toward(task, target, TOP_DOWN_Y_CLOSE, 1.0, speed)
                )
                _execute_action(task, action, trace)
                for button_color in maximum_depression:
                    maximum_depression[button_color] = max(
                        maximum_depression[button_color], task.depression(button_color)
                    )
                if len(task.press_history) >= 1 and "after_first_press" not in trace["snapshots"]:
                    trace["snapshots"]["after_first_press"] = task.get_observation()
                if (
                    sequence_index == 0
                    and task.press_history
                    and task.depression(color) <= BUTTON_PANEL.release_threshold_m
                ):
                    first_button_returned_above_release = True
    while not task.rollout_done:
        _execute_action(task, np.zeros(7, dtype=np.float64), trace)
        for color in maximum_depression:
            maximum_depression[color] = max(maximum_depression[color], task.depression(color))
    return {
        "suite": task.suite_name,
        "variant": list(task.current_variant),
        "physical_sequence": list(sequence),
        "logical_status": task.logical_status,
        "status_step": task.status_step,
        "success_reason": task.success_reason,
        "failure_reason": task.failure_reason,
        "final_step": task.step_count,
        "rollout_done": task.rollout_done,
        **_rollout_timing(task),
        "actions_sent": trace["actions"],
        "all_actions_7d": trace["all_actions_7d"],
        "all_finite": trace["all_finite"],
        "joint_limits_respected": trace["joint_limits_respected"],
        "press_history": list(task.press_history),
        "maximum_depression_m": maximum_depression,
        "first_button_returned_above_release": first_button_returned_above_release,
        "persistent_dark_buttons": sorted(task.persistent_dark),
        "no_button_joint_writes": True,
        "snapshots": trace["snapshots"],
    }


def _tilt_degrees(quaternion_wxyz: np.ndarray) -> float:
    vertical_alignment = float(
        np.clip(
            1.0
            - 2.0
            * (
                quaternion_wxyz[1] ** 2
                + quaternion_wxyz[2] ** 2
            ),
            -1.0,
            1.0,
        )
    )
    return float(np.rad2deg(np.arccos(vertical_alignment)))


def run_push_can_expert(
    task: PushCanTargetTask,
    *,
    frame_callback: Callable[[np.ndarray], None] | None = None,
) -> dict[str, Any]:
    reset_observation = task.get_observation()
    trace = _fresh_trace(reset_observation, frame_callback)
    initial = task.environment.dynamic_object_state("tomato_soup_can")
    spec = task.environment.object_registry["tomato_soup_can"]
    target_xy = np.asarray(task.layout["target"]["center_xy"], dtype=np.float64)
    initial_push_vector = target_xy - initial.position[:2]
    push_distance = float(np.linalg.norm(initial_push_vector))
    if push_distance <= 0.0:
        raise RuntimeError("Push source and target must be distinct")
    initial_push_direction = initial_push_vector / push_distance
    radius = float(max(spec.nominal_dimensions[:2]) / 2.0)
    contact_height = alignment.TABLE_TOP_Z + 0.050
    stage_states: list[dict[str, Any]] = []
    maximum_lift = 0.0
    maximum_tilt = _tilt_degrees(initial.quaternion_wxyz)
    minimum_finger_opening = float(np.min(task.environment.scene.finger_qpos()))
    total_pushed_distance = 0.0
    previous_can_position = initial.position.copy()
    contact_steps: list[int] = []

    def robot_contact() -> bool:
        scene = task.environment.scene
        model = scene.model
        collision_name = "tomato_soup_can_collision"
        for contact in scene.data.contact:
            first = model.geom(int(contact.geom1)).name or ""
            second = model.geom(int(contact.geom2)).name or ""
            if collision_name not in (first, second):
                continue
            other_geom_id = int(contact.geom2) if first == collision_name else int(contact.geom1)
            other_body_id = int(model.geom_bodyid[other_geom_id])
            other_body_name = model.body(other_body_id).name or ""
            if other_body_name not in ("world", "tomato_soup_can"):
                return True
        return False

    def update_physical_metrics() -> None:
        nonlocal maximum_lift, maximum_tilt, minimum_finger_opening
        nonlocal total_pushed_distance, previous_can_position
        state = task.environment.dynamic_object_state("tomato_soup_can")
        total_pushed_distance += float(
            np.linalg.norm(state.position[:2] - previous_can_position[:2])
        )
        previous_can_position = state.position.copy()
        maximum_lift = max(
            maximum_lift,
            float(state.position[2] - initial.position[2]),
        )
        maximum_tilt = max(maximum_tilt, _tilt_degrees(state.quaternion_wxyz))
        minimum_finger_opening = min(
            minimum_finger_opening,
            float(np.min(task.environment.scene.finger_qpos())),
        )
        if robot_contact():
            contact_steps.append(task.step_count)

    def execute_stage(
        stage_name: str,
        target: np.ndarray,
        rotation: np.ndarray,
        steps: int,
        speed: float,
    ) -> None:
        for _ in range(steps):
            if task.rollout_done:
                break
            action = _action_toward(
                task,
                target,
                rotation,
                -1.0,
                speed,
            )
            _execute_action(task, action, trace)
            update_physical_metrics()
        stage_state = task.environment.dynamic_object_state("tomato_soup_can")
        stage_states.append(
            {
                "stage": stage_name,
                "step": task.step_count,
                **stage_state.to_dict(),
            }
        )

    push_direction = initial_push_direction
    push_roll = np.deg2rad(10.0)
    downward_axis = np.array([0.0, 0.0, -1.0])
    transverse_axis = np.array([-push_direction[1], push_direction[0], 0.0])
    push_rotation = np.column_stack(
        (
            downward_axis * np.cos(push_roll)
            + transverse_axis * np.sin(push_roll),
            -downward_axis * np.sin(push_roll)
            + transverse_axis * np.cos(push_roll),
            np.array([push_direction[0], push_direction[1], 0.0]),
        )
    )
    behind_xy = initial.position[:2] - push_direction * (radius + 0.040)
    above_behind = np.array([behind_xy[0], behind_xy[1], contact_height + 0.095])
    behind = np.array([behind_xy[0], behind_xy[1], contact_height])
    execute_stage("approach_behind_can", above_behind, push_rotation, 32, 0.10)
    execute_stage("lower_behind_can", behind, push_rotation, 36, 0.055)

    # One feedback-controlled stroke: the target advances directly from the
    # behind-can pose into contact, then follows the current can pose without
    # retreating or scheduling a second approach.
    push_steps = 0
    while not task.rollout_done and push_steps < 360:
        current = task.environment.dynamic_object_state("tomato_soup_can")
        target_vector = target_xy - current.position[:2]
        target_distance = float(np.linalg.norm(target_vector))
        if target_distance > 1e-9:
            push_direction = target_vector / target_distance
        transverse_xy = np.array([-push_direction[1], push_direction[0]])
        desired_xy = (
            current.position[:2]
            + push_direction * 0.020
            + transverse_xy * 0.004
        )
        desired = np.array([desired_xy[0], desired_xy[1], contact_height])
        if target_distance > 0.075:
            speed = 0.024
        elif target_distance > 0.035:
            speed = 0.016
        else:
            speed = 0.008
        action = _action_toward(
            task,
            desired,
            push_rotation,
            -1.0,
            speed,
        )
        _execute_action(task, action, trace)
        update_physical_metrics()
        push_steps += 1
    stage_state = task.environment.dynamic_object_state("tomato_soup_can")
    stage_states.append(
        {"stage": "continuous_contact_and_push", "step": task.step_count, **stage_state.to_dict()}
    )

    while not task.rollout_done:
        _execute_action(task, np.zeros(7, dtype=np.float64), trace)
        update_physical_metrics()

    raw_contact_intervals: list[tuple[int, int]] = []
    for step in contact_steps:
        if not raw_contact_intervals or step > raw_contact_intervals[-1][1] + 1:
            raw_contact_intervals.append((step, step))
        else:
            raw_contact_intervals[-1] = (raw_contact_intervals[-1][0], step)
    contact_gap_tolerance_steps = 6
    contact_intervals: list[tuple[int, int]] = []
    for start, end in raw_contact_intervals:
        if (
            not contact_intervals
            or start > contact_intervals[-1][1] + contact_gap_tolerance_steps + 1
        ):
            contact_intervals.append((start, end))
        else:
            contact_intervals[-1] = (contact_intervals[-1][0], end)
    final = task.environment.dynamic_object_state("tomato_soup_can")
    return {
        "suite": task.suite_name,
        "variant": task.metadata()["variant"],
        "logical_status": task.logical_status,
        "status_step": task.status_step,
        "success_reason": task.success_reason,
        "failure_reason": task.failure_reason,
        "final_step": task.step_count,
        "rollout_done": task.rollout_done,
        **_rollout_timing(task),
        "actions_sent": trace["actions"],
        "all_actions_7d": trace["all_actions_7d"],
        "all_finite": trace["all_finite"],
        "joint_limits_respected": trace["joint_limits_respected"],
        "instruction": task.environment.language,
        "initial_can_position_m": initial.position.tolist(),
        "target_center_xy_m": target_xy.tolist(),
        "source_target_distance_m": push_distance,
        "contact_height_m": contact_height,
        "contact_height_above_table_m": contact_height - alignment.TABLE_TOP_Z,
        "maximum_can_lift_m": maximum_lift,
        "maximum_can_tilt_degrees": maximum_tilt,
        "minimum_finger_opening_m": minimum_finger_opening,
        "final_can_state": final.to_dict(),
        "completed_push_strokes": 1,
        "contact_intervals": [list(interval) for interval in contact_intervals],
        "contact_interval_count": len(contact_intervals),
        "raw_contact_intervals": [
            list(interval) for interval in raw_contact_intervals
        ],
        "raw_contact_interval_count": len(raw_contact_intervals),
        "contact_gap_tolerance_steps": contact_gap_tolerance_steps,
        "contact_policy_steps": len(contact_steps),
        "total_pushed_distance_m": total_pushed_distance,
        "deliberate_recontact_strokes": False,
        "schedule_policy_steps": trace["actions"],
        "stage_states": stage_states,
        "gripper_command": "open for every non-neutral expert action",
        "no_live_qpos_writes": True,
        "snapshots": trace["snapshots"],
    }
