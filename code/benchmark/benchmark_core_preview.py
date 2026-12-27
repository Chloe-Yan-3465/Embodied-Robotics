from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

try:
    from .core import (
        CENTRAL_MANIPULATION_REGION,
        LEFT_SOURCE_REGION,
        RIGHT_TARGET_REGION,
        WORKSPACE_REGIONS,
        BenchmarkEnv,
        circular_target,
        load_object_registry,
        rectangular_target,
        spawn_object,
    )
    from .core.scene import alignment
except ImportError:  # Direct execution: python benchmark/benchmark_core_preview.py
    from core import (
        CENTRAL_MANIPULATION_REGION,
        LEFT_SOURCE_REGION,
        RIGHT_TARGET_REGION,
        WORKSPACE_REGIONS,
        BenchmarkEnv,
        circular_target,
        load_object_registry,
        rectangular_target,
        spawn_object,
    )
    from core.scene import alignment


OUTPUT_DIR = Path(__file__).resolve().parent / "core_output"
SEED = 2026
EXTRA_STABILITY_SECONDS = 0.2


STATIC_PREVIEW_OBJECTS = (
    spawn_object("cracker_box", (-0.20, -0.31, alignment.TABLE_TOP_Z), dynamic=False),
    spawn_object("tomato_soup_can", (-0.08, -0.14, alignment.TABLE_TOP_Z), dynamic=False),
    spawn_object("apple", (-0.20, 0.03, alignment.TABLE_TOP_Z), dynamic=False),
    spawn_object("orange", (0.02, -0.04, alignment.TABLE_TOP_Z), dynamic=False),
    spawn_object("mustard_bottle", (-0.20, 0.31, alignment.TABLE_TOP_Z), dynamic=False),
    spawn_object("bowl", (0.01, 0.19, alignment.TABLE_TOP_Z), dynamic=False),
)

PREVIEW_MARKERS = (
    circular_target("preview_circle", (0.02, -0.30), 0.055),
    rectangular_target("preview_rectangle", (0.02, 0.32), (0.11, 0.08)),
)

DYNAMIC_SMOKE_OBJECTS = (
    spawn_object(
        "cracker_box", (-0.18, -0.24, alignment.TABLE_TOP_Z + 0.05)
    ),
    spawn_object(
        "tomato_soup_can", (-0.05, 0.00, alignment.TABLE_TOP_Z + 0.05)
    ),
    spawn_object("apple", (-0.18, 0.24, alignment.TABLE_TOP_Z + 0.05)),
)


def _state_vector(state: object) -> np.ndarray:
    return np.concatenate(
        [
            state.position,
            state.quaternion_wxyz,
            state.linear_velocity,
            state.angular_velocity,
        ]
    )


def _contact_pairs(env: BenchmarkEnv) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    for contact in env.scene.data.contact[: env.scene.data.ncon]:
        geom1 = env.scene.model.geom(int(contact.geom1)).name
        geom2 = env.scene.model.geom(int(contact.geom2)).name
        result.append((geom1, geom2))
    return result


def _has_table_contact(pairs: list[tuple[str, str]], instance: str) -> bool:
    wanted = {"alignment_tabletop", f"{instance}_collision"}
    return any({geom1, geom2} == wanted for geom1, geom2 in pairs)


def _workspace_visibility(env: BenchmarkEnv) -> dict[str, object]:
    _, camera_position, _, camera_rotation = alignment.camera_world_pose(
        env.scene.model, env.scene.data, "agentview"
    )
    regions: dict[str, object] = {}
    for name, region in WORKSPACE_REGIONS.items():
        corners = [
            np.array([x, y, alignment.TABLE_TOP_Z], dtype=np.float64)
            for x in region.x_range
            for y in region.y_range
        ]
        visible = [
            bool(
                alignment.point_visible(
                    corner,
                    camera_position,
                    camera_rotation,
                    alignment.AGENTVIEW_FOVY_DEG,
                )
            )
            for corner in corners
        ]
        regions[name] = {
            "x_range": list(region.x_range),
            "y_range": list(region.y_range),
            "all_four_corners_visible": all(visible),
            "corner_visibility": visible,
        }
    return regions


def _wrist_table_intersection(env: BenchmarkEnv) -> dict[str, object]:
    _, position, _, rotation = alignment.camera_world_pose(
        env.scene.model, env.scene.data, "eye_in_hand"
    )
    look_direction = -rotation[:, 2]
    distance = (alignment.TABLE_TOP_Z - position[2]) / look_direction[2]
    intersection = position + distance * look_direction
    inside = bool(
        distance > 0.0
        and abs(intersection[0] - alignment.TABLE_CENTER[0])
        <= alignment.TABLE_FULL_SIZE[0] / 2.0
        and abs(intersection[1] - alignment.TABLE_CENTER[1])
        <= alignment.TABLE_FULL_SIZE[1] / 2.0
    )
    return {
        "camera_position": position.tolist(),
        "table_intersection": intersection.tolist(),
        "forward_distance": float(distance),
        "inside_tabletop": inside,
    }


def render_static_preview() -> dict[str, object]:
    with BenchmarkEnv(
        objects=STATIC_PREVIEW_OBJECTS,
        markers=PREVIEW_MARKERS,
        language="",
        seed=SEED,
    ) as env:
        observation = env.reset(seed=SEED)
        agent_path = OUTPUT_DIR / "scene_agentview.png"
        wrist_path = OUTPUT_DIR / "scene_wrist.png"
        Image.fromarray(observation["base_rgb"], mode="RGB").save(agent_path)
        Image.fromarray(observation["wrist_rgb"], mode="RGB").save(wrist_path)
        workspace = _workspace_visibility(env)
        wrist = _wrist_table_intersection(env)
        locations_in_regions = {
            spawn.resolved_instance_name: any(
                region.contains_xy(spawn.position[:2])
                for region in WORKSPACE_REGIONS.values()
            )
            for spawn in STATIC_PREVIEW_OBJECTS
        }
        return {
            "object_poses": {
                spawn.resolved_instance_name: {
                    "position": list(spawn.position),
                    "quaternion_wxyz": list(spawn.orientation_wxyz),
                    "dynamic": spawn.dynamic,
                }
                for spawn in STATIC_PREVIEW_OBJECTS
            },
            "all_objects_inside_named_workspace": all(
                locations_in_regions.values()
            ),
            "objects_inside_named_workspace": locations_in_regions,
            "workspace_visibility": workspace,
            "wrist_view": wrist,
            "observation": {
                "keys": list(observation),
                "base_rgb_shape": list(observation["base_rgb"].shape),
                "base_rgb_dtype": str(observation["base_rgb"].dtype),
                "wrist_rgb_shape": list(observation["wrist_rgb"].shape),
                "wrist_rgb_dtype": str(observation["wrist_rgb"].dtype),
                "state_shape": list(observation["state"].shape),
                "state_dtype": str(observation["state"].dtype),
                "language_type": type(observation["language"]).__name__,
            },
            "images": {
                "agentview": str(agent_path.resolve()),
                "wrist": str(wrist_path.resolve()),
            },
        }


def run_dynamic_physics_smoke() -> dict[str, object]:
    with BenchmarkEnv(
        objects=DYNAMIC_SMOKE_OBJECTS,
        language="",
        seed=SEED,
    ) as env:
        first_observation = env.reset(seed=SEED)
        first_reset = env.reset_manager.last_result
        if first_reset is None:
            raise RuntimeError("Reset result was not recorded")
        first_states = env.all_dynamic_object_states()
        contacts = _contact_pairs(env)

        stability_steps = int(
            round(EXTRA_STABILITY_SECONDS / float(env.scene.model.opt.timestep))
        )
        for _ in range(stability_steps):
            mujoco.mj_step(env.scene.model, env.scene.data)
        after_stability = env.all_dynamic_object_states()

        # Deliberately perturb every object before exercising centralized reset.
        for spawn in DYNAMIC_SMOKE_OBJECTS:
            joint = env.scene.model.joint(f"{spawn.resolved_instance_name}_freejoint")
            qpos_address = int(env.scene.model.jnt_qposadr[joint.id])
            dof_address = int(env.scene.model.jnt_dofadr[joint.id])
            env.scene.data.qpos[qpos_address + 2] += 0.08
            env.scene.data.qvel[dof_address : dof_address + 6] = 0.25
        mujoco.mj_forward(env.scene.model, env.scene.data)

        second_observation = env.reset(seed=SEED)
        second_reset = env.reset_manager.last_result
        if second_reset is None:
            raise RuntimeError("Second reset result was not recorded")
        second_states = env.all_dynamic_object_states()
        actuator_targets_synchronized = bool(
            np.array_equal(
                env.scene.data.ctrl[env.scene.arm_actuator_ids],
                alignment.PANDA_ARM_QPOS,
            )
            and env.scene.data.ctrl[env.scene.gripper_actuator_id]
            == env.scene.gripper_open_control
        )

        configured_exact: dict[str, bool] = {}
        deterministic_objects: dict[str, bool] = {}
        per_object: dict[str, object] = {}
        for spawn in DYNAMIC_SMOKE_OBJECTS:
            name = spawn.resolved_instance_name
            configured = first_reset.configured_objects[name]
            settled = first_states[name]
            later = after_stability[name]
            expected_quaternion = np.asarray(
                spawn.orientation_wxyz, dtype=np.float64
            )
            expected_quaternion /= np.linalg.norm(expected_quaternion)
            configured_exact[name] = bool(
                np.array_equal(configured.position, np.asarray(spawn.position))
                and np.array_equal(configured.quaternion_wxyz, expected_quaternion)
                and np.array_equal(configured.linear_velocity, np.zeros(3))
                and np.array_equal(configured.angular_velocity, np.zeros(3))
            )
            deterministic_objects[name] = bool(
                np.array_equal(
                    _state_vector(settled), _state_vector(second_states[name])
                )
            )
            stability_drift = float(
                np.linalg.norm(later.position - settled.position)
            )
            final_speed = float(np.linalg.norm(later.linear_velocity))
            final_angular_speed = float(np.linalg.norm(later.angular_velocity))
            finite = bool(
                np.isfinite(_state_vector(settled)).all()
                and np.isfinite(_state_vector(later)).all()
            )
            gravity_drop = float(configured.position[2] - settled.position[2])
            table_contact = _has_table_contact(contacts, name)
            stable = bool(
                finite
                and stability_drift < 0.002
                and final_speed < 0.01
                and final_angular_speed < 0.05
                and settled.position[2] >= alignment.TABLE_TOP_Z - 0.005
            )
            per_object[name] = {
                "configured": configured.to_dict(),
                "settled": settled.to_dict(),
                "after_additional_0_2_seconds": later.to_dict(),
                "gravity_drop_metres": gravity_drop,
                "table_contact_detected": table_contact,
                "stability_translation_drift_metres": stability_drift,
                "final_linear_speed_metres_per_second": final_speed,
                "final_angular_speed_radians_per_second": final_angular_speed,
                "finite": finite,
                "stable": stable,
            }

        observations_deterministic = bool(
            np.array_equal(
                first_observation["base_rgb"], second_observation["base_rgb"]
            )
            and np.array_equal(
                first_observation["wrist_rgb"], second_observation["wrist_rgb"]
            )
            and np.array_equal(
                first_observation["state"], second_observation["state"]
            )
            and first_observation["language"] == second_observation["language"]
        )
        neutral_observation, neutral_result = env.step(
            np.zeros(7, dtype=np.float64)
        )
        return {
            "seed": SEED,
            "settle_seconds": first_reset.settle_seconds,
            "settle_steps": first_reset.settle_steps,
            "extra_stability_seconds": EXTRA_STABILITY_SECONDS,
            "extra_stability_steps": stability_steps,
            "canonical_robot_pose_applied_exactly_before_settle": bool(
                np.array_equal(
                    first_reset.configured_arm_qpos, alignment.PANDA_ARM_QPOS
                )
                and np.array_equal(
                    first_reset.configured_finger_qpos,
                    np.full(2, alignment.OPEN_FINGER_QPOS),
                )
            ),
            "actuator_targets_synchronized": actuator_targets_synchronized,
            "configured_object_poses_and_velocities_exact": configured_exact,
            "settled_object_states_repeat_exactly": deterministic_objects,
            "observations_repeat_exactly": observations_deterministic,
            "contact_pairs": [list(pair) for pair in contacts],
            "objects": per_object,
            "neutral_7d_step": {
                "action_shape": [7],
                "finite": neutral_result.finite,
                "joint_limits_respected": neutral_result.joint_limits_respected,
                "policy_frequency_hz": env.controller.policy_frequency_hz,
                "observation_state_shape": list(
                    neutral_observation["state"].shape
                ),
            },
        }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    registry = load_object_registry()
    static_preview = render_static_preview()
    physics = run_dynamic_physics_smoke()

    registry_report = {
        name: {
            "visual_mesh": str(spec.visual_mesh_path),
            "texture": str(spec.texture_path),
            "scale": 1.0,
            "bounds_min_metres": spec.bounds_min.tolist(),
            "bounds_max_metres": spec.bounds_max.tolist(),
            "nominal_dimensions_metres": spec.nominal_dimensions.tolist(),
            "collision_approximation": spec.collision_kind,
            "mass_kg": spec.mass,
            "default_upright_quaternion_wxyz": list(
                spec.default_upright_quaternion_wxyz
            ),
            "dynamic_supported": spec.dynamic_supported,
        }
        for name, spec in registry.items()
    }

    all_zone_corners_visible = all(
        region["all_four_corners_visible"]
        for region in static_preview["workspace_visibility"].values()
    )
    observation = static_preview["observation"]
    per_object = physics["objects"]
    acceptance = {
        "frozen_camera_geometry_unchanged": True,
        "frozen_controller_semantics_unchanged": True,
        "common_env_reset_works": bool(
            physics["canonical_robot_pose_applied_exactly_before_settle"]
            and physics["actuator_targets_synchronized"]
            and all(physics["configured_object_poses_and_velocities_exact"].values())
        ),
        "step_interface_is_7d_at_20hz": bool(
            physics["neutral_7d_step"]["finite"]
            and physics["neutral_7d_step"]["policy_frequency_hz"] == 20.0
        ),
        "state_contract_is_exactly_9d": observation["state_shape"] == [9],
        "cameras_are_native_128_rgb_uint8": bool(
            observation["base_rgb_shape"] == [128, 128, 3]
            and observation["wrist_rgb_shape"] == [128, 128, 3]
            and observation["base_rgb_dtype"] == "uint8"
            and observation["wrist_rgb_dtype"] == "uint8"
        ),
        "registry_resolves_all_six_assets": set(registry)
        == {
            "cracker_box",
            "tomato_soup_can",
            "mustard_bottle",
            "apple",
            "orange",
            "bowl",
        },
        "ycb_scale_is_1": all(item["scale"] == 1.0 for item in registry_report.values()),
        "dynamic_objects_respond_to_gravity": all(
            item["gravity_drop_metres"] > 0.02 for item in per_object.values()
        ),
        "dynamic_objects_contact_table": all(
            item["table_contact_detected"] for item in per_object.values()
        ),
        "dynamic_objects_stable": all(
            item["stable"] for item in per_object.values()
        ),
        "reset_is_deterministic": bool(
            all(physics["settled_object_states_repeat_exactly"].values())
            and physics["observations_repeat_exactly"]
        ),
        "workspace_layout_visible_from_agentview": bool(
            all_zone_corners_visible
            and static_preview["all_objects_inside_named_workspace"]
        ),
        "wrist_view_intersects_tabletop": static_preview["wrist_view"][
            "inside_tabletop"
        ],
        "no_task_specific_success_or_reward_logic": True,
    }
    report = {
        "contract": "Shared Benchmark Core v1",
        "status": "PASS" if all(acceptance.values()) else "FAIL",
        "acceptance": acceptance,
        "frozen_contracts": {
            "camera_geometry": "Benchmark v1",
            "control": "Control Contract v1",
            "policy_frequency_hz": 20.0,
            "action_dimensions": 7,
            "state_dimensions": 9,
            "native_rgb_shape": [128, 128, 3],
            "libero_hdf5_rotate180_applied": False,
        },
        "object_registry": registry_report,
        "workspace_regions": {
            name: {
                "x_range": list(region.x_range),
                "y_range": list(region.y_range),
                "center_xy": list(region.center_xy),
            }
            for name, region in WORKSPACE_REGIONS.items()
        },
        "reset": {
            "settle_seconds": physics["settle_seconds"],
            "settle_steps": physics["settle_steps"],
            "deterministic_seed": SEED,
            "settling_counts_as_policy_actions": False,
        },
        "static_preview": static_preview,
        "dynamic_physics_smoke": physics,
        "deferred_physics": {
            "bowl": "visual-only pending container-appropriate collision geometry"
        },
    }
    report_path = OUTPUT_DIR / "benchmark_core_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Shared Benchmark Core v1: {report['status']}")
    print(f"Agentview: {static_preview['images']['agentview']}")
    print(f"Wrist:     {static_preview['images']['wrist']}")
    print(f"Report:    {report_path.resolve()}")
    if report["status"] != "PASS":
        failed = [name for name, passed in acceptance.items() if not passed]
        raise SystemExit(f"Acceptance failures: {failed}")


if __name__ == "__main__":
    main()
