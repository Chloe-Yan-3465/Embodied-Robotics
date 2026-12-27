"""Record accepted expert episodes for all four benchmark suites.

Episode counts and pose perturbation come from ``SUITE_SCHEDULE``: the three
object suites are recorded with perturbed object poses, while the fixed button
panel is recorded unperturbed. Each episode is audited before it is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.demonstration_recorder import (
    DemonstrationRecorder,
    EpisodeData,
    observation_max_differences,
    write_episode_group,
)
from benchmark.generate_pilot_demonstrations import (
    EpisodePlan,
    POLICY_HZ,
    RecordingTaskProxy,
    build_task,
    frozen_hash_audit,
    pilot_plans,
    run_accepted_expert,
)
from benchmark.tasks import MAX_STEPS

DATA_DIR = ROOT / "data"
HDF5_PATH = DATA_DIR / "multitask_demonstrations.hdf5"
MANIFEST_PATH = DATA_DIR / "multitask_manifest.json"
SPLIT_PATH = DATA_DIR / "multitask_split.json"

# ButtonSequenceTask rejects perturbation because the panel is fixed, so only the
# object suites receive the lighter XY/yaw perturbation.
SUITE_SCHEDULE = {
    "selected_object": {"train": 50, "validation": 10, "perturbed": True},
    "push_can": {"train": 50, "validation": 10, "perturbed": True},
    "left_right": {"train": 50, "validation": 10, "perturbed": True},
    "button_sequence": {"train": 5, "validation": 2, "perturbed": False},
}
SEED_STRIDE = 100
# NVIDIA's offscreen backend can differ by one code value between two renders of
# an unchanged state, so repeated renders are compared with a 1 LSB tolerance.
RENDER_TOLERANCE = 1


def _schedule(plan: EpisodePlan) -> dict[str, Any]:
    return SUITE_SCHEDULE[plan.suite]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _variant_key(plan: EpisodePlan) -> str:
    return f"{plan.suite}/{plan.semantic_variant}"


def _jobs() -> list[tuple[int, int, bool]]:
    """(variant index, seed, audit_alignment) for every planned episode."""
    jobs: list[tuple[int, int, bool]] = []
    for index, plan in enumerate(pilot_plans()):
        schedule = _schedule(plan)
        base = 1000 + SEED_STRIDE * index
        total = schedule["train"] + schedule["validation"]
        for offset in range(total):
            jobs.append((index, base + offset, offset == 0))
    return jobs


def _split(plans: tuple[EpisodePlan, ...]) -> dict[str, Any]:
    train_ids: list[str] = []
    validation_ids: list[str] = []
    train_seeds: dict[str, list[int]] = {}
    validation_seeds: dict[str, list[int]] = {}
    for index, plan in enumerate(plans):
        schedule = _schedule(plan)
        base = 1000 + SEED_STRIDE * index
        train = [base + offset for offset in range(schedule["train"])]
        validation = [
            base + schedule["train"] + offset
            for offset in range(schedule["validation"])
        ]
        train_ids.extend(plan.episode_id(seed) for seed in train)
        validation_ids.extend(plan.episode_id(seed) for seed in validation)
        key = _variant_key(plan)
        train_seeds[key] = train
        validation_seeds[key] = validation
    return {
        "rule": (
            "per semantic variant: first train seeds, then validation seeds; "
            + ", ".join(
                f"{suite} {schedule['train']}/{schedule['validation']}"
                for suite, schedule in SUITE_SCHEDULE.items()
            )
        ),
        "object_pose_mode": "XY +-8 mm, yaw +-5 deg for object suites; button panel fixed",
        "variants": [_variant_key(plan) for plan in pilot_plans()],
        "suite_schedule": SUITE_SCHEDULE,
        "train_episode_ids": train_ids,
        "validation_episode_ids": validation_ids,
        "train_seeds": train_seeds,
        "validation_seeds": validation_seeds,
    }


def _record_episode(
    variant_index: int, seed: int, *, audit_alignment: bool
) -> tuple[dict, dict | None, EpisodeData]:
    plans = pilot_plans()
    template = plans[variant_index]
    plan = EpisodePlan(
        suite=template.suite,
        task_name=template.task_name,
        variant=template.variant,
        semantic_variant=template.semantic_variant,
        seeds=(seed, seed),
        perturbed=_schedule(template)["perturbed"],
    )
    episode_id = plan.episode_id(seed)
    task = build_task(plan)
    try:
        task.reset(seed=seed, variant=plan.variant, perturbed=plan.perturbed)
        initial = task.get_observation()
        metadata = {
            "episode_id": episode_id,
            "task_name": plan.task_name,
            "benchmark_suite_name": task.suite_name,
            "suite": plan.suite,
            "variant": (
                list(plan.variant) if isinstance(plan.variant, tuple) else plan.variant
            ),
            "semantic_variant": plan.semantic_variant,
            "language": plan.instruction(),
            "seed": seed,
            "perturbed": plan.perturbed,
            "object_pose_mode": (
                "XY +-8 mm, yaw +-5 deg"
                if plan.perturbed
                else "fixed canonical pose (panel is immutable)"
            ),
            "policy_hz": POLICY_HZ,
            "max_steps": MAX_STEPS,
            "reset_determinism": "task class + variant + seed + perturbed flag",
            "camera_orientation": "native MuJoCo raw RGB; no rotation",
            "action_semantics": "normalized public [dx,dy,dz,drx,dry,drz,gripper]",
        }
        recorder = DemonstrationRecorder()
        recorder.begin_episode(initial, metadata)
        proxy = RecordingTaskProxy(task, recorder, audit_live_alignment=audit_alignment)
        result = run_accepted_expert(plan, proxy)
        if result["logical_status"] != "success":
            raise RuntimeError(
                f"Accepted expert failed for {episode_id}: {result['failure_reason']}"
            )
        episode = recorder.finalize_episode(
            success=True,
            success_step=result["success_step"],
            success_reason=result["success_reason"],
        )
        terminal = observation_max_differences(
            recorder.current_observation, result["snapshots"]["status"]
        )
        if (
            terminal["base_rgb"] > RENDER_TOLERANCE
            or terminal["wrist_rgb"] > RENDER_TOLERANCE
            or terminal["state"] > 1e-6
        ):
            raise RuntimeError(f"Terminal observation mismatch: {episode_id}")
        entry = {
            "episode_id": episode_id,
            "task": plan.task_name,
            "suite": plan.suite,
            "variant": (
                list(plan.variant) if isinstance(plan.variant, tuple) else plan.variant
            ),
            "semantic_variant": plan.semantic_variant,
            "instruction": plan.instruction(),
            "seed": seed,
            "perturbed": plan.perturbed,
            "success": True,
            "success_step": int(episode.metadata["success_step"]),
            "num_actions": int(episode.metadata["num_actions"]),
            "num_observations": int(episode.metadata["num_observations"]),
            "hdf5_group": f"/episodes/{episode_id}",
        }
        alignment = None
        if audit_alignment:
            alignment = {
                "episode_id": episode_id,
                **proxy.alignment,
                "terminal_status_vs_saved_observation": terminal,
                "maximum_preexecution_clip_delta": proxy.maximum_preexecution_clip_delta,
                "maximum_controller_requested_action_difference": (
                    proxy.maximum_controller_requested_action_difference
                ),
                "maximum_controller_clipped_action_difference": (
                    proxy.maximum_controller_clipped_action_difference
                ),
                "render_tolerance_code_values": RENDER_TOLERANCE,
            }
        return entry, alignment, episode
    finally:
        task.close()


def _record_job(job: tuple[int, int, bool]) -> tuple[dict, dict | None, EpisodeData]:
    variant_index, seed, audit = job
    return _record_episode(variant_index, seed, audit_alignment=audit)


def _audit(hdf5_path: Path, entries: list[dict], plans: tuple[EpisodePlan, ...]) -> dict:
    expected_ids = [_plan_episode_ids(plan, index) for index, plan in enumerate(plans)]
    flat_expected = [episode for group in expected_ids for episode in group]
    result: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "transition_convention": "observation[t] -- action[t] --> observation[t+1]",
        "object_pose_mode": "XY +-8 mm, yaw +-5 deg for object suites; button panel fixed",
        "episode_count": len(entries),
        "variant_count": len(plans),
        "suite_schedule": SUITE_SCHEDULE,
        "train_episodes": sum(_schedule(plan)["train"] for plan in plans),
        "validation_episodes": sum(
            _schedule(plan)["validation"] for plan in plans
        ),
        "actions_by_suite": {},
        "lengths": {},
        "sha256": _sha256(hdf5_path),
        "file_size_bytes": hdf5_path.stat().st_size,
    }
    if len(flat_expected) != len(entries):
        raise RuntimeError("Planned episode bookkeeping mismatch")
    with h5py.File(hdf5_path, "r") as handle:
        ids = tuple(handle["episodes"].keys())
        checks = {
            "ordered_episode_ids": list(ids) == flat_expected,
            "root_episode_count": int(handle.attrs["episode_count"]) == len(entries),
            "transition_convention": str(handle.attrs["transition_convention"])
            == "observation[t] -- action[t] --> observation[t+1]",
            "native_camera_orientation": str(handle.attrs["camera_orientation"])
            == "native MuJoCo raw RGB; no rotation",
            "action_semantics": str(handle.attrs["action_semantics"])
            == "normalized public [dx,dy,dz,drx,dry,drz,gripper]",
        }
        lengths: list[int] = []
        actions_by_suite: Counter[str] = Counter()
        episodes_by_suite: Counter[str] = Counter()
        for episode_id in ids:
            group = handle[f"episodes/{episode_id}"]
            actions = int(group["action"].shape[0])
            observations = int(group["state"].shape[0])
            if observations != actions + 1:
                raise RuntimeError(f"Observation/action mismatch: {episode_id}")
            if group["base_rgb"].shape[0] != observations:
                raise RuntimeError(f"Camera frame mismatch: {episode_id}")
            if not bool(group.attrs["success"]):
                raise RuntimeError(f"Episode not marked successful: {episode_id}")
            lengths.append(actions)
            actions_by_suite[str(group.attrs["suite"])] += actions
            episodes_by_suite[str(group.attrs["suite"])] += 1
    result["checks"] = checks
    result["actions_by_suite"] = dict(actions_by_suite)
    result["episodes_by_suite"] = dict(episodes_by_suite)
    result["lengths"] = {
        "min": int(min(lengths)),
        "mean": float(np.mean(lengths)),
        "max": int(max(lengths)),
        "total_actions": int(sum(lengths)),
    }
    result["status"] = "PASS" if all(checks.values()) else "FAIL"
    return result


def _plan_episode_ids(plan: EpisodePlan, index: int) -> list[str]:
    schedule = _schedule(plan)
    base = 1000 + SEED_STRIDE * index
    return [
        plan.episode_id(seed)
        for seed in range(base, base + schedule["train"] + schedule["validation"])
    ]


def _existing_progress(
    episodes: h5py.Group, jobs: list[tuple[int, int, bool]]
) -> tuple[list[dict], dict[str, dict], list[str]]:
    plans = pilot_plans()
    completed: list[dict] = []
    alignments: dict[str, dict] = {}
    ordered: list[str] = []
    index = 0
    while index < len(jobs):
        variant_index, seed, _ = jobs[index]
        episode_id = plans[variant_index].episode_id(seed)
        if episode_id not in episodes:
            break
        group = episodes[episode_id]
        attrs = group.attrs
        variant = json.loads(str(attrs["variant_json"]))
        completed.append(
            {
                "episode_id": episode_id,
                "task": str(attrs["task_name"]),
                "suite": str(attrs["suite"]),
                "variant": variant,
                "semantic_variant": str(attrs["semantic_variant"]),
                "instruction": str(attrs["language"]),
                "seed": int(attrs["seed"]),
                "perturbed": bool(attrs["perturbed"]),
                "success": bool(attrs["success"]),
                "success_step": int(attrs["success_step"]),
                "num_actions": int(attrs["num_actions"]),
                "num_observations": int(attrs["num_observations"]),
                "hdf5_group": f"/episodes/{episode_id}",
            }
        )
        ordered.append(episode_id)
        audit_json = attrs.get("alignment_audit_json")
        if audit_json is not None:
            alignments[str(attrs["suite"])] = json.loads(str(audit_json))
        index += 1
    return completed, alignments, ordered


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    pending = HDF5_PATH.with_suffix(".incomplete.hdf5")
    for path in (HDF5_PATH, MANIFEST_PATH, SPLIT_PATH):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    frozen_before = frozen_hash_audit()
    if not frozen_before["all_match"]:
        mismatched = [k for k, v in frozen_before["matches"].items() if not v]
        raise RuntimeError(f"Frozen benchmark hash mismatch: {mismatched}")

    plans = pilot_plans()
    jobs = _jobs()
    entries: list[dict] = []
    alignments: dict[str, dict] = {}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    handle = h5py.File(pending, "a" if pending.exists() else "w", libver="latest")
    try:
        if pending.exists() and "episodes" in handle:
            entries, alignments, _ = _existing_progress(handle["episodes"], jobs)
            print(f"Resuming: {len(entries)}/{len(jobs)} episodes present", flush=True)
        else:
            handle.attrs["format"] = "embodied-robotics-suite-demonstrations"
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
            handle.attrs["object_pose_mode"] = (
                "XY +-8 mm, yaw +-5 deg for object suites; button panel fixed"
            )
            handle.attrs["created_at_utc"] = datetime.now(timezone.utc).isoformat()
            handle.create_group("episodes", track_order=True)
        episodes = handle["episodes"]
        remaining = jobs[len(entries):]
        started = time.time()
        results: Iterable[tuple[dict, dict | None, EpisodeData]]
        pool = None
        if args.workers == 1 or len(remaining) <= 1:
            results = (_record_job(job) for job in remaining)
        else:
            pool = ProcessPoolExecutor(max_workers=min(args.workers, len(remaining)))
            results = pool.map(_record_job, remaining, chunksize=1)
        try:
            for entry, alignment, episode in results:
                group = write_episode_group(episodes, episode)
                if alignment is not None:
                    group.attrs["alignment_audit_json"] = json.dumps(alignment)
                    alignments[str(entry["suite"])] = alignment
                entries.append(entry)
                handle.flush()
                print(
                    f"[{len(entries):03d}/{len(jobs):03d}] {entry['episode_id']} "
                    f"steps={entry['success_step']} elapsed={time.time() - started:.0f}s",
                    flush=True,
                )
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
        handle.attrs["episode_count"] = len(entries)
    finally:
        handle.close()

    audit = _audit(pending, entries, plans)
    if audit["status"] != "PASS":
        raise RuntimeError(f"Dataset audit failed: {audit['checks']}")
    frozen_after = frozen_hash_audit()
    if not frozen_after["all_match"] or frozen_after["actual"] != frozen_before["actual"]:
        raise RuntimeError("Frozen benchmark changed during demonstration generation")

    split = _split(plans)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": HDF5_PATH.relative_to(ROOT).as_posix(),
        "format": "HDF5",
        "schema": "/episodes/<episode_id>/{base_rgb,wrist_rgb,state,action}",
        "transition_convention": "observation[t] -- action[t] --> observation[t+1]",
        "object_pose_mode": audit["object_pose_mode"],
        "episode_count": len(entries),
        "counts_by_suite": audit["episodes_by_suite"],
        "train_per_variant": {
            key: value["train"] for key, value in SUITE_SCHEDULE.items()
        },
        "validation_per_variant": {
            key: value["validation"] for key, value in SUITE_SCHEDULE.items()
        },
        "alignment_audits": alignments,
        "frozen_hash_audit_before": frozen_before,
        "frozen_hash_audit_after": frozen_after,
        "episodes": entries,
    }
    os.replace(pending, HDF5_PATH)
    for path, payload in ((MANIFEST_PATH, manifest), (SPLIT_PATH, split)):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    print(json.dumps({k: audit[k] for k in (
        "status", "episode_count", "variant_count", "train_episodes",
        "validation_episodes", "actions_by_suite", "lengths", "sha256",
    )}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
