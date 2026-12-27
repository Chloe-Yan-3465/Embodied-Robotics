import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time


RUN = Path(os.environ.get("EXP3_RUN_DIR", Path(__file__).resolve().parent)).expanduser().resolve()
PROJECT = RUN / "project"
PILOT = RUN / "pilot"
LOGS = RUN / "logs"
TASK_COUNTS = {"selected_object": 10, "push_can": 10, "left_right": 10, "button_sequence": 60}
BASE = PROJECT / "checkpoints/minivla_base.pt"
STEP_FILES = {
    **{step: f"step_{step:05d}.pt" for step in range(20000, 30000, 2000)},
    30000: "final_checkpoint.pt",
}
GIB = 1024 ** 3
ENVIRONMENT = dict(os.environ)
ENVIRONMENT.update(
    MUJOCO_GL="egl", CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
    HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
    TMPDIR=str(RUN / "tmp"),
)
ENVIRONMENT["LD_LIBRARY_PATH"] = ":".join(
    filter(None, (str(RUN / "graphics"), ENVIRONMENT.get("LD_LIBRARY_PATH")))
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(stage, **info):
    entry = {"stage": stage, "utc": datetime.now(timezone.utc).isoformat(), **info}
    print(json.dumps(entry, ensure_ascii=False), flush=True)
    with (LOGS / "events.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps(entry, ensure_ascii=False) + "\n")


def command(label, *arguments, cwd=PROJECT, check=True):
    argv = [sys.executable, "-B", "-u", *map(str, arguments)]
    path = LOGS / f"{label}.log"
    started = time.monotonic()
    record(label + "_start", command=shlex.join(argv), cwd=str(cwd), log=str(path))
    with path.open("a", encoding="utf-8") as out:
        print(shlex.join(argv), file=out, flush=True)
        result = subprocess.run(argv, cwd=cwd, env=ENVIRONMENT, stdout=out, stderr=subprocess.STDOUT)
    record(label + "_exit", returncode=result.returncode, seconds=round(time.monotonic() - started, 1))
    if check:
        result.check_returncode()
    return result.returncode


def collect(project, label, pilot=False):
    data = project / "data"
    finals = [data / f"multitask_{name}" for name in ("demonstrations.hdf5", "manifest.json", "split.json")]
    if all(path.is_file() for path in finals):
        record(label + "_verified_existing", path=str(data))
        return
    if pilot:
        command(label, "-c",
                "import sys; from benchmark import generate_suite_demonstrations as g;"
                " [schedule.update(train=1, validation=1) for schedule in g.SUITE_SCHEDULE.values()];"
                " sys.argv=['generate_suite_demonstrations.py','--workers','4']; raise SystemExit(g.main())",
                cwd=project)
    else:
        command(label, "benchmark/generate_suite_demonstrations.py", "--workers", 4, cwd=project)


def verify_dataset(project, train_count, val_count):
    import h5py

    data = project / "data"
    manifest = read(data / "multitask_manifest.json")
    split = read(data / "multitask_split.json")
    train, valid = (set(split[f"{name}_episode_ids"]) for name in ("train", "validation"))
    assert (len(train), len(valid)) == (train_count, val_count) and not train & valid
    assert manifest["episode_count"] == train_count + val_count and len(split["variants"]) == 17
    for key in ("frozen_hash_audit_before", "frozen_hash_audit_after"):
        assert manifest[key]["all_match"]
    episodes = manifest["episodes"]
    assert len({row["seed"] for row in episodes}) == len(episodes)
    assert all(row["seed"] > 10 and row["success"] for row in episodes)
    assert all(row["num_observations"] == row["num_actions"] + 1 for row in episodes)
    assert len({row["suite"] for row in episodes}) == 4
    by_suite = defaultdict(lambda: {"episodes": 0, "actions": 0, "bytes": 0})
    sizes_by_variant = defaultdict(list)
    path = data / "multitask_demonstrations.hdf5"
    with h5py.File(path, "r") as handle:
        groups = handle["episodes"]
        assert set(groups) == train | valid
        for row in episodes:
            group = groups[row["episode_id"]]
            lengths = {group[name].shape[0] for name in ("base_rgb", "wrist_rgb", "state")}
            assert lengths == {row["num_observations"]}
            assert group["action"].shape == (row["num_actions"], 7)
            payload_bytes = sum(item.id.get_storage_size() for item in group.values())
            key = (row["suite"], row["semantic_variant"])
            sizes_by_variant[key].append(payload_bytes)
            suite = by_suite[row["suite"]]
            suite["episodes"] += 1
            suite["actions"] += row["num_actions"]
            suite["bytes"] += payload_bytes
    estimate = sum(max(sizes) * (7 if suite == "button_sequence" else 60)
                   for (suite, _), sizes in sizes_by_variant.items())
    return {"train": train_count, "validation": val_count, "by_suite": dict(by_suite),
            "actual_bytes": path.stat().st_size, "projected_formal_bytes": estimate}


def stats(project, label, expected_episodes):
    command(label, "training/compute_downstream_stats.py",
            "--data", "data/multitask_demonstrations.hdf5", "--split", "data/multitask_split.json",
            "--output", "data/multitask_stats.json", cwd=project)
    baseline = read(project / "data/multitask_stats.json")
    assert baseline["episode_count"] == expected_episodes
    for key, dimensions in (("action_mean", 7), ("action_std", 7), ("state_mean", 9), ("state_std", 9)):
        assert len(baseline[key]) == dimensions and all(math.isfinite(x) for x in baseline[key])


def training(project, profile, output, *, starting_batch=16):
    for batch in (size for size in (16, 8, 4) if size <= starting_batch):
        destination = output if batch == starting_batch else output.with_name(f"{output.name}_batch{batch}")
        label = f"train_{profile}_batch{batch}"
        expected = destination / "training_metrics.json"
        if expected.is_file() and read(expected)["status"] == "complete":
            code = 0
        else:
            if destination.exists():
                original = destination
                attempt = 2
                while destination.exists():
                    destination = original.with_name(f"{original.name}_attempt{attempt}")
                    attempt += 1
                record("preserved_interrupted_training", old=str(original), new=str(destination))
            code = command(label, "training/run_experiment_training.py", "--profile", profile,
                           "--physical-batch", batch, "--output", destination, cwd=project, check=False)
        if code == 0:
            data = read(destination / "training_metrics.json")
            steps = 50 if profile == "pilot" else 30000
            assert data["status"] == "complete" and len(data["train"]) == steps
            assert [row["step"] for row in data["train"]] == list(range(1, steps + 1))
            assert all(math.isfinite(row["loss"]) for row in [*data["train"], *data["validation"]])
            return destination, batch
        if "OutOfMemoryError" not in (LOGS / f"{label}.log").read_text(encoding="utf-8", errors="replace"):
            raise RuntimeError(f"Training failed, see {label}.log")
        record("training_batch_retry", profile=profile, failed_batch=batch)
    raise RuntimeError(f"CUDA memory is insufficient for {profile} training at physical batch 4")


def eval_one(project, log, checkpoint, output, *args, video=False, check=True):
    return command(log, "evaluation/evaluate_multitask.py", "--checkpoint", checkpoint, "--output-dir", output,
                   "--device", "cuda", "--execute-k", 1, "--guidance-scale", 1.0, "--action-samples", 8,
                   *(() if video else ("--no-video",)), *args, cwd=project, check=check)


def verify_evaluation(output, checkpoint, step):
    result = read(output / "multitask_results.json")
    assert result["evaluation_config"]["checkpoint_sha256"] == digest(checkpoint)
    assert result["rollouts"] == 90 and result["checkpoint_step"] == step and result["device"] == "cuda"
    assert {suite: row["rollouts"] for suite, row in result["by_suite"].items()} == TASK_COUNTS
    raw = result["results"]
    assert len(raw) == 90 and all(row["checkpoint_step"] == step for row in raw)
    seed_groups = defaultdict(list)
    for row in raw:
        seed_groups[row["suite"], row["semantic_variant"]].append(row["environment_seed"])
    assert len(seed_groups) == 17
    assert all(sorted(ids) == list(range(1, 11 if suite == "push_can" else 6))
               for (suite, _), ids in seed_groups.items())
    assert result["successes"] == sum(row["success"] for row in raw)
    return result


def inspect_render(project):
    command("probe_nvidia_egl", "-c", """
import json
import numpy as np
from benchmark.generate_pilot_demonstrations import build_task, frozen_hash_audit, pilot_plans
audit = frozen_hash_audit()
assert audit["all_match"], audit
plan = pilot_plans()[0]
task = build_task(plan)
try:
    observation = task.reset(seed=1000, variant=plan.variant, perturbed=plan.perturbed)
    from OpenGL import GL
    for key in ("base_rgb", "wrist_rgb"):
        assert observation[key].shape == (128, 128, 3) and observation[key].dtype == np.uint8
        assert np.std(observation[key]) > 2
    vendor = GL.glGetString(GL.GL_VENDOR).decode()
    renderer = GL.glGetString(GL.GL_RENDERER).decode()
    print(json.dumps({"vendor": vendor, "renderer": renderer, "audit": audit}, indent=2))
    assert "NVIDIA" in vendor.upper() and "NVIDIA" in renderer.upper()
finally:
    task.close()
""", cwd=project)


def preflight():
    ignore = shutil.ignore_patterns("assets", "checkpoints", "__pycache__")
    if not PILOT.exists():
        shutil.copytree(PROJECT, PILOT, ignore=ignore)
        for name in ("assets", "checkpoints"):
            (PILOT / name).symlink_to(PROJECT / name, target_is_directory=True)
    command("probe_cuda_model", "training/probe_cuda.py", cwd=PILOT)
    inspect_render(PILOT)
    collect(PILOT, "pilot_collect", pilot=True)
    data = verify_dataset(PILOT, 17, 17)
    stats(PILOT, "pilot_stats", 17)
    command("pilot_dataset_tests", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests", cwd=PILOT)
    destination, batch = training(PILOT, "pilot", PILOT / "training_output/trial")
    checkpoint = destination / "final_checkpoint.pt"
    command("probe_flow_equivalence", "training/probe_cuda.py", "--checkpoint", checkpoint, cwd=PILOT)
    probe_outputs = PILOT / "platform_rollouts"
    for suite, variant in zip(TASK_COUNTS, (0, 2, 3, 5)):
        video = variant == 2
        case_dir = probe_outputs / suite
        eval_one(PILOT, f"pilot_rollout_{suite}", checkpoint, case_dir,
                 "--variant-index", variant, "--rollout-index", 0, video=video)
        entry, = list((case_dir / suite).glob("*.json"))
        result = read(entry)
        assert result["suite"] == suite and result["checkpoint_step"] == 50
        assert result["device"] == "cuda" and not result["invalid_action"]
        assert result["environment_seed"] == 1 and result["final_step"] > 0
        assert result["evaluation_config"]["checkpoint_sha256"] == digest(checkpoint)
    metrics = read(destination / "training_metrics.json")
    elapsed = metrics["train"][22]["elapsed_seconds"] - metrics["train"][4]["elapsed_seconds"]
    seconds_per_step = elapsed / 18
    # Model checkpoints from both permitted runs, final copied submission, and working headroom.
    required = math.ceil(1.2 * data["projected_formal_bytes"]) + 17 * BASE.stat().st_size + 2 * GIB
    data.update(physical_batch=batch, formal_storage_budget_bytes=required,
                available_bytes=shutil.disk_usage(RUN).free, seconds_per_training_step=seconds_per_step,
                base_sha256=digest(BASE))
    write(RUN / "preflight.json", data)
    record("preflight_verified", **data)


def all_candidates(output, profile):
    metrics = read(output / "training_metrics.json")
    files = {step: output / filename for step, filename in STEP_FILES.items()}
    files.setdefault(int(metrics["best_step"]), output / "best_checkpoint.pt")
    validation = {row["step"]: row["loss"] for row in metrics["validation"]}
    validation[30000] = metrics["final_validation_loss"]
    for step, checkpoint in sorted(files.items()):
        folder = RUN / "evaluation" / profile / f"step_{step:05d}"
        for workers in (4, 2, 1):
            label = f"eval_{profile}_{step:05d}_w{workers}"
            if eval_one(PROJECT, label, checkpoint, folder, "--concurrency", workers, check=False) == 0:
                break
            error = (LOGS / f"{label}.log").read_text(encoding="utf-8", errors="replace")
            if workers == 1 or not any(token in error for token in (
                "OutOfMemoryError", "EGL_BAD_ALLOC", "resource temporarily unavailable", "Resource temporarily unavailable"
            )):
                raise RuntimeError(f"Evaluation failed, see {label}.log")
            record("evaluation_concurrency_retry", profile=profile, step=step, failed_workers=workers)
        score = verify_evaluation(folder, checkpoint, step)
        yield {
            "profile": profile, "epoch_step": step, "checkpoint": str(checkpoint),
            "sha256": score["evaluation_config"]["checkpoint_sha256"],
            "evaluation": str(folder / "multitask_results.json"), "training_output": str(output),
            "mean": score["mean_task_success_rate"], "overall": score["overall_success_rate"],
            "by_suite": score["by_suite"], "validation_loss": validation[step],
            "validation_baseline": step == metrics["best_step"], "late_candidate": step in STEP_FILES,
        }


def ranking(row):
    rates = [Fraction(bucket["successes"], bucket["rollouts"]) for bucket in row["by_suite"].values()]
    return (-sum(rates) / 4, -min(rates), row["validation_loss"], row["epoch_step"])


def choose_retry(baseline):
    weakest = min(baseline["by_suite"], key=lambda suite: baseline["by_suite"][suite]["success_rate"])
    results = read(Path(baseline["evaluation"]))["results"]
    failures = [row for row in results if row["suite"] == weakest and not row["success"]]
    wrong = sum(any(word in (row["failure_reason"] or "").lower() for word in (
        "wrong_button", "wrong_order", "wrong_target", "wrong_object", "distractor"
    )) for row in failures)
    profile = "language-lr" if failures and 2 * wrong > len(failures) else "global-lr"
    if baseline["profile"] == "global-lr":
        profile = "stable-" + profile
    return profile, dict(weakest_suite=weakest, failures=len(failures), wrong_instruction=wrong)


def formal(initial_profile):
    check = read(RUN / "preflight.json")
    assert check["base_sha256"] == digest(BASE)
    existing_bytes = sum(path.stat().st_size for path in PROJECT.glob("data/*.hdf5"))
    if shutil.disk_usage(RUN).free < check["formal_storage_budget_bytes"] - existing_bytes:
        record("needs_storage", required_bytes=check["formal_storage_budget_bytes"] - existing_bytes,
               available_bytes=shutil.disk_usage(RUN).free)
        raise RuntimeError("Projected run exceeds free storage")
    collect(PROJECT, "formal_collect")
    data = verify_dataset(PROJECT, 310, 74)
    write(RUN / "dataset_summary.json", data)
    stats(PROJECT, "formal_stats", 310)
    directory_name = "multitask_finetune" if initial_profile == "baseline" else initial_profile
    first, batch = training(PROJECT, initial_profile, PROJECT / "training_output" / directory_name,
                            starting_batch=check["physical_batch"])
    metrics = read(first / "training_metrics.json")
    record("first_training_complete", profile=initial_profile, steps=30000, best_step=metrics["best_step"],
           best_validation_loss=metrics["best_validation_loss"], physical_batch=batch, output=str(first))
    candidates = list(all_candidates(first, initial_profile))
    write(RUN / "all_candidates.json", candidates)
    winner = min((item for item in candidates if item["epoch_step"] > 0), key=ranking)
    if -ranking(winner)[0] < Fraction(9, 10):
        profile, reason = choose_retry(winner)
        record("followup_selected", profile=profile, best_first_round=winner["mean"], **reason)
        retry, _ = training(PROJECT, profile, PROJECT / "training_output" / profile, starting_batch=batch)
        record("followup_training_complete", profile=profile, output=str(retry))
        candidates.extend(all_candidates(retry, profile))
        write(RUN / "all_candidates.json", candidates)
        winner = min((item for item in candidates if item["epoch_step"] > 0), key=ranking)
    output = RUN / "final_replay"
    eval_one(PROJECT, "final_video_evaluation", Path(winner["checkpoint"]), output,
             "--concurrency", 4, video=True)
    replay = verify_evaluation(output, Path(winner["checkpoint"]), winner["epoch_step"])
    source = read(Path(winner["evaluation"]))
    key = lambda row: (row["suite"], row["semantic_variant"], row["environment_seed"],
                       row["success"], row["final_step"], row["failure_reason"])
    winner = dict(winner, final_replay=str(output / "multitask_results.json"),
                  replay_matches=[key(row) for row in replay["results"]] == [key(row) for row in source["results"]])
    write(RUN / "selection.json", winner)
    record("evaluation_complete", profile=winner["profile"], step=winner["epoch_step"],
           mean=winner["mean"], overall=winner["overall"], replay_matches=winner["replay_matches"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "formal"))
    parser.add_argument("--initial-profile", choices=("baseline", "global-lr"), default="baseline")
    args = parser.parse_args()
    if args.stage == "preflight":
        preflight()
    else:
        formal(args.initial_profile)


if __name__ == "__main__":
    main()
