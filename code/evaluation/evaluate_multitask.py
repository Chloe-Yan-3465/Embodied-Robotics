"""Closed-loop evaluation of one checkpoint over every suite variant.

Five rollouts per variant, fixed object poses, execute-K chunked control.
"""

from __future__ import annotations

import argparse
import errno
import tempfile
import time
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CHECKPOINT = ROOT / "training_output" / "multitask_finetune" / "best_checkpoint.pt"
TRAINING_METRICS = ROOT / "training_output" / "multitask_finetune" / "training_metrics.json"
OUTPUT = ROOT / "evaluation_output" / "multitask"
ROLLOUTS_BY_SUITE = {
    "selected_object": 5,
    "push_can": 10,
    "left_right": 5,
    "button_sequence": 5,
}
# Deterministic rollout seeds, numbered from 1 inside every task variant. The
# environment seed also drives the pose perturbation for object suites, so each
# rollout index evaluates a different pose.
EPISODE_SEED_START = 1
FLOW_STEPS = 5
# Actions executed before re-planning. The harness re-plans after every action;
# execute_k is clamped to the checkpoint's action horizon because a chunk cannot
# supply more steps than it contains.
EXECUTE_K = 1
# Flow draws averaged per chunk. Instruction grounding is the weak link, so the
# conditional mean has to be estimated instead of trusting one noise draw: a
# single draw lets residual noise decide between nearly equally likely modes.
ACTION_SAMPLES = 8
FPS = 20.0
PERTURBED_BY_SUITE = {
    "selected_object": True,
    "push_can": True,
    "left_right": True,
    "button_sequence": False,
}


# A shared disk can temporarily run out of inodes even with free quota.
# Only scratch data may fall back to tmpfs. All results stay on persistent storage.
try:
    tempfile.gettempdir()
except FileNotFoundError:
    if not os.access("/dev/shm", os.W_OK | os.X_OK):
        raise
    tempfile.tempdir = "/dev/shm"


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    for attempt in range(7):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(temporary, path)
            return
        except OSError as exc:
            if exc.errno != errno.ENOSPC or attempt == 6:
                raise
            time.sleep(10)


def _variant_list() -> list[dict[str, Any]]:
    from benchmark.generate_pilot_demonstrations import pilot_plans

    return [
        {
            "index": index,
            "suite": plan.suite,
            "variant": plan.variant,
            "semantic_variant": plan.semantic_variant,
            "instruction": plan.instruction(),
            "episode_prefix": plan.episode_id(0).rsplit("_seed_", 1)[0],
        }
        for index, plan in enumerate(pilot_plans())
    ]


def _evaluation_config(
    checkpoint: Path, device: str, execute_k: int | None, guidance_scale: float,
    action_samples: int | None, save_video: bool,
) -> dict[str, Any]:
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "checkpoint_sha256": digest,
        "device_request": device,
        "renderer": os.environ.get("MUJOCO_GL"),
        "execution_k_request": EXECUTE_K if execute_k is None else execute_k,
        "guidance_scale": guidance_scale,
        "action_samples": ACTION_SAMPLES if action_samples is None else action_samples,
        "flow_steps": FLOW_STEPS,
        "save_video": save_video,
        "action_draw_batching": "batched",
    }


def _worker(
    variant_index: int,
    rollout_index: int,
    execute_k_override: int | None = None,
    guidance_scale: float = 1.0,
    action_samples_override: int | None = None,
    *,
    checkpoint: Path = CHECKPOINT,
    output: Path = OUTPUT,
    device_request: str = "auto",
    save_video: bool = True,
) -> int:
    config = _evaluation_config(
        checkpoint, device_request, execute_k_override, guidance_scale,
        action_samples_override, save_video,
    )
    torch_loaded_before_first_render = "torch" in sys.modules
    if torch_loaded_before_first_render:
        raise RuntimeError("Torch imported before first MuJoCo render")

    from benchmark.generate_pilot_demonstrations import build_task, pilot_plans

    plan = pilot_plans()[variant_index]
    seed = EPISODE_SEED_START + rollout_index
    action_samples = (
        ACTION_SAMPLES if action_samples_override is None else int(action_samples_override)
    )
    task = build_task(plan)
    try:
        observation = task.reset(
            seed=seed, variant=plan.variant,
            perturbed=PERTURBED_BY_SUITE[plan.suite],
        )
        observation = task.get_observation()
        if "torch" in sys.modules:
            raise RuntimeError("A benchmark import loaded Torch before both camera renders")
        if any(observation[key].shape != (128, 128, 3) for key in ("base_rgb", "wrist_rgb")):
            raise RuntimeError("Expected native 128x128 camera observations")

        import torch
        from benchmark.rollout_recorder import RolloutRecorder
        from minivla.normalization import NormalizationStats
        from training.downstream_dataset import IMAGE_MEAN, IMAGE_STD
        from training.model_setup import load_pretrained_model

        if device_request == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA evaluation requested, but CUDA is unavailable")
        device = torch.device(
            "cuda" if device_request == "auto" and torch.cuda.is_available() else
            "cpu" if device_request == "auto" else device_request
        )
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("format") != "mini-vla-multitask-finetune":
            raise RuntimeError("Unexpected fine-tuned checkpoint format")
        stats = NormalizationStats.from_dict(payload["normalization_stats"])
        horizon = int(payload["model_config"]["action_horizon"])
        execute_k = EXECUTE_K
        if execute_k_override is not None:
            execute_k = int(execute_k_override)
        execute_k = min(execute_k, horizon)
        model, tokenizer, stats, _ = load_pretrained_model(
            device=device, stats=stats, action_horizon=horizon
        )
        model.load_state_dict(payload["model_state_dict"], strict=True)
        model.eval()

        image_mean = torch.tensor(IMAGE_MEAN, device=device).view(1, 3, 1, 1)
        image_std = torch.tensor(IMAGE_STD, device=device).view(1, 3, 1, 1)
        instruction = plan.instruction()
        if observation["language"] != instruction:
            raise RuntimeError("Live instruction does not match the planned variant")
        encoded = tokenizer(
            instruction, max_length=32, padding="max_length", truncation=True,
            return_attention_mask=True,
        )
        input_ids = torch.tensor(encoded["input_ids"], dtype=torch.long, device=device).unsqueeze(0)
        attention_mask = torch.tensor(
            encoded["attention_mask"], dtype=torch.long, device=device
        ).unsqueeze(0)
        empty = tokenizer(
            "", max_length=32, padding="max_length", truncation=True,
            return_attention_mask=True,
        )
        empty_ids = torch.tensor(
            empty["input_ids"], dtype=torch.long, device=device
        ).unsqueeze(0)
        empty_mask = torch.tensor(
            empty["attention_mask"], dtype=torch.long, device=device
        ).unsqueeze(0)

        def encode(current: dict[str, Any]):
            def image(key: str) -> torch.Tensor:
                raw = np.asarray(current[key])
                if raw.dtype != np.uint8 or raw.shape != (128, 128, 3):
                    raise RuntimeError(f"Invalid live {key} image")
                chw = torch.from_numpy(np.ascontiguousarray(raw)).permute(2, 0, 1).float()
                chw = chw.unsqueeze(0).to(device)
                return (chw.div_(255.0) - image_mean) / image_std

            raw_state = np.asarray(current["state"], dtype=np.float32)
            if raw_state.shape != (9,) or not np.isfinite(raw_state).all():
                raise RuntimeError("Invalid live 9D state")
            state = stats.normalize_state(
                torch.from_numpy(raw_state.copy()).to(device)
            ).unsqueeze(0)
            return image("base_rgb"), image("wrist_rgb"), state

        def integrate(
            memory: torch.Tensor,
            padding: torch.Tensor,
            noise: torch.Tensor,
            empty_memory: torch.Tensor | None,
            empty_padding: torch.Tensor | None,
        ) -> torch.Tensor:
            x = noise
            dt = 1.0 / FLOW_STEPS
            batch = len(x)
            action_mask = torch.ones(batch, horizon, dtype=torch.bool, device=device)
            for step in range(FLOW_STEPS):
                flow_time = torch.full((batch,), step * dt, device=device, dtype=x.dtype)
                velocity = model.velocity_field(x, flow_time, memory, padding, action_mask)
                if empty_memory is not None:
                    # Classifier-free guidance over the instruction only.
                    uncond = model.velocity_field(
                        x, flow_time, empty_memory, empty_padding, action_mask
                    )
                    velocity = uncond + guidance_scale * (velocity - uncond)
                x = x + dt * velocity
            return x

        def sample_chunk(current: dict[str, Any]) -> torch.Tensor:
            base, wrist, state = encode(current)
            memory, padding = model.encode_observation(
                base, wrist, input_ids, attention_mask, state
            )
            if guidance_scale > 1.0:
                empty_memory, empty_padding = model.encode_observation(
                    base, wrist, empty_ids, empty_mask, state
                )
            else:
                empty_memory, empty_padding = None, None
            # Draw noise in the original order. Integrate independent samples as
            # a batch so each control step needs only five model invocations.
            draws = torch.cat([
                torch.randn((1, horizon, 7), device=device, generator=generator)
                for _ in range(action_samples)
            ])
            samples = integrate(
                memory.expand(action_samples, -1, -1), padding.expand(action_samples, -1),
                draws,
                None if empty_memory is None else empty_memory.expand(action_samples, -1, -1),
                None if empty_padding is None else empty_padding.expand(action_samples, -1),
            )
            total = samples[0:1].clone()
            for sample in samples[1:]:
                total += sample.unsqueeze(0)
            return model.stats.inverse_action(total / action_samples, threshold_gripper=True)

        generator = torch.Generator(device=device).manual_seed(20261213 + seed)
        recorder = RolloutRecorder() if save_video else None
        if recorder is not None:
            recorder.add_frame(observation["base_rgb"])
        gripper_transitions = 0
        previous_gripper = None
        commanded = 0
        invalid = False

        with torch.inference_mode():
            while not task.rollout_done:
                # A latched failure is irreversible in BenchmarkTask. Score-only
                # runs can return it immediately; videos preserve the full tail.
                if not save_video and task.logical_status == "failure":
                    break
                if observation["language"] != instruction:
                    raise RuntimeError("Instruction changed during rollout")
                chunk = sample_chunk(observation)[0].detach().cpu().numpy()
                if chunk.shape != (horizon, 7) or not np.isfinite(chunk).all():
                    invalid = True
                    break
                executed_any = False
                for index in range(execute_k):
                    if task.rollout_done:
                        break
                    action = np.ascontiguousarray(
                        np.clip(chunk[index], -1.0, 1.0), dtype=np.float32
                    )
                    commanded += 1
                    gripper = float(action[6])
                    if previous_gripper is not None and gripper != previous_gripper:
                        gripper_transitions += 1
                    previous_gripper = gripper
                    observation, _ = task.step(action)
                    if recorder is not None:
                        recorder.add_frame(observation["base_rgb"])
                    executed_any = True
                if not executed_any:
                    break

        success = task.logical_status == "success" and not invalid
        output_dir = output / plan.suite
        output_dir.mkdir(parents=True, exist_ok=True)
        # A replayed rollout can flip outcome, and the parent resolves caches by
        # the shared stem, so stale siblings must not survive.
        for stale in output_dir.glob(f"{plan.episode_id(seed)}_*"):
            stale.unlink()
        stem = f"{plan.episode_id(seed)}_{'success' if success else 'failure'}"
        video = (
            recorder.save_mp4(output_dir / f"{stem}.mp4", fps=FPS)
            if recorder is not None else None
        )
        state = task._task_state()
        result = {
            "suite": plan.suite,
            "semantic_variant": plan.semantic_variant,
            "variant": list(plan.variant) if isinstance(plan.variant, tuple) else plan.variant,
            "instruction": instruction,
            "environment_seed": seed,
            "rollout_index": rollout_index,
            "perturbed": PERTURBED_BY_SUITE[plan.suite],
            "torch_loaded_before_first_render": torch_loaded_before_first_render,
            "both_cameras_rendered_before_torch": True,
            "action_horizon": horizon,
            "execution_k": execute_k,
            "guidance_scale": float(guidance_scale),
            "action_samples": action_samples,
            "flow_steps": FLOW_STEPS,
            "checkpoint_step": int(payload["optimizer_step"]),
            "device": str(device),
            "evaluation_config": config,
            "success": success,
            "success_step": int(task.status_step) if success else None,
            "failure_step": int(task.status_step) if task.logical_status == "failure" else None,
            "final_step": int(task.step_count),
            "failure_reason": None if success else (task.failure_reason or "timeout"),
            "invalid_action": bool(invalid),
            "commanded_action_count": commanded,
            "gripper_open_close_transition_count": gripper_transitions,
            "task_state": state,
            "video_path": video["path"] if video is not None else None,
            "video_frame_count": video["source_frame_count"] if video is not None else 0,
        }
        _atomic_json(output_dir / f"{stem}.json", result)
        print(json.dumps({
            "suite": plan.suite,
            "variant": plan.semantic_variant,
            "seed": seed,
            "success": success,
            "step": result["final_step"],
            "reason": result["failure_reason"],
        }), flush=True)
        return 0
    finally:
        task.close()


def _aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_suite: dict[str, dict[str, Any]] = {}
    for suite in sorted({entry["suite"] for entry in results}):
        entries = [entry for entry in results if entry["suite"] == suite]
        variants: dict[str, dict[str, Any]] = {}
        for entry in entries:
            bucket = variants.setdefault(
                entry["semantic_variant"], {"attempts": 0, "successes": 0}
            )
            bucket["attempts"] += 1
            bucket["successes"] += int(entry["success"])
        successes = sum(entry["success"] for entry in entries)
        by_suite[suite] = {
            "rollouts": len(entries),
            "successes": successes,
            "success_rate": successes / len(entries),
            "variants": variants,
        }
    suite_rates = [value["success_rate"] for value in by_suite.values()]
    return {
        "rollouts": len(results),
        "successes": sum(entry["success"] for entry in results),
        "overall_success_rate": sum(entry["success"] for entry in results) / len(results),
        "mean_task_success_rate": float(np.mean(suite_rates)),
        "by_suite": by_suite,
        "rollouts_by_suite": ROLLOUTS_BY_SUITE,
        "rollout_seed_scheme": (
            "deterministic fixed seeds; seed = 1..N independently per variant"
        ),
        "perturbed_by_suite": PERTURBED_BY_SUITE,
        "results": results,
    }


def _parent(
    concurrency: int,
    execute_k_override: int | None = None,
    guidance_scale: float = 1.0,
    action_samples_override: int | None = None,
    *,
    checkpoint: Path | None = None,
    output: Path = OUTPUT,
    device_request: str = "auto",
    save_video: bool = True,
) -> int:
    if checkpoint is None:
        if not TRAINING_METRICS.is_file():
            raise FileNotFoundError(TRAINING_METRICS)
        metrics = json.loads(TRAINING_METRICS.read_text(encoding="utf-8"))
        if metrics.get("status") != "complete":
            raise RuntimeError("Training is not complete")
        checkpoint = CHECKPOINT
    config = _evaluation_config(
        checkpoint, device_request, execute_k_override, guidance_scale,
        action_samples_override, save_video,
    )
    variants = _variant_list()
    split_path = ROOT / "data" / "multitask_split.json"
    if split_path.is_file():
        split = json.loads(split_path.read_text(encoding="utf-8"))
        data_seeds = {
            int(item.rsplit("_seed_", 1)[-1])
            for item in (*split["train_episode_ids"], *split["validation_episode_ids"])
        }
        eval_seeds = {
            EPISODE_SEED_START + rollout
            for rollout in range(max(ROLLOUTS_BY_SUITE.values()))
        }
        if data_seeds & eval_seeds:
            raise RuntimeError(
                f"Evaluation seeds overlap training data seeds: {sorted(data_seeds & eval_seeds)}"
            )
    output.mkdir(parents=True, exist_ok=True)
    jobs = [
        (variant["index"], rollout)
        for variant in variants
        for rollout in range(ROLLOUTS_BY_SUITE[variant["suite"]])
    ]

    def existing(variant_index: int, rollout: int) -> dict[str, Any] | None:
        variant = variants[variant_index]
        seed = EPISODE_SEED_START + rollout
        stem = f"{variant['episode_prefix']}_seed_{seed}"
        matches = sorted((output / variant["suite"]).glob(f"{stem}_*.json"))
        if len(matches) != 1:
            return None
        entry = json.loads(matches[0].read_text(encoding="utf-8"))
        if (entry.get("evaluation_config") != config or entry.get("environment_seed") != seed
                or entry.get("rollout_index") != rollout or entry.get("suite") != variant["suite"]
                or entry.get("semantic_variant") != variant["semantic_variant"]):
            return None
        if save_video and not matches[0].with_suffix(".mp4").is_file():
            return None
        return entry

    def run(job: tuple[int, int]) -> dict[str, Any]:
        variant_index, rollout = job
        cached = existing(variant_index, rollout)
        if cached is not None:
            return cached
        import subprocess

        environment = os.environ.copy()
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        completed = subprocess.run(
            [
                sys.executable, "-B", __file__,
                "--variant-index", str(variant_index),
                "--rollout-index", str(rollout),
                "--checkpoint", str(checkpoint.resolve()),
                "--output-dir", str(output.resolve()),
                "--device", device_request,
                *(("--no-video",) if not save_video else ()),
                *(("--execute-k", str(execute_k_override))
                  if execute_k_override is not None else ()),
                *(("--action-samples", str(action_samples_override))
                  if action_samples_override is not None else ()),
                "--guidance-scale", str(guidance_scale),
            ],
            cwd=ROOT, env=environment, text=True, capture_output=True,
            timeout=3600, check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"variant {variant_index} rollout {rollout} failed:\n"
                f"{completed.stdout}\n{completed.stderr}"
            )
        entry = existing(variant_index, rollout)
        if entry is None:
            raise RuntimeError("Rollout result was not persisted for the requested checkpoint and settings")
        return entry

    results: list[dict[str, Any]] = []
    if concurrency <= 1:
        iterator = map(run, jobs)
    else:
        executor = ThreadPoolExecutor(max_workers=concurrency)
        iterator = executor.map(run, jobs)
    try:
        for entry in iterator:
            results.append(entry)
            print(
                f"[{len(results):03d}/{len(jobs):03d}] {entry['suite']:16s} "
                f"{entry['semantic_variant']:22s} seed={entry['environment_seed']} "
                f"success={entry['success']} step={entry['final_step']}",
                flush=True,
            )
    finally:
        if concurrency > 1:
            executor.shutdown(wait=True)

    for entry in results:
        if entry["torch_loaded_before_first_render"] or not entry["both_cameras_rendered_before_torch"]:
            raise RuntimeError("MuJoCo-first rendering contract violated")
    steps = {entry["checkpoint_step"] for entry in results}
    devices = {entry["device"] for entry in results}
    if len(steps) != 1 or len(devices) != 1:
        raise RuntimeError("Rollout results disagree on checkpoint step or device")
    aggregate = _aggregate(results)
    aggregate.update({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint),
        "checkpoint_step": next(iter(steps)),
        "device": next(iter(devices)),
        "evaluation_config": config,
        "object_pose_mode": (
            "XY +-8 mm, yaw +-5 deg for object suites; button panel fixed"
        ),
        "success_criterion": (
            "object landed and stable in the instructed target; final lift not required"
        ),
        "guidance_scale": float(guidance_scale),
        "execution_k": int(execute_k_override) if execute_k_override is not None
        else EXECUTE_K,
        "action_samples": int(action_samples_override)
        if action_samples_override is not None else ACTION_SAMPLES,
    })
    _atomic_json(output / "multitask_results.json", aggregate)
    print(json.dumps({
        "overall_success_rate": aggregate["overall_success_rate"],
        "mean_task_success_rate": aggregate["mean_task_success_rate"],
        "by_suite": {
            suite: {
                "successes": value["successes"],
                "rollouts": value["rollouts"],
                "success_rate": value["success_rate"],
                "variants": value["variants"],
            }
            for suite, value in aggregate["by_suite"].items()
        },
    }, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant-index", type=int)
    parser.add_argument("--rollout-index", type=int)
    parser.add_argument("--execute-k", type=int)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--action-samples", type=int)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if (args.execute_k is not None and args.execute_k < 1
            or args.action_samples is not None and args.action_samples < 1
            or not np.isfinite(args.guidance_scale) or args.guidance_scale < 1):
        parser.error("execute-k and action-samples must be positive, guidance-scale must be finite and at least 1")
    if args.variant_index is not None:
        if args.rollout_index is None:
            parser.error("Worker requires --rollout-index")
        return _worker(
            args.variant_index, args.rollout_index, args.execute_k,
            args.guidance_scale, args.action_samples,
            checkpoint=args.checkpoint or CHECKPOINT, output=args.output_dir,
            device_request=args.device, save_video=not args.no_video,
        )
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    return _parent(
        args.concurrency, args.execute_k, args.guidance_scale, args.action_samples,
        checkpoint=args.checkpoint, output=args.output_dir, device_request=args.device,
        save_video=not args.no_video,
    )


if __name__ == "__main__":
    raise SystemExit(main())
