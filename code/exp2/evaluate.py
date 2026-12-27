from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from exp2.cli import resolve_device, seed_everything, task_argument
from exp2.model import VisualBCPolicy
from exp2.rollout import policy_rollout
from exp2.tasks import get_task_spec, make_env


def main():
    parser = argparse.ArgumentParser(description="Evaluate a visual BC policy in closed loop.")
    task_argument(parser)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--video-dir", type=Path, default=Path("outputs") / "evaluation")
    parser.add_argument("--no-video", action="store_true", help="Write metrics JSON without MP4 rollouts.")
    args = parser.parse_args()

    spec = get_task_spec(args.task)
    seed_everything(spec.evaluation_seed)
    # Closed-loop dynamics amplify tiny policy differences.  Keep evaluation
    # reproducible even when policy inference runs on CUDA.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    checkpoint_path = args.checkpoint or Path("checkpoints") / f"{args.task}_visual_bc.pt"
    device = resolve_device(args.device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint["task"] != args.task:
        raise ValueError(f"Checkpoint task {checkpoint['task']!r} does not match {args.task!r}")
    if checkpoint.get("scenario", "unspecified") != spec.scenario:
        raise ValueError(
            f"Checkpoint scenario {checkpoint.get('scenario', 'unspecified')!r} does not match {spec.scenario!r}"
        )
    cameras = tuple(checkpoint["cameras"])
    image_size = int(checkpoint["image_size"])
    frame_stack = int(checkpoint["frame_stack"])
    model = VisualBCPolicy(num_views=len(cameras), frame_stack=frame_stack)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    env = make_env(args.task, image_size=image_size, cameras=cameras)
    results = []
    try:
        for episode in range(spec.evaluation_episodes):
            seed = spec.evaluation_seed + episode
            video_path = None
            if not args.no_video:
                video_path = args.video_dir / args.task / f"episode_{episode:03d}_seed{seed}.mp4"
            result = policy_rollout(
                env, model, device, seed, spec.max_steps, frame_stack, video_path=video_path
            )
            diagnostics = result["diagnostics"]
            clean_success = bool(result["success"])
            if diagnostics.get("kind") == "blue_block":
                clean_success = bool(
                    clean_success
                    and diagnostics.get("lifted", False)
                    and not diagnostics.get("premature_drop", False)
                )
            elif diagnostics.get("kind") == "drawer_open":
                clean_success = bool(
                    clean_success
                    and diagnostics.get("drawer_progressed", False)
                    and not diagnostics.get("drawer_reversed", False)
                )
            record = {
                "episode": episode,
                "seed": seed,
                "success": result["success"],
                "clean_success": clean_success,
                "steps": result["steps"],
                "diagnostics": diagnostics,
            }
            results.append(record)
            print(f"episode={episode} seed={seed} success={record['success']} steps={record['steps']}")
    finally:
        env.close()
    successes = sum(item["success"] for item in results)
    clean_successes = sum(item["clean_success"] for item in results)
    summary = {
        "task": args.task,
        "scenario": checkpoint["scenario"],
        "cameras": list(cameras),
        "checkpoint": str(checkpoint_path),
        "episodes": spec.evaluation_episodes,
        "evaluation_seed": spec.evaluation_seed,
        "evaluation_seeds": list(
            range(spec.evaluation_seed, spec.evaluation_seed + spec.evaluation_episodes)
        ),
        "successes": successes,
        "success_rate": successes / spec.evaluation_episodes,
        "clean_successes": clean_successes,
        "clean_success_rate": clean_successes / spec.evaluation_episodes,
        "frame_stack": frame_stack,
        "policy_inputs": "rgb_only",
        "results": results,
    }
    args.video_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.video_dir / f"{args.task}_results.json"
    result_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"success_rate={summary['success_rate']:.3f} "
        f"clean_success_rate={summary['clean_success_rate']:.3f} results={result_path}"
    )


if __name__ == "__main__":
    main()
