from __future__ import annotations

import argparse
from pathlib import Path

from exp2.cli import task_argument
from exp2.rollout import expert_rollout
from exp2.tasks import get_task_spec, make_env, make_expert


def main():
    parser = argparse.ArgumentParser(description="Run one scripted-expert demonstration.")
    task_argument(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()

    spec = get_task_spec(args.task)
    video_path = args.video or Path("outputs") / args.task / f"expert_seed{args.seed}.mp4"
    env = make_env(args.task, image_size=args.image_size)
    try:
        result = expert_rollout(
            env, make_expert(args.task, env), args.seed, spec.max_steps, video_path=video_path, record=False
        )
    finally:
        env.close()
    print(
        f"task={args.task} seed={args.seed} success={result['success']} clean={result['clean']} "
        f"steps={result['steps']} quality={result['quality']}"
    )
    print(f"video={video_path}")


if __name__ == "__main__":
    main()
