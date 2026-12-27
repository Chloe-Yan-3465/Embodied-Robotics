from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np

from exp2.cli import task_argument
from exp2.rollout import expert_rollout
from exp2.storage import save_episode, write_manifest
from exp2.tasks import get_task_spec, make_env, make_expert


def collect_split(task, split, requested, seed_start, root, image_size, max_attempts):
    spec = get_task_spec(task)
    split_dir = root / task / split
    split_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(split_dir.glob("episode_*.npz"))
    manifest_path = split_dir / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = (spec.scenario, list(spec.cameras), image_size)
        actual = (previous.get("scenario"), previous.get("cameras"), previous.get("image_size"))
        if actual != expected:
            raise ValueError(f"Existing dataset configuration {actual} does not match requested {expected}")
    episode_idx = len(existing)
    used_seeds = set()
    for path in existing:
        with np.load(path, allow_pickle=False) as episode:
            used_seeds.add(int(episode["seed"]))
    successes = 0
    attempts = 0
    candidate_seed = seed_start
    env = make_env(task, image_size=image_size)
    try:
        while successes < requested and attempts < max_attempts:
            while candidate_seed in used_seeds:
                candidate_seed += 1
            seed = candidate_seed
            candidate_seed += 1
            result = expert_rollout(env, make_expert(task, env), seed, spec.max_steps, record=True)
            attempts += 1
            print(
                f"split={split} attempt={attempts}/{max_attempts} seed={seed} "
                f"success={result['success']} clean={result['clean']} steps={result['steps']} quality={result['quality']}"
            )
            if not result["success"] or not result["clean"]:
                continue
            path = split_dir / f"episode_{episode_idx:05d}.npz"
            save_episode(path, result["images"], result["actions"], seed, task)
            used_seeds.add(seed)
            episode_idx += 1
            successes += 1
    finally:
        env.close()
    write_manifest(split_dir, task, spec.cameras, image_size, spec.scenario)
    if successes < requested:
        raise RuntimeError(f"Collected only {successes}/{requested} successful {split} episodes")
    return successes, attempts


def main():
    parser = argparse.ArgumentParser(description="Collect successful RGB/action expert episodes.")
    task_argument(parser)
    parser.add_argument("--train-episodes", type=int, default=100)
    parser.add_argument("--val-episodes", type=int, default=20)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=random.randint(0, 2026))
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--max-attempt-factor", type=int, default=5)
    args = parser.parse_args()
    if args.train_episodes < 0 or args.val_episodes < 0:
        parser.error("episode counts must be non-negative")
    data_root = args.data_root or Path("data") / "exp2_mild_jitter_3cam"

    totals = []
    if args.train_episodes:
        totals.append(
            collect_split(
                args.task,
                "train",
                args.train_episodes,
                args.seed,
                data_root,
                args.image_size,
                max(args.train_episodes * args.max_attempt_factor, args.train_episodes),
            )
        )
    if args.val_episodes:
        totals.append(
            collect_split(
                args.task,
                "val",
                args.val_episodes,
                args.seed + 1_000_000,
                data_root,
                args.image_size,
                max(args.val_episodes * args.max_attempt_factor, args.val_episodes),
            )
        )
    successes = sum(item[0] for item in totals)
    attempts = sum(item[1] for item in totals)
    print(f"task={args.task} saved={successes} attempts={attempts} root={data_root / args.task}")


if __name__ == "__main__":
    main()
