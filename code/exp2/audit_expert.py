from __future__ import annotations

import argparse
import json
from pathlib import Path

from exp2.cli import task_argument
from exp2.rollout import expert_rollout
from exp2.tasks import get_task_spec, make_env, make_expert


def main():
    parser = argparse.ArgumentParser(description="Audit expert success and clean-trajectory rates without saving data.")
    task_argument(parser)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    spec = get_task_spec(args.task)
    env = make_env(args.task)
    records = []
    try:
        for episode in range(args.episodes):
            seed = args.seed + episode
            result = expert_rollout(env, make_expert(args.task, env), seed, spec.max_steps)
            record = {
                "episode": episode,
                "seed": seed,
                "success": result["success"],
                "clean": result["clean"],
                "steps": result["steps"],
                "quality": result["quality"],
            }
            records.append(record)
            print(
                f"episode={episode} seed={seed} success={record['success']} clean={record['clean']} "
                f"steps={record['steps']} quality={record['quality']}",
                flush=True,
            )
    finally:
        env.close()

    successes = sum(record["success"] for record in records)
    clean = sum(record["clean"] for record in records)
    summary = {
        "task": args.task,
        "episodes": args.episodes,
        "successes": successes,
        "clean_episodes": clean,
        "success_rate": successes / args.episodes,
        "clean_rate": clean / args.episodes,
        "records": records,
    }
    output = args.output or Path("outputs") / "expert_audit" / f"{args.task}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"success_rate={summary['success_rate']:.3f} clean_rate={summary['clean_rate']:.3f} output={output}")


if __name__ == "__main__":
    main()
