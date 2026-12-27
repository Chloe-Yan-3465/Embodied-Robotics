"""Run deterministic two-cube stacking trials and report success rate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from franka_stack import StackExperiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100, help="number of trials (default: 100)")
    parser.add_argument("--start-seed", type=int, default=1, help="first deterministic seed")
    parser.add_argument(
        "--quick", action="store_true",
        help="quick smoke evaluation: run only seed 1 headlessly",
    )
    parser.add_argument("--render", action="store_true", help="open MuJoCo's interactive viewer")
    parser.add_argument("--video", type=Path, help="record an MP4 visualization (for example demo.mp4)")
    parser.add_argument(
        "--camera", choices=("overview", "front"), default="overview",
        help="camera used by the viewer/video",
    )
    parser.add_argument("--json", type=Path, default=Path("results.json"), help="optional path for a machine-readable report")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.quick:
        args.trials = 1
        args.start_seed = 1
    if args.trials < 1:
        raise SystemExit("--trials must be positive")

    experiment = StackExperiment(render=args.render, video_path=args.video, camera=args.camera)
    results = []
    try:
        for seed in range(args.start_seed, args.start_seed + args.trials):
            result = experiment.run_trial(seed)
            results.append(result)
            mark = "PASS" if result.success else "FAIL"
            print(
                f"seed={seed:2d} {mark}  border_margin={result.projection_margin:+.3f} m  "
                f"height_gap={result.height_gap:.3f} m  "
                f"speed={result.max_speed:.3f} m/s  ({result.reason})"
            )
    finally:
        experiment.close()

    successes = sum(result.success for result in results)
    rate = 100.0 * successes / len(results)
    print(f"\nSuccess rate: {successes}/{len(results)} = {rate:.1f}%")

    if args.json:
        payload = {
            "successes": successes,
            "trials": len(results),
            "success_rate": rate / 100.0,
            "results": [result.__dict__ for result in results],
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Report written to {args.json}")
    if args.video:
        print(f"Video written to {args.video}")
    return 0 if successes == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
