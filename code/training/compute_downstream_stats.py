"""Compute downstream normalization statistics from the training split only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DATA = ROOT / "data" / "left_right_demonstrations.hdf5"
DEFAULT_SPLIT = ROOT / "data" / "left_right_split.json"
DEFAULT_OUTPUT = ROOT / "data" / "left_right_stats.json"
STD_FLOOR = 1e-3


def _relative(path: str) -> str:
    """Project-relative POSIX path so the record does not embed a machine path."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).as_posix()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--split", default=str(DEFAULT_SPLIT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    episode_ids = tuple(split["train_episode_ids"])
    if not episode_ids:
        raise RuntimeError("Training split is empty")

    action_sum = np.zeros(7)
    action_sq = np.zeros(7)
    action_count = 0
    state_sum = np.zeros(9)
    state_sq = np.zeros(9)
    state_count = 0
    with h5py.File(args.data, "r") as handle:
        for episode_id in episode_ids:
            group = handle[f"episodes/{episode_id}"]
            actions = np.asarray(group["action"], dtype=np.float64)
            states = np.asarray(group["state"], dtype=np.float64)[: actions.shape[0]]
            if actions.ndim != 2 or actions.shape[1] != 7:
                raise RuntimeError(f"Unexpected action shape in {episode_id}")
            if states.shape != (actions.shape[0], 9):
                raise RuntimeError(f"Unexpected state shape in {episode_id}")
            action_sum += actions.sum(axis=0)
            action_sq += np.square(actions).sum(axis=0)
            action_count += actions.shape[0]
            state_sum += states.sum(axis=0)
            state_sq += np.square(states).sum(axis=0)
            state_count += states.shape[0]

    action_mean = action_sum / action_count
    state_mean = state_sum / state_count
    action_std = np.sqrt(np.maximum(action_sq / action_count - np.square(action_mean), 0.0))
    state_std = np.sqrt(np.maximum(state_sq / state_count - np.square(state_mean), 0.0))
    action_std = np.maximum(action_std, STD_FLOOR)
    state_std = np.maximum(state_std, STD_FLOOR)

    payload = {
        "source_data": _relative(args.data),
        "source_split": _relative(args.split),
        "episode_count": len(episode_ids),
        "action_count": int(action_count),
        "state_count": int(state_count),
        "std_floor": STD_FLOOR,
        "action_mean": action_mean.tolist(),
        "action_std": action_std.tolist(),
        "state_mean": state_mean.tolist(),
        "state_std": state_std.tolist(),
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
