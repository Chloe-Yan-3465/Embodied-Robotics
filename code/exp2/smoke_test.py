from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from exp2.model import VisualBCPolicy
from exp2.storage import EpisodeDataset, save_episode
from exp2.tasks import TASK_NAMES, make_env


def main():
    parser = argparse.ArgumentParser(description="Fast environment/data/model integration checks.")
    parser.add_argument("--task", choices=(*TASK_NAMES, "all"), default="all")
    args = parser.parse_args()
    tasks = TASK_NAMES if args.task == "all" else (args.task,)
    for task in tasks:
        env = make_env(task)
        try:
            observation, _ = env.reset(seed=7)
            assert observation.shape == (3, 128, 128, 3) and observation.dtype == np.uint8
            next_observation, _, _, _, _ = env.step(np.zeros(7, dtype=np.float32))
            assert next_observation.shape == observation.shape
        finally:
            env.close()
        print(f"environment_ok task={task} observation={observation.shape}")

    with tempfile.TemporaryDirectory(prefix="exp2_smoke_") as directory:
        split = Path(directory)
        images = np.zeros((3, 3, 128, 128, 3), dtype=np.uint8)
        actions = np.zeros((3, 7), dtype=np.float32)
        save_episode(split / "episode_00000.npz", images, actions, 0, "blue_block")
        dataset = EpisodeDataset(split, frame_stack=2)
        batch_images, batch_actions = dataset[1]
        model = VisualBCPolicy(num_views=3, frame_stack=2)
        loss = model(batch_images.unsqueeze(0)).sub(batch_actions.unsqueeze(0)).square().mean()
        loss.backward()
        assert torch.isfinite(loss)
        print(f"data_model_ok input={tuple(batch_images.shape)} loss={float(loss.detach()):.7f}")


if __name__ == "__main__":
    main()
