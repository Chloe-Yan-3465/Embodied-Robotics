from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from minivla.language import load_local_tokenizer
from minivla.normalization import NormalizationStats
from training.downstream_dataset import (
    ACTION_HORIZON,
    IMAGE_MEAN,
    IMAGE_STD,
    DownstreamPilotDataset,
)
from training.model_setup import BASE_CHECKPOINT, BERT_ASSETS, PROJECT_ROOT, load_base_payload


DATASET = PROJECT_ROOT / "data" / "multitask_demonstrations.hdf5"
LEFT = "left_right_left_seed_1300"
RIGHT = "left_right_right_seed_1400"


@pytest.fixture(scope="module")
def dataset() -> DownstreamPilotDataset:
    if not DATASET.is_file():
        pytest.skip(
            f"{DATASET} is missing; run benchmark/generate_suite_demonstrations.py first"
        )
    payload = load_base_payload(BASE_CHECKPOINT)
    stats = NormalizationStats.from_dict(payload["normalization_stats"])
    tokenizer = load_local_tokenizer(BERT_ASSETS)
    result = DownstreamPilotDataset(
        DATASET, tokenizer=tokenizer, stats=stats, episode_ids=(LEFT, RIGHT)
    )
    yield result
    result.close()


def _length(episode_id: str) -> int:
    with h5py.File(DATASET, "r") as handle:
        return int(handle[f"episodes/{episode_id}/action"].shape[0])


def test_far_from_end_and_raw_image_preprocessing(dataset: DownstreamPilotDataset) -> None:
    sample = dataset[dataset.anchor_index(LEFT, 0)]
    assert len(dataset) == _length(LEFT) + _length(RIGHT)
    assert sample["timestep"] == 0
    assert sample["base_rgb"].shape == (3, 128, 128)
    assert sample["wrist_rgb"].shape == (3, 128, 128)
    assert sample["base_rgb"].dtype == torch.float32
    assert sample["wrist_rgb"].dtype == torch.float32
    assert sample["state"].shape == (9,)
    assert sample["actions"].shape == (16, 7)
    assert sample["action_mask"].shape == (16,)
    assert sample["action_mask"].dtype == torch.bool
    assert sample["action_mask"].all()
    assert sample["input_ids"].shape == (32,)
    assert sample["attention_mask"].shape == (32,)
    with h5py.File(DATASET, "r") as handle:
        raw = handle[f"episodes/{LEFT}"]
        for key in ("base_rgb", "wrist_rgb"):
            expected = (
                torch.from_numpy(raw[key][0].copy()).permute(2, 0, 1).float() / 255.0
                - torch.tensor(IMAGE_MEAN).view(3, 1, 1)
            ) / torch.tensor(IMAGE_STD).view(3, 1, 1)
            torch.testing.assert_close(sample[key], expected, rtol=0.0, atol=0.0)
        raw_state = torch.from_numpy(raw["state"][0].copy())
        torch.testing.assert_close(
            sample["state"], dataset.stats.normalize_state(raw_state), rtol=0.0, atol=0.0
        )
        raw_actions = torch.from_numpy(raw["action"][0:16].copy())
        torch.testing.assert_close(
            sample["actions"], dataset.stats.normalize_action(raw_actions), rtol=0.0, atol=0.0
        )


def test_exactly_sixteen_remaining(dataset: DownstreamPilotDataset) -> None:
    length = _length(LEFT)
    sample = dataset[dataset.anchor_index(LEFT, length - ACTION_HORIZON)]
    assert sample["action_mask"].tolist() == [True] * ACTION_HORIZON
    with h5py.File(DATASET, "r") as handle:
        raw = torch.from_numpy(
            handle[f"episodes/{LEFT}/action"][length - ACTION_HORIZON : length].copy()
        )
    torch.testing.assert_close(sample["actions"], dataset.stats.normalize_action(raw))


def test_short_tail_repeats_final_real_action_and_never_crosses(
    dataset: DownstreamPilotDataset,
) -> None:
    length = _length(LEFT)
    sample = dataset[dataset.anchor_index(LEFT, length - 3)]
    assert sample["action_mask"].tolist() == [True] * 3 + [False] * 13
    assert sample["episode_id"] == LEFT
    with h5py.File(DATASET, "r") as handle:
        raw = handle[f"episodes/{LEFT}/action"][length - 3 : length]
        next_episode_first = handle[f"episodes/{RIGHT}/action"][0]
    torch.testing.assert_close(
        sample["actions"][:3], dataset.stats.normalize_action(torch.from_numpy(raw.copy()))
    )
    expected_final = dataset.stats.normalize_action(torch.from_numpy(raw[-1].copy()))
    assert torch.equal(sample["actions"][3:], expected_final.expand(13, -1))
    assert not np.array_equal(raw[-1], next_episode_first)


@pytest.mark.parametrize("episode_id", (LEFT, RIGHT))
def test_final_valid_anchor_and_terminal_exclusion(
    dataset: DownstreamPilotDataset, episode_id: str
) -> None:
    length = _length(episode_id)
    sample = dataset[dataset.anchor_index(episode_id, length - 1)]
    with h5py.File(DATASET, "r") as handle:
        final = torch.from_numpy(handle[f"episodes/{episode_id}/action"][length - 1].copy())
    normalized_final = dataset.stats.normalize_action(final)
    assert sample["timestep"] == length - 1
    assert sample["action_mask"].tolist() == [True] + [False] * 15
    assert torch.equal(sample["actions"], normalized_final.expand(16, -1))
    with pytest.raises(IndexError):
        dataset.anchor_index(episode_id, length)


def test_two_instructions_and_batch_collation(dataset: DownstreamPilotDataset) -> None:
    left = dataset[dataset.anchor_index(LEFT, 0)]
    right = dataset[dataset.anchor_index(RIGHT, 0)]
    assert left["instruction"] == "place the tomato soup can on the left target"
    assert right["instruction"] == "place the tomato soup can on the right target"
    assert not torch.equal(left["input_ids"], right["input_ids"])
    loader = DataLoader(
        torch.utils.data.Subset(
            dataset, (dataset.anchor_index(LEFT, 0), dataset.anchor_index(RIGHT, 0))
        ),
        batch_size=2,
        num_workers=0,
    )
    batch = next(iter(loader))
    assert batch["base_rgb"].shape == (2, 3, 128, 128)
    assert batch["wrist_rgb"].shape == (2, 3, 128, 128)
    assert batch["state"].shape == (2, 9)
    assert batch["input_ids"].shape == (2, 32)
    assert batch["attention_mask"].shape == (2, 32)
    assert batch["actions"].shape == (2, 16, 7)
    assert batch["action_mask"].shape == (2, 16)


def test_adjacent_episode_boundary_is_not_crossed(dataset: DownstreamPilotDataset) -> None:
    final_first_episode = dataset[_length(LEFT) - 1]
    first_second_episode = dataset[_length(LEFT)]
    assert final_first_episode["episode_id"] == LEFT
    assert final_first_episode["timestep"] == _length(LEFT) - 1
    assert first_second_episode["episode_id"] == RIGHT
    assert first_second_episode["timestep"] == 0
    assert final_first_episode["action_mask"].sum().item() == 1
