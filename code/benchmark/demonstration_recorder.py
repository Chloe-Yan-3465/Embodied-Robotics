from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

import h5py
import numpy as np


CAMERA_SHAPE = (128, 128, 3)
STATE_SHAPE = (9,)
ACTION_SHAPE = (7,)


def copy_policy_observation(
    observation: Mapping[str, Any],
    *,
    expected_language: str | None = None,
) -> dict[str, np.ndarray | str]:
    required = ("base_rgb", "wrist_rgb", "state", "language")
    missing = [key for key in required if key not in observation]
    if missing:
        raise KeyError(f"Observation is missing keys: {missing}")
    base_rgb = np.asarray(observation["base_rgb"])
    wrist_rgb = np.asarray(observation["wrist_rgb"])
    state = np.asarray(observation["state"])
    language = observation["language"]
    for name, image in (("base_rgb", base_rgb), ("wrist_rgb", wrist_rgb)):
        if image.dtype != np.uint8 or image.shape != CAMERA_SHAPE:
            raise ValueError(
                f"{name} must be uint8 {CAMERA_SHAPE}, got "
                f"dtype={image.dtype}, shape={image.shape}"
            )
    if state.shape != STATE_SHAPE or not np.isfinite(state).all():
        raise ValueError(
            f"state must be finite and shaped {STATE_SHAPE}, got {state.shape}"
        )
    if not isinstance(language, str):
        raise TypeError("Observation language must be a string")
    if expected_language is not None and language != expected_language:
        raise ValueError(
            f"Language changed within episode: {language!r} != "
            f"{expected_language!r}"
        )
    return {
        "base_rgb": np.ascontiguousarray(base_rgb).copy(),
        "wrist_rgb": np.ascontiguousarray(wrist_rgb).copy(),
        "state": np.ascontiguousarray(state, dtype=np.float32).copy(),
        "language": language,
    }


def observation_max_differences(
    first: Mapping[str, Any], second: Mapping[str, Any]
) -> dict[str, float]:
    return {
        "base_rgb": float(
            np.max(
                np.abs(
                    np.asarray(first["base_rgb"], dtype=np.int16)
                    - np.asarray(second["base_rgb"], dtype=np.int16)
                )
            )
        ),
        "wrist_rgb": float(
            np.max(
                np.abs(
                    np.asarray(first["wrist_rgb"], dtype=np.int16)
                    - np.asarray(second["wrist_rgb"], dtype=np.int16)
                )
            )
        ),
        "state": float(
            np.max(
                np.abs(
                    np.asarray(first["state"], dtype=np.float64)
                    - np.asarray(second["state"], dtype=np.float64)
                )
            )
        ),
    }


@dataclass(frozen=True)
class EpisodeData:
    metadata: dict[str, Any]
    base_rgb: np.ndarray
    wrist_rgb: np.ndarray
    state: np.ndarray
    action: np.ndarray

    @property
    def episode_id(self) -> str:
        return str(self.metadata["episode_id"])


class DemonstrationRecorder:
    """Record canonical obs[t] --action[t]--> obs[t+1] transitions."""

    def __init__(self) -> None:
        self._metadata: dict[str, Any] | None = None
        self._base_rgb: list[np.ndarray] = []
        self._wrist_rgb: list[np.ndarray] = []
        self._state: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._language: str | None = None

    @property
    def num_actions(self) -> int:
        return len(self._actions)

    @property
    def num_observations(self) -> int:
        return len(self._state)

    @property
    def current_observation(self) -> dict[str, np.ndarray | str]:
        if self._language is None or not self._state:
            raise RuntimeError("Episode has not begun")
        return {
            "base_rgb": self._base_rgb[-1].copy(),
            "wrist_rgb": self._wrist_rgb[-1].copy(),
            "state": self._state[-1].copy(),
            "language": self._language,
        }

    def begin_episode(
        self,
        initial_observation: Mapping[str, Any],
        metadata: Mapping[str, Any],
    ) -> None:
        if self._metadata is not None:
            raise RuntimeError("Recorder already contains an episode")
        required_metadata = {
            "episode_id",
            "task_name",
            "suite",
            "variant",
            "semantic_variant",
            "language",
            "seed",
            "perturbed",
            "policy_hz",
            "max_steps",
        }
        missing = required_metadata - set(metadata)
        if missing:
            raise KeyError(f"Episode metadata is missing: {sorted(missing)}")
        copied = copy_policy_observation(
            initial_observation,
            expected_language=str(metadata["language"]),
        )
        self._metadata = dict(metadata)
        self._language = str(copied["language"])
        self._base_rgb.append(copied["base_rgb"])
        self._wrist_rgb.append(copied["wrist_rgb"])
        self._state.append(copied["state"])

    def record_transition(
        self,
        executed_action: np.ndarray,
        next_observation: Mapping[str, Any],
    ) -> None:
        if self._metadata is None or self._language is None:
            raise RuntimeError("Call begin_episode before recording transitions")
        action = np.asarray(executed_action)
        if action.shape != ACTION_SHAPE or not np.isfinite(action).all():
            raise ValueError(
                f"Action must be finite and shaped {ACTION_SHAPE}, got {action.shape}"
            )
        if np.any(action < -1.0) or np.any(action > 1.0):
            raise ValueError("Executed public action lies outside [-1, 1]")
        copied = copy_policy_observation(
            next_observation, expected_language=self._language
        )
        self._actions.append(
            np.ascontiguousarray(action, dtype=np.float32).copy()
        )
        self._base_rgb.append(copied["base_rgb"])
        self._wrist_rgb.append(copied["wrist_rgb"])
        self._state.append(copied["state"])
        if self.num_observations != self.num_actions + 1:
            raise RuntimeError("Recorder lost the T actions / T+1 observations invariant")

    def finalize_episode(
        self,
        *,
        success: bool,
        success_step: int | None,
        success_reason: str | None,
    ) -> EpisodeData:
        if self._metadata is None:
            raise RuntimeError("Episode has not begun")
        if not success:
            raise RuntimeError("Refusing to finalize an unsuccessful demonstration")
        if self.num_actions < 1:
            raise RuntimeError("Refusing to finalize an empty demonstration")
        if success_step != self.num_actions:
            raise RuntimeError(
                f"success_step={success_step} does not equal "
                f"num_actions={self.num_actions}"
            )
        metadata = dict(self._metadata)
        metadata.update(
            {
                "success": True,
                "success_step": int(success_step),
                "num_actions": self.num_actions,
                "num_observations": self.num_observations,
                "success_reason": success_reason,
                "success_step_indexing": "one_based_policy_step_count",
                "terminal_action_index": self.num_actions - 1,
                "terminal_observation_index": self.num_actions,
            }
        )
        episode = EpisodeData(
            metadata=metadata,
            base_rgb=np.stack(self._base_rgb).astype(np.uint8, copy=False),
            wrist_rgb=np.stack(self._wrist_rgb).astype(np.uint8, copy=False),
            state=np.stack(self._state).astype(np.float32, copy=False),
            action=np.stack(self._actions).astype(np.float32, copy=False),
        )
        validate_episode_data(episode)
        return episode


def validate_episode_data(episode: EpisodeData) -> None:
    actions = int(episode.action.shape[0])
    observations = actions + 1
    expected = {
        "base_rgb": ((observations, *CAMERA_SHAPE), np.dtype(np.uint8)),
        "wrist_rgb": ((observations, *CAMERA_SHAPE), np.dtype(np.uint8)),
        "state": ((observations, *STATE_SHAPE), np.dtype(np.float32)),
        "action": ((actions, *ACTION_SHAPE), np.dtype(np.float32)),
    }
    for name, array in (
        ("base_rgb", episode.base_rgb),
        ("wrist_rgb", episode.wrist_rgb),
        ("state", episode.state),
        ("action", episode.action),
    ):
        shape, dtype = expected[name]
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(
                f"{name}: expected shape={shape}, dtype={dtype}; "
                f"got shape={array.shape}, dtype={array.dtype}"
            )
    if actions < 1:
        raise ValueError("Episode must contain at least one action")
    if not np.isfinite(episode.state).all() or not np.isfinite(episode.action).all():
        raise ValueError("State and action arrays must be finite")
    if np.any(episode.action < -1.0) or np.any(episode.action > 1.0):
        raise ValueError("Action array violates public [-1, 1] bounds")
    if int(episode.metadata["num_actions"]) != actions:
        raise ValueError("num_actions metadata mismatch")
    if int(episode.metadata["num_observations"]) != observations:
        raise ValueError("num_observations metadata mismatch")
    if int(episode.metadata["success_step"]) != actions:
        raise ValueError("success_step metadata mismatch")


def _attribute_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (bool, int, float, str, np.bool_, np.integer, np.floating)):
        return value
    return json.dumps(value, sort_keys=True)


def write_episode_group(
    episodes_group: h5py.Group,
    episode: EpisodeData,
) -> h5py.Group:
    validate_episode_data(episode)
    if episode.episode_id in episodes_group:
        raise KeyError(f"Duplicate episode id: {episode.episode_id}")
    group = episodes_group.create_group(episode.episode_id, track_order=True)
    for key, value in episode.metadata.items():
        if key == "variant":
            group.attrs["variant_json"] = json.dumps(value)
        else:
            group.attrs[key] = _attribute_value(value)
    group.attrs["group_path"] = f"/episodes/{episode.episode_id}"
    group.create_dataset(
        "base_rgb",
        data=episode.base_rgb,
        dtype=np.uint8,
        chunks=(1, *CAMERA_SHAPE),
        compression="lzf",
        shuffle=True,
    )
    group.create_dataset(
        "wrist_rgb",
        data=episode.wrist_rgb,
        dtype=np.uint8,
        chunks=(1, *CAMERA_SHAPE),
        compression="lzf",
        shuffle=True,
    )
    group.create_dataset(
        "state",
        data=episode.state,
        dtype=np.float32,
        chunks=(min(256, episode.state.shape[0]), *STATE_SHAPE),
        compression="lzf",
        shuffle=True,
    )
    group.create_dataset(
        "action",
        data=episode.action,
        dtype=np.float32,
        chunks=(min(256, episode.action.shape[0]), *ACTION_SHAPE),
        compression="lzf",
        shuffle=True,
    )
    return group
