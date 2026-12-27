from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch


class VideoWriter:
    def __init__(self, path: str | Path | None, fps: int = 25):
        self.path = None if path is None else Path(path)
        self.fps = fps
        self.writer = None

    def add(self, observation: np.ndarray):
        if self.path is None:
            return
        frame = np.concatenate(list(observation), axis=1)
        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height)
            )
            if not self.writer.isOpened():
                raise RuntimeError(f"Could not open video writer for {self.path}")
        self.writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


def expert_rollout(env, expert, seed: int, max_steps: int, video_path=None, record=False):
    np.random.seed(seed)
    observation, info = env.reset(seed=seed)
    expert.reset(observation, info, transition_idx=0)
    images = []
    actions = []
    fps = int(round(1.0 / env.unwrapped._control_timestep))
    video = VideoWriter(video_path, fps=fps)
    success = False
    steps = 0
    try:
        for step in range(max_steps):
            video.add(observation)
            action = np.asarray(expert.select_action(observation, info, transition_idx=step), dtype=np.float32)
            if record:
                images.append(observation.copy())
                actions.append(action.copy())
            observation, _, terminated, truncated, info = env.step(action)
            steps = step + 1
            success = bool(info.get("success", False))
            if hasattr(expert, "update_quality"):
                expert.update_quality(info, success)
            if terminated or truncated:
                video.add(observation)
                break
        expert.finish_episode(max(steps - 1, 0), info)
    finally:
        video.close()
    quality = expert.quality_report(success) if hasattr(expert, "quality_report") else {"clean": success}
    result = {"success": success, "clean": bool(quality["clean"]), "quality": quality, "steps": steps, "info": info}
    if record:
        result["images"] = np.asarray(images, dtype=np.uint8)
        result["actions"] = np.asarray(actions, dtype=np.float32)
    return result


def stacked_observation(history: deque[np.ndarray], observation: np.ndarray, frame_stack: int):
    if not history:
        for _ in range(frame_stack - 1):
            history.append(observation.copy())
    history.append(observation.copy())
    while len(history) > frame_stack:
        history.popleft()
    frames = np.stack(list(history), axis=1)
    frames = frames.transpose(0, 1, 4, 2, 3)
    views, stack, channels, height, width = frames.shape
    return frames.reshape(views, stack * channels, height, width)


def policy_rollout(env, model, device, seed: int, max_steps: int, frame_stack: int, video_path=None):
    observation, info = env.reset(seed=seed)
    history = deque(maxlen=frame_stack)
    fps = int(round(1.0 / env.unwrapped._control_timestep))
    video = VideoWriter(video_path, fps=fps)
    success = False
    steps = 0
    action_abs_sum = np.zeros(env.action_space.shape, dtype=np.float64)
    action_abs_max = np.zeros(env.action_space.shape, dtype=np.float64)
    diagnostics = {}
    if hasattr(env.unwrapped, "_cube_target_mocap_ids"):
        block_pos = env.unwrapped._data.joint("object_joint_0").qpos[:3].copy()
        target_pos = env.unwrapped._data.mocap_pos[env.unwrapped._cube_target_mocap_ids[0]].copy()
        diagnostics = {
            "kind": "blue_block",
            "initial_block_pos": block_pos.tolist(),
            "source_z": float(block_pos[2]),
            "max_block_z": float(block_pos[2]),
            "min_target_distance": float(np.linalg.norm(block_pos - target_pos)),
            "premature_drop": False,
        }
    elif hasattr(env.unwrapped, "_drawer_open_threshold"):
        drawer_pos = float(env.unwrapped._data.joint("drawer_slide").qpos[0])
        diagnostics = {
            "kind": "drawer_open",
            "initial_drawer_pos": drawer_pos,
            "initial_drawer_base_pos": env.unwrapped._data.mocap_pos[
                env.unwrapped._drawer_base_mocap_id
            ].copy().tolist(),
            "initial_handle_pos": env.unwrapped._data.site_xpos[
                env.unwrapped._drawer_site_id
            ].copy().tolist(),
            "min_drawer_pos": drawer_pos,
            "drawer_progressed": False,
            "drawer_reversed": False,
        }
    model.eval()
    try:
        for step in range(max_steps):
            video.add(observation)
            stacked = stacked_observation(history, observation, frame_stack)
            inputs = torch.from_numpy(stacked.copy()).float().div_(255.0).unsqueeze(0).to(device)
            with torch.inference_mode():
                action = model(inputs).squeeze(0).cpu().numpy().astype(np.float32)
            action_abs_sum += np.abs(action)
            action_abs_max = np.maximum(action_abs_max, np.abs(action))
            observation, _, terminated, truncated, info = env.step(action)
            steps = step + 1
            success = bool(info.get("success", False))
            if diagnostics.get("kind") == "blue_block":
                block_pos = env.unwrapped._data.joint("object_joint_0").qpos[:3].copy()
                target_pos = env.unwrapped._data.mocap_pos[env.unwrapped._cube_target_mocap_ids[0]].copy()
                diagnostics["max_block_z"] = max(diagnostics["max_block_z"], float(block_pos[2]))
                diagnostics["min_target_distance"] = min(
                    diagnostics["min_target_distance"], float(np.linalg.norm(block_pos - target_pos))
                )
                lifted = diagnostics["max_block_z"] >= diagnostics["source_z"] + 0.025
                if lifted and not success and block_pos[2] < diagnostics["source_z"] + 0.015:
                    diagnostics["premature_drop"] = True
            elif diagnostics.get("kind") == "drawer_open":
                drawer_pos = float(env.unwrapped._data.joint("drawer_slide").qpos[0])
                diagnostics["min_drawer_pos"] = min(diagnostics["min_drawer_pos"], drawer_pos)
                if drawer_pos <= diagnostics["initial_drawer_pos"] - 0.02:
                    diagnostics["drawer_progressed"] = True
                if (
                    diagnostics["drawer_progressed"]
                    and drawer_pos > diagnostics["min_drawer_pos"] + 0.01
                ):
                    diagnostics["drawer_reversed"] = True
            if terminated or truncated:
                video.add(observation)
                break
    finally:
        video.close()
    if diagnostics.get("kind") == "blue_block":
        block_pos = env.unwrapped._data.joint("object_joint_0").qpos[:3].copy()
        target_pos = env.unwrapped._data.mocap_pos[env.unwrapped._cube_target_mocap_ids[0]].copy()
        diagnostics["final_block_pos"] = block_pos.tolist()
        diagnostics["target_pos"] = target_pos.tolist()
        diagnostics["final_target_distance"] = float(np.linalg.norm(block_pos - target_pos))
        diagnostics["lifted"] = diagnostics["max_block_z"] >= diagnostics["source_z"] + 0.025
    elif diagnostics.get("kind") == "drawer_open":
        diagnostics["final_drawer_pos"] = float(env.unwrapped._data.joint("drawer_slide").qpos[0])
        diagnostics["success_threshold"] = float(env.unwrapped._drawer_open_threshold)
    diagnostics["mean_abs_action"] = (action_abs_sum / max(steps, 1)).tolist()
    diagnostics["max_abs_action"] = action_abs_max.tolist()
    return {"success": success, "steps": steps, "info": info, "diagnostics": diagnostics}
