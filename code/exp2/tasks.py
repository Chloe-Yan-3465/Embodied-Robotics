from __future__ import annotations

from dataclasses import dataclass

from exp2.envs import BlueBlockRelocationEnv, DrawerOpeningEnv
from exp2.experts import DrawerOpeningController, StableBlockController


TASK_NAMES = ("blue_block", "drawer_open")


@dataclass(frozen=True)
class TaskSpec:
    name: str
    max_steps: int
    cameras: tuple[str, ...] = ("front_pixels", "side", "ur5e/wrist")
    image_size: int = 128
    scenario: str = "fixed_scene_v1"
    evaluation_episodes: int = 10
    evaluation_seed: int = 1


TASK_SPECS = {
    "blue_block": TaskSpec("blue_block", max_steps=1250, scenario="blue_block_mild_jitter_v2"),
    "drawer_open": TaskSpec("drawer_open", max_steps=500, scenario="drawer_mild_jitter_v2"),
}


def get_task_spec(task: str) -> TaskSpec:
    try:
        return TASK_SPECS[task]
    except KeyError as exc:
        raise ValueError(f"Unknown task {task!r}; choose from {TASK_NAMES}.") from exc


def make_env(task: str, image_size: int | None = None, cameras: tuple[str, ...] | None = None):
    spec = get_task_spec(task)
    size = spec.image_size if image_size is None else image_size
    camera_names = spec.cameras if cameras is None else cameras
    kwargs = dict(width=size, height=size, pixel_cameras=camera_names)
    if task == "blue_block":
        return BlueBlockRelocationEnv(**kwargs)
    return DrawerOpeningEnv(**kwargs)


def make_expert(task: str, env):
    get_task_spec(task)
    if task == "blue_block":
        return StableBlockController(env)
    return DrawerOpeningController(env)
