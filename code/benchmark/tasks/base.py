from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

try:
    from ..core.env import BenchmarkEnv, Observation
except ImportError:
    from core.env import BenchmarkEnv, Observation


MAX_STEPS = 600
STABLE_STEPS_REQUIRED = 5
LOGICAL_STATUSES = ("running", "success", "failure")


class BenchmarkTask(ABC):
    suite_name = "benchmark task"
    variants: tuple[Any, ...] = ()

    def __init__(self) -> None:
        self.env: BenchmarkEnv | None = None
        self.step_count = 0
        self.logical_status = "running"
        self.status_step: int | None = None
        self.success_reason: str | None = None
        self.failure_reason: str | None = None
        self.current_variant: Any = None
        self.current_seed = 0
        self.perturbed = False
        self.stable_step_count = 0

    @property
    def rollout_done(self) -> bool:
        return self.logical_status == "success" or self.step_count >= MAX_STEPS

    @property
    def environment(self) -> BenchmarkEnv:
        if self.env is None:
            raise RuntimeError("Task must be reset before use")
        return self.env

    def reset(
        self,
        *,
        seed: int = 0,
        variant: Any,
        perturbed: bool = False,
    ) -> Observation:
        if variant not in self.variants:
            raise ValueError(f"Unsupported {self.suite_name} variant: {variant!r}")
        if seed < 0:
            raise ValueError("Seed must be nonnegative")
        if self.env is not None:
            self.env.close()
        self.step_count = 0
        self.logical_status = "running"
        self.status_step = None
        self.success_reason = None
        self.failure_reason = None
        self.current_variant = variant
        self.current_seed = int(seed)
        self.perturbed = bool(perturbed)
        self.stable_step_count = 0
        self.env = self._build_environment(seed, variant, perturbed)
        observation = self.env.reset(seed=seed)
        self._after_reset()
        return observation

    def step(self, action: np.ndarray) -> tuple[Observation, dict[str, Any]]:
        if self.rollout_done:
            raise RuntimeError("Rollout already terminated")
        result = self.environment.step_physics(action)
        self.step_count += 1
        self._after_physics_step()
        if self.logical_status == "running":
            self._evaluate_running_status()
        if self.logical_status == "running" and self.step_count >= MAX_STEPS:
            self._latch_failure("timeout")
        observation = self.environment.get_observation()
        metadata = self.metadata()
        metadata["control_result_finite"] = result.finite
        metadata["joint_limits_respected"] = result.joint_limits_respected
        return observation, metadata

    def get_observation(self) -> Observation:
        return self.environment.get_observation()

    def metadata(self) -> dict[str, Any]:
        return {
            "suite": self.suite_name,
            "variant": self._json_variant(self.current_variant),
            "seed": self.current_seed,
            "perturbed": self.perturbed,
            "step_count": self.step_count,
            "max_steps": MAX_STEPS,
            "logical_status": self.logical_status,
            "status_step": self.status_step,
            "success_reason": self.success_reason,
            "failure_reason": self.failure_reason,
            "rollout_done": self.rollout_done,
            "task_state": self._task_state(),
        }

    def _latch_success(self, reason: str) -> None:
        if self.logical_status != "running":
            return
        self.logical_status = "success"
        self.status_step = self.step_count
        self.success_reason = reason

    def _latch_failure(self, reason: str) -> None:
        if self.logical_status != "running":
            return
        self.logical_status = "failure"
        self.status_step = self.step_count
        self.failure_reason = reason

    def _stable_window(self, condition: bool, reason: str) -> None:
        self.stable_step_count = self.stable_step_count + 1 if condition else 0
        if self.stable_step_count >= STABLE_STEPS_REQUIRED:
            self._latch_success(reason)

    @staticmethod
    def _json_variant(variant: Any) -> Any:
        return list(variant) if isinstance(variant, tuple) else variant

    @abstractmethod
    def _build_environment(
        self, seed: int, variant: Any, perturbed: bool
    ) -> BenchmarkEnv:
        raise NotImplementedError

    @abstractmethod
    def _evaluate_running_status(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def _task_state(self) -> dict[str, Any]:
        raise NotImplementedError

    def _after_reset(self) -> None:
        pass

    def _after_physics_step(self) -> None:
        pass

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None

    def __enter__(self) -> "BenchmarkTask":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
