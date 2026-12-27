from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader

from .flow_matching import sample_flow_matching_path, sample_flow_time
from .utils import tensor_batch_to_device


@dataclass
class ValidationPlan:
    """Fixed sample indices and fixed Flow inputs for comparable validation."""

    indices: tuple[int, ...]
    tasks: tuple[str, ...]
    source_noise: torch.Tensor
    flow_time: torch.Tensor

    def __len__(self) -> int:
        return len(self.indices)


@dataclass
class ValidationMetrics:
    macro: float
    micro: float
    per_task: dict[str, float]
    sample_count: int
    per_task_counts: dict[str, int]
    per_dimension: tuple[float, ...]
    continuous: float
    gripper: float


def update_early_stopping(
    *, improved: bool, bad_validations: int, patience: int
) -> tuple[int, bool]:
    """Update validation patience; a patience of zero disables stopping."""
    if bad_validations < 0 or patience < 0:
        raise ValueError("Early-stopping counters must be nonnegative")
    updated = 0 if improved else bad_validations + 1
    return updated, patience > 0 and updated >= patience


def _fixed_flow_inputs(
    *,
    dataset_size: int,
    selected_indices: Sequence[int],
    validation_seed: int,
    action_horizon: int,
    action_dim: int,
    time_sampling: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate fixed inputs by dataset index without persisting tensors to disk."""
    generator = torch.Generator(device="cpu").manual_seed(validation_seed)
    all_source_noise = torch.randn(
        dataset_size,
        action_horizon,
        action_dim,
        generator=generator,
        dtype=torch.float32,
    )
    all_flow_time = sample_flow_time(
        dataset_size,
        device="cpu",
        dtype=torch.float32,
        mode=time_sampling,
        generator=generator,
    )
    indices = torch.tensor(selected_indices, dtype=torch.long)
    return all_source_noise[indices], all_flow_time[indices]


def _historical_plan_order_flow_inputs(
    *,
    selected_count: int,
    validation_seed: int,
    action_horizon: int,
    action_dim: int,
    time_sampling: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce the completed run's plan-order epsilon-then-time draws."""
    generator = torch.Generator(device="cpu").manual_seed(validation_seed)
    source_noise = torch.randn(
        selected_count,
        action_horizon,
        action_dim,
        generator=generator,
        dtype=torch.float32,
    )
    flow_time = sample_flow_time(
        selected_count,
        device="cpu",
        dtype=torch.float32,
        mode=time_sampling,
        generator=generator,
    )
    return source_noise, flow_time


def build_task_balanced_validation_plan(
    dataset: Any,
    *,
    samples_per_task: int,
    seed: int,
    validation_seed: int | None = None,
    action_horizon: int,
    action_dim: int,
    time_sampling: str,
    flow_input_mode: str = "dataset_index",
) -> ValidationPlan:
    """Select fixed per-task indices and deterministically reconstruct eps/t."""
    if samples_per_task <= 0:
        raise ValueError("samples_per_task must be positive")
    task_ranges: Mapping[str, Sequence[tuple[int, int]]] = dataset.task_ranges
    if not task_ranges:
        raise ValueError("Validation dataset has no tasks")

    rng = random.Random(seed)
    selected_indices: list[int] = []
    selected_tasks: list[str] = []
    for task in sorted(task_ranges):
        available = [
            index
            for start, length in task_ranges[task]
            for index in range(start, start + length)
        ]
        count = min(samples_per_task, len(available))
        # Sorting the random selection keeps HDF5 access stable and reasonably local.
        chosen = sorted(rng.sample(available, count))
        selected_indices.extend(chosen)
        selected_tasks.extend([task] * count)

    fixed_seed = seed if validation_seed is None else validation_seed
    if flow_input_mode == "dataset_index":
        source_noise, flow_time = _fixed_flow_inputs(
            dataset_size=len(dataset),
            selected_indices=selected_indices,
            validation_seed=fixed_seed,
            action_horizon=action_horizon,
            action_dim=action_dim,
            time_sampling=time_sampling,
        )
    elif flow_input_mode == "historical_plan_order":
        source_noise, flow_time = _historical_plan_order_flow_inputs(
            selected_count=len(selected_indices),
            validation_seed=fixed_seed,
            action_horizon=action_horizon,
            action_dim=action_dim,
            time_sampling=time_sampling,
        )
    else:
        raise ValueError(f"Unknown validation Flow input mode: {flow_input_mode!r}")
    return ValidationPlan(
        indices=tuple(selected_indices),
        tasks=tuple(selected_tasks),
        source_noise=source_noise,
        flow_time=flow_time,
    )


def build_full_validation_plan(
    dataset: Any,
    *,
    validation_seed: int,
    action_horizon: int,
    action_dim: int,
    time_sampling: str,
) -> ValidationPlan:
    """Use every held-out timestep with deterministic Flow inputs."""
    task_ranges: Mapping[str, Sequence[tuple[int, int]]] = dataset.task_ranges
    selected_indices: list[int] = []
    selected_tasks: list[str] = []
    for task in sorted(task_ranges):
        for start, length in task_ranges[task]:
            selected_indices.extend(range(start, start + length))
            selected_tasks.extend([task] * length)
    if len(selected_indices) != len(dataset):
        raise ValueError("Task ranges do not cover the full validation dataset")
    source_noise, flow_time = _fixed_flow_inputs(
        dataset_size=len(dataset),
        selected_indices=selected_indices,
        validation_seed=validation_seed,
        action_horizon=action_horizon,
        action_dim=action_dim,
        time_sampling=time_sampling,
    )
    return ValidationPlan(
        indices=tuple(selected_indices),
        tasks=tuple(selected_tasks),
        source_noise=source_noise,
        flow_time=flow_time,
    )


def per_sample_masked_velocity_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    action_mask: torch.Tensor,
) -> torch.Tensor:
    """Return one valid-action-element mean squared error per sample."""
    if prediction.shape != target.shape:
        raise ValueError("Prediction and velocity target shapes differ")
    mask = action_mask.to(dtype=prediction.dtype).unsqueeze(-1)
    denominator = mask.sum(dim=(1, 2)) * prediction.shape[-1]
    if torch.any(denominator <= 0):
        raise ValueError("Every validation sample needs a valid action position")
    return ((prediction - target).square() * mask).sum(dim=(1, 2)) / denominator


def aggregate_validation_losses(
    sample_losses: torch.Tensor,
    tasks: Sequence[str],
    *,
    per_dimension: Sequence[float] = (),
) -> ValidationMetrics:
    """Compute equal-task macro and equal-sample micro validation metrics."""
    losses = sample_losses.detach().float().cpu().reshape(-1)
    if losses.numel() != len(tasks) or not tasks:
        raise ValueError("Loss/task lengths must match and be non-empty")
    grouped: dict[str, list[float]] = {}
    for loss, task in zip(losses.tolist(), tasks):
        grouped.setdefault(task, []).append(loss)
    per_task = {
        task: sum(values) / len(values) for task, values in sorted(grouped.items())
    }
    macro = sum(per_task.values()) / len(per_task)
    micro = losses.mean().item()
    dimension_losses = tuple(float(value) for value in per_dimension)
    continuous_dimensions = dimension_losses[:6]
    continuous = (
        sum(continuous_dimensions) / len(continuous_dimensions)
        if continuous_dimensions
        else float("nan")
    )
    gripper = dimension_losses[6] if len(dimension_losses) > 6 else float("nan")
    return ValidationMetrics(
        macro=macro,
        micro=micro,
        per_task=per_task,
        sample_count=len(tasks),
        per_task_counts=dict(sorted(Counter(tasks).items())),
        per_dimension=dimension_losses,
        continuous=continuous,
        gripper=gripper,
    )


@torch.no_grad()
def validate_fixed_plan(
    model: nn.Module,
    loader: DataLoader[Any],
    plan: ValidationPlan,
    device: torch.device,
    use_amp: bool,
) -> ValidationMetrics:
    """Evaluate the complete fixed plan without redrawing Flow noise or time."""
    was_training = model.training
    model.eval()
    all_losses: list[torch.Tensor] = []
    all_dimension_losses: list[torch.Tensor] = []
    processed = 0
    try:
        for raw_batch in loader:
            batch = tensor_batch_to_device(raw_batch, device)
            batch_size = int(batch["actions"].shape[0])
            stop = processed + batch_size
            source_noise = plan.source_noise[processed:stop].to(
                device=device, dtype=batch["actions"].dtype
            )
            flow_time = plan.flow_time[processed:stop].to(
                device=device, dtype=batch["actions"].dtype
            )
            path = sample_flow_matching_path(
                batch["actions"],
                batch["action_mask"],
                source_noise=source_noise,
                flow_time=flow_time,
            )
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=use_amp
            ):
                prediction = model(
                    base_rgb=batch["base_rgb"],
                    wrist_rgb=batch["wrist_rgb"],
                    state=batch["state"],
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    noisy_actions=path.noisy_actions,
                    flow_time=path.flow_time,
                    action_mask=batch["action_mask"],
                )
                losses = per_sample_masked_velocity_mse(
                    prediction, path.target_velocity, batch["action_mask"]
                )
            all_losses.append(losses.cpu())
            valid = batch["action_mask"].bool().unsqueeze(-1)
            squared_error = (prediction.float() - path.target_velocity.float()).square()
            valid_per_sample = batch["action_mask"].sum(dim=1, keepdim=True)
            all_dimension_losses.append(
                ((squared_error * valid).sum(dim=1) / valid_per_sample).cpu()
            )
            processed = stop
    finally:
        model.train(was_training)
    if processed != len(plan):
        raise ValueError(
            f"Validation loader yielded {processed} samples for a {len(plan)}-sample plan"
        )
    if not all_dimension_losses:
        raise ValueError("Validation produced no valid action positions")
    per_dimension = torch.cat(all_dimension_losses, dim=0).mean(dim=0).tolist()
    return aggregate_validation_losses(
        torch.cat(all_losses), plan.tasks, per_dimension=per_dimension
    )
