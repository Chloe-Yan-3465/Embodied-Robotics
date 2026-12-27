from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class FlowMatchingSample:
    noisy_actions: torch.Tensor
    flow_time: torch.Tensor
    target_velocity: torch.Tensor


def sample_flow_time(
    batch_size: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    mode: str = "noisy_beta",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample Flow time with t=0 as noise and t=1 as clean actions.

    ``noisy_beta`` draws z ~ Beta(1.5, 1.0) via its exact inverse CDF and
    returns t=1-z, biasing samples toward the noisy (low-t) side.

    ``noisy_beta_flat`` keeps half of that skewed draw and fills the other half
    uniformly, so mid and high flow times stay represented while the noisy side
    keeps its extra weight.

    ``low_t_focus`` draws four fifths of the batch from ``t=u**6`` and the rest
    uniformly, so draws concentrate on the noisy end of the path while high flow
    times stay represented.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not dtype.is_floating_point:
        raise TypeError("Flow time requires a floating dtype")
    uniform = torch.rand(
        batch_size, device=device, dtype=dtype, generator=generator
    )
    if mode == "uniform":
        return uniform
    if mode == "noisy_beta":
        beta_sample = uniform.pow(1.0 / 1.5)
        return 1.0 - beta_sample
    if mode == "noisy_beta_flat":
        beta_sample = uniform.pow(1.0 / 1.5)
        skewed = 1.0 - beta_sample
        selector = torch.rand(
            batch_size, device=device, dtype=dtype, generator=generator
        )
        uniform_second = torch.rand(
            batch_size, device=device, dtype=dtype, generator=generator
        )
        return torch.where(selector < 0.5, skewed, uniform_second)
    if mode == "low_t_focus":
        selector = torch.rand(
            batch_size, device=device, dtype=dtype, generator=generator
        )
        concentrated = torch.rand(
            batch_size, device=device, dtype=dtype, generator=generator
        ).pow(6.0)
        return torch.where(selector < 0.8, concentrated, uniform)
    raise ValueError(f"Unknown flow time sampling mode: {mode!r}")


def sample_flow_matching_path(
    clean_actions: torch.Tensor,
    action_mask: torch.Tensor,
    *,
    source_noise: torch.Tensor | None = None,
    flow_time: torch.Tensor | None = None,
    time_sampling: str = "noisy_beta",
) -> FlowMatchingSample:
    """Gaussian-source linear path x_t=(1-t)eps+tA with target A-eps."""
    batch = clean_actions.shape[0]
    if source_noise is None:
        source_noise = torch.randn_like(clean_actions)
    if flow_time is None:
        flow_time = sample_flow_time(
            batch,
            device=clean_actions.device,
            dtype=clean_actions.dtype,
            mode=time_sampling,
        )
    flow_time = flow_time.reshape(batch)
    broadcast_time = flow_time.reshape(batch, 1, 1)
    noisy = (1.0 - broadcast_time) * source_noise + broadcast_time * clean_actions
    target = clean_actions - source_noise
    # Padding is not a conditioning channel. It is removed from action inputs as
    # well as the loss, so repeated end padding cannot leak into valid tokens.
    padding = ~action_mask.bool().unsqueeze(-1)
    noisy = noisy.masked_fill(padding, 0.0)
    target = target.masked_fill(padding, 0.0)
    return FlowMatchingSample(noisy, flow_time, target)


def masked_velocity_mse(
    prediction: torch.Tensor, target: torch.Tensor, action_mask: torch.Tensor
) -> torch.Tensor:
    if prediction.shape != target.shape:
        raise ValueError("Prediction and velocity target shapes differ")
    mask = action_mask.to(dtype=prediction.dtype).unsqueeze(-1)
    denominator = mask.sum() * prediction.shape[-1]
    if denominator.item() <= 0:
        raise ValueError("At least one action position must be valid")
    return ((prediction - target).square() * mask).sum() / denominator
