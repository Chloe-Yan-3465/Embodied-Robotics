from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class EulerIntegrationResult:
    final: torch.Tensor
    trajectory: torch.Tensor | None


def euler_integrate_flow(
    initial_noise: torch.Tensor,
    velocity_field: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    num_steps: int,
    return_trajectory: bool = False,
) -> EulerIntegrationResult:
    """Integrate a Flow Matching field forward from t=0 to t=1."""
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if initial_noise.ndim < 1:
        raise ValueError("initial_noise must include a batch dimension")
    x = initial_noise
    states = [x] if return_trajectory else None
    dt = 1.0 / num_steps
    for step in range(num_steps):
        flow_time = torch.full(
            (x.shape[0],), step * dt, device=x.device, dtype=x.dtype
        )
        velocity = velocity_field(x, flow_time)
        if velocity.shape != x.shape:
            raise ValueError("velocity field output shape must match its input")
        x = x + dt * velocity
        if states is not None:
            states.append(x)
    trajectory = torch.stack(states, dim=0) if states is not None else None
    return EulerIntegrationResult(final=x, trajectory=trajectory)
