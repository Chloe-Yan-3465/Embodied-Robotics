from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch


ACTION_NAMES = ("dx", "dy", "dz", "drx", "dry", "drz", "gripper")


def _stats(values: torch.Tensor) -> dict[str, float]:
    values = values.detach().float().reshape(-1)
    if values.numel() == 0:
        raise ValueError("Cannot summarize an empty tensor")
    return {
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "min": values.min().item(),
        "max": values.max().item(),
    }


def summarize_generated_actions(
    predictions: torch.Tensor,
    ground_truth: torch.Tensor,
    action_mask: torch.Tensor,
) -> dict[str, Any]:
    """Summarize physical continuous actions and raw gripper outputs.

    Predictions have shape [observations, samples, horizon, 7]. Ground truth and
    masks have shapes [observations, horizon, 7] and [observations, horizon].
    """
    if predictions.ndim != 4 or predictions.shape[-1] != 7:
        raise ValueError("predictions must have shape [N, K, H, 7]")
    if ground_truth.shape != predictions.shape[:1] + predictions.shape[2:]:
        raise ValueError("ground_truth shape does not match predictions")
    if action_mask.shape != predictions.shape[:1] + predictions.shape[2:3]:
        raise ValueError("action_mask shape does not match predictions")

    sample_count = predictions.shape[1]
    expanded_truth = ground_truth.unsqueeze(1).expand_as(predictions)
    expanded_mask = action_mask.bool().unsqueeze(1).expand(
        -1, sample_count, -1
    )
    dimensions: dict[str, dict[str, Any]] = {}
    for dimension, name in enumerate(ACTION_NAMES[:6]):
        predicted = predictions[..., dimension][expanded_mask]
        target = expanded_truth[..., dimension][expanded_mask]
        error = predicted - target
        dimensions[name] = {
            "predicted": _stats(predicted),
            "ground_truth": _stats(target),
            "mae": error.abs().mean().item(),
            "rmse": error.square().mean().sqrt().item(),
        }

    predicted_gripper = predictions[..., 6][expanded_mask]
    target_gripper = expanded_truth[..., 6][expanded_mask]
    thresholded = torch.where(
        predicted_gripper >= 0,
        torch.ones_like(predicted_gripper),
        -torch.ones_like(predicted_gripper),
    )
    gripper = {
        "raw_predicted": _stats(predicted_gripper),
        "accuracy": (thresholded == target_gripper).float().mean().item(),
        "predicted_open_fraction_minus_one": (thresholded == -1).float().mean().item(),
        "predicted_close_fraction_plus_one": (thresholded == 1).float().mean().item(),
        "ground_truth_open_fraction_minus_one": (target_gripper == -1).float().mean().item(),
        "ground_truth_close_fraction_plus_one": (target_gripper == 1).float().mean().item(),
    }

    if sample_count > 1:
        variation = predictions.std(dim=1, unbiased=False)
        first_difference = (
            predictions[:, 1:] - predictions[:, :1]
        ).abs().mean(dim=1)
        valid = action_mask.bool()
        within_observation_std = {
            name: variation[..., dimension][valid].mean().item()
            for dimension, name in enumerate(ACTION_NAMES)
        }
        mean_abs_difference_from_first = {
            name: first_difference[..., dimension][valid].mean().item()
            for dimension, name in enumerate(ACTION_NAMES)
        }
    else:
        within_observation_std = {name: 0.0 for name in ACTION_NAMES}
        mean_abs_difference_from_first = {name: 0.0 for name in ACTION_NAMES}

    return {
        "observations": predictions.shape[0],
        "samples_per_observation": sample_count,
        "valid_action_positions": int(action_mask.sum().item()),
        "continuous_dimensions": dimensions,
        "gripper": gripper,
        "stochastic_variation": {
            "mean_within_observation_std": within_observation_std,
            "mean_abs_difference_from_first_sample": mean_abs_difference_from_first,
        },
        "all_outputs_finite": bool(torch.isfinite(predictions).all()),
    }


def save_action_comparison_plot(
    path: str | Path,
    *,
    base_rgb: torch.Tensor,
    wrist_rgb: torch.Tensor,
    instruction: str,
    ground_truth: torch.Tensor,
    action_mask: torch.Tensor,
    generated: Mapping[int, torch.Tensor],
) -> None:
    """Save cameras, instruction, and all seven action dimensions in one figure."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    image_mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    image_std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)

    def display_image(image: torch.Tensor) -> Any:
        return ((image.cpu() * image_std + image_mean).clamp(0, 1).permute(1, 2, 0)).numpy()

    figure, axes = plt.subplots(4, 3, figsize=(15, 14))
    axes[0, 0].imshow(display_image(base_rgb))
    axes[0, 0].set_title("Base camera")
    axes[0, 1].imshow(display_image(wrist_rgb))
    axes[0, 1].set_title("Wrist camera")
    for axis in (axes[0, 0], axes[0, 1]):
        axis.axis("off")
    axes[0, 2].axis("off")
    axes[0, 2].text(0.0, 0.9, instruction, va="top", wrap=True, fontsize=10)
    axes[0, 2].set_title("Instruction")

    horizon = ground_truth.shape[0]
    x_axis = list(range(horizon))
    action_axes = [axis for row in axes[1:] for axis in row]
    valid_count = int(action_mask.sum().item())
    colors = {5: "tab:blue", 10: "tab:orange"}
    for dimension, name in enumerate(ACTION_NAMES):
        axis = action_axes[dimension]
        axis.plot(
            x_axis,
            ground_truth[:, dimension].cpu(),
            color="black",
            linestyle="--",
            linewidth=2,
            label="ground truth",
        )
        for flow_steps, samples in sorted(generated.items()):
            samples = samples.cpu()
            color = colors.get(flow_steps)
            for sample in samples:
                axis.plot(x_axis, sample[:, dimension], color=color, alpha=0.12)
            axis.plot(
                x_axis,
                samples.mean(dim=0)[:, dimension],
                color=color,
                linewidth=1.8,
                label=f"{flow_steps}-step mean",
            )
        if valid_count < horizon:
            axis.axvspan(valid_count - 0.5, horizon - 0.5, color="gray", alpha=0.12)
        axis.set_title(name)
        axis.set_xlabel("Action horizon index")
        axis.grid(alpha=0.2)
    action_axes[0].legend(fontsize=8)
    for axis in action_axes[len(ACTION_NAMES) :]:
        axis.axis("off")
    figure.suptitle("Held-out Mini-VLA action generation", fontsize=14)
    figure.tight_layout()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=140)
    plt.close(figure)
