from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Any, Sequence


METRIC_COLUMNS = (
    "event",
    "epoch",
    "step",
    "train_loss",
    "val_macro",
    "val_micro",
    "backbone_lr",
    "new_module_lr",
    "samples_per_sec",
    "peak_allocated_gib",
    "peak_reserved_gib",
    "best_val_macro",
)


class WallClockThroughputMeter:
    """Track actual samples processed per wall-clock second in this process."""

    def __init__(self, *, started_at: float | None = None) -> None:
        self.started_at = time.perf_counter() if started_at is None else started_at
        self.processed_samples = 0

    def record_batch(self, batch_size: int) -> None:
        if batch_size < 0:
            raise ValueError("batch_size must be non-negative")
        self.processed_samples += batch_size

    def samples_per_second(self, *, now: float | None = None) -> float:
        current_time = time.perf_counter() if now is None else now
        elapsed = current_time - self.started_at
        if elapsed <= 0.0:
            return 0.0
        return self.processed_samples / elapsed


class MetricsCSVLogger:
    """Crash-resistant append-only experiment metrics CSV."""

    def __init__(self, log_dir: str | Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.log_dir / "metrics.csv"
        self._seen_events: set[tuple[str, str]] = set()
        if self.path.exists() and self.path.stat().st_size > 0:
            with self.path.open("r", newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    self._seen_events.add((row.get("event", ""), row.get("step", "")))
        else:
            with self.path.open("a", newline="", encoding="utf-8") as handle:
                csv.DictWriter(handle, fieldnames=METRIC_COLUMNS).writeheader()
                handle.flush()
                os.fsync(handle.fileno())

    def write(self, *, event: str, epoch: int, step: int, **metrics: Any) -> bool:
        if event not in {"train", "val"}:
            raise ValueError("event must be train or val")
        key = (event, str(step))
        if key in self._seen_events:
            return False
        unknown = set(metrics) - set(METRIC_COLUMNS)
        if unknown:
            raise ValueError(f"Unknown metric columns: {sorted(unknown)}")
        row = {column: "" for column in METRIC_COLUMNS}
        row.update({"event": event, "epoch": epoch, "step": step})
        row.update({name: value for name, value in metrics.items() if value is not None})
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
            writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
        self._seen_events.add(key)
        return True


def exponential_moving_average(values: Sequence[float], alpha: float = 0.1) -> list[float]:
    if not 0.0 < alpha <= 1.0:
        raise ValueError("EMA alpha must be in (0, 1]")
    smoothed: list[float] = []
    for value in values:
        estimate = value if not smoothed else alpha * value + (1.0 - alpha) * smoothed[-1]
        smoothed.append(estimate)
    return smoothed


def plot_loss_curve(
    metrics_path: str | Path,
    output_path: str | Path,
    *,
    ema_alpha: float = 0.1,
) -> None:
    """Plot logged train loss (raw + EMA) and unsmoothed validation macro loss."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    train_steps: list[int] = []
    train_losses: list[float] = []
    val_steps: list[int] = []
    val_losses: list[float] = []
    metrics_path = Path(metrics_path)
    if metrics_path.exists() and metrics_path.stat().st_size > 0:
        with metrics_path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("event") == "train" and row.get("train_loss"):
                    train_steps.append(int(row["step"]))
                    train_losses.append(float(row["train_loss"]))
                elif row.get("event") == "val" and row.get("val_macro"):
                    val_steps.append(int(row["step"]))
                    val_losses.append(float(row["val_macro"]))

    figure, axis = plt.subplots(figsize=(9, 5))
    if train_losses:
        axis.plot(train_steps, train_losses, color="tab:blue", alpha=0.2, label="Train raw")
        axis.plot(
            train_steps,
            exponential_moving_average(train_losses, ema_alpha),
            color="tab:blue",
            linewidth=1.8,
            label=f"Train EMA (alpha={ema_alpha:g})",
        )
    if val_losses:
        axis.plot(
            val_steps,
            val_losses,
            color="tab:orange",
            marker="o",
            linewidth=1.8,
            label="Validation macro",
        )
    axis.set_title("Mini-VLA Pretraining Loss")
    axis.set_xlabel("Optimizer step")
    axis.set_ylabel("Loss")
    axis.grid(alpha=0.2)
    if train_losses or val_losses:
        axis.legend()
    figure.tight_layout()
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
