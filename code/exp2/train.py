from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from exp2.cli import resolve_device, seed_everything, task_argument
from exp2.model import VisualBCPolicy, checkpoint_payload
from exp2.storage import EpisodeBatchSampler, EpisodeDataset


'''
#ToDo 1: Complete Function batch_step(model, images, actions, criterion, optimizer=None)
The batch_step function runs one behavioral-cloning batch and returns its loss as a
detached Python float. When `optimizer` is None, this is a pure evaluation batch:
compute the predictions and the action-regression loss only, and do not update any
parameter. When an optimizer is provided, also clear the previous gradients, run
backpropagation, and update the parameters. The batch tensors are already on the
correct device; do not change the model's train/eval mode here, and do not return a
tensor that still holds a computation graph.
Before you complete a function, remove the `raise` line left below it.
'''
def batch_step(model, images, actions, criterion, optimizer=None):
    """Run one BC batch and return the detached scalar loss.

    Training mode is selected by passing an optimizer. The caller is responsible
    for moving tensors to the device and for setting the model's train/eval mode.

    Args:
        model: VisualBCPolicy instance.
        images: Batch of stacked observations [B, V, C, H, W].
        actions: Batch of demonstrated actions [B, 7].
        criterion: Loss function, constructed as ``nn.MSELoss()``.
        optimizer: Optimizer used for training, or None for evaluation.

    Returns:
        The batch loss as a detached Python float.
    """
    if optimizer is not None:
        optimizer.zero_grad()

    loss = criterion(model(images), actions)
    if optimizer is not None:
        loss.backward()
        optimizer.step()

    return loss.detach().item()


'''
#ToDo 2: Complete Function run_epoch(model, loader, criterion, device, optimizer=None)
The run_epoch function performs one full pass over the loader and returns the mean
behavioral-cloning loss of the epoch. Set the model's train/eval mode once according
to whether an optimizer is given, move every batch to `device`, and delegate each
batch to `batch_step`. The returned value must be the loss averaged over all samples
seen in the epoch, not the average of batch means, because EpisodeBatchSampler
yields batches of different sizes. Return 0.0 for an empty loader.
Before you complete a function, remove the `raise` line left below it.
'''
def run_epoch(model, loader, criterion, device, optimizer=None):
    """Run one epoch and return the sample-weighted mean BC loss.

    Training mode is selected by passing an optimizer; evaluation mode
    (``optimizer=None``) must not update any parameter. The caller already wraps
    evaluation in ``torch.no_grad()``.

    Args:
        model: VisualBCPolicy instance.
        loader: Iterable yielding ``(images [B, V, C, H, W], actions [B, 7])``.
        criterion: Loss function, constructed as ``nn.MSELoss()``.
        device: Device used for the forward and backward passes.
        optimizer: Optimizer used for training, or None for evaluation.

    Returns:
        The epoch mean loss, averaged over all samples seen in the epoch.
    """
    model.train(optimizer is not None)
    total_loss = 0.0
    total_samples = 0
    for images, actions in loader:
        batch_size = images.shape[0]
        loss = batch_step(model, images.to(device), actions.to(device), criterion, optimizer)
        total_loss += loss * batch_size
        total_samples += batch_size

    return total_loss / total_samples if total_samples else 0.0


def main():
    parser = argparse.ArgumentParser(description="Train pure RGB deterministic behavioral cloning.")
    task_argument(parser)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--frame-stack", type=int, choices=(1, 2), default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = resolve_device(args.device)
    data_root = args.data_root or Path("data") / "exp2_mild_jitter_3cam"
    task_root = data_root / args.task
    train_dataset = EpisodeDataset(task_root / "train", frame_stack=args.frame_stack)
    val_dataset = EpisodeDataset(task_root / "val", frame_stack=args.frame_stack)
    manifest = json.loads((task_root / "train" / "manifest.json").read_text(encoding="utf-8"))
    cameras = tuple(manifest["cameras"])
    image_size = int(manifest["image_size"])
    scenario = manifest.get("scenario", "unspecified")
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=EpisodeBatchSampler(train_dataset, args.batch_size, shuffle=True, seed=args.seed),
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=EpisodeBatchSampler(val_dataset, args.batch_size, shuffle=False),
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model = VisualBCPolicy(num_views=len(cameras), frame_stack=args.frame_stack).to(device)
    if args.init_checkpoint is not None:
        initial = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        if initial["task"] != args.task:
            raise ValueError(f"Initial checkpoint task {initial['task']!r} does not match {args.task!r}")
        if tuple(initial["cameras"]) != cameras or int(initial["frame_stack"]) != args.frame_stack:
            raise ValueError("Initial checkpoint camera order or frame stack does not match this run")
        if initial.get("scenario", "unspecified") != scenario:
            raise ValueError("Initial checkpoint scenario does not match this dataset")
        model.load_state_dict(initial["model_state"])
        print(f"initialized_from={args.init_checkpoint}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    criterion = nn.MSELoss()
    output = args.output or Path("checkpoints") / f"{args.task}_visual_bc.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    history = []
    best_val_loss = float("inf")
    print(
        f"device={device} train_transitions={len(train_dataset)} val_transitions={len(val_dataset)} "
        f"frame_stack={args.frame_stack}"
    )
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        with torch.no_grad():
            val_loss = run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"epoch={epoch:03d} train_loss={train_loss:.7f} val_loss={val_loss:.7f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            payload = checkpoint_payload(
                model,
                optimizer,
                epoch,
                best_val_loss,
                args.task,
                cameras,
                image_size,
                args.frame_stack,
                scenario,
            )
            payload["epoch_val_loss"] = val_loss
            torch.save(payload, output)
        if args.save_every_epoch:
            epoch_payload = checkpoint_payload(
                model,
                optimizer,
                epoch,
                best_val_loss,
                args.task,
                cameras,
                image_size,
                args.frame_stack,
                scenario,
            )
            epoch_payload["epoch_val_loss"] = val_loss
            epoch_path = output.with_name(f"{output.stem}_epoch{epoch:03d}{output.suffix}")
            torch.save(epoch_payload, epoch_path)
    history_path = output.with_suffix(".history.json")
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"best_val_loss={best_val_loss:.7f} checkpoint={output}")


if __name__ == "__main__":
    main()
