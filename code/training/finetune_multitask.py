"""Single mini-VLA fine-tuning run over all four benchmark suites."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minivla.flow_matching import sample_flow_matching_path, sample_flow_time  # noqa: E402
from minivla.model import count_parameters  # noqa: E402
from training.downstream_dataset import DownstreamPilotDataset  # noqa: E402
from training.model_setup import load_pretrained_model  # noqa: E402

DATA = ROOT / "data" / "multitask_demonstrations.hdf5"
SPLIT = ROOT / "data" / "multitask_split.json"
STATS = ROOT / "data" / "multitask_stats.json"
OUTPUT = ROOT / "training_output" / "multitask_finetune"
BEST = OUTPUT / "best_checkpoint.pt"
FINAL = OUTPUT / "final_checkpoint.pt"
METRICS = OUTPUT / "training_metrics.json"
CONFIG = OUTPUT / "training_config.json"

SEED = 20261213
VALIDATION_SEED = 20261214
PHYSICAL_BATCH = 16
GRADIENT_ACCUMULATION = 1
EFFECTIVE_BATCH = PHYSICAL_BATCH * GRADIENT_ACCUMULATION
ACTION_HORIZON = 1
EXECUTE_K = 1
MAX_STEPS = 30000
VALIDATION_INTERVAL = 500
VALIDATION_ANCHORS_PER_EPISODE = 32
BACKBONE_LR = 1e-3
HEAD_LR = 1e-3
LANGUAGE_LR = 1e-3
MIN_LR_RATIO = 0.1
WARMUP_STEPS = 200
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
FLOW_TIME_SAMPLING = "uniform"
BALANCE_SUITES = True
EARLY_ANCHORS = 20
EARLY_ANCHOR_BOOST = 3.0
INSTRUCTION_DROPOUT = 0.0
SNAPSHOT_STEPS = (20000, 22000, 24000, 26000, 28000)
EXPERIMENT_PROFILE = "default"

TENSOR_KEYS = (
    "base_rgb", "wrist_rgb", "state", "input_ids", "attention_mask", "actions", "action_mask"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def learning_rate_scale(step: int) -> float:
    if not 1 <= step <= MAX_STEPS:
        raise ValueError(step)
    if step <= WARMUP_STEPS:
        return step / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine


def device_batch(raw: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return {key: raw[key].to(device, non_blocking=True) for key in TENSOR_KEYS}


@torch.no_grad()
def validate(model, loader, fixed_noise, fixed_times, device, suite_of_position):
    model.eval()
    total_squared = 0.0
    total_valid = 0
    per_suite_squared: dict[str, float] = defaultdict(float)
    per_suite_valid: dict[str, int] = defaultdict(int)
    offset = 0
    for raw in loader:
        batch = device_batch(raw, device)
        count = batch["actions"].shape[0]
        path = sample_flow_matching_path(
            batch["actions"],
            batch["action_mask"],
            time_sampling=model.flow_time_sampling,
            source_noise=fixed_noise[offset:offset + count].to(device),
            flow_time=fixed_times[offset:offset + count].to(device),
        )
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
        mask = batch["action_mask"].to(prediction.dtype).unsqueeze(-1)
        squared = (prediction - path.target_velocity).square() * mask
        total_squared += float(squared.sum().item())
        total_valid += int(mask.sum().item())
        for local in range(count):
            suite = suite_of_position[offset + local]
            per_suite_squared[suite] += float(squared[local].sum().item())
            per_suite_valid[suite] += int(mask[local].sum().item())
        offset += count
    if offset != len(fixed_times) or total_valid <= 0:
        raise RuntimeError("Validation anchor or mask accounting mismatch")
    overall = total_squared / (total_valid * 7)
    if not math.isfinite(overall):
        raise RuntimeError("Nonfinite validation loss")
    per_suite = {
        suite: per_suite_squared[suite] / (per_suite_valid[suite] * 7)
        for suite in per_suite_squared
    }
    model.train()
    return overall, per_suite


def build_language_probe(val_data):
    """Two button anchors whose instructions demand opposite lateral motion.

    Every button variant shares the same rendered panel, so a gap between the
    two instructions here cannot come from the images.
    """
    picked = {}
    for tag in ("red_then_yellow", "yellow_then_red"):
        for episode in val_data.episodes:
            if episode.episode_id.startswith(f"button_{tag}_seed_"):
                picked[tag] = val_data[val_data.anchor_index(episode.episode_id, 0)]
                break
    if len(picked) != 2:
        return None
    left, right = picked["red_then_yellow"], picked["yellow_then_red"]
    if float(left["actions"][0, 1]) * float(right["actions"][0, 1]) > 0.0:
        return None
    return {
        "base_rgb": left["base_rgb"].unsqueeze(0),
        "wrist_rgb": left["wrist_rgb"].unsqueeze(0),
        "state": left["state"].unsqueeze(0),
        "clean": left["actions"].unsqueeze(0),
        "texts": {
            "left": (left["input_ids"].unsqueeze(0), left["attention_mask"].unsqueeze(0)),
            "right": (right["input_ids"].unsqueeze(0), right["attention_mask"].unsqueeze(0)),
        },
        "target_gap_dy": float(right["actions"][0, 1] - left["actions"][0, 1]),
    }


@torch.no_grad()
def language_probe(model, probe, device):
    """How far the predicted first action moves when only the instruction changes."""
    model.eval()
    clean = probe["clean"].to(device)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(0)).to(device)
    mask = torch.ones(1, model.action_horizon, dtype=torch.bool, device=device)
    report = {"target_gap_dy": probe["target_gap_dy"]}
    for flow_time in (0.0, 0.5):
        noisy = (1.0 - flow_time) * noise + flow_time * clean
        target = float(clean[0, 0, 1] - noise[0, 0, 1])
        per_text = {}
        for name, (ids, attention) in probe["texts"].items():
            memory, memory_padding = model.encode_observation(
                probe["base_rgb"].to(device), probe["wrist_rgb"].to(device),
                ids.to(device), attention.to(device), probe["state"].to(device),
            )
            velocity = model.velocity_field(
                noisy, torch.full((1,), flow_time, device=device),
                memory, memory_padding, mask,
            )
            per_text[name] = float(velocity[0, 0, 1])
        report[f"t{flow_time:g}"] = {
            "instruction_gap_dy": per_text["right"] - per_text["left"],
            "error_dy": per_text["left"] - target,
        }
    model.train()
    return report


def save_checkpoint(
    path: Path,
    model,
    *,
    model_config: dict[str, Any],
    stats,
    source_step: int,
    step: int,
    val_loss: float,
    config: dict[str, Any],
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "format": "mini-vla-multitask-finetune",
            "model_state_dict": model.state_dict(),
            "model_config": dict(model_config),
            "normalization_stats": stats.to_dict(),
            "source_pretrained_step": int(source_step),
            "optimizer_step": step,
            "validation_loss": val_loss,
            "training_config": config,
        },
        temporary,
    )
    os.replace(temporary, path)


def main() -> int:
    for required in (DATA, SPLIT, STATS):
        if not required.is_file():
            raise FileNotFoundError(required)
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing experiment output: {OUTPUT}")
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    train_ids = tuple(split["train_episode_ids"])
    val_ids = tuple(split["validation_episode_ids"])
    if not train_ids or not val_ids or set(train_ids) & set(val_ids):
        raise RuntimeError("Invalid episode-level split")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, tokenizer, stats, base_payload = load_pretrained_model(
        device=device, stats_path=STATS, action_horizon=ACTION_HORIZON
    )
    total_parameters, trainable_parameters = count_parameters(model)
    if trainable_parameters != total_parameters:
        raise RuntimeError("Full-model fine-tuning requires every parameter to be trainable")
    if model.flow_time_sampling != "noisy_beta":
        raise RuntimeError("Accepted Flow time sampling changed")
    model.flow_time_sampling = FLOW_TIME_SAMPLING

    train_data = DownstreamPilotDataset(
        DATA, tokenizer=tokenizer, stats=stats,
        episode_ids=train_ids, action_horizon=ACTION_HORIZON,
    )
    val_data = DownstreamPilotDataset(
        DATA, tokenizer=tokenizer, stats=stats,
        episode_ids=val_ids, action_horizon=ACTION_HORIZON,
    )
    try:
        train_suite = {episode.episode_id: episode.suite for episode in train_data.episodes}
        anchors_by_suite: dict[str, int] = defaultdict(int)
        for episode in train_data.episodes:
            anchors_by_suite[episode.suite] += episode.length

        selected_indices: list[int] = []
        selected_anchors: dict[str, list[int]] = {}
        suite_of_position: dict[int, str] = {}
        for episode in val_data.episodes:
            anchors = np.linspace(
                0, episode.length - 1,
                num=min(VALIDATION_ANCHORS_PER_EPISODE, episode.length),
                dtype=np.int64,
            ).tolist()
            selected_anchors[episode.episode_id] = anchors
            for anchor in anchors:
                suite_of_position[len(selected_indices)] = episode.suite
                selected_indices.append(val_data.anchor_index(episode.episode_id, anchor))
        validation_by_suite: dict[str, int] = defaultdict(int)
        for suite in suite_of_position.values():
            validation_by_suite[suite] += 1

        val_loader = DataLoader(
            Subset(val_data, selected_indices), batch_size=PHYSICAL_BATCH,
            shuffle=False, num_workers=0,
        )
        language_probe_inputs = build_language_probe(val_data)
        if language_probe_inputs is None:
            raise RuntimeError("Language probe requires the two opposite button variants")
        if BALANCE_SUITES:
            # Equal expected weight per suite so the smallest suite (push_can)
            # is not swamped by the 12 button variants.
            suite_count = len(set(train_suite.values()))
            suite_weights = {
                suite: 1.0 / (suite_count * max(count, 1))
                for suite, count in anchors_by_suite.items()
            }
            anchor_weights = [
                suite_weights[train_suite[episode.episode_id]]
                * (EARLY_ANCHOR_BOOST if anchor < EARLY_ANCHORS else 1.0)
                for episode in train_data.episodes
                for anchor in range(episode.length)
            ]
            sampler = WeightedRandomSampler(
                anchor_weights, num_samples=len(train_data), replacement=True,
                generator=torch.Generator().manual_seed(SEED),
            )
            train_loader = DataLoader(
                train_data, batch_size=PHYSICAL_BATCH, sampler=sampler,
                drop_last=True, num_workers=0,
            )
        else:
            suite_weights = {}
            train_loader = DataLoader(
                train_data, batch_size=PHYSICAL_BATCH, shuffle=True,
                drop_last=True, num_workers=0,
                generator=torch.Generator().manual_seed(SEED),
            )
        val_generator = torch.Generator(device="cpu").manual_seed(VALIDATION_SEED)
        fixed_noise = torch.randn(
            (len(selected_indices), model.action_horizon, model.action_dim),
            generator=val_generator,
        )
        fixed_times = sample_flow_time(
            len(selected_indices), device="cpu", dtype=torch.float32,
            # Keep the validation probes comparable when a run changes the
            # draw distribution used for training.
            mode="uniform", generator=val_generator,
        )
        config = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_path": str(DATA), "data_sha256": sha256(DATA),
            "split_path": str(SPLIT), "split_sha256": sha256(SPLIT),
            "stats_path": str(STATS), "stats_sha256": sha256(STATS),
            "source_checkpoint": str(ROOT / "checkpoints" / "minivla_base.pt"),
            "source_checkpoint_sha256": sha256(ROOT / "checkpoints" / "minivla_base.pt"),
            "source_checkpoint_step": int(base_payload["step"]),
            "train_episode_ids": list(train_ids),
            "validation_episode_ids": list(val_ids),
            "train_action_anchors": len(train_data),
            "train_anchors_by_suite": dict(anchors_by_suite),
            "validation_anchor_count": len(selected_indices),
            "validation_anchors_by_suite": dict(validation_by_suite),
            "validation_anchors": selected_anchors,
            "action_horizon": ACTION_HORIZON,
            "execution_k": EXECUTE_K,
            "backbone_lr": BACKBONE_LR,
            "language_lr": LANGUAGE_LR,
            "new_module_lr": HEAD_LR,
            "instruction_dropout": INSTRUCTION_DROPOUT,
            "min_lr_ratio": MIN_LR_RATIO,
            "warmup_steps": WARMUP_STEPS,
            "optimizer": "AdamW", "optimizer_betas": [0.9, 0.999],
            "optimizer_eps": 1e-8, "weight_decay": WEIGHT_DECAY,
            "physical_batch_size": PHYSICAL_BATCH,
            "gradient_accumulation": GRADIENT_ACCUMULATION,
            "effective_batch_size": EFFECTIVE_BATCH,
            "gradient_clip_global_norm": GRAD_CLIP,
            "max_optimizer_steps": MAX_STEPS,
            "validation_interval": VALIDATION_INTERVAL,
            "validation_noise_and_times_fixed": True,
            "validation_seed": VALIDATION_SEED,
            "train_noise_and_times_fresh_each_batch": True,
            "seed": SEED, "amp": False, "num_workers": 0,
            "trainable_parameters": trainable_parameters,
            "model_parameters": total_parameters,
            "flow_time_sampling": model.flow_time_sampling,
            "validation_flow_time_sampling": "uniform",
            "experiment_profile": EXPERIMENT_PROFILE,
            "suite_balanced_sampling": BALANCE_SUITES,
            "suite_sampling_weights": suite_weights,
            "early_anchors": EARLY_ANCHORS,
            "early_anchor_boost": EARLY_ANCHOR_BOOST,
            "image_orientation": "native MuJoCo RGB; no rotate180",
            "checkpoint_selection": "best_checkpoint.pt is the validation-loss baseline; closed-loop selection is external",
            "language_probe": "opposite-instruction dy gap on the fixed button panel",
            "snapshot_steps": list(SNAPSHOT_STEPS),
        }
        OUTPUT.mkdir(parents=True, exist_ok=False)
        write_json(CONFIG, config)

        backbone = list(model.backbone_parameters())
        backbone_ids = {id(parameter) for parameter in backbone}
        language = list(model.language_backbone_parameters())
        language_ids = {id(parameter) for parameter in language}
        vision = [p for p in backbone if id(p) not in language_ids]
        head = [
            p for p in model.parameters()
            if id(p) not in backbone_ids and id(p) not in language_ids
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": vision, "lr": BACKBONE_LR},
                {"params": language, "lr": LANGUAGE_LR},
                {"params": head, "lr": HEAD_LR},
            ],
            weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999), eps=1e-8,
        )
        lr_bases = (BACKBONE_LR, LANGUAGE_LR, HEAD_LR)
        empty_encoding = tokenizer(
            "", max_length=32, padding="max_length", truncation=True,
            return_attention_mask=True,
        )
        empty_ids = torch.tensor(
            empty_encoding["input_ids"], dtype=torch.long, device=device
        )
        empty_mask = torch.tensor(
            empty_encoding["attention_mask"], dtype=torch.long, device=device
        )
        checkpoint_kwargs = {
            "model_config": {
                **base_payload["model_config"],
                "action_horizon": ACTION_HORIZON,
                # Base-export metadata would otherwise claim LIBERO's rotate180
                # and the pretraining time sampler, both of which this run
                # overrides.
                "libero_rotate_180": False,
                "flow_time_sampling": FLOW_TIME_SAMPLING,
                "num_flow_steps": 5,
            },
            "stats": stats,
            "source_step": int(base_payload["step"]),
        }

        started = time.perf_counter()
        initial_validation, initial_per_suite = validate(
            model, val_loader, fixed_noise, fixed_times, device, suite_of_position
        )
        best_validation, best_step = initial_validation, 0
        save_checkpoint(BEST, model, step=0, val_loss=initial_validation,
                        config=config, **checkpoint_kwargs)
        initial_probe = language_probe(model, language_probe_inputs, device)
        tqdm.write(f"validation step=0 loss={initial_validation:.6f} probe={initial_probe} {initial_per_suite}")

        train_metrics: list[dict[str, Any]] = []
        validation_metrics: list[dict[str, Any]] = [
            {"step": 0, "loss": initial_validation, "per_suite": initial_per_suite,
             "language_probe": initial_probe, "elapsed_seconds": 0.0}
        ]
        iterator = iter(train_loader)
        progress = tqdm(range(1, MAX_STEPS + 1), desc="Multi-task fine-tune", unit="step")
        for step in progress:
            scale = learning_rate_scale(step)
            for group, base_lr in zip(optimizer.param_groups, lr_bases):
                group["lr"] = base_lr * scale
            optimizer.zero_grad(set_to_none=True)
            batch_losses = []
            for _ in range(GRADIENT_ACCUMULATION):
                try:
                    raw = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    raw = next(iterator)
                batch = device_batch(raw, device)
                model.train()
                if INSTRUCTION_DROPOUT > 0.0:
                    drop = torch.rand(
                        batch["input_ids"].shape[0], device=device
                    ) < INSTRUCTION_DROPOUT
                    if bool(drop.any()):
                        ids = batch["input_ids"].clone()
                        attention = batch["attention_mask"].clone()
                        ids[drop] = empty_ids
                        attention[drop] = empty_mask
                        batch["input_ids"] = ids
                        batch["attention_mask"] = attention
                loss, _ = model.flow_matching_loss(batch)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite training loss at step {step}")
                (loss / GRADIENT_ACCUMULATION).backward()
                batch_losses.append(float(loss.detach().item()))
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), GRAD_CLIP, error_if_nonfinite=True
            )
            optimizer.step()
            elapsed = time.perf_counter() - started
            train_loss = float(np.mean(batch_losses))
            peak_gib = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
            train_metrics.append({
                "step": step, "loss": train_loss, "lr": HEAD_LR * scale,
                "gradient_norm_before_clipping": float(norm.item()),
                "elapsed_seconds": elapsed, "peak_cuda_allocated_gib": peak_gib,
            })
            progress.set_postfix(step=step, loss=f"{train_loss:.4f}", lr=f"{HEAD_LR * scale:.2g}")
            if step % VALIDATION_INTERVAL == 0:
                val_loss, per_suite = validate(
                    model, val_loader, fixed_noise, fixed_times, device, suite_of_position
                )
                probe_report = language_probe(model, language_probe_inputs, device)
                validation_metrics.append({
                    "step": step, "loss": val_loss, "per_suite": per_suite,
                    "language_probe": probe_report,
                    "elapsed_seconds": time.perf_counter() - started,
                })
                if val_loss < best_validation:
                    best_validation, best_step = val_loss, step
                    save_checkpoint(BEST, model, step=step, val_loss=val_loss,
                                    config=config, **checkpoint_kwargs)
                    marker = " best"
                else:
                    marker = ""
                tqdm.write(
                    f"step={step}{marker} val={val_loss:.6f} "
                    f"lang_gap_t0={probe_report['t0']['instruction_gap_dy'] / probe_report['target_gap_dy']:.2f} "
                    f"lang_gap_t0.5={probe_report['t0.5']['instruction_gap_dy'] / probe_report['target_gap_dy']:.2f} "
                    f"{per_suite}"
                )
                if step in SNAPSHOT_STEPS:
                    save_checkpoint(OUTPUT / f"step_{step:05d}.pt", model, step=step,
                                    val_loss=val_loss, config=config, **checkpoint_kwargs)
                write_json(METRICS, {
                    "status": "running", "train": train_metrics,
                    "validation": validation_metrics,
                    "best_validation_loss": best_validation, "best_step": best_step,
                })

        final_validation, final_per_suite = validate(
            model, val_loader, fixed_noise, fixed_times, device, suite_of_position
        )
        save_checkpoint(FINAL, model, step=MAX_STEPS, val_loss=final_validation,
                        config=config, **checkpoint_kwargs)
        write_json(METRICS, {
            "status": "complete",
            "train": train_metrics,
            "validation": validation_metrics,
            "initial_validation_loss": initial_validation,
            "best_validation_loss": best_validation,
            "best_step": best_step,
            "final_validation_loss": final_validation,
            "final_validation_per_suite": final_per_suite,
            "final_train_loss": float(np.mean([m["loss"] for m in train_metrics[-100:]])),
            "wall_clock_seconds": time.perf_counter() - started,
            "peak_cuda_allocated_gib": (
                torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None
            ),
            "nan_or_inf_encountered": False,
            "best_checkpoint": str(BEST),
            "final_checkpoint": str(FINAL),
        })
        print(json.dumps({
            "status": "complete",
            "initial_validation_loss": initial_validation,
            "best_validation_loss": best_validation,
            "best_step": best_step,
            "final_validation_per_suite": final_per_suite,
            "wall_clock_seconds": time.perf_counter() - started,
        }, indent=2), flush=True)
    finally:
        train_data.close()
        val_data.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
