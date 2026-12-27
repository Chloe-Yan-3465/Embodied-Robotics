"""Run a reproducible pilot, first training run, or one controlled follow-up."""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training import finetune_multitask as training


def grounding_failure_evidence() -> bool:
    """Detect instruction insensitivity after all first-round candidates have run."""
    candidate_file = ROOT.parent / "all_candidates.json"
    if not candidate_file.is_file():
        return False
    candidates = json.loads(candidate_file.read_text(encoding="utf-8"))
    late_steps = {row["epoch_step"] for row in candidates if row["late_candidate"]}
    if late_steps != {20000, 22000, 24000, 26000, 28000, 30000}:
        return False
    winner = max(candidates, key=lambda row: row["mean"])
    if winner["mean"] >= 0.9:
        return False
    metrics = json.loads((Path(winner["training_output"]) / "training_metrics.json").read_text())
    ratios = [abs(probe["t0"]["instruction_gap_dy"]) / abs(probe["target_gap_dy"])
              for row in metrics["validation"][-5:]
              if (probe := row.get("language_probe")) and abs(probe["target_gap_dy"]) > 1e-6]
    buttons = [row for candidate in candidates
               for row in json.loads(Path(candidate["evaluation"]).read_text(encoding="utf-8"))["results"]
               if row["suite"] == "button_sequence"]
    wrong = sum((row["failure_reason"] or "").startswith("wrong_button:") for row in buttons)
    return len(ratios) == 5 and max(ratios) < 0.01 and buttons and 4 * wrong >= len(buttons)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("pilot", "baseline", "language-lr", "global-lr",
                        "stable-language-lr", "stable-global-lr", "grounding"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-batch", type=int, choices=(4, 8, 16), default=16)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This experimental workflow requires CUDA training")
    training.OUTPUT = args.output.resolve()
    training.BEST = training.OUTPUT / "best_checkpoint.pt"
    training.FINAL = training.OUTPUT / "final_checkpoint.pt"
    training.CONFIG = training.OUTPUT / "training_config.json"
    training.METRICS = training.OUTPUT / "training_metrics.json"
    training.PHYSICAL_BATCH = args.physical_batch
    training.GRADIENT_ACCUMULATION = 16 // args.physical_batch
    training.EFFECTIVE_BATCH = 16
    profile = args.profile
    if profile in ("stable-language-lr", "stable-global-lr") and grounding_failure_evidence():
        profile = "grounding"
    training.EXPERIMENT_PROFILE = profile
    if profile == "pilot":
        training.MAX_STEPS = 50
        training.WARMUP_STEPS = 5
        training.VALIDATION_INTERVAL = 25
        training.SNAPSHOT_STEPS = ()
    elif profile == "language-lr":
        training.LANGUAGE_LR = 1e-4
    elif profile == "grounding":
        training.BACKBONE_LR = training.HEAD_LR = 3e-4
        training.LANGUAGE_LR = 1e-5
        training.FLOW_TIME_SAMPLING = "low_t_focus"
    elif profile in ("global-lr", "stable-language-lr", "stable-global-lr"):
        rate = 1e-4 if profile == "stable-global-lr" else 3e-4
        training.BACKBONE_LR = training.HEAD_LR = rate
        training.LANGUAGE_LR = 1e-4 if profile == "stable-language-lr" else rate
    print(f"Experiment profile: {profile}")
    return training.main()


if __name__ == "__main__":
    raise SystemExit(main())
