from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import shutil

import torch

from run_experiment import EVAL_SEEDS, LOGS, RUN, TASKS, command, read_json


SWEEP = RUN / "checkpoint_sweep"
FINAL = SWEEP / "final"
LATE = range(21, 31)


def verify_result(task, path):
    result = read_json(path)
    episodes = result["results"]
    if (result["task"] != task or result["frame_stack"] != 2 or result["episodes"] != 10
            or [row["seed"] for row in episodes] != EVAL_SEEDS
            or result["evaluation_seeds"] != EVAL_SEEDS
            or result["successes"] != sum(row["success"] for row in episodes)
            or result["clean_successes"] != sum(row["clean_success"] for row in episodes)):
        raise RuntimeError(f"Invalid fixed-seed result in {path}")
    return result


def evaluate(task, epoch, checkpoint, directory, *, with_video=False):
    path = directory / f"{task}_results.json"
    if path.is_file() and not with_video:
        result = verify_result(task, path)
        if Path(result["checkpoint"]) == checkpoint:
            return path, result
    stage = f"sweep_{task}_epoch{epoch:03d}" + ("_final_video" if with_video else "")
    args = ("-m", "exp2.evaluate", "--task", task, "--checkpoint", checkpoint,
            "--device", "cuda", "--video-dir", directory)
    if with_video:
        code = command(stage, *args, require_success=False)
        if code:
            if "Could not open video writer" not in (LOGS / f"{stage}.log").read_text(encoding="utf-8"):
                raise RuntimeError(f"Final policy replay failed, see {stage}.log")
            command(f"{stage}_json_only", *args, "--no-video")
    else:
        command(stage, *args, "--no-video")
    return path, verify_result(task, path)


def summarize(task, epoch, checkpoint, history_row, result_path, result, *, baseline=False):
    return {
        "task": task,
        "epoch": epoch,
        "checkpoint": str(checkpoint.relative_to(RUN)),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "train_loss": history_row["train_loss"],
        "val_loss": history_row["val_loss"],
        "successes": result["successes"],
        "clean_successes": result["clean_successes"],
        "success_rate": result["success_rate"],
        "clean_success_rate": result["clean_success_rate"],
        "evaluation": str(result_path.relative_to(RUN)),
        "baseline": baseline,
    }


def candidate(task, epoch, checkpoint, history_row):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["task"] != task or saved["epoch"] != epoch or saved["epoch_val_loss"] != history_row["val_loss"]:
        raise RuntimeError(f"Checkpoint metadata mismatch: {checkpoint}")
    path, result = evaluate(task, epoch, checkpoint, SWEEP / "candidates" / task / f"epoch{epoch:03d}")
    return summarize(task, epoch, checkpoint, history_row, path, result)


def episode_signature(result):
    return [(row["seed"], row["success"], row["clean_success"], row["steps"]) for row in result["results"]]


def main():
    candidates = {}
    jobs = []
    for task, checkpoint in read_json(RUN / "selected_checkpoints.json").items():
        checkpoint = Path(checkpoint)
        history = {row["epoch"]: row for row in read_json(checkpoint.with_suffix(".history.json"))}
        baseline = torch.load(checkpoint, map_location="cpu", weights_only=True)
        epoch = baseline["epoch"]
        snapshot = checkpoint.with_name(f"{checkpoint.stem}_epoch{epoch:03d}.pt")
        snapshot_data = torch.load(snapshot, map_location="cpu", weights_only=True)
        if baseline["model_state"].keys() != snapshot_data["model_state"].keys() or any(
            not torch.equal(value, snapshot_data["model_state"][name])
            for name, value in baseline["model_state"].items()
        ):
            raise RuntimeError(f"Previously evaluated weight differs from epoch snapshot for {task}")
        path = RUN / "evaluation" / f"{task}_results.json"
        result = verify_result(task, path)
        if Path(result["checkpoint"]) != checkpoint:
            raise RuntimeError(f"Baseline weight path mismatch for {task}")
        candidates[task] = [summarize(task, epoch, snapshot, history[epoch], path, result, baseline=True)]
        for item in LATE:
            if item != epoch:
                path = checkpoint.with_name(f"{checkpoint.stem}_epoch{item:03d}.pt")
                jobs.append((task, item, path, history[item]))

    jobs.sort(key=lambda item: (item[1], item[0]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        for result in pool.map(lambda arguments: candidate(*arguments), jobs):
            candidates[result["task"]].append(result)

    FINAL.mkdir(parents=True, exist_ok=True)
    winners = {}
    for task in TASKS:
        rows = candidates[task]
        if {row["epoch"] for row in rows if row["epoch"] in LATE} != set(LATE):
            raise RuntimeError(f"Missing a late checkpoint for {task}")
        rows.sort(key=lambda row: row["epoch"])
        winner = dict(min(rows, key=lambda row: (-row["successes"], -row["clean_successes"], row["val_loss"], row["epoch"])))
        checkpoint = RUN / winner["checkpoint"]
        final_checkpoint = FINAL / f"{task}.pt"
        shutil.copy2(checkpoint, final_checkpoint)
        original = verify_result(task, RUN / winner["evaluation"])
        if winner["baseline"]:
            for video in (RUN / "evaluation" / task).glob("episode_*.mp4"):
                directory = FINAL / task
                directory.mkdir(exist_ok=True)
                shutil.copy2(video, directory / video.name)
            final_result = FINAL / f"{task}_results.json"
            shutil.copy2(RUN / winner["evaluation"], final_result)
            winner["video_replay_matches"] = True
        else:
            final_result, replay = evaluate(task, winner["epoch"], final_checkpoint, FINAL, with_video=True)
            winner["video_replay_matches"] = episode_signature(replay) == episode_signature(original)
        winner["final_checkpoint"] = str(final_checkpoint.relative_to(RUN))
        winner["final_replay"] = str(final_result.relative_to(RUN))
        winners[task] = winner

    summary = {
        "seeds": EVAL_SEEDS,
        "late_epochs": list(LATE),
        "selection_order": ["highest_successes", "highest_clean_successes", "lowest_val_loss", "earliest_epoch"],
        "candidates": candidates,
        "winners": winners,
    }
    (SWEEP / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Winners:", {task: (row["epoch"], row["successes"], row["clean_successes"])
                       for task, row in winners.items()}, flush=True)


if __name__ == "__main__":
    with (RUN / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
