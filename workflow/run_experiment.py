import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time

import cv2
import numpy as np
import torch


WORKFLOW = Path(__file__).resolve().parent
RUN = Path(os.environ.get("EXP2_RUN_DIR", WORKFLOW / "run")).expanduser().resolve()
PROJECT = WORKFLOW.parent / "code"
LOGS = RUN / "logs"
TASKS = {"blue_block": 100000, "drawer_open": 200000}
AUDIT_SEEDS = {"blue_block": 60000, "drawer_open": 62000}
EVAL_SEEDS = list(range(1, 11))
BACKEND = os.environ.get("MUJOCO_GL", "egl")
ENV = dict(os.environ)
ENV.update(
    MUJOCO_GL=BACKEND,
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
    PYTHONDONTWRITEBYTECODE="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    TMPDIR=str(RUN / "tmp"),
)
GRAPHICS_LIB = RUN / "graphics/root/usr/lib/x86_64-linux-gnu"
ENV["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(GRAPHICS_LIB), ENV.get("LD_LIBRARY_PATH"))))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def command(name, *arguments, require_success=True):
    argv = [sys.executable, "-B", "-u", *map(str, arguments)]
    start = time.monotonic()
    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    path = LOGS / f"{name}.log"
    print(f"{started_at} {name} started. Log: {path}", flush=True)
    with path.open("ab") as stream:
        stream.write(f"\n{started_at}\n{shlex.join(argv)}\n".encode())
        stream.flush()
        result = subprocess.run(argv, cwd=PROJECT, env=ENV, stdout=stream, stderr=subprocess.STDOUT)
    seconds = round(time.monotonic() - start, 1)
    with (LOGS / "commands.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(stage=name, command=argv, start=started_at, seconds=seconds,
                                     returncode=result.returncode, log=str(path))) + "\n")
    print(f"{name} exited with {result.returncode} after {seconds}s", flush=True)
    if require_success:
        result.check_returncode()
    return result.returncode


def runtime_information():
    import dm_control
    from importlib.metadata import version
    import mujoco

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch could not initialize CUDA")
    sample = torch.ones((64, 64), device="cuda", requires_grad=True)
    (sample @ sample).mean().backward()
    if not torch.isfinite(sample.grad).all():
        raise RuntimeError("CUDA backward pass produced non-finite gradients")
    properties = torch.cuda.get_device_properties(0)
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    info = {
        "os": platform.freedesktop_os_release().get("PRETTY_NAME", platform.platform()),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("torch", "mujoco", "dm-control", "gymnasium",
                                             "numpy", "opencv-python-headless", "PyOpenGL")},
        "torch_cuda": torch.version.cuda,
        "gpu": properties.name,
        "gpu_memory_mib": properties.total_memory // (1024 * 1024),
        "nvidia_smi": gpu,
        "mujoco_gl": BACKEND,
        "cuda_forward_backward": True,
        "threads": {"OMP_NUM_THREADS": ENV["OMP_NUM_THREADS"], "MKL_NUM_THREADS": ENV["MKL_NUM_THREADS"]},
        "train_source_sha256": hashlib.sha256((PROJECT / "exp2/train.py").read_bytes()).hexdigest(),
    }
    (RUN / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    command("pip_freeze", "-m", "pip", "freeze")
    print(json.dumps(info, ensure_ascii=False), flush=True)


def collect(task, seed, root, train_count, val_count, label):
    arguments = []
    for split, target in (("train", train_count), ("val", val_count)):
        files = sorted((root / task / split).glob("episode_*.npz"))
        for index, path in enumerate(files):
            if path.name != f"episode_{index:05d}.npz":
                raise RuntimeError(f"Noncontiguous episode names in {path.parent}")
            with np.load(path, allow_pickle=False) as episode:
                if len(episode["actions"]) < 1:
                    raise RuntimeError(f"Empty episode: {path}")
        if len(files) > target:
            raise RuntimeError(f"Too many existing files for {task}/{split}: {len(files)}")
        arguments.extend((f"--{split}-episodes", target - len(files)))
    if any(arguments[1::2]):
        command(label, "-m", "exp2.collect", "--task", task, "--seed", seed, "--data-root", root,
                "--image-size", 128, *arguments)


def verify_data(task, root, train_count, val_count):
    splits = {}
    for split, total in (("train", train_count), ("val", val_count)):
        directory = root / task / split
        manifest = read_json(directory / "manifest.json")
        files = sorted(directory.glob("episode_*.npz"))
        if len(files) != total or manifest["episodes"] != total:
            raise RuntimeError(f"Expected {total} episodes in {directory}")
        if manifest["task"] != task or manifest["image_size"] != 128 or manifest["cameras"] != [
            "front_pixels", "side", "ur5e/wrist"
        ]:
            raise RuntimeError(f"Unexpected manifest configuration in {directory}")
        seeds, lengths = [], []
        for path in files:
            with np.load(path, allow_pickle=False) as episode:
                images, actions = episode["images"], episode["actions"]
                if (str(episode["task"]) != task or images.shape != (len(actions), 3, 128, 128, 3)
                        or images.dtype != np.uint8 or actions.shape[1:] != (7,) or actions.dtype != np.float32
                        or len(actions) < 1 or not np.isfinite(actions).all()):
                    raise RuntimeError(f"Invalid data in {path}")
                seeds.append(int(episode["seed"]))
                lengths.append(len(actions))
        if len(set(seeds)) != total or lengths != manifest["episode_lengths"] or sum(lengths) != manifest["transitions"]:
            raise RuntimeError(f"Episode seeds or lengths disagree with manifest in {directory}")
        splits[split] = {"seeds": seeds, "lengths": lengths, "transitions": sum(lengths), "episodes": total}
    train_seeds, val_seeds = (set(splits[part]["seeds"]) for part in ("train", "val"))
    if train_seeds & val_seeds or (train_seeds | val_seeds) & set(EVAL_SEEDS):
        raise RuntimeError(f"Overlapping train, validation or test seeds for {task}")
    return splits


def train(task, root, checkpoint, epochs, label):
    command(label, "-m", "exp2.train", "--task", task, "--data-root", root, "--output", checkpoint,
            "--epochs", epochs, "--batch-size", 64, "--learning-rate", "3e-4", "--frame-stack", 2,
            "--num-workers", 0, "--device", "cuda", "--seed", 0, "--save-every-epoch")


def verify_training(task, checkpoint, epochs):
    history = read_json(checkpoint.with_suffix(".history.json"))
    best = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if [row["epoch"] for row in history] != list(range(1, epochs + 1)) or not all(
        math.isfinite(row[field]) for row in history for field in ("train_loss", "val_loss")
    ):
        raise RuntimeError(f"Incorrect epoch count or non-finite losses for {task}")
    expected = min(history, key=lambda row: row["val_loss"])
    if (best["task"] != task or best["frame_stack"] != 2 or best["epoch"] != expected["epoch"]
            or best["epoch_val_loss"] != expected["val_loss"]):
        raise RuntimeError(f"Best checkpoint metadata disagrees with history for {task}")
    for epoch in range(1, epochs + 1):
        if not checkpoint.with_name(f"{checkpoint.stem}_epoch{epoch:03d}.pt").is_file():
            raise RuntimeError(f"Missing checkpoint for {task} epoch {epoch}")


def video_sample(path):
    capture = cv2.VideoCapture(str(path))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for index in (0, count // 2, count - 1):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame.shape != (128, 384, 3):
                raise RuntimeError(f"Invalid demo frame {index} in {path}")
            if any(np.std(view) < 5 for view in np.split(frame, 3, axis=1)):
                raise RuntimeError(f"Blank camera view in {path} at frame {index}")
            frames.append(frame)
        if np.mean(np.abs(frames[-1].astype(float) - frames[0])) < 0.5:
            raise RuntimeError(f"Demo appears static: {path}")
        return np.concatenate(frames, axis=1)
    finally:
        capture.release()


def preflight():
    runtime_information()
    command("preflight_smoke", "-m", "exp2.smoke_test", "--task", "all")
    preflight_dir = RUN / "preflight"
    preflight_dir.mkdir(exist_ok=True)
    previews = []
    for task, seed in AUDIT_SEEDS.items():
        audit = preflight_dir / f"{task}_audit.json"
        command(f"preflight_audit_{task}", "-m", "exp2.audit_expert", "--task", task, "--episodes", 3,
                "--seed", seed, "--output", audit)
        result = read_json(audit)
        if result["successes"] != 3 or result["clean_episodes"] != 3:
            raise RuntimeError(f"Expert audit failed for {task}: {audit}")
        video = preflight_dir / f"{task}.mp4"
        demo_exit = command(f"preflight_demo_{task}", "-m", "exp2.demo", "--task", task, "--seed", seed,
                            "--video", video, require_success=False)
        if demo_exit == 0:
            previews.append(video_sample(video))
        elif "Could not open video writer" in (LOGS / f"preflight_demo_{task}.log").read_text():
            print(f"Demo MP4 codec unavailable for {task}", flush=True)
        else:
            raise RuntimeError(f"Expert demo failed for {task}")
    if previews:
        cv2.imwrite(str(preflight_dir / "camera_preview.png"), np.concatenate(previews, axis=0))
    root = preflight_dir / "data"
    checkpoint = preflight_dir / "blue_block.pt"
    collect("blue_block", 80000, root, 1, 1, "preflight_collect")
    verify_data("blue_block", root, 1, 1)
    train("blue_block", root, checkpoint, 1, "preflight_train")
    verify_training("blue_block", checkpoint, 1)
    (preflight_dir / "passed.json").write_text(json.dumps({"backend": BACKEND, "passed": True}), encoding="utf-8")
    print("Preflight passed", flush=True)


def full():
    if read_json(RUN / "preflight/passed.json") != {"backend": BACKEND, "passed": True}:
        raise RuntimeError("The preflight must pass with the same renderer before full collection")
    if read_json(RUN / "environment.json")["train_source_sha256"] != hashlib.sha256(
        (PROJECT / "exp2/train.py").read_bytes()
    ).hexdigest():
        raise RuntimeError("train.py changed after the preflight; repeat the validation")
    root, results = RUN / "data", RUN / "evaluation"
    data_summary = {}
    for task, seed in TASKS.items():
        collect(task, seed, root, 100, 20, f"collect_{task}")
        data_summary[task] = verify_data(task, root, 100, 20)
    (RUN / "dataset_verification.json").write_text(json.dumps(data_summary, indent=2), encoding="utf-8")
    checkpoints = {}
    for task in TASKS:
        destination = RUN / "checkpoints"
        checkpoint = destination / f"{task}.pt"
        attempt = 1
        while checkpoint.with_name(f"{task}_epoch001.pt").exists() or checkpoint.exists():
            if checkpoint.with_suffix(".history.json").is_file():
                verify_training(task, checkpoint, 30)
                break
            attempt += 1
            checkpoint = destination / f"{task}_attempt{attempt}" / f"{task}.pt"
        else:
            train(task, root, checkpoint, 30, f"train_{task}_attempt{attempt}")
        verify_training(task, checkpoint, 30)
        checkpoints[task] = str(checkpoint)
    (RUN / "selected_checkpoints.json").write_text(json.dumps(checkpoints, indent=2), encoding="utf-8")
    for task, checkpoint in checkpoints.items():
        args = ("-m", "exp2.evaluate", "--task", task, "--checkpoint", checkpoint, "--device", "cuda",
                "--video-dir", results)
        code = command(f"evaluate_{task}", *args, require_success=False)
        if code:
            if "Could not open video writer" not in (LOGS / f"evaluate_{task}.log").read_text():
                raise RuntimeError(f"Closed-loop evaluation failed for {task}: see the evaluation log")
            command(f"evaluate_{task}_no_video", *args, "--no-video")
        result = read_json(results / f"{task}_results.json")
        if result["episodes"] != 10 or [episode["seed"] for episode in result["results"]] != EVAL_SEEDS:
            raise RuntimeError(f"Incorrect evaluation protocol for {task}")
        if result["successes"] != sum(row["success"] for row in result["results"]):
            raise RuntimeError(f"Success count disagrees with episode results for {task}")
        if result["clean_successes"] != sum(row["clean_success"] for row in result["results"]):
            raise RuntimeError(f"Clean success count disagrees with episode results for {task}")
    print("Both 30-epoch runs and official evaluations finished", flush=True)


if __name__ == "__main__":
    LOGS.mkdir(parents=True, exist_ok=True)
    (RUN / "tmp").mkdir(exist_ok=True)
    with (RUN / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"preflight": preflight, "full": full}[sys.argv[1]]()
