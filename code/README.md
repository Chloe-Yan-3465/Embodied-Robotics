# Xiamen University "Embodied Robotics" Experiment 2

# Before completing this experiment, please fill in the code for the two TODO sections at exp2\train.py. Additionally, please complete this experiment independently. We will verify your work by checking the hash of your model.

This project is a teaching experiment project built on the [OCBench](https://github.com/seohongpark/ocbench) CPU MuJoCo environment, and contains two complete robot manipulation tasks:

1. **Blue Block Relocation**: UR5e uses a Robotiq 2F-85 gripper to pick up a blue block and move it to a fixed green target region.
2. **Drawer Opening**: UR5e approaches the drawer handle, closes the gripper, and pulls the drawer open along the slide direction.

The policy is Visual Behavioral Cloning:

```text
three RGB images → shared lightweight CNN → feature concatenation → MLP → 7-dim robot action
```

---

## 1. Project Structure

```text
.
├─ exp2/                         Teaching experiment code
│  ├─ envs.py                    Two mildly jittered MuJoCo environments
│  ├─ experts.py                 Canonical scripted experts
│  ├─ tasks.py                   Tasks, cameras, and the fixed evaluation protocol
│  ├─ storage.py                 Episode compression storage and dynamic frame stacking
│  ├─ model.py                   Lightweight Visual BC model
│  ├─ rollout.py                 Closed-loop expert/policy execution and video output
│  ├─ collect.py                 Data collection entry point
│  ├─ train.py                   PyTorch training entry point
│  ├─ evaluate.py                Fixed-protocol evaluation entry point
│  ├─ demo.py                    Single expert demonstration
│  ├─ audit_expert.py            Expert success-rate and trajectory-quality audit
│  └─ smoke_test.py              Fast environment, data, and model checks
├─ ocbench/                      OCBench materials required by the experiment
│  ├─ envs/                      Base Block/Manipulation environments
│  ├─ controllers/               Differential IK
│  ├─ oracles/                   Block, Cube, and Drawer expert components
│  ├─ descriptions/              UR5e, Robotiq, block, and drawer models
│  └─ lie/                       SE(3)/SO(3) utilities
├─ requirements-exp2-windows.txt
├─ pyproject.toml
└─ LICENSE
```

---

## 2. Task Configuration

### 2.1 Blue Block Relocation

- Block center position: `[0.30, -0.19, 0.03]`
- Fixed target center: `[0.425, 0.0, 0.03]`
- Nominal planar transport distance: about `22.7 cm`
- Block x/y jitter: `±8 mm`
- Block yaw jitter: `±5°`
- Arm x/y jitter: `±3 mm`
- Arm z jitter: `±2 mm`
- Arm yaw jitter: `±1°`
- Success condition: the distance between the block center and the target center does not exceed the original environment's `4 cm` threshold

The expert follows a canonical vertical-grasp, lift, transport, and vertical-place trajectory, with mistake injection, tilt randomization, and grasp retries disabled. Data accepts only clean trajectories that truly lift, succeed, and do not drop prematurely.

### 2.2 Drawer Opening

- Drawer center position: `[0.33, -0.42, 0.084]`
- Drawer base x/y jitter: `±5 mm`
- Drawer height and yaw: fixed
- Initial slide position: fixed at `0.0`
- Arm jitter: same as the blue block task
- Success condition: true `drawer_slide <= -0.12 m`

The drawer has no locking constraints and contains no window, button, or other composite subtasks. The expert only performs handle approach, grasp, and a straight pull along the slide rail. A clean trajectory requires the drawer to keep moving in the opening direction without noticeable reverse rebound.

### 2.3 Vision and Control

- Cameras: `front_pixels`, `side`, `ur5e/wrist`
- Each image: `128 × 128` RGB
- Policy input: the two most recent RGB frames, built dynamically in the Dataset
- Single model input shape: `[3, 6, 128, 128]`
- Action: 7 dims, 6 arm joint deltas + 1 gripper action
- Control period: keeps OCBench's original stable setting of `0.02 s`, i.e. `50 Hz`
- Loss: plain MSE
- Inference: single-step deterministic action prediction, closed-loop execution

---

## 3. Windows Environment Setup

Windows 10/11 and Python 3.10 or 3.11 are recommended. The verified development environment is Python 3.10, CPU MuJoCo, and NVIDIA CUDA PyTorch.

### 3.1 Create a Conda Environment

```powershell
conda create -n ocbench-exp2 python=3.10 -y
conda activate ocbench-exp2
python -m pip install --upgrade pip
```

### 3.2 Install PyTorch

If using an NVIDIA GPU, first install a PyTorch CUDA build matching your local driver. After installation, check:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

CPU training also works without CUDA, but it will be noticeably slower.

### 3.3 Install Project Dependencies

```powershell
python -m pip install -r requirements-exp2-windows.txt
python -m pip install -e .
```

The project does not depend on WSL, Docker, Bash, MJWarp, or JAX CUDA.

### 3.4 Quick Test

```powershell
python -m exp2.smoke_test --task all
```

Expected output should include:

```text
environment_ok task=blue_block observation=(3, 128, 128, 3)
environment_ok task=drawer_open observation=(3, 128, 128, 3)
data_model_ok input=(3, 6, 128, 128) ...
```

This test verifies Reset/Step for both environments, the three RGB views, two-frame dynamic stacking, and the model's forward and backward passes.

---

## 4. Viewing Expert Demonstrations

Run a single expert trajectory and save a three-camera concatenated video:

```powershell
python -u -m exp2.demo --task blue_block --seed 1 `
  --video outputs\demo\blue_block_seed1.mp4

python -u -m exp2.demo --task drawer_open --seed 1 `
  --video outputs\demo\drawer_open_seed1.mp4
```

The video is three `128 × 128` images concatenated horizontally, producing a `384 × 128` output at `50 FPS`.

---

## 5. Expert Reliability Audit

Before collecting training data, first verify that the expert is stable across multiple jitter seeds:

```powershell
python -u -m exp2.audit_expert --task blue_block --episodes 20 --seed 60000 `
  --output outputs\expert_audit\blue_block.json

python -u -m exp2.audit_expert --task drawer_open --episodes 20 --seed 62000 `
  --output outputs\expert_audit\drawer_open.json
```

Focus on checking:

- `success_rate`
- `clean_rate`
- Whether the blue block truly lifts, drops prematurely, or triggers grasp retries
- Whether the drawer truly advances or rebounds in reverse

It is recommended to start collecting BC data only after expert success and clean rates are stable.

---

## 6. Generating 100+20 Expert Data

### 6.1 Blue Block

```powershell
python -u -m exp2.collect --task blue_block `
  --train-episodes 100 --val-episodes 20
```

### 6.2 Drawer

```powershell
python -u -m exp2.collect --task drawer_open `
  --train-episodes 100 --val-episodes 20
```

Default data directory:

```text
data/exp2_mild_jitter_3cam/
├─ blue_block/
│  ├─ train/
│  └─ val/
└─ drawer_open/
   ├─ train/
   └─ val/
```

Each episode is saved independently as a compressed `.npz`:

```text
images   uint8    [T, 3, 128, 128, 3]
actions  float32  [T, 7]
seed     int64
task     string
```

Image `t` is captured before action `t` is executed, so observations and actions are strictly aligned. The two most recent frames are built dynamically at training read time and are not duplicated on disk.

Reference data scale:

| Task       | Train Episodes | Val Episodes | Train Transitions | Val Transitions | Approx. size |
| ---------- | -------------: | -----------: | ----------------: | --------------: | -----------: |
| Blue block |            100 |           20 |            41,078 |           8,230 |      1.23 GB |
| Drawer     |            100 |           20 |            20,394 |           4,077 |      0.64 GB |

The collector saves only trajectories with `success=True` and `clean=True`, and ensures training and validation use different episode seeds.

> Note: If the target directory already exists, `collect` appends after the existing episodes. For an independent reproduction run, use a new directory, e.g. `--data-root data\reproduction_v1`, and do not mix data from different scenarios.

---

## 7. Training Visual BC

Training uses PyTorch. On Windows, `DataLoader num_workers` defaults to `0`; MuJoCo is not involved in the training stage, and the GPU only trains the policy network.

### 7.1 Blue Block: 30 Epochs

```powershell
python -u -m exp2.train --task blue_block `
  --data-root data\exp2_mild_jitter_3cam `
  --epochs 30 --batch-size 64 --learning-rate 3e-4 `
  --frame-stack 2 --num-workers 0 --device cuda `
  --save-every-epoch `
  --output checkpoints\blue_block_reproduction_e30.pt
```

### 7.2 Drawer: 30 Epochs

```powershell
python -u -m exp2.train --task drawer_open `
  --data-root data\exp2_mild_jitter_3cam `
  --epochs 30 --batch-size 64 --learning-rate 3e-4 `
  --frame-stack 2 --num-workers 0 --device cuda `
  --save-every-epoch `
  --output checkpoints\drawer_open_reproduction_e30.pt
```

`-u` disables Python stdout buffering so that each epoch's log is displayed immediately.

Output:

```text
checkpoints/<name>.pt                 Checkpoint with the lowest validation MSE
checkpoints/<name>.history.json       30-epoch training/validation curves
checkpoints/<name>_epoch001.pt        Epoch 1 weights
...
checkpoints/<name>_epoch030.pt        Epoch 30 weights
```

---

## 8. Fixed-Protocol Closed-Loop Evaluation

The evaluation protocol is fixed in `exp2/tasks.py`:

- Each task runs exactly **10 episodes**
- Fixed seeds **1, 2, 3, 4, 5, 6, 7, 8, 9, 10**
- The CLI provides no `--episodes` or `--seed` overrides
- Two checkpoints can be compared directly only when evaluated under the same fixed initial conditions

### 8.1 Blue Block Evaluation

Replace the checkpoint path with an actual training output or a specific per-epoch checkpoint:

```powershell
python -u -m exp2.evaluate --task blue_block `
  --checkpoint checkpoints\blue_block_reproduction_e30.pt `
  --device cuda `
  --video-dir outputs\standard_evaluation
```

###  8.2 Drawer Evaluation

For example, testing epoch 23:

```powershell
python -u -m exp2.evaluate --task drawer_open `
  --checkpoint checkpoints\drawer_open_reproduction_e30_epoch023.pt `
  --device cuda `
  --video-dir outputs\standard_evaluation
```

Output structure:

```text
outputs/standard_evaluation/
├─ blue_block_results.json
├─ drawer_open_results.json
├─ blue_block/
│  ├─ episode_000_seed1.mp4
│  ├─ ...
│  └─ episode_009_seed10.mp4
└─ drawer_open/
   ├─ episode_000_seed1.mp4
   ├─ ...
   └─ episode_009_seed10.mp4
```

10 MP4 files are generated by default. If only JSON metrics are needed, add:

```text
--no-video
```

## 9. Video Notes

Evaluation videos are written to MP4 by OpenCV:

- Codec: `mp4v`
- Frame rate: `50 FPS`
- Single camera: `128 × 128`
- Three-camera horizontal concatenation: `384 × 128`
- The video frame count is typically the number of execution steps plus a final state frame

If an MP4 cannot be opened in a system player, use VLC, or verify it with OpenCV:

```powershell
python -c "import cv2; p=r'outputs\standard_evaluation\blue_block\episode_000_seed1.mp4'; c=cv2.VideoCapture(p); print(c.isOpened(), int(c.get(cv2.CAP_PROP_FRAME_COUNT))); c.release()"
```
