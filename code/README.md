# Embodied Robotics Experiment 3 — Mini-VLA on a Franka manipulation benchmark

## **You will need to configure the parameters related to dataset generation (such as the number of entries) and model training; these are currently all set to initial default values, so you will need to adjust them yourself.**

# Your requirement is to train a single, unified model, with the ultimate goal of achieving a mean task success rate of 90%.

A self-contained study of a small vision-language-action (VLA) policy: one model
is fine-tuned on demonstrations from four manipulation suites in a MuJoCo
Franka Panda scene and then evaluated in closed loop.

The repository contains everything needed to reproduce the pipeline end to end:
the MuJoCo environment and task definitions, a scripted expert that records
demonstrations, the Mini-VLA model, the fine-tuning script, and the closed-loop
evaluation harness.

**Quick start.** The repository ships the pretrained base checkpoint and the
fine-tuning code, but no demonstrations and no fine-tuned policy, so the full
sequence is:

```bash
python -m pip install -r requirements.txt
python benchmark/generate_suite_demonstrations.py --workers 4
python training/compute_downstream_stats.py \
  --data data/multitask_demonstrations.hdf5 \
  --split data/multitask_split.json \
  --output data/multitask_stats.json
python training/finetune_multitask.py
python evaluation/evaluate_multitask.py --concurrency 4
```

Sections 5–8 explain each stage in detail.

---

## 1. What is in here

One policy is trained on four task families at once, so the model has to use the
instruction to decide *what* to do while using the cameras and proprioception to
decide *how*.

| Suite               | Instruction (example)                            | Variants                            | Success condition                                                                                       |
| ------------------- | ------------------------------------------------ | ----------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `selected_object` | *place the tomato soup can on the target*      | 2 (tomato soup can, mustard bottle) | requested object is released and stable inside the 14 × 14 cm target, and the distractor object is not |
| `push_can`        | *push the tomato soup can to the target*       | 1                                   | can ends up inside the 12 × 12 cm target, still upright (≤ 15° tilt), gripper open                   |
| `left_right`      | *place the tomato soup can on the left target* | 2 (left, right)                     | object released and stable on the instructed 12 × 12 cm target                                         |
| `button_sequence` | *press the red button then the yellow button*  | 12 (all ordered colour pairs)       | both buttons pressed in the instructed order                                                            |

Details that are easy to get wrong:

- The **button panel is fixed** and never perturbed, so those variants differ
  only in the instruction. The three object suites use XY ±8 mm and yaw ±5°
  object-pose perturbation, so every rollout sees a slightly different layout.
- "Stable" means 5 consecutive steps of the success predicate. A final retreat
  of the arm is *not* required; the gripper must be released.
- Every episode is capped at **600 environment steps** at 20 Hz.
- Actions are 7-D end-effector deltas — `Δx, Δy, Δz, Δrx, Δry, Δrz, gripper` —
  with `POSITION_SCALE = 0.05 m` and `ROTATION_SCALE = 0.5 rad`, clipped to
  `[-1, 1]`. The proprioceptive state is 9-D (7 arm joints + 2 finger joints).

## 2. How Mini-VLA works

Mini-VLA is a ~47 M parameter model with three parts.

**Observation encoder** (`minivla/observation_encoder.py`). Each timestep
produces four token groups:

- base camera RGB (128 × 128) → ResNet-18, stage-3 feature map → **64 spatial tokens**
- 
- wrist camera RGB (128 × 128) → a *separate* ResNet-18 copy → 64 spatial tokens
- instruction → BERT-mini → up to 32 token embeddings
- 9-D state → a small MLP → 1 token

All groups get a modality embedding and go through a 4-layer pre-LN Transformer
encoder. Its output is the **observation memory** that conditions everything
downstream.

**Action head** (`minivla/flow_action_transformer.py`). Actions are not
regressed directly. A 6-layer AdaLN-Zero Transformer takes a noisy action chunk
plus a flow time and predicts a velocity field, cross-attending to the
observation memory. Sampling integrates that field from `t = 0` (pure Gaussian
noise) to `t = 1` (a clean chunk) with a few Euler steps — 5 at inference.

**Training objective** (`minivla/flow_matching.py`). Conditional flow matching on
a straight path: draw source noise `ε` and a flow time `t`, form
`x_t = (1 - t)·ε + t·A` for the demonstrated chunk `A`, and fit the network to
the constant target velocity `A - ε`. The loss is a masked MSE over valid action
steps. Because the target does not depend on `t`, the network is really learning
"what action belongs here" at every noise level. `FLOW_TIME_SAMPLING` in the
training script selects how `t` is drawn; supported modes are `uniform`,
`noisy_beta`, `noisy_beta_flat` and `low_t_focus` (see `sample_flow_time`).

The action chunk covers `ACTION_HORIZON` steps, which the fine-tuning script
currently sets to 1, i.e. the policy is trained and replanned one action at a
time.

**Closed-loop control.** At every replanning step the policy encodes the current
observation once and integrates the flow field to produce a chunk of
`ACTION_HORIZON` actions. The first `execute_k` actions of the chunk are sent to
the controller, then the policy observes again and replans. With both values at
1, the policy re-plans after every single action.

## 3. Repository layout

```
assets/pretrained/        local ResNet-18 and BERT-mini weights (no download needed)
checkpoints/minivla_base.pt   frozen LIBERO-pretrained base export (read-only input)
data/                     generated demonstrations, split, normalization statistics
benchmark/
  core/                   MuJoCo scene, controller, object registry, reset logic
  tasks/                  the four task definitions and their success predicates
  fixtures/               button panel and bowl fixtures
  experts/scripted.py     scripted expert used to record demonstrations
  generate_suite_demonstrations.py   demonstration recorder (main data entry point)
  demonstration_recorder.py          HDF5 schema and per-episode audit
  rollout_recorder.py     mp4 writer used by the evaluation harness
minivla/                  model, flow matching, normalization, config
training/
  compute_downstream_stats.py   action/state normalization statistics
  downstream_dataset.py         HDF5 → (images, state, tokens, action chunk)
  model_setup.py                loads the base checkpoint with local assets
  finetune_multitask.py         single-model multi-task fine-tuning
evaluation/evaluate_multitask.py   closed-loop rollout harness
tests/                    dataset-windowing unit tests
```

## 4. Setup

```bash
python -m pip install -r requirements.txt
```

Python 3.13 was used for development. `requirements.txt` pins the CUDA 12.8
PyTorch build; the file explains the CPU-only alternative.

**MuJoCo must render on the NVIDIA GPU.** If the offscreen renderer silently
falls back to an integrated GPU, every camera frame changes and rendering is slower, which makes training and evaluation useless.

`benchmark/benchmark_core_preview.py` is a quick way to confirm that the scene
builds and both cameras render. `benchmark/task_suite_smoke_test.py` additionally
replays the scripted expert through every suite, but it enforces a stricter
trajectory-quality contract than the task success criteria — it also requires the
gripper to be nearly stationary before release — so it can report `FAIL` on runs
that the tasks themselves score as successful.

The pretrained vision and language weights live under `assets/pretrained/`, and
`training/model_setup.py` always resolves them from there, so no Hugging Face or
torchvision download is involved. `checkpoints/minivla_base.pt` is the frozen
starting point for fine-tuning and is never written to.

## 5. Step 1 — record demonstrations

```bash
python benchmark/generate_suite_demonstrations.py --workers 4
```

This runs the scripted expert through every variant defined by
`benchmark/generate_pilot_demonstrations.py:pilot_plans()` and writes:

| Output                                 | Content                                                 |
| -------------------------------------- | ------------------------------------------------------- |
| `data/multitask_demonstrations.hdf5` | accepted episodes, both cameras, 9-D state, 7-D actions |
| `data/multitask_manifest.json`       | per-episode metadata and audit results                  |
| `data/multitask_split.json`          | train/validation episode ids, per-suite seeds           |

Episode counts and perturbation per suite come from `SUITE_SCHEDULE` in the same
file; with the values as shipped (50/10 per object variant, 5/2 per button
variant) a full run produces 384 episodes. Recording is CPU/GPU heavy: two
128x128 cameras at 20 Hz mean roughly 48 KB per frame, so expect several
gigabytes of HDF5 and a run measured in tens of minutes. Each episode is replayed
and compared against the recorded frames and states before it is accepted;
NVIDIA's offscreen backend can differ by one code value between two renders of an
unchanged state, so the render check uses a 1-LSB tolerance.

The script **refuses to overwrite an existing HDF5 file**. Move the current
`data/multitask_*` files aside if you want to regenerate them.

Each episode is audited while it is recorded (replay, render comparison, frozen
task-hash check) and the verdicts are stored in `data/multitask_manifest.json`
under `alignment_audits` and `frozen_hash_audit_before`.

## 6. Step 2 — compute normalization statistics

```bash
python training/compute_downstream_stats.py \
  --data data/multitask_demonstrations.hdf5 \
  --split data/multitask_split.json \
  --output data/multitask_stats.json
```

Writes `data/multitask_stats.json`. Action and state mean/std are computed from
the **training split only**; the evaluation harness loads these exact statistics
from the checkpoint, so a mismatch here changes the meaning of every action
value. The default paths in this script still point at the older single-suite
`left_right` dataset, so pass the arguments explicitly.

## 7. Step 3 — fine-tune

```bash
python training/finetune_multitask.py
```

This script has no command-line arguments — all settings are module-level
constants at the top of the file (chunk horizon, optimizer groups and learning
rates, schedule, batch size, step budget, sampling policy, checkpoint interval).
Change them there.

It fine-tunes every parameter of the base model and writes to
`training_output/multitask_finetune/`:

| File                      | Content                                                    |
| ------------------------- | ---------------------------------------------------------- |
| `training_config.json`  | full resolved configuration plus data/checkpoint hashes    |
| `training_metrics.json` | per-step training loss, periodic validation loss per suite |
| `best_checkpoint.pt`    | lowest held-out flow-matching loss                         |
| `final_checkpoint.pt`   | last step                                                  |

`best_checkpoint.pt` carries the model config, the real normalization statistics,
and `action_horizon`, so evaluation can rebuild the model from the file alone.
Checkpoints are ~181 MB each.

Like the generator, the trainer **refuses to run if the output directory already
exists** — move `training_output/multitask_finetune/` aside for a fresh run.

## 8. Step 4 — evaluate in closed loop

```bash
python evaluation/evaluate_multitask.py --concurrency 4
```

This rolls out all 17 variants: 5 rollouts each, 10 for `push_can` (90 rollouts).
Seeds are deterministic and numbered from 1 inside every variant, and they never
overlap the demonstration seeds. Each rollout is a separate process so MuJoCo
renders before Torch is imported.

Useful flags:

| Flag                                    | Meaning                                                                                      |
| --------------------------------------- | -------------------------------------------------------------------------------------------- |
| `--concurrency N`                     | parallel rollout processes (default 4)                                                       |
| `--variant-index I --rollout-index R` | run a single rollout                                                                         |
| `--execute-k K`                       | actions executed per replanned chunk (default 1; clamped to the checkpoint's action horizon) |
| `--action-samples S`                  | flow draws averaged per chunk (default 8)                                                    |
| `--guidance-scale G`                  | classifier-free guidance on the instruction; `1.0` disables it                             |

Outputs under `evaluation_output/multitask/`:

- `<suite>/<episode>_<seed>_{success,failure}.json` — full task state, failure
  reason, commanded action count, gripper transitions
- the matching `.mp4` — base-camera video of the rollout
- `multitask_results.json` — aggregate report

Two aggregates are reported:

- **`mean_task_success_rate`** — the mean of the four per-suite success rates.
  Small suites count as much as large ones.
- **`overall_success_rate`** — successes divided by all 90 rollouts.

Finished rollouts are cached, so an interrupted run resumes where it stopped.
Delete `evaluation_output/multitask/` (or run a single rollout) to force a
re-computation — the cache key does not include the inference flags, so a cached
result is reused even if you change `--execute-k` or `--action-samples`.

## 9. Tests

```bash
python -m pytest tests
```

Seven tests over two `left_right` episodes of the recorded dataset. They pin the
action-chunk windowing contract: raw image preprocessing matches
`IMAGE_MEAN`/`IMAGE_STD`, a full chunk is emitted when at least `ACTION_HORIZON`
steps remain, a short tail repeats the last real action instead of crossing into
the next episode, the terminal observation is not an action anchor, and batch
collation works.

The tests need `data/multitask_demonstrations.hdf5`; they are skipped with an
explanatory message if it has not been generated yet.

The tests use the dataset default `ACTION_HORIZON = 16`, which is independent of
the horizon the fine-tuning script trains with (currently 1). Both are legal —
the model resamples its horizon embedding when they differ.
