#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")/code"
export MUJOCO_GL=egl CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p ../evaluation_output
OUT=$(mktemp -d ../evaluation_output/selected-XXXXXXXX)
python -B evaluation/evaluate_multitask.py --device cuda --checkpoint ../models/minivla_final.pt --concurrency 4 --no-video --guidance-scale 1 --execute-k 12 --action-samples 2 --output-dir "$OUT"
echo "$OUT/multitask_results.json"
