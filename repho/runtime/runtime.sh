#!/usr/bin/env bash
# Source from a staged experiment with the Isaac Gym environment active.
: "${REPHO_CODE:?Set REPHO_CODE to the patched upstream RePHO checkout}"
export REPHO_CODE="$(cd "$REPHO_CODE" && pwd)"
test -f "$REPHO_CODE/intermimic/run.py"
test -f "$REPHO_CODE/intermimic/env/tasks/phone_gym_camera.py"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1 MAX_JOBS=2
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi
