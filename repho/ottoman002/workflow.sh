#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
trial() {
    local tag=$1
    export MODE=$2 INP="$base/input$3" FROM_CKPT="$4" LR=$5 POP=$6 SEARCH=$7
    export TRIAL="$base/$tag" ARM=guided RUN_SEED=42 UPDATES=24
    test -s "$FROM_CKPT" && test -d "$INP/phone_002_ottoman" || {
        echo "Missing $FROM_CKPT or motion in $INP" >&2; exit 1
    }
    mkdir "$TRIAL"
    echo "$MODE -> $TRIAL/log"
    (cd "$REPHO_CODE" && python "$base/train.py") >"$TRIAL/log" 2>&1
}
case "${1:-}" in
  video)
    : "${GVHMR_CODE:?Set GVHMR_CODE to the RePHO GVHMR checkout}"
    (cd "$GVHMR_CODE" && PYTHONPATH="$PWD:${PYTHONPATH:-}" PYOPENGL_PLATFORM=egl \
      python tools/demo/demo_custom.py --video "$base/002.mp4" \
      --intrinsics_json "$base/K.json" --output_dir "$base/body")
    python extract_pose.py
    ;;
  reference)
    python human.py
    python room.py
    python build.py
    ;;
  prepare) python prepare.py ;;
  train)
    source ./runtime.sh
    teacher="${TEACHER:-$REPHO_CODE/checkpoints/smplx_teachers_new/student_new.pth}"
    trial retrainA trainA "" "$teacher" 1e-5 512 0
    trial retrainB trainB B "$base/retrainA/smplx/nn/mimic_00053024.pth" 2e-6 512 0
    test -s retrainB/smplx/nn/mimic_00053048.pth
    ;;
  search)
    source ./runtime.sh
    ckpt="${POLICY_002:-$base/retrainB/smplx/nn/mimic_00053048.pth}"
    trial finalC final002 C "$ckpt" 4e-6 1280 558
    python collect.py finalC
    trial refineC refine C "$ckpt" 4e-6 1152 340
    python collect.py refineC
    trial releaseD releaseD D "$ckpt" 4e-6 1280 773
    python collect.py releaseD
    ;;
  audit)
    python audit.py simulation
    if [[ -f masks_small.npz ]]; then python observe.py; fi
    ;;
  render) python render.py body simulation && python triptych.py ;;
  usd) python export_isaac.py ;;
  *) echo "Usage: bash workflow.sh video|reference|prepare|train|search|audit|render|usd" >&2; exit 2 ;;
esac
