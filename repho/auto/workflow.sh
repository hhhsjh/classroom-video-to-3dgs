#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
trial() {
    export MODE=$1 FROM_CKPT=$2 LR=$3 TRIAL="$base/$1"
    test -s "$FROM_CKPT" && test -s "$base/input/phone_auto_object/intermimic_vistracker/intermimic.pt" || {
        echo "Missing checkpoint or prepared motion" >&2
        exit 1
    }
    mkdir "$TRIAL"
    echo "Running $MODE. Log in $TRIAL/log"
    (cd "$REPHO_CODE" && python "$base/train.py") >"$TRIAL/log" 2>&1
}
case "${1:-}" in
  prepare) python pack.py ;;
  train|search|run)
    source ./runtime.sh
    if [[ "$1" == run ]]; then python pack.py; fi
    if [[ "$1" != search ]]; then
        trial trainA "${TEACHER:-$REPHO_CODE/checkpoints/smplx_teachers_new/student_new.pth}" 1e-5
        trial trainB "$base/trainA/smplx/nn/mimic_00053024.pth" 2e-6
        test -s trainB/smplx/nn/mimic_00053048.pth
    fi
    if [[ "$1" != train ]]; then
        export FROM_CKPT="${POLICY:-$base/trainB/smplx/nn/mimic_00053048.pth}" LR=4e-6
        test -s "$FROM_CKPT"
        python recover.py
        cat search/result.json
    fi
    ;;
  reference-usd) python export_usd.py --reference ;;
  usd) python export_usd.py ;;
  *) echo "Usage: bash workflow.sh prepare|train|search|run|reference-usd|usd" >&2; exit 2 ;;
esac
