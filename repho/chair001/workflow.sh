#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  reference)
    test -d walkP_input/phone_001_chair_measured
    test -s walkP_input/layout.json
    test -s chair_f2000.ply
    python contacts.py lockF lockM
    for group in four step; do
        ref=lockF
        if [[ "$group" == step ]]; then ref=lockM; fi
        for suffix in "" ref new; do ln -s "${ref}_input" "${group}${suffix}_input"; done
    done
    ln -s walkP_input walkPnew_input
    ;;
  train)
    source ./runtime.sh
    for seed in 42 43 44; do
        test -s "walkP_${seed}.pth"
        mkdir -p "baseline_$seed/smplx/nn"
        ln -s "$PWD/walkP_${seed}.pth" "baseline_$seed/smplx/nn/mimic.pth"
        bash control.sh walkPnew "$seed" old
        for group in four step; do
            bash control.sh "${group}ref" "$seed" old
            bash train.sh "$group" "$seed" 32 > "train_${group}_$seed.log" 2>&1
        done
    done
    ;;
  audit)
    python audit_contact.py four lockF
    python audit_contact.py step lockM
    python events.py
    ;;
  render) python render.py stepnew && python triptych.py stepnew ;;
  usd) python export_isaac.py stepnew ;;
  *) echo "Usage: bash workflow.sh reference|train|audit|render|usd" >&2; exit 2 ;;
esac
