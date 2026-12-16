#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
source "$base/runtime.sh"
export FIT="${1:?reference}" ARM=guided RUN_SEED="${2:?seed}" UPDATES="${3:-32}"
export FROM_CKPT="$base/walkP_${RUN_SEED}.pth"
export INP="$base/${FIT}_input"
tag="train_${FIT}_${RUN_SEED}"
export TRIAL="$base/$tag/guided"
mkdir "$base/$tag" "$TRIAL"
cd "$REPHO_CODE"
sha256sum "$INP/states.npz" "$base/train.py" "$base/contact_reward.py" "$base/controller.py" "$FROM_CKPT" "$INP/hoi_data.pt" "$INP/ref_hoi.npz"
echo "TRAIN $tag $(date -Is)"
python "$base/train.py" > "$TRIAL/train.log" 2>&1
test -s "$TRIAL/smplx/nn/mimic.pth"
grep -q "CONTACT_STATS $UPDATES " "$TRIAL/train.log"
echo "TRAINED $tag $(date -Is)"
cd "$base"
export POLICY="../$tag/guided"
for n in 1 2 3;do
   bash launch_open.sh "${FIT}new" "$RUN_SEED" "$n" > "${FIT}new_${RUN_SEED}_r$n.log" 2>&1
done
echo COMPLETE "$tag"
