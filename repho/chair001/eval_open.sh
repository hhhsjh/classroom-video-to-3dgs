#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
source "$base/runtime.sh"
tag=${1:?run}; shift
[[ "$tag" =~ ^[a-zA-Z0-9_]+$ ]]
cd "$REPHO_CODE"
seq=phone_001_chair_measured
for label in "$@"; do
    [[ "$label" == guided ]]
    out="$base/$tag/eval/$label/forward"
    mkdir -p "$base/$tag/eval/$label"
    mkdir "$out"
    export ALIGN_OUTPUT="$out" ALIGN_RENDER="${RENDER:-0}"
    export INP="$base/${FIT}_input"
    ln -s "$INP" "$out/input"
    ckpt="$base/$tag/guided/smplx/nn/mimic.pth"
    echo "$label start $(date -Is)"
    sha256sum "$ckpt" | tee "$out/checkpoint.sha256"
    python "$base/launch_pd.py" --task InterMimic --cfg_env "$base/phone_001_physx.yaml" \
       --cfg_train intermimic/data/cfg/train/rlg/omomo.yaml --headless --output_path "$out" \
       --stateInit Start --init_range_left 0 --no_reverse_time --device_id 0 --rl_device cuda:0 \
       --motion_file "$out/input/$seq" --sub_file_name intermimic_vistracker --checkpoint "$ckpt" \
       --hoi_refs_path "$out/input/ref_hoi.npz" --hoi_data_path "$out/input/hoi_data.pt" \
       --test --num_envs 1 --enable_camera_sensors --save_images > "$out/infer.log" 2>&1
    test -s "$out/trajectory.npz"
    python "$base/assess.py" "$out" > "$out/assess.log"
    echo "$label done $(date -Is)"
done
