#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export FIT="$1"
s="$2"
n="$3"
tag="${FIT}_${s}_r$n"
mkdir "$tag"
ln -s "${POLICY:?missing policy}" "$tag/guided"
bash eval_open.sh "$tag" guided
echo "COMPLETE $tag"
