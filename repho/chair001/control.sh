#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
tag="$1";s="$2";policy="$3"
if [[ "$policy" == "old" ]];then
    export POLICY="../baseline_$s"
else
    export POLICY="../train_${policy}_$s/guided"
fi
for n in 1 2 3;do bash launch_open.sh "$tag" "$s" "$n" > "${tag}_${s}_r$n.log" 2>&1;done
echo COMPLETE "$tag" "$s"
