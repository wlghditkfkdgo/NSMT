#!/usr/bin/env bash
# MODI 2026-12-11 (user request 12-11 item 5, past content vs position signal; pre-registered in docs/MODI_PROJECT_LOG.md):
# one shard of cvp_eval.py (test time only, no training) on one GPU, for scripts/gpu_pool2.sh (the pool appends the GPU id).
# usage (from NSMT/): bash nsmt_flif_v1/classification/scripts/run_cvp.sh <mb|ett> <base|fill> <shard> <nshard> <gpu>
# stdout: nsmt_flif_v1/classification/log/flif-v1-cvp/cvp_<task>_<model>_<shard>of<nshard>.stdout (local); rows: cvp_eval.py OUTD.
set -u
T=${1:?task}; M=${2:?model}; S=${3:?shard}; N=${4:?nshard}; G=${5:?gpu}
[[ $T == mb || $T == ett ]] && [[ $M == base || $M == fill ]] && [[ $S =~ ^[0-9]+$ && $N =~ ^[1-9][0-9]*$ ]] && [ "$S" -lt "$N" ] \
  || { echo "SKIP(bad args) cvp $*"; exit 1; }
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
C="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
L=${LOG:-$C/log/flif-v1-cvp}; mkdir -p "$L"                     # LOG: the command check only
OUT=$L/cvp_${T}_${M}_${S}of${N}.stdout
ulimit -c 0
(cd "$C" && CUDA_VISIBLE_DEVICES=$G "$PY" -B cvp_eval.py --task "$T" --model "$M" --shard "$S" --nshard "$N") > "$OUT" 2>&1
rc=$?
echo "CVP task=$T model=$M shard=$S/$N rc=$rc out=$OUT"
exit $rc
