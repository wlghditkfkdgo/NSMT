#!/usr/bin/env bash
# run_fc_hrefit.sh (2026-12-02, exp/f-lif-pop-v3; pre-registration "remaining NSMT forecasting datasets"): one head refit (fc_hrefit.py,
# arms keep and 3) of one trained run, as a gpu_pool2.sh job (the pool appends the gpu).
# usage (from NSMT/): bash cinc_mixer_v1/results/check-fcrest-20261202/run_fc_hrefit.sh <suite> <tag> <DS> <PL> <seed> <gpu>
set -u
SU=${1:?}; TAG=${2:?}; DS=${3:?}; PL=${4:?}; S=${5:?}; GPU=${6:?}
C="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
O="$C/results/check-fcrest-20261202/refit"; mkdir -p "$O"
J="$O/${DS}_H${PL}_seed${S}.json"
[ -e "$J" ] && { echo "REFIT_SKIP(exists) $DS $PL $S" | tee -a "$O/refit_log.txt"; exit 1; }
(cd "$C" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $PY -B -W ignore -u results/check-fcrest-20261202/fc_hrefit.py --suite "$SU" --tag "$TAG" \
   --ds "$DS" --pl "$PL" --seed "$S" --out "$J" --save_dir "$C/log/fcrest-wd3-heads" > "$O/${DS}_H${PL}_seed${S}.txt" 2>&1)
RC=$?
if [ $RC -eq 0 ] && [ -s "$J" ]; then echo "REFIT_OK $DS $PL $S" | tee -a "$O/refit_log.txt"; else echo "REFIT_FAIL(rc=$RC) $DS $PL $S" | tee -a "$O/refit_log.txt"; exit 1; fi
