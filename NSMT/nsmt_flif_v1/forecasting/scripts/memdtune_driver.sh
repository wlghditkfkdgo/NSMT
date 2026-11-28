#!/usr/bin/env bash
# MODI 2026-11-29 (ETT tuning of pop LIF (나) = rd_pop_lif_memd; user decisions 11-29; approved plan 1-snuggly-galaxy.md): validation-only
# selection in stages (select_memdtune.py), then the pre-registered test reading (summarize_memdtune.py):
#   stage 1   96 runs: per dataset lr {0.00025, 0.001}, emb {32, 128}, patch {4, 16}, Neocortex layers (ETTh2 {2, 3}, ETTm2 {1, 3}),
#             one axis at a time, x H96 / H720 x seeds 42 / 7 / 2026 (ETTm2 first)
#   stage 2a  one more step on an axis whose winner is an end value (0-48 runs)
#   stage 2b  the combination when >= 2 axes changed (0-12 runs)
# Slots: GPUS as given (default two runs per GPU); a stage-2a / 2b queue with EMB=256 or PATCH=2 runs one per GPU (smoke 11-29: emb 256
# + patch 2 + 4 layers peaked at 19.2 GB on ETTm2 H720; patch 2 alone 4.6 GB, emb 256 alone 2.3 GB, every stage-1 setting <= 1.2 GB).
# The current setting = the rd_pop_lif_memd rows of flif-v1-ett-rd (not rerun). A stage that ends with a RESULT count other than
# expected, or with a SKIP line, stops the driver (later stages do not run).
# Run from NSMT/ in tmux:
#   tmux new-session -d -s flif_tune "bash nsmt_flif_v1/forecasting/scripts/memdtune_driver.sh 0,1,2,3,0,1,2,3"
# Every line goes to forecasting/results/flif-v1-ett-memdtune-pool.log (local). No commits and no code edits while it runs.
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; SU=flif-v1-ett-memdtune; RS=$F/results/$SU; PL=$F/results/$SU-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d)
say() { echo "[memdtune $(date '+%F %T')] $*" | tee -a "$PL"; }
mkdir -p "$QD"
[ -e "$RS/raw.txt" ] && { say "STOP: $RS/raw.txt exists"; exit 1; }

sel() {
  (cd "$F" && "$PY" select_memdtune.py "$@") 2>&1 | tee -a "$PL"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: select_memdtune.py $* failed"; exit 1; }
}
G1=$(tr ',' '\n' <<<"$GPUS" | awk '!s[$0]++' | paste -sd,)   # each GPU once
pool() {   # pool <stage> <queue> <expected RESULT total in raw.txt>
  local N r k G; N=$(grep -c . "$2")
  if [ "$N" -eq 0 ]; then say "stage $1: no jobs"; return; fi
  G=$GPUS; grep -qE 'EMB=256|PATCH=2 ' "$2" && G=$G1
  say "stage $1 start: $N jobs, gpus $G, sha $(git rev-parse --short HEAD)"
  bash scripts/gpu_pool2.sh "$2" "$G" 2>&1 | tee -a "$PL"
  r=$(grep -c '^RESULT' "$RS/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$RS/raw.txt" 2>/dev/null)
  say "stage $1: RESULT ${r:-0} / $3, SKIP ${k:-0}"
  if [ "${r:-0}" -ne "$3" ] || [ "${k:-0}" -ne 0 ]; then say "STOP: stage $1 incomplete, later stages not run"; exit 1; fi
}

Q1=$QD/memdtune-1-$TS.txt; Q2=$QD/memdtune-2a-$TS.txt; Q3=$QD/memdtune-2b-$TS.txt
sel --stage plan --queue "$Q1"
pool 1 "$Q1" 96
sel --stage 1 --queue "$Q2"; N2=$(grep -c . "$Q2")
pool 2a "$Q2" $((96 + N2))
sel --stage 2a --queue "$Q3"; N3=$(grep -c . "$Q3")
pool 2b "$Q3" $((96 + N2 + N3))
sel --stage final
(cd "$F" && "$PY" summarize_memdtune.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_memdtune.py failed"; exit 1; }
say "ALL DONE"
