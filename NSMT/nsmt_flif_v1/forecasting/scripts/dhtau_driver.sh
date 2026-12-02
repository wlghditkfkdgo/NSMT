#!/usr/bin/env bash
# MODI 2026-12-02 (dhtau; user decision 12-02 "2. (나)": ETT DH with time constants matched to the token count; pre-registered in
# docs/MODI_PROJECT_LOG.md).
#   1. pool, 13 jobs: the reproduction run rd_dh_memd official init ETTh1 H96 seed 42 PATCH=32 (suite flif-v1-ett-dhtau-repro; stored:
#      flif-v1-ett-nswap) + 12 runs rd_dh_memd PATCH=32 DHTAU=taum, ETTm1 / ETTh1 x H96 / H720 x seeds 42 / 7 / 2026 (flif-v1-ett-dhtau).
#      Stops unless RESULT 1 + 12 and SKIP 0.
#   2. summarize_dhtau.py --repro-only (reproduction gate; on failure nothing is summarized), then summarize_dhtau.py
#      (results/flif-v1-dhtau-summary.md / -decision.json).
#   3. check_dhtau_silent.py (report: readout input dependence, spikes per DH layer; results/flif-v1-dhtau-dhsilent.{md,json}).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_dhtau "bash nsmt_flif_v1/forecasting/scripts/dhtau_driver.sh <gpu slots>"
# Every line goes to forecasting/results/flif-v1-dhtau-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write the queue to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification
SE=flif-v1-ett-dhtau; SER=flif-v1-ett-dhtau-repro; PL=$F/results/flif-v1-dhtau-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q=$QD/dhtau-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[dhtau $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
if [ -z "${QONLY:-}" ]; then
  for s in $SE $SER; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
fi
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
SF=nsmt_flif_v1/forecasting/scripts
: > "$Q"
for ds in ETTm1 ETTh1; do for pl in 720 96; do for s in 42 7 2026; do
  echo "COND=rd_dh_memd SUITE=$SE PATCH=32 DHTAU=taum bash $SF/run_ett_dual.sh $ds $pl $s" >> "$Q"; done; done; done
echo "COND=rd_dh_memd SUITE=$SER PATCH=32 bash $SF/run_ett_dual.sh ETTh1 96 42" >> "$Q"
N=$(grep -c . "$Q"); [ "$N" -eq 13 ] || { say "STOP: queue has $N lines"; exit 1; }
if [ -n "${QONLY:-}" ]; then cp "$Q" "$QONLY"; rm -f "$Q"; echo "queue written to $QONLY (nothing run)"; exit 0; fi
say "pool start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
r=$(grep -c '^RESULT' "$F/results/$SE/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$SE/raw.txt" 2>/dev/null)
rr=$(grep -c '^RESULT' "$F/results/$SER/raw.txt" 2>/dev/null); kr=$(grep -c '^SKIP' "$F/results/$SER/raw.txt" 2>/dev/null)
say "pool: $SE RESULT ${r:-0} / 12, SKIP ${k:-0}; $SER RESULT ${rr:-0} / 1, SKIP ${kr:-0}"
if [ "${r:-0}" -ne 12 ] || [ "${k:-0}" -ne 0 ] || [ "${rr:-0}" -ne 1 ] || [ "${kr:-0}" -ne 0 ]; then say "STOP: pool incomplete, the summary is not run"; exit 1; fi
(cd "$F" && "$PY" -B summarize_dhtau.py --repro-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing is summarized"; exit 1; }
(cd "$F" && "$PY" -B summarize_dhtau.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_dhtau.py failed"; exit 1; }
(cd "$C" && CUDA_VISIBLE_DEVICES=${GPUS%%,*} "$PY" -B check_dhtau_silent.py) 2>&1 | grep -v '^gradient type' | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: check_dhtau_silent.py failed"; exit 1; }
say "ALL DONE"
