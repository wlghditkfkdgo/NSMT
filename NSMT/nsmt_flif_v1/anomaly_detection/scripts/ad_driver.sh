#!/usr/bin/env bash
# MODI 2026-12-02 (AD batch; user request 12-02; pre-registered in docs/MODI_PROJECT_LOG.md).
#   1. pool, 24 jobs: rd_pop_lif_memd (pop LIF (나)) and rd_pop_lif_memd_acc (pop LIF (나) + aux) x SMAP / MSL / PSM / SMD (longest
#      first) x seeds 42 / 7 / 2026, suite flif-v1-ad (scripts/run_ad_dual.sh). Stops unless RESULT 24 and SKIP 0.
#   2. summarize_ad.py (results/flif-v1-ad-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_ad "bash nsmt_flif_v1/anomaly_detection/scripts/ad_driver.sh <gpu slots>"
# Every line goes to anomaly_detection/results/flif-v1-ad-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write the queue to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
A=$PWD/nsmt_flif_v1/anomaly_detection
SE=flif-v1-ad; PL=$A/results/flif-v1-ad-pool.log
QD=$A/scripts/queues; TS=$(date +%Y%m%d); Q=$QD/ad-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[ad $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD" "$A/results"
if [ -z "${QONLY:-}" ]; then
  [ -e "$A/results/$SE/raw.txt" ] && { say "STOP: $A/results/$SE/raw.txt exists"; exit 1; }
fi
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
SF=nsmt_flif_v1/anomaly_detection/scripts
: > "$Q"
for ds in SMAP MSL PSM SMD; do for c in rd_pop_lif_memd rd_pop_lif_memd_acc; do for s in 42 7 2026; do
  echo "COND=$c SUITE=$SE bash $SF/run_ad_dual.sh $ds $s" >> "$Q"; done; done; done
N=$(grep -c . "$Q"); [ "$N" -eq 24 ] || { say "STOP: queue has $N lines"; exit 1; }
if [ -n "${QONLY:-}" ]; then cp "$Q" "$QONLY"; rm -f "$Q"; echo "queue written to $QONLY (nothing run)"; exit 0; fi
say "pool start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
r=$(grep -c '^RESULT' "$A/results/$SE/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$A/results/$SE/raw.txt" 2>/dev/null)
say "pool: $SE RESULT ${r:-0} / 24, SKIP ${k:-0}"
if [ "${r:-0}" -ne 24 ] || [ "${k:-0}" -ne 0 ]; then say "STOP: pool incomplete, the summary is not run"; exit 1; fi
(cd "$A" && "$PY" -B summarize_ad.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_ad.py failed"; exit 1; }
say "ALL DONE"
