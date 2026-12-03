#!/usr/bin/env bash
# MODI 2026-12-02 (S3 low-rank head at patch 8; user request 12-02 "S3 low-rank head로 patch 8 실험해줘"; pre-registered in
# docs/MODI_PROJECT_LOG.md).
#   1. pool, 50 jobs: reproduction gate 2 runs (pop LIF (나) rd_pop_lif_memd and Spikformer(DE) spkall_lif, flat head, patch 8, ETTh2 H96
#      seed 42; suite flif-v1-ett-lowrank-repro; stored: flif-v1-ett-rd / flif-v1-ett-r1) + 48 runs HEAD=lowrank HRANK=16 | 64 for the
#      same two models at patch 8 (runner defaults), ETTm2 / ETTh2 x H720 / H96 x seeds 42 / 7 / 2026 (suite flif-v1-ett-lowrank).
#      Stops unless RESULT 48 + 2 and SKIP 0.
#   2. summarize_lowrank.py --repro-only (reproduction gate; on failure nothing is summarized), then summarize_lowrank.py
#      (results/flif-v1-lowrank-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_lowrank "bash nsmt_flif_v1/forecasting/scripts/lowrank_driver.sh <gpu slots>"
# Every line goes to forecasting/results/flif-v1-lowrank-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write the queue to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
F=$PWD/nsmt_flif_v1/forecasting
[ -f scripts/gpu_pool2.sh ] || [ -n "${QONLY:-}" ] || { echo "run from NSMT/"; exit 1; }
SE=flif-v1-ett-lowrank; SER=flif-v1-ett-lowrank-repro; PL=$F/results/flif-v1-lowrank-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q=$QD/lowrank-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[lowrank $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
if [ -z "${QONLY:-}" ]; then
  for s in $SE $SER; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
fi
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
SF=nsmt_flif_v1/forecasting/scripts
: > "$Q"
for ds in ETTm2 ETTh2; do for pl in 720 96; do for m in rd_pop_lif_memd:run_ett_dual.sh spkall_lif:run_ett_mixer.sh; do
  for r in 16 64; do for s in 42 7 2026; do
    echo "COND=${m%%:*} SUITE=$SE HEAD=lowrank HRANK=$r bash $SF/${m##*:} $ds $pl $s" >> "$Q"; done; done; done; done; done
echo "COND=rd_pop_lif_memd SUITE=$SER bash $SF/run_ett_dual.sh ETTh2 96 42" >> "$Q"
echo "COND=spkall_lif SUITE=$SER bash $SF/run_ett_mixer.sh ETTh2 96 42" >> "$Q"
N=$(grep -c . "$Q"); [ "$N" -eq 50 ] || { say "STOP: queue has $N lines"; exit 1; }
if [ -n "${QONLY:-}" ]; then cp "$Q" "$QONLY"; rm -f "$Q"; echo "queue written to $QONLY (nothing run)"; exit 0; fi
say "pool start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
r=$(grep -c '^RESULT' "$F/results/$SE/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$SE/raw.txt" 2>/dev/null)
rr=$(grep -c '^RESULT' "$F/results/$SER/raw.txt" 2>/dev/null); kr=$(grep -c '^SKIP' "$F/results/$SER/raw.txt" 2>/dev/null)
say "pool: $SE RESULT ${r:-0} / 48, SKIP ${k:-0}; $SER RESULT ${rr:-0} / 2, SKIP ${kr:-0}"
if [ "${r:-0}" -ne 48 ] || [ "${k:-0}" -ne 0 ] || [ "${rr:-0}" -ne 2 ] || [ "${kr:-0}" -ne 0 ]; then say "STOP: pool incomplete, the summary is not run"; exit 1; fi
(cd "$F" && "$PY" -B summarize_lowrank.py --repro-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing is summarized"; exit 1; }
(cd "$F" && "$PY" -B summarize_lowrank.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_lowrank.py failed"; exit 1; }
say "ALL DONE"
