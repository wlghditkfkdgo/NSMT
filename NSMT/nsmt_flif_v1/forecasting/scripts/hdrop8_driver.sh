#!/usr/bin/env bash
# MODI 2026-12-06 (head dropout 0.1 at H96, user decision 12-06 "(가)": complete dropout 0.1 on all 8 ETT cells and apply the 8-cell
# rule; pre-registered in docs/MODI_PROJECT_LOG.md). Recipe = head wd 10 end-to-end + dropout 0.1 on the flat head input (DROP env).
#   one pool, 14 runs (8 slots):
#     gate  (suite flif-v1-ett-hdrop8-repro)  G1 HWD=10 ETTh1 H96 seed 42, no DROP  vs the stored stage-1b row (flif-v1-ett-hwd5)
#                                             G2 HWD=10 DROP=0.1 ETTh1 H720 seed 42 vs the stored dropout row (flif-v1-ett-hdrop0.1)
#           summarize_hdrop8.py checks both first and judges nothing if either differs
#     12    rd_pop_lif_memd HWD=10 DROP=0.1 x ETTm1 / ETTm2 / ETTh1 / ETTh2 x H96 x seeds 42 / 7 / 2026 (suite flif-v1-ett-hdrop0.1h96)
#   then summarize_hdrop8.py (results/flif-v1-ett-hdrop8-summary.md / -decision.json): 8 cells = these H96 runs + the stored H720
#   dropout 0.1 runs (flif-v1-ett-hdrop0.1) vs the stored head wd 10 runs (flif-v1-ett-hwd5).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_hdrop8 "bash nsmt_flif_v1/forecasting/scripts/hdrop8_driver.sh <train slots>"
# Every line goes to forecasting/results/flif-v1-ett-hdrop8-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write the queue to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting
SR=flif-v1-ett-hdrop8-repro; SU=flif-v1-ett-hdrop0.1h96
PL=$F/results/flif-v1-ett-hdrop8-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q=$QD/hdrop8-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[hdrop8 $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
if [ -z "${QONLY:-}" ]; then
  for s in $SR $SU; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
fi
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
SF=nsmt_flif_v1/forecasting/scripts
: > "$Q"
echo "COND=rd_pop_lif_memd SUITE=$SR HWD=10 DROP=0.1 bash $SF/run_ett_dual.sh ETTh1 720 42" >> "$Q"
echo "COND=rd_pop_lif_memd SUITE=$SR HWD=10 bash $SF/run_ett_dual.sh ETTh1 96 42" >> "$Q"
for ds in ETTm1 ETTm2 ETTh1 ETTh2; do for s in 42 7 2026; do
  echo "COND=rd_pop_lif_memd SUITE=$SU HWD=10 DROP=0.1 bash $SF/run_ett_dual.sh $ds 96 $s" >> "$Q"
done; done
N=$(grep -c . "$Q"); [ "$N" -eq 14 ] || { say "STOP: queue has $N lines"; exit 1; }
n=$(grep -c " SUITE=$SU HWD=10 DROP=0.1 " "$Q"); [ "$n" -eq 12 ] || { say "STOP: queue has $n H96 dropout lines"; exit 1; }
if [ -n "${QONLY:-}" ]; then cp "$Q" "$QONLY"; rm -f "$Q"; echo "queue written to $QONLY (nothing run)"; exit 0; fi
say "pool start: $N jobs (2 gate + 12), slots $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
for s in $SR $SU; do
  r=$(grep -c '^RESULT' "$F/results/$s/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$s/raw.txt" 2>/dev/null)
  say "$s: RESULT ${r:-0}, SKIP ${k:-0}"
done
(cd "$F" && "$PY" -B summarize_hdrop8.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_hdrop8.py failed (gate, missing runs or a check); see above"; exit 1; }
say "ALL DONE"
