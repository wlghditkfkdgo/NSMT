#!/usr/bin/env bash
# MODI 2026-12-05 (head weight decay, stage 1; user decisions 12-05 "1. 변경 2. (가) 3. {0.3, 1, 3} 으로 우선 하자. 단, optimal value는 test
# 값을 보고 결정할거야"; pre-registered in docs/MODI_PROJECT_LOG.md). One end-to-end recipe: body weight decay 0.06, the flat head's
# weights at HWD (--head_wd), no head refit.
#   0. reproduction gate (3 runs, HWD unset): rd_pop_lif_memd ETTh1 / ETTh2 and spkall_lif ETTh1, H96 seed 42 (suite flif-v1-ett-hwd-repro;
#      stored: flif-v1-ett-nswap / flif-v1-ett-rd); check_hwd_repro.py must pass or nothing else runs.
#   1. pool, 72 runs: pop LIF (나) rd_pop_lif_memd (run_ett_dual.sh, runner default patch 8 / stride 4, input 96), HWD 0.3 / 1 / 3 x
#      ETTh1 / ETTh2 / ETTm1 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026 -> suite flif-v1-ett-hwd. Longest cells first. Stops unless
#      RESULT 72 and SKIP 0.
#   2. summarize_hwd.py (results/flif-v1-ett-hwd-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_hwd "bash nsmt_flif_v1/forecasting/scripts/hwd_driver.sh <train slots>"
# Every line goes to forecasting/results/flif-v1-ett-hwd-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write both queues to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting
SU=flif-v1-ett-hwd; SR=flif-v1-ett-hwd-repro
PL=$F/results/flif-v1-ett-hwd-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q0=$QD/hwd-repro-$TS.txt; Q=$QD/hwd-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[hwd $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
if [ -z "${QONLY:-}" ]; then
  for s in $SU $SR; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
fi
for q in "$Q0" "$Q"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
SF=nsmt_flif_v1/forecasting/scripts
: > "$Q0"
echo "COND=rd_pop_lif_memd SUITE=$SR bash $SF/run_ett_dual.sh ETTh1 96 42" >> "$Q0"
echo "COND=spkall_lif SUITE=$SR bash $SF/run_ett_mixer.sh ETTh1 96 42" >> "$Q0"
echo "COND=rd_pop_lif_memd SUITE=$SR bash $SF/run_ett_dual.sh ETTh2 96 42" >> "$Q0"
: > "$Q"
# longest first (ETTm1 / ETTm2: 4x the rows of ETTh1 / ETTh2; H720 slower than H96)
for cell in "ETTm1 720" "ETTm2 720" "ETTm1 96" "ETTm2 96" "ETTh2 720" "ETTh1 720" "ETTh2 96" "ETTh1 96"; do
  for v in 0.3 1 3; do for s in 42 7 2026; do
    echo "COND=rd_pop_lif_memd SUITE=$SU HWD=$v bash $SF/run_ett_dual.sh $cell $s" >> "$Q"
  done; done
done
N=$(grep -c . "$Q"); [ "$N" -eq 72 ] || { say "STOP: queue has $N lines"; exit 1; }
for v in 0.3 1 3; do n=$(grep -c " HWD=$v " "$Q"); [ "$n" -eq 24 ] || { say "STOP: queue has $n HWD=$v lines"; exit 1; }; done
if [ -n "${QONLY:-}" ]; then cat "$Q0" "$Q" > "$QONLY"; rm -f "$Q0" "$Q"; echo "queues written to $QONLY (nothing run)"; exit 0; fi
say "stage 0 (reproduction gate) start: 3 jobs, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q0" "0,1,2" 2>&1 | tee -a "$PL"
(cd "$F" && "$PY" -B check_hwd_repro.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 1 start: $N jobs, slots $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
r=$(grep -c '^RESULT' "$F/results/$SU/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$SU/raw.txt" 2>/dev/null)
say "stage 1: $SU RESULT ${r:-0} / 72, SKIP ${k:-0}"
{ [ "${r:-0}" -eq 72 ] && [ "${k:-0}" -eq 0 ]; } || { say "STOP: stage 1 incomplete, the summary is not run"; exit 1; }
(cd "$F" && "$PY" -B summarize_hwd.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_hwd.py failed"; exit 1; }
say "ALL DONE"
