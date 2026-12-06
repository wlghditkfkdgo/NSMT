#!/usr/bin/env bash
# MODI 2026-12-06 (head dropout, light test; user decision 12-06 "1. 우리의 목표는 end-to-end 학습이야. 2. dropout을 가볍게 시험해보자.
# 4개의 ETT 데이터셋에서 H=720만 end-to-end로 학습 후 test 성능을 비교해줘."; pre-registered in docs/MODI_PROJECT_LOG.md).
# Same end-to-end recipe as head weight decay stage 1b (body weight decay 0.06, the flat head's weights at head wd 10) plus dropout on the
# flat head's input during training (runner env DROP -> --head_dropout, existing option of 2026-11-19; no code change).
# DROP is not part of the stdout name or the run folder tag, so each dropout value has its own suite (own log / results folders):
#   one pool, 25 runs (8 slots):
#     gate  rd_pop_lif_memd HWD=10 ETTh1 H720 seed 42, no DROP (suite flif-v1-ett-hdrop-repro); must reproduce the stored stage-1b row
#           (flif-v1-ett-hwd5, sha 5e6bfe3da); summarize_hdrop.py checks it first and judges nothing if it differs
#     24    rd_pop_lif_memd HWD=10 DROP 0.1 / 0.3 x ETTm1 / ETTm2 / ETTh1 / ETTh2 x H720 x seeds 42 / 7 / 2026
#           (suites flif-v1-ett-hdrop0.1 / flif-v1-ett-hdrop0.3), longest cells first
#   then summarize_hdrop.py (results/flif-v1-ett-hdrop-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_hdrop "bash nsmt_flif_v1/forecasting/scripts/hdrop_driver.sh <train slots>"
# Every line goes to forecasting/results/flif-v1-ett-hdrop-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write the queue to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting
SR=flif-v1-ett-hdrop-repro; S1=flif-v1-ett-hdrop0.1; S3=flif-v1-ett-hdrop0.3
PL=$F/results/flif-v1-ett-hdrop-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q=$QD/hdrop-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[hdrop $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
if [ -z "${QONLY:-}" ]; then
  for s in $SR $S1 $S3; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
fi
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
SF=nsmt_flif_v1/forecasting/scripts
: > "$Q"
echo "COND=rd_pop_lif_memd SUITE=$SR HWD=10 bash $SF/run_ett_dual.sh ETTh1 720 42" >> "$Q"
for ds in ETTm1 ETTm2 ETTh1 ETTh2; do
  for v in 0.1 0.3; do for s in 42 7 2026; do
    echo "COND=rd_pop_lif_memd SUITE=flif-v1-ett-hdrop$v HWD=10 DROP=$v bash $SF/run_ett_dual.sh $ds 720 $s" >> "$Q"
  done; done
done
N=$(grep -c . "$Q"); [ "$N" -eq 25 ] || { say "STOP: queue has $N lines"; exit 1; }
for v in 0.1 0.3; do n=$(grep -c " SUITE=flif-v1-ett-hdrop$v HWD=10 DROP=$v " "$Q"); [ "$n" -eq 12 ] || { say "STOP: queue has $n DROP=$v lines"; exit 1; }; done
if [ -n "${QONLY:-}" ]; then cp "$Q" "$QONLY"; rm -f "$Q"; echo "queue written to $QONLY (nothing run)"; exit 0; fi
say "pool start: $N jobs (gate + 24), slots $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
for s in $SR $S1 $S3; do
  r=$(grep -c '^RESULT' "$F/results/$s/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$s/raw.txt" 2>/dev/null)
  say "$s: RESULT ${r:-0}, SKIP ${k:-0}"
done
(cd "$F" && "$PY" -B summarize_hdrop.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_hdrop.py failed (gate, missing runs or a check); see above"; exit 1; }
say "ALL DONE"
