#!/usr/bin/env bash
# MODI 2026-12-10 (user 12-10 "1. 세기를 맞춰서 regularization을 해보자. MIT-BIH에서 head wd 0.5-1+dropout 0.1로 돌려보자.
# - 이것도 (A) reg 만 적용 -> (A)+(B)=(C) patch 조정까지 적용 순으로 진행"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-10):
# pop LIF (나) (rd_pop_lif_memd) on MIT-BIH, the stored base protocol (lr 0.01, 30 epochs cosine, batch 512) otherwise.
#   stage 1 (7 runs, one pool): gate G2 (no env, patch 32, seed 42)              suite flif-v1-mitbih-mitwd-repro
#                               (A05) HWD=0.5 DROP=0.1, patch 32                 suite flif-v1-mitbih-w05d01   seeds 42 / 7 / 2026
#                               (A1)  HWD=1   DROP=0.1, patch 32                 suite flif-v1-mitbih-w1d01    seeds 42 / 7 / 2026
#           stops unless RESULT 1 / 3 / 3 and SKIP 0; then summarize_mitwd.py --gate-only and --stage 1.
#   stage 2 (6 runs, one pool, right after stage 1 at the same commit; the user fixed the order, not a gate on the stage-1 result):
#                               (C05) PATCH=8 HWD=0.5 DROP=0.1 (stride 4)        suite flif-v1-mitbih-p8w05d01 seeds 42 / 7 / 2026
#                               (C1)  PATCH=8 HWD=1   DROP=0.1                   suite flif-v1-mitbih-p8w1d01  seeds 42 / 7 / 2026
#           stops unless RESULT 3 / 3 and SKIP 0; then summarize_mitwd.py --stage 2.
# Run from NSMT/ of the worktree that holds the pre-registration commit:
#   tmux new-session -d -s flif_mitwd "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/classification/scripts/mitwd_driver.sh 0,1,2,3,0,1,2,3"
# QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit (for check_mitwd_cmd.sh). Every line goes to
# classification/results/flif-v1-mitbih-mitwd-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
C=$PWD/nsmt_flif_v1/classification; QD=$C/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; PL=$C/results/flif-v1-mitbih-mitwd-pool.log
SG=flif-v1-mitbih-mitwd-repro; S05=flif-v1-mitbih-w05d01; S1=flif-v1-mitbih-w1d01; SC05=flif-v1-mitbih-p8w05d01; SC1=flif-v1-mitbih-p8w1d01
queue() {   # queue <stage> <file>
  : > "$2"
  if [ "$1" = 1 ]; then
    for s in 42 7 2026; do echo "HWD=0.5 DROP=0.1 COND=rd_pop_lif_memd SUITE=$S05 bash $RM $s" >> "$2"; done
    for s in 42 7 2026; do echo "HWD=1 DROP=0.1 COND=rd_pop_lif_memd SUITE=$S1 bash $RM $s" >> "$2"; done
    echo "COND=rd_pop_lif_memd SUITE=$SG bash $RM 42" >> "$2"
  else
    for s in 42 7 2026; do echo "PATCH=8 HWD=0.5 DROP=0.1 COND=rd_pop_lif_memd SUITE=$SC05 bash $RM $s" >> "$2"; done
    for s in 42 7 2026; do echo "PATCH=8 HWD=1 DROP=0.1 COND=rd_pop_lif_memd SUITE=$SC1 bash $RM $s" >> "$2"; done
  fi
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }; done
say() { echo "[mitwd $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$2" "$C/results/$1/raw.txt" 2>/dev/null); echo "${n:-0}"; }
mkdir -p "$QD"
for s in $SG $S05 $S1 $SC05 $SC1; do [ -e "$C/results/$s/raw.txt" ] && { say "STOP: results/$s/raw.txt exists"; exit 1; }; done
for st in 1 2; do
  Q=$QD/mitwd-s$st-$TS.txt
  [ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$([ $st = 1 ] && echo 7 || echo 6); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  say "stage $st start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD), DATA $DATA"
  bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
  ok=1
  if [ $st = 1 ]; then L="$SG:1 $S05:3 $S1:3"; else L="$SC05:3 $SC1:3"; fi
  for x in $L; do s=${x%%:*}; w=${x##*:}
    r=$(cnt "$s" RESULT); k=$(cnt "$s" SKIP); say "$s: RESULT $r / $w, SKIP $k"; [ "$r" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
  [ $ok = 1 ] || { say "STOP: stage $st incomplete, no summary"; exit 1; }
  if [ $st = 1 ]; then
    (cd "$C" && "$PY" -B summarize_mitwd.py --gate-only) 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: gate G2 failed"; exit 1; }
  fi
  (cd "$C" && "$PY" -B summarize_mitwd.py --stage $st) 2>&1 | tee -a "$PL"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_mitwd.py --stage $st failed"; exit 1; }
  say "stage $st done"
done
say "ALL DONE"
