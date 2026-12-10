#!/usr/bin/env bash
# MODI 2026-12-10 (user 12-10 "MIT-BIH에서 ... 우선 ETT 설정 대로 조정해보고 실험 결과를 분석해보자. (A) regularization 적용 후 실험
# (B) patch 8/ slide 4 실험 (C) (A)와 (B)의 결과를 확인한 뒤에 (A)+(B) 착수"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-10):
# pop LIF (나) (rd_pop_lif_memd) on MIT-BIH, the stored base protocol (lr 0.01, 30 epochs cosine, batch 512) otherwise.
#   PART=ab  7 runs in one pool (longest first):
#              (B) PATCH=8 (stride 4 = patch / 2, the runner default)        suite flif-v1-mitbih-p8           seeds 42 / 7 / 2026
#              (A) HWD=10 DROP=0.1 (head wd 10, head dropout 0.1), patch 32   suite flif-v1-mitbih-hd01         seeds 42 / 7 / 2026
#              gate G1: no env (patch 32, no recipe)                           suite flif-v1-mitbih-mitreg-repro seed 42
#            stops unless RESULT 3 / 3 / 1 and SKIP 0; then summarize_mitreg.py --gate-only and --part ab.
#   PART=c   (only after part ab is analysed and logged; needs results/flif-v1-mitbih-mitreg-decision.json)
#              (C) PATCH=8 HWD=10 DROP=0.1                                     suite flif-v1-mitbih-p8hd01       seeds 42 / 7 / 2026
#            stops unless RESULT 3 and SKIP 0; then summarize_mitreg.py --part c.
# Run from NSMT/ of the worktree that holds the pre-registration commit (both parts at the same commit, so one code sha):
#   tmux new-session -d -s flif_mitreg "PART=ab bash nsmt_flif_v1/classification/scripts/mitreg_driver.sh 0,1,2,3,0,1,2,3"
# DATA = the MIT-BIH csv folder (local, not in Git; a worktree has none, so the driver needs DATA when the default is missing).
# QONLY=<file>: write the queue to <file> and exit (for check_mitreg_cmd.sh). Every line goes to
# classification/results/flif-v1-mitbih-mitreg-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
PART=${PART:?PART=ab or PART=c}; [ "$PART" = ab ] || [ "$PART" = c ] || { echo "PART: ab or c"; exit 1; }
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
C=$PWD/nsmt_flif_v1/classification; QD=$C/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; PL=$C/results/flif-v1-mitbih-mitreg-pool.log
SB=flif-v1-mitbih-p8; SA=flif-v1-mitbih-hd01; SG=flif-v1-mitbih-mitreg-repro; SC=flif-v1-mitbih-p8hd01
queue() {
  : > "$1"
  if [ "$PART" = ab ]; then
    for s in 42 7 2026; do echo "PATCH=8 COND=rd_pop_lif_memd SUITE=$SB bash $RM $s" >> "$1"; done
    for s in 42 7 2026; do echo "HWD=10 DROP=0.1 COND=rd_pop_lif_memd SUITE=$SA bash $RM $s" >> "$1"; done
    echo "COND=rd_pop_lif_memd SUITE=$SG bash $RM 42" >> "$1"
  else
    for s in 42 7 2026; do echo "PATCH=8 HWD=10 DROP=0.1 COND=rd_pop_lif_memd SUITE=$SC bash $RM $s" >> "$1"; done
  fi
}
if [ -n "${QONLY:-}" ]; then queue "$QONLY"; exit 0; fi
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }; done
say() { echo "[mitreg-$PART $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$2" "$C/results/$1/raw.txt" 2>/dev/null); echo "${n:-0}"; }
mkdir -p "$QD"; Q=$QD/mitreg-$PART-$TS.txt
if [ "$PART" = ab ]; then SU="$SB $SA $SG"; else SU="$SC"
  [ -s "$C/results/flif-v1-mitbih-mitreg-decision.json" ] || { say "STOP: part ab not summarised yet"; exit 1; }; fi
for s in $SU; do [ -e "$C/results/$s/raw.txt" ] && { say "STOP: results/$s/raw.txt exists"; exit 1; }; done
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
queue "$Q"
N=$(grep -c . "$Q"); W=$([ "$PART" = ab ] && echo 7 || echo 3); [ "$N" -eq "$W" ] || { say "STOP: queue has $N lines (want $W)"; exit 1; }
say "start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD), DATA $DATA"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
ok=1
if [ "$PART" = ab ]; then
  for x in "$SB 3" "$SA 3" "$SG 1"; do set -- $x
    r=$(cnt "$1" RESULT); k=$(cnt "$1" SKIP); say "$1: RESULT $r / $2, SKIP $k"
    [ "$r" -eq "$2" ] && [ "$k" -eq 0 ] || ok=0; done
else
  r=$(cnt "$SC" RESULT); k=$(cnt "$SC" SKIP); say "$SC: RESULT $r / 3, SKIP $k"; [ "$r" -eq 3 ] && [ "$k" -eq 0 ] || ok=0
fi
[ $ok = 1 ] || { say "STOP: pool incomplete, no summary"; exit 1; }
if [ "$PART" = ab ]; then
  (cd "$C" && "$PY" -B summarize_mitreg.py --gate-only) 2>&1 | tee -a "$PL"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: gate G1 failed"; exit 1; }
fi
(cd "$C" && "$PY" -B summarize_mitreg.py --part "$PART") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_mitreg.py --part $PART failed"; exit 1; }
say "ALL DONE"
