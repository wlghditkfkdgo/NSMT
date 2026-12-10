#!/usr/bin/env bash
# MODI 2026-12-11 (user 12-11 "1. MIT-BIH 에 대해서 dropout 0.1과 weighte decay를 각각 적용한 실험을 진행해줘."; pre-registered in
# docs/MODI_PROJECT_LOG.md 2026-12-11): pop LIF (나) (rd_pop_lif_memd) on MIT-BIH, patch 32 / stride 16, the stored base protocol
# (lr 0.01, 30 epochs cosine, batch 512), head dropout and head weight decay SEPARATELY (12-10 mitwd stage 1 had them together).
#   one pool, 10 runs: gate G3 (no env, seed 42)            suite flif-v1-mitbih-mitsep-repro
#                      (D)   DROP=0.1                       suite flif-v1-mitbih-d01   seeds 42 / 7 / 2026
#                      (W05) HWD=0.5                        suite flif-v1-mitbih-w05   seeds 42 / 7 / 2026
#                      (W1)  HWD=1                          suite flif-v1-mitbih-w1    seeds 42 / 7 / 2026
#   stops unless RESULT 1 / 3 / 3 / 3 and SKIP 0; then summarize_mitsep.py --gate-only and the summary.
# Run from NSMT/ of the worktree that holds the pre-registration commit:
#   tmux new-session -d -s flif_mitsep "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/classification/scripts/mitsep_driver.sh 0,1,2,3"
# QONLY=<file>: write the queue to <file> and exit (for check_mitsep_cmd.sh). Every line goes to
# classification/results/flif-v1-mitbih-mitsep-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
GPUS=${1:-0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
C=$PWD/nsmt_flif_v1/classification; QD=$C/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; PL=$C/results/flif-v1-mitbih-mitsep-pool.log
SG=flif-v1-mitbih-mitsep-repro; SD=flif-v1-mitbih-d01; S05=flif-v1-mitbih-w05; S1=flif-v1-mitbih-w1
queue() {   # queue <file>
  : > "$1"
  for s in 42 7 2026; do echo "DROP=0.1 COND=rd_pop_lif_memd SUITE=$SD bash $RM $s" >> "$1"; done
  for s in 42 7 2026; do echo "HWD=0.5 COND=rd_pop_lif_memd SUITE=$S05 bash $RM $s" >> "$1"; done
  for s in 42 7 2026; do echo "HWD=1 COND=rd_pop_lif_memd SUITE=$S1 bash $RM $s" >> "$1"; done
  echo "COND=rd_pop_lif_memd SUITE=$SG bash $RM 42" >> "$1"
}
if [ -n "${QONLY:-}" ]; then queue "$QONLY"; exit 0; fi
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }; done
say() { echo "[mitsep $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$2" "$C/results/$1/raw.txt" 2>/dev/null); echo "${n:-0}"; }
mkdir -p "$QD"
for s in $SG $SD $S05 $S1; do [ -e "$C/results/$s/raw.txt" ] && { say "STOP: results/$s/raw.txt exists"; exit 1; }; done
Q=$QD/mitsep-$TS.txt
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
queue "$Q"
N=$(grep -c . "$Q"); [ "$N" -eq 10 ] || { say "STOP: queue has $N lines (want 10)"; exit 1; }
say "start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD), DATA $DATA"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
ok=1
for x in "$SG:1" "$SD:3" "$S05:3" "$S1:3"; do s=${x%%:*}; w=${x##*:}
  r=$(cnt "$s" RESULT); k=$(cnt "$s" SKIP); say "$s: RESULT $r / $w, SKIP $k"; [ "$r" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
[ $ok = 1 ] || { say "STOP: incomplete, no summary"; exit 1; }
(cd "$C" && "$PY" -B summarize_mitsep.py --gate-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: gate G3 failed"; exit 1; }
(cd "$C" && "$PY" -B summarize_mitsep.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_mitsep.py failed"; exit 1; }
say "ALL DONE"
