#!/usr/bin/env bash
# MODI 2026-12-11 (user requests 12-11: item 2 short time constants, item 3 first-token fill, item 5 past content vs position signal,
# idea A Neocortex on the hippocampus embedding, idea B kd loss; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-11): every change
# on pop LIF (나) (rd_pop_lif_memd), compared with the stored base runs. ETT: the main recipe (HWD=10 DROP=0.1, input 96, patch 8 /
# stride 4), H720, ETTh1 / ETTh2 / ETTm1 / ETTm2, seeds 42 / 7 / 2026; MIT-BIH: the stored protocol (patch 32 / stride 16, lr 0.01,
# 30 epochs, no head regularisation), seeds 42 / 7 / 2026.
#   stage 1, reproduction gates (2 runs, seed 42; each must equal its stored row in every field but time_s / sha / dir):
#     ETT  flif-v1-ett-fabk-repro     rd_pop_lif_memd ETTh1 H720 (stored flif-v1-ett-hdrop0.1)
#     MIT  flif-v1-mitbih-fabk-repro  rd_pop_lif_memd           (stored flif-v1-mitbih-rd)
#     -> stops unless RESULT 1 / 1 and SKIP 0, then summarize_fabk.py --gate-only must pass, else nothing else runs.
#   stage 2 (60 runs, one pool, longest first):
#     fill  rd_pop_lif_memd_fill  (--neo_init first)                 flif-v1-ett-fill 12, flif-v1-mitbih-fill 3
#     hq    rd_pop_lif_memd_hq    (--neo_from_hippo 1, idea A)       flif-v1-ett-hq 12,   flif-v1-mitbih-hq 3
#     kd    rd_pop_lif_memd_kd    (--neo_kd_w KDW, idea B)           flif-v1-ett-kd 12,   flif-v1-mitbih-kd 3
#     spt   rd_pop_lif_memd PT=$PTS (short time constants, item 2) flif-v1-ett-spt 12,  flif-v1-mitbih-spt 3
#     KDW per dataset (pre-registered rule: 0.1 x the first-batch task / kd loss ratio of the seed-42 smoke, 1 significant digit).
#     -> stops unless every suite has its RESULT count and SKIP 0, then summarize_fabk.py.
#   stage 3 (no training): cvp_eval.py shards (base and fill models, MIT-BIH and ETT) through run_cvp.sh, then cvp_eval.py --summarize
#     for both tasks (fails unless every row is present).
# Run from NSMT/ of the worktree that holds the pre-registration commit:
#   tmux new-session -d -s flif_fabk "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/fabk_driver.sh <gpu slots>"
# QONLY=<file> STAGE=1|2|3: write that stage's queue to <file> and exit (for check_fabk_cmd.sh). Every line goes to
# forecasting/results/flif-v1-fabk-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
# Codex implementation audit 2026-12-11 (P2): no inherited runner setting may reach the queue (e.g. EPOCHS would cut the ETT recipe's
# epoch cap and still pass the gate); every value a run needs is on its queue line.
unset ALPHA AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LR LRF M MEM ML N NEO_TAU PATCH \
      PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
SF=nsmt_flif_v1/forecasting/scripts; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; RC=nsmt_flif_v1/classification/scripts/run_cvp.sh
PL=$F/results/flif-v1-fabk-pool.log
GE=flif-v1-ett-fabk-repro; GM=flif-v1-mitbih-fabk-repro
PTS=1.156518,1.581977,2.541494,4.520812          # Euler time constants with 1 - 1/tau = exp(-1/tau_c), tau_c = 0.5 / 1 / 2 / 4
R="HWD=10 DROP=0.1"
kdw() { case $1 in MITBIH) echo 5 ;; ETTh1) echo 2 ;; ETTh2) echo 1 ;; ETTm1) echo 1 ;; ETTm2) echo 0.9 ;; *) echo X ;; esac; }
queue() {   # queue <stage> <file>
  : > "$2"
  local ds s c
  if [ "$1" = 1 ]; then
    echo "COND=rd_pop_lif_memd SUITE=$GE $R bash $SF/run_ett_dual.sh ETTh1 720 42" >> "$2"
    echo "COND=rd_pop_lif_memd SUITE=$GM bash $RM 42" >> "$2"
  elif [ "$1" = 2 ]; then
    # longest first: ETTm (4x the windows of ETTh), hq (4 Neocortex sequences per sample) first within a dataset
    for ds in ETTm1 ETTm2 ETTh1 ETTh2; do for c in hq kd fill spt; do for s in 42 7 2026; do
      case $c in
        hq|fill) echo "COND=rd_pop_lif_memd_$c SUITE=flif-v1-ett-$c $R bash $SF/run_ett_dual.sh $ds 720 $s" ;;
        kd) echo "COND=rd_pop_lif_memd_kd KDW=$(kdw $ds) SUITE=flif-v1-ett-kd $R bash $SF/run_ett_dual.sh $ds 720 $s" ;;
        spt) echo "COND=rd_pop_lif_memd PT=$PTS SUITE=flif-v1-ett-spt $R bash $SF/run_ett_dual.sh $ds 720 $s" ;;
      esac >> "$2"; done; done; done
    for c in hq kd fill spt; do for s in 42 7 2026; do
      case $c in
        hq|fill) echo "COND=rd_pop_lif_memd_$c SUITE=flif-v1-mitbih-$c bash $RM $s" ;;
        kd) echo "COND=rd_pop_lif_memd_kd KDW=$(kdw MITBIH) SUITE=flif-v1-mitbih-kd bash $RM $s" ;;
        spt) echo "COND=rd_pop_lif_memd PT=$PTS SUITE=flif-v1-mitbih-spt bash $RM $s" ;;
      esac >> "$2"; done; done
  else
    for m in base fill; do for i in 0 1 2 3 4 5; do echo "bash $RC ett $m $i 6" >> "$2"; done; done
    for m in base fill; do for i in 0 1 2; do echo "bash $RC mb $m $i 3" >> "$2"; done; done
  fi
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2|3}" "$QONLY"; exit 0; fi
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }; done
say() { echo "[fabk $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$3" "$1/results/$2/raw.txt" 2>/dev/null); echo "${n:-0}"; }
mkdir -p "$QD"
for x in hq kd fill spt; do for s in flif-v1-ett-$x; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: forecasting/results/$s/raw.txt exists"; exit 1; }; done
  [ -e "$C/results/flif-v1-mitbih-$x/raw.txt" ] && { say "STOP: classification/results/flif-v1-mitbih-$x/raw.txt exists"; exit 1; }; done
[ -e "$F/results/$GE/raw.txt" ] && { say "STOP: forecasting/results/$GE/raw.txt exists"; exit 1; }
[ -e "$C/results/$GM/raw.txt" ] && { say "STOP: classification/results/$GM/raw.txt exists"; exit 1; }
for d in "$C/results/flif-v1-mitbih-cvp" "$F/results/flif-v1-ett-cvp"; do [ -e "$d" ] && { say "STOP: $d exists"; exit 1; }; done
clean() { [ -z "$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts)" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }; }
clean
for st in 1 2 3; do
  Q=$QD/fabk-s$st-$TS.txt
  [ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$(case $st in 1) echo 2 ;; 2) echo 60 ;; 3) echo 18 ;; esac); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  clean
  say "stage $st start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD), DATA $DATA"
  bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
  ok=1
  if [ $st = 1 ]; then L="$F:$GE:1 $C:$GM:1"
  elif [ $st = 2 ]; then L=""; for x in hq kd fill spt; do L="$L $F:flif-v1-ett-$x:12 $C:flif-v1-mitbih-$x:3"; done
  else L=""; fi
  for x in $L; do IFS=: read -r d s w <<<"$x"
    r=$(cnt "$d" "$s" RESULT); k=$(cnt "$d" "$s" SKIP); say "$s: RESULT $r / $w, SKIP $k"; [ "$r" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
  [ $ok = 1 ] || { say "STOP: stage $st incomplete, no summary"; exit 1; }
  if [ $st = 1 ]; then
    (cd "$F" && "$PY" -B summarize_fabk.py --gate-only) 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed"; exit 1; }
  elif [ $st = 2 ]; then
    (cd "$F" && "$PY" -B summarize_fabk.py) 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_fabk.py failed"; exit 1; }
  else
    for t in mb ett; do
      (cd "$C" && "$PY" -B cvp_eval.py --summarize --task $t) 2>&1 | tee -a "$PL"
      [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: cvp_eval.py --summarize --task $t failed"; exit 1; }
    done
  fi
  say "stage $st done"
done
say "ALL DONE"
