#!/usr/bin/env bash
# MODI 2026-12-13 (user requests 12-12 items 1, 3, 5, 6, 7; designs revised after three Codex design audits; pre-registered in
# docs/MODI_PROJECT_LOG.md 2026-12-13): the training part. Every model is pop LIF (나) (rd_pop_lif_memd) or one change of it, against
# stored runs. ETT: the main recipe (HWD=10 DROP=0.1, input 96, patch 8 / stride 4), H720, ETTh1 / ETTh2 / ETTm1 / ETTm2, seeds
# 42 / 7 / 2026. MIT-BIH: the stored protocol (patch 32 / stride 16, lr 0.01, 30 epochs, last-epoch test), seeds 42 / 7 / 2026, except
# item 6 (validation fold, VAL=1).
#   stage 1, reproduction gates (2 runs, seed 42; each must equal its stored row in every field but time_s / sha / dir):
#     ETT  flif-v1-ett-qa13-repro     rd_pop_lif_memd ETTh1 H720 (stored flif-v1-ett-hdrop0.1)
#     MIT  flif-v1-mitbih-qa13-repro  rd_pop_lif_memd           (stored flif-v1-mitbih-rd)
#     -> stops unless RESULT 1 / 1 and SKIP 0, then summarize_qa13.py --gate-only must pass, else nothing else runs.
#   stage 2 (189 runs, one pool, longest first):
#     item 1  tauh   rd_pop_lif_memd PT=2,4,8,16                     flif-v1-ett-tauh 12, flif-v1-mitbih-tauh 3
#             teps   rd_pop_lif_memd_tepsl PT=2,4,8,16 (eps / layer) flif-v1-ett-teps 12, flif-v1-mitbih-teps 3
#     item 3  rdo    rd_pop_lif_memr, rd_pop_lif_spkd                flif-v1-mitbih-rdo 6
#     item 5  pe1    PE=1 rd_pop_lif_memd / _nqu / _nml              flif-v1-ett-pe1 36, flif-v1-mitbih-pe1 9
#             pe1sf  PE=1 spkall_lif (Spikformer(DE))                flif-v1-ett-pe1sf 12, flif-v1-mitbih-pe1sf 3
#     item 7  kdabl  rd_pop_lif_memd_kd_nshuf / _kd_nml / _kd_ntrep (KDW per dataset, the stored idea-B values) and _ntrep
#                                                                    flif-v1-ett-kdabl 48, flif-v1-mitbih-kdabl 12
#             nshuf  rd_pop_lif_memd_nshuf ETTh2 / ETTm2 (the stored order control has ETTh1 / ETTm1 only)
#                                                                    flif-v1-ett-nshuf96b 6
#     item 6  tok    MIT-BIH VAL=1 (validation fold 0 of the training file; the test file is still scored and kept, not used to
#                    choose): rd_pop_lif_memd at patch 32 / stride 16 (11 tokens), PATCH=8 (46 tokens), PATCH=32 STRIDE=4 LPAD=24
#                    (the same 46 token end points, 32 samples each), PATCH=8 ASM=0.2391304 (attention scale x 11/46), PATCH=8
#                    EPOCHS=90 WU=6 (90-epoch schedule, warm-up 6 epochs; the timm rule puts the warm-up inside the cosine, so
#                    the peak lr is 0.0098907 at epoch 6, as the stored 30-epoch runs peak at 0.0090451, never 0.01); _nml and _nqu at 11 tokens and at
#                    PATCH=32 STRIDE=4 LPAD=24                       flif-v1-mitbih-tok 27
#     -> stops unless every suite has its RESULT count and SKIP 0. Summaries and the no-training evaluations run afterwards (separate
#        commands, pre-registered in the same log entry).
# Run from NSMT/ of a detached worktree at the pre-registration commit:
#   tmux new-session -d -s flif_qa13 "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/qa13_driver.sh <gpu slots>"
# QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit (for check_qa13_cmd.sh). Every line goes to
# forecasting/results/flif-v1-qa13-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
SF=nsmt_flif_v1/forecasting/scripts; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
PL=$F/results/flif-v1-qa13-pool.log
GE=flif-v1-ett-qa13-repro; GM=flif-v1-mitbih-qa13-repro
HT=2,4,8,16                                       # item 1: half of the default branch time constants 4,8,16,32
AS=0.2391304                                      # item 6: 11 / 46 (attention scale at 46 tokens back to the 11-token sum)
R="HWD=10 DROP=0.1"
kdw() { case $1 in MITBIH) echo 5 ;; ETTh1) echo 2 ;; ETTh2) echo 1 ;; ETTm1) echo 1 ;; ETTm2) echo 0.9 ;; *) echo X ;; esac; }
ETT_SUITES="tauh:12 teps:12 pe1:36 pe1sf:12 kdabl:48 nshuf96b:6"
MIT_SUITES="tauh:3 teps:3 rdo:6 pe1:9 pe1sf:3 kdabl:12 tok:27"
ett_lines() {   # ett_lines <ds> <seed>: every ETT stage-2 line of one cell, longest first
  local ds=$1 s=$2 e=$SF/run_ett_dual.sh k
  k=$(kdw "$ds")
  echo "COND=rd_pop_lif_memd_kd_ntrep KDW=$k SUITE=flif-v1-ett-kdabl $R bash $e $ds 720 $s"
  echo "COND=rd_pop_lif_memd_ntrep SUITE=flif-v1-ett-kdabl $R bash $e $ds 720 $s"
  echo "COND=rd_pop_lif_memd_kd_nshuf KDW=$k SUITE=flif-v1-ett-kdabl $R bash $e $ds 720 $s"
  echo "COND=rd_pop_lif_memd_kd_nml KDW=$k SUITE=flif-v1-ett-kdabl $R bash $e $ds 720 $s"
  echo "COND=rd_pop_lif_memd_tepsl PT=$HT SUITE=flif-v1-ett-teps $R bash $e $ds 720 $s"
  echo "COND=rd_pop_lif_memd PT=$HT SUITE=flif-v1-ett-tauh $R bash $e $ds 720 $s"
  echo "COND=rd_pop_lif_memd PE=1 SUITE=flif-v1-ett-pe1 $R bash $e $ds 720 $s"
  echo "COND=rd_pop_lif_memd_nqu PE=1 SUITE=flif-v1-ett-pe1 $R bash $e $ds 720 $s"
  echo "COND=rd_pop_lif_memd_nml PE=1 SUITE=flif-v1-ett-pe1 $R bash $e $ds 720 $s"
  case $ds in ETTh2|ETTm2) echo "COND=rd_pop_lif_memd_nshuf SUITE=flif-v1-ett-nshuf96b $R bash $e $ds 720 $s" ;; esac
  echo "COND=spkall_lif PE=1 SUITE=flif-v1-ett-pe1sf $R bash $SF/run_ett_mixer.sh $ds 720 $s"
}
queue() {   # queue <stage> <file>
  : > "$2"
  local ds s c
  if [ "$1" = 1 ]; then
    echo "COND=rd_pop_lif_memd SUITE=$GE $R bash $SF/run_ett_dual.sh ETTh1 720 42" >> "$2"
    echo "COND=rd_pop_lif_memd SUITE=$GM bash $RM 42" >> "$2"
    return
  fi
  local T=flif-v1-mitbih-tok
  for s in 42 7 2026; do echo "COND=rd_pop_lif_memd PATCH=8 EPOCHS=90 WU=6 VAL=1 SUITE=$T bash $RM $s"; done >> "$2"
  for s in 42 7 2026; do
    echo "COND=rd_pop_lif_memd PATCH=32 STRIDE=4 LPAD=24 VAL=1 SUITE=$T bash $RM $s"
    echo "COND=rd_pop_lif_memd_nml PATCH=32 STRIDE=4 LPAD=24 VAL=1 SUITE=$T bash $RM $s"
    echo "COND=rd_pop_lif_memd_nqu PATCH=32 STRIDE=4 LPAD=24 VAL=1 SUITE=$T bash $RM $s"
    echo "COND=rd_pop_lif_memd PATCH=8 VAL=1 SUITE=$T bash $RM $s"
    echo "COND=rd_pop_lif_memd PATCH=8 ASM=$AS VAL=1 SUITE=$T bash $RM $s"
  done >> "$2"
  for ds in ETTm1 ETTm2 ETTh1 ETTh2; do for s in 42 7 2026; do ett_lines "$ds" "$s"; done; done >> "$2"
  for s in 42 7 2026; do
    echo "COND=rd_pop_lif_memd_kd_ntrep KDW=$(kdw MITBIH) SUITE=flif-v1-mitbih-kdabl bash $RM $s"
    echo "COND=rd_pop_lif_memd_ntrep SUITE=flif-v1-mitbih-kdabl bash $RM $s"
    echo "COND=rd_pop_lif_memd_kd_nshuf KDW=$(kdw MITBIH) SUITE=flif-v1-mitbih-kdabl bash $RM $s"
    echo "COND=rd_pop_lif_memd_kd_nml KDW=$(kdw MITBIH) SUITE=flif-v1-mitbih-kdabl bash $RM $s"
    echo "COND=rd_pop_lif_memd_tepsl PT=$HT SUITE=flif-v1-mitbih-teps bash $RM $s"
    echo "COND=rd_pop_lif_memd PT=$HT SUITE=flif-v1-mitbih-tauh bash $RM $s"
    echo "COND=rd_pop_lif_memr SUITE=flif-v1-mitbih-rdo bash $RM $s"
    echo "COND=rd_pop_lif_spkd SUITE=flif-v1-mitbih-rdo bash $RM $s"
    echo "COND=rd_pop_lif_memd PE=1 SUITE=flif-v1-mitbih-pe1 bash $RM $s"
    echo "COND=rd_pop_lif_memd_nqu PE=1 SUITE=flif-v1-mitbih-pe1 bash $RM $s"
    echo "COND=rd_pop_lif_memd_nml PE=1 SUITE=flif-v1-mitbih-pe1 bash $RM $s"
    echo "COND=spkall_lif PE=1 SUITE=flif-v1-mitbih-pe1sf bash $RM $s"
    echo "COND=rd_pop_lif_memd VAL=1 SUITE=$T bash $RM $s"
    echo "COND=rd_pop_lif_memd_nml VAL=1 SUITE=$T bash $RM $s"
    echo "COND=rd_pop_lif_memd_nqu VAL=1 SUITE=$T bash $RM $s"
  done >> "$2"
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }; done
say() { echo "[qa13 $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$3" "$1/results/$2/raw.txt" 2>/dev/null); echo "${n:-0}"; }
mkdir -p "$QD" "$F/results"
for x in $ETT_SUITES; do s=flif-v1-ett-${x%%:*}; [ -e "$F/results/$s/raw.txt" ] && { say "STOP: forecasting/results/$s/raw.txt exists"; exit 1; }; done
for x in $MIT_SUITES; do s=flif-v1-mitbih-${x%%:*}; [ -e "$C/results/$s/raw.txt" ] && { say "STOP: classification/results/$s/raw.txt exists"; exit 1; }; done
[ -e "$F/results/$GE/raw.txt" ] && { say "STOP: forecasting/results/$GE/raw.txt exists"; exit 1; }
[ -e "$C/results/$GM/raw.txt" ] && { say "STOP: classification/results/$GM/raw.txt exists"; exit 1; }
clean() { [ -z "$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts)" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  # Codex 12-13 P2-10: an untracked .py / .sh beside the code could be imported or run without being in the recorded sha
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*')
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
for st in 1 2; do
  Q=$QD/qa13-s$st-$TS.txt
  [ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$(case $st in 1) echo 2 ;; 2) echo 189 ;; esac); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  clean
  say "stage $st start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD), DATA $DATA"
  bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
  ok=1
  if [ $st = 1 ]; then L="$F:$GE:1 $C:$GM:1"
  else L=""; for x in $ETT_SUITES; do L="$L $F:flif-v1-ett-${x%%:*}:${x##*:}"; done
    for x in $MIT_SUITES; do L="$L $C:flif-v1-mitbih-${x%%:*}:${x##*:}"; done; fi
  for x in $L; do IFS=: read -r d s w <<<"$x"
    r=$(cnt "$d" "$s" RESULT); k=$(cnt "$d" "$s" SKIP); say "$s: RESULT $r / $w, SKIP $k"; [ "$r" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
  [ $ok = 1 ] || { say "STOP: stage $st incomplete"; exit 1; }
  if [ $st = 1 ]; then
    (cd "$F" && "$PY" -B summarize_qa13.py --gate-only) 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed"; exit 1; }
  fi
  say "stage $st done"
done
# Codex 12-13 P2-10: every row of every suite must pass the judge's audit (schema, ranges, config.pt, weights) before ALL DONE
(cd "$F" && "$PY" -B summarize_qa13_judge.py --grid-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: grid audit failed"; exit 1; }
say "ALL DONE"
