#!/usr/bin/env bash
# MODI 2026-12-10 (user request 12-10 item 6, "Exp A: 그렇다면 Neocortex만 제거하는 ablation에서 query layer의 입력이 'memberane
# potential' 혹은 'continuous emb'이어야 한다는 것이지? 이부분에 대해서도 실험을 진행해서 기존의 Neo 제거(즉, Spikformer(DE)) 실험과
# 어떻게 양상이 달라지는지 점검해줘."; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-10): condition U (rd_pop_lif_memd_nqu =
# Neocortex removed, memd query = q_bn(u0)) and the missing memoryless controls M (rd_pop_lif_memd_nml), next to the stored full model
# F (rd_pop_lif_memd) and Spikformer(DE) D (spkall_lif). ETT: the main recipe (HWD=10 DROP=0.1, patch 8 / stride 4), H720, seeds 42 /
# 7 / 2026; MIT-BIH: the stored protocol (patch 32 / stride 16, lr 0.01, 30 epochs, no head regularisation).
#   stage 1, reproduction gates (8 runs, one pool), every line seed 42; each must equal its stored row in every field but time_s / sha / dir:
#     ETT, ETTh1 H720 (input 96 in suite flif-v1-ett-nqu-repro, input 336 in flif-v1-ett-nqu-repro336: the runners do not put SEQ in
#     the stdout name, so the two lengths must not share a suite):
#       G1 F input 96   (stored flif-v1-ett-hdrop0.1)     G2 F SEQ=336 (stored flif-v1-ett-hd01-full336)
#       G3 D input 96   (stored flif-v1-ett-hd01-wo96)    G4 D SEQ=336 (stored flif-v1-ett-hd01-wo336)
#       G5 M input 96   (stored flif-v1-ett-ordctl)
#     MIT-BIH suite flif-v1-mitbih-nqu-repro: G6 F (stored flif-v1-mitbih-rd), G7 D (flif-v1-mitbih-r1), G8 M (flif-v1-mitbih-ctl)
#     -> stops unless RESULT 3 / 2 / 3 and SKIP 0, then summarize_nqu.py --gate-only must pass, else nothing else runs.
#   stage 2 (45 runs, one pool, longest first):
#     flif-v1-ett-nml336  M SEQ=336, H720 x ETTh1 / ETTh2 / ETTm1 / ETTm2                12
#     flif-v1-ett-nqu336  U SEQ=336, H720 x 4 datasets                                   12
#     flif-v1-ett-nml96b  M input 96, H720 x ETTh2 / ETTm2 (ETTh1 / ETTm1: stored ordctl)  6
#     flif-v1-ett-nqu96   U input 96, H720 x 4 datasets                                   12
#     flif-v1-mitbih-nqu  U MIT-BIH                                                         3
#     -> stops unless every suite has its RESULT count and SKIP 0, then summarize_nqu.py.
# Run from NSMT/ of the worktree that holds the pre-registration commit:
#   tmux new-session -d -s flif_nqu "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/nqu_driver.sh <gpu slots>"
# QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit (for check_nqu_cmd.sh). Every line goes to
# forecasting/results/flif-v1-nqu-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
SF=nsmt_flif_v1/forecasting/scripts; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; PL=$F/results/flif-v1-nqu-pool.log
GE=flif-v1-ett-nqu-repro; GE3=flif-v1-ett-nqu-repro336; GM=flif-v1-mitbih-nqu-repro
M3=flif-v1-ett-nml336; U3=flif-v1-ett-nqu336; M9=flif-v1-ett-nml96b; U9=flif-v1-ett-nqu96; UM=flif-v1-mitbih-nqu
R="HWD=10 DROP=0.1"
queue() {   # queue <stage> <file>
  : > "$2"
  if [ "$1" = 1 ]; then
    echo "COND=rd_pop_lif_memd SUITE=$GE $R bash $SF/run_ett_dual.sh ETTh1 720 42" >> "$2"
    echo "COND=rd_pop_lif_memd SUITE=$GE3 $R SEQ=336 bash $SF/run_ett_dual.sh ETTh1 720 42" >> "$2"
    echo "COND=spkall_lif SUITE=$GE $R bash $SF/run_ett_mixer.sh ETTh1 720 42" >> "$2"
    echo "COND=spkall_lif SUITE=$GE3 $R SEQ=336 bash $SF/run_ett_mixer.sh ETTh1 720 42" >> "$2"
    echo "COND=rd_pop_lif_memd_nml SUITE=$GE $R bash $SF/run_ett_dual.sh ETTh1 720 42" >> "$2"
    for c in rd_pop_lif_memd spkall_lif rd_pop_lif_memd_nml; do echo "COND=$c SUITE=$GM bash $RM 42" >> "$2"; done
  else
    local ds s
    # longest first (stored times: pop LIF (나) ETTm1 input 336 about 2 h; U runs no Neocortex)
    for ds in ETTm1 ETTm2 ETTh2 ETTh1; do for s in 42 7 2026; do
      echo "COND=rd_pop_lif_memd_nml SUITE=$M3 $R SEQ=336 bash $SF/run_ett_dual.sh $ds 720 $s" >> "$2"; done; done
    for ds in ETTm1 ETTm2 ETTh2 ETTh1; do for s in 42 7 2026; do
      echo "COND=rd_pop_lif_memd_nqu SUITE=$U3 $R SEQ=336 bash $SF/run_ett_dual.sh $ds 720 $s" >> "$2"; done; done
    for s in 42 7 2026; do echo "COND=rd_pop_lif_memd_nqu SUITE=$UM bash $RM $s" >> "$2"; done
    for ds in ETTm2 ETTh2; do for s in 42 7 2026; do
      echo "COND=rd_pop_lif_memd_nml SUITE=$M9 $R bash $SF/run_ett_dual.sh $ds 720 $s" >> "$2"; done; done
    for ds in ETTm1 ETTm2 ETTh2 ETTh1; do for s in 42 7 2026; do
      echo "COND=rd_pop_lif_memd_nqu SUITE=$U9 $R bash $SF/run_ett_dual.sh $ds 720 $s" >> "$2"; done; done
  fi
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }; done
say() { echo "[nqu $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$3" "$1/results/$2/raw.txt" 2>/dev/null); echo "${n:-0}"; }
mkdir -p "$QD"
for s in $GE $GE3 $M3 $U3 $M9 $U9; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: forecasting/results/$s/raw.txt exists"; exit 1; }; done
for s in $GM $UM; do [ -e "$C/results/$s/raw.txt" ] && { say "STOP: classification/results/$s/raw.txt exists"; exit 1; }; done
for st in 1 2; do
  Q=$QD/nqu-s$st-$TS.txt
  [ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$([ $st = 1 ] && echo 8 || echo 45); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  say "stage $st start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD), DATA $DATA"
  bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
  ok=1
  if [ $st = 1 ]; then L="$F:$GE:3 $F:$GE3:2 $C:$GM:3"; else L="$F:$M3:12 $F:$U3:12 $F:$M9:6 $F:$U9:12 $C:$UM:3"; fi
  for x in $L; do IFS=: read -r d s w <<<"$x"
    r=$(cnt "$d" "$s" RESULT); k=$(cnt "$d" "$s" SKIP); say "$s: RESULT $r / $w, SKIP $k"; [ "$r" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
  [ $ok = 1 ] || { say "STOP: stage $st incomplete, no summary"; exit 1; }
  if [ $st = 1 ]; then
    (cd "$F" && "$PY" -B summarize_nqu.py --gate-only) 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed"; exit 1; }
  else
    (cd "$F" && "$PY" -B summarize_nqu.py) 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_nqu.py failed"; exit 1; }
  fi
  say "stage $st done"
done
say "ALL DONE"
