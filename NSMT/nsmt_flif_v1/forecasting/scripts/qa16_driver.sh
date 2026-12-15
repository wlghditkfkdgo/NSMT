#!/usr/bin/env bash
# MODI 2026-12-15 (user request 12-15 20:1x item 1 (가); pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-15; Codex plan audit). MIT-BIH,
# stored protocol (VAL=0, 11 tokens, last-epoch test), pop LIF (나): where the Neocortex state meets the attention, and a position-only
# control. Nothing else is trained.
#   precheck  summarize_qa16.py --precheck: the stored rows the judge reuses load (5 seeds, sha, content hash); the code at HEAD differs
#             from 6de61f99b (the qa15 pool) only in the registered model change and the qa16 judge / test / driver / checker files
#   stage 1   reproduction gates, seed 42 (4 runs): suite flif-v1-mitbih-qa16-repro rd_pop_lif_memd, _nml, _nqu, and suite
#             flif-v1-mitbih-qa16-repro1 rd_pop_lif_memd PE=1 (the runner's tag / stdout name do not carry PE, so the two F gates
#             need separate log folders); the code paths the change touches; each row must equal its stored row in every field but time_s / sha / dir
#             (summarize_qa16.py --gate-only), else nothing else runs
#   stage 2   30 runs, one pool, seeds 42 / 7 / 2026 / 123 / 1024:
#             flif-v1-mitbih-qa16t  (PE=0, 15): _lf (late additive fusion), _lfnml (late fusion, memoryless state), _npos (position-only)
#             flif-v1-mitbih-qa16tb (PE=1, 15): the same with the relative position bias
#   judge     summarize_qa16.py --sha HEAD -> forecasting/results/flif-v1-qa16/
# Run from NSMT/ of a clean detached worktree at the pre-registration commit:
#   tmux new-session -d -s flif_qa16 "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/qa16_driver.sh <gpu slots>"
# QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit (check_qa16_cmd.sh). Every line goes to
# forecasting/results/flif-v1-qa16-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
# 16 slots (4 per GPU): the 1-epoch smoke ran 4 new jobs on one GPU, peak 12,052 MiB of 49,140
GPUS=${1:-0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
PL=$F/results/flif-v1-qa16-pool.log
GM=flif-v1-mitbih-qa16-repro; GMB=flif-v1-mitbih-qa16-repro1; ST=flif-v1-mitbih-qa16t; STB=flif-v1-mitbih-qa16tb
TAG=exp/nsmt-flif-neo-20261215-qa16-prereg
B=rd_pop_lif_memd
SUITES="$ST:15 $STB:15"
queue() {   # queue <stage> <file>
  : > "$2"
  local s c
  if [ "$1" = 1 ]; then
    for c in "$B" "${B}_nml" "${B}_nqu"; do echo "COND=$c SUITE=$GM bash $RM 42"; done >> "$2"
    echo "COND=$B PE=1 SUITE=$GMB bash $RM 42" >> "$2"      # own suite: the tag / stdout name do not carry PE
    return
  fi
  for s in 42 7 2026 123 1024; do                         # the state-carrying runs first (longer)
    for c in ${B}_lf ${B}_lfnml ${B}_npos; do
      echo "COND=$c PE=1 SUITE=$STB bash $RM $s"
      echo "COND=$c SUITE=$ST bash $RM $s"
    done
  done >> "$2"
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }; done
say() { echo "[qa16 $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$2" "$C/results/$1/raw.txt" 2>/dev/null); echo "${n:-0}"; }
mkdir -p "$QD" "$F/results"
for s in $GM $GMB $ST $STB; do
  [ -e "$C/results/$s/raw.txt" ] && { say "STOP: classification/results/$s/raw.txt exists"; exit 1; }
  [ -e "$C/log/$s" ] && { say "STOP: classification/log/$s exists (earlier run artifacts)"; exit 1; }
done
[ -e "$F/results/flif-v1-qa16" ] && { say "STOP: forecasting/results/flif-v1-qa16 exists"; exit 1; }
clean() { [ -z "$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts)" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*')
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
[ "$(git rev-parse HEAD)" = "$(git rev-parse -q --verify "$TAG^{commit}")" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) is not the pre-registration tag $TAG"; exit 1; }
SHA=$(git rev-parse --short HEAD)
say "data sha256: $(cd "$DATA" && sha256sum 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv | tr '\n' ' ')"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$F" && "$PY" -B summarize_qa16.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: precheck failed"; exit 1; }
for st in 1 2; do
  Q=$QD/qa16-s$st-$TS.txt
  [ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$(case $st in 1) echo 4 ;; 2) echo 30 ;; esac); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  clean
  say "stage $st start: $N jobs, gpus $GPUS, sha $SHA, DATA $DATA"
  bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
  clean
  ok=1
  if [ $st = 1 ]; then L="$GM:3 $GMB:1"; else L="$SUITES"; fi
  for x in $L; do su=${x%%:*}; w=${x##*:}
    r=$(cnt "$su" RESULT); k=$(cnt "$su" SKIP); say "$su: RESULT $r / $w, SKIP $k"; [ "$r" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
  [ $ok = 1 ] || { say "STOP: stage $st incomplete"; exit 1; }
  if [ $st = 1 ]; then
    (cd "$F" && "$PY" -B summarize_qa16.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed"; exit 1; }
  fi
  say "stage $st done"
done
(cd "$F" && "$PY" -B summarize_qa16.py --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summary / audit failed"; exit 1; }
say "ALL DONE"
