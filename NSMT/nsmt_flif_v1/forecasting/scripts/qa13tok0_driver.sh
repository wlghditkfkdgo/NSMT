#!/usr/bin/env bash
# MODI 2026-12-14 (user request 12-12 item 6; the registered next stage of pre-registration 6ea4f79c1: the qa13 judge named lp as the
# item-6 retrain). Pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-14; Codex plan audit K fixes. MIT-BIH on the stored protocol
# (VAL=0: the whole training file, 30 epochs, last-epoch test macro-F1):
#   precheck  summarize_qa13_tok0.py --precheck: the qa13 judge builds and names lp; the training code at HEAD = 6ea4f79c1 (git)
#   stage 1   reproduction gate (Codex K item 6): rd_pop_lif_memd seed 42 at 11 tokens, suite flif-v1-mitbih-tok0-repro, then
#             summarize_qa13_tok0.py --gate-only (every field but time_s / sha / dir = the stored flif-v1-mitbih-rd row)
#   stage 2   9 runs, seeds 42 / 7 / 2026, suite flif-v1-mitbih-tok0:
#               rd_pop_lif_memd      PATCH=32 STRIDE=4 LPAD=24   (46 token end points as patch 8 / stride 4, each token the last 32 samples)
#               rd_pop_lif_memd_nml  PATCH=32 STRIDE=4 LPAD=24   (memoryless control)
#               rd_pop_lif_memd_nqu  PATCH=32 STRIDE=4 LPAD=24   (Neocortex removed)
#   judge     summarize_qa13_tok0.py --sha HEAD -> forecasting/results/flif-v1-qa13-tok0/
# Run from NSMT/ of a clean detached worktree at the pre-registration commit:
#   tmux new-session -d -s flif_tok0 "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/qa13tok0_driver.sh <gpu slots>"
# QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit. Every line goes to forecasting/results/flif-v1-qa13tok0-pool.log
# (local). No commits and no code edits in this checkout while it runs.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
GPUS=${1:-0,1,2,3,0,1,2,3,0}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
PL=$F/results/flif-v1-qa13tok0-pool.log
T=flif-v1-mitbih-tok0; GM0=flif-v1-mitbih-tok0-repro
TAG=exp/nsmt-flif-neo-20261214-qa13tok0-prereg
queue() {   # queue <stage> <file>
  : > "$2"
  local s
  if [ "$1" = 1 ]; then echo "COND=rd_pop_lif_memd SUITE=$GM0 bash $RM 42" >> "$2"; return; fi
  for s in 42 7 2026; do echo "COND=rd_pop_lif_memd PATCH=32 STRIDE=4 LPAD=24 VAL=0 SUITE=$T bash $RM $s"; done >> "$2"
  for s in 42 7 2026; do
    echo "COND=rd_pop_lif_memd_nml PATCH=32 STRIDE=4 LPAD=24 VAL=0 SUITE=$T bash $RM $s"
    echo "COND=rd_pop_lif_memd_nqu PATCH=32 STRIDE=4 LPAD=24 VAL=0 SUITE=$T bash $RM $s"
  done >> "$2"
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }; done
say() { echo "[tok0 $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$2" "$C/results/$1/raw.txt" 2>/dev/null); echo "${n:-0}"; }
mkdir -p "$QD" "$F/results"
for s in $T $GM0; do
  [ -e "$C/results/$s/raw.txt" ] && { say "STOP: classification/results/$s/raw.txt exists"; exit 1; }
  [ -e "$C/log/$s" ] && { say "STOP: classification/log/$s exists (earlier run artifacts; Codex K P2-7)"; exit 1; }
done
[ -e "$F/results/flif-v1-qa13-tok0" ] && { say "STOP: forecasting/results/flif-v1-qa13-tok0 exists"; exit 1; }
clean() { [ -z "$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts)" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*')
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
[ "$(git rev-parse HEAD)" = "$(git rev-parse -q --verify "$TAG^{commit}")" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) is not the pre-registration tag $TAG"; exit 1; }
SHA=$(git rev-parse --short HEAD)
# environment record (Codex K item 6): data files, python / torch / CUDA, GPU driver
say "data sha256: $(cd "$DATA" && sha256sum 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv | tr '\n' ' ')"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$F" && "$PY" -B summarize_qa13_tok0.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: precheck failed"; exit 1; }
for st in 1 2; do
  Q=$QD/qa13tok0-s$st-$TS.txt
  [ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$(case $st in 1) echo 1 ;; 2) echo 9 ;; esac); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  clean
  say "stage $st start: $N jobs, gpus $GPUS, sha $SHA, DATA $DATA"
  bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
  clean
  su=$( [ $st = 1 ] && echo $GM0 || echo $T )
  r=$(cnt "$su" RESULT); k=$(cnt "$su" SKIP); say "$su: RESULT $r / $W, SKIP $k"
  [ "$r" -eq "$W" ] && [ "$k" -eq 0 ] || { say "STOP: stage $st incomplete"; exit 1; }
  if [ $st = 1 ]; then
    (cd "$F" && "$PY" -B summarize_qa13_tok0.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed"; exit 1; }
  fi
  say "stage $st done"
done
(cd "$F" && "$PY" -B summarize_qa13_tok0.py --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summary / audit failed"; exit 1; }
say "ALL DONE"
