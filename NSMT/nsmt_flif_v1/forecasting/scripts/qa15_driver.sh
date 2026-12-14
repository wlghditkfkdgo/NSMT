#!/usr/bin/env bash
# MODI 2026-12-15 (user request 12-15 items 4 and 5; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-15; Codex plan audit P). MIT-BIH,
# pop LIF (나) (rd_pop_lif_memd) and its controls; nothing else is trained.
#   precheck  summarize_qa15.py --precheck: the stored rows the judge reuses load (seeds, sha, finite); the training code at HEAD equals
#             6ea4f79c1 (the qa13 pool) apart from the listed non-training files and the runner's STRIDE rule (check_qa15_cmd.sh)
#   stage 1   reproduction gates, seed 42, suite flif-v1-mitbih-qa15-repro (7 runs): the stored-protocol model and each stored control
#             (rd_pop_lif_memd, _nml, _nshuf, _nqu, _ntrep, spkall_lif; VAL=0) and the validation-stage 11-token model (VAL=1); each row
#             must equal its stored row in every field but time_s / sha / dir (summarize_qa15.py --gate-only), else nothing else runs
#   stage 2   93 runs, one pool, longest first
#     part A  validation stage (VAL=1: fold 0 of the training file held out; the test file is still scored, not used to choose), seeds
#             42 / 7 / 2026, the 24 token end points 7, 15, ..., 191:
#               c8  = PATCH=8  STRIDE=8           (8 samples per token, no overlap)
#               c16 = PATCH=16 STRIDE=8 LPAD=8    (16 samples per token, 50 % overlap)
#               c32 = PATCH=32 STRIDE=8 LPAD=24   (32 samples per token, 75 % overlap)
#             flif-v1-mitbih-qa15v  (PE=0, 33): c8 / c32 x {model, _nml, _nqu, _nshuf, spkall_lif}, c16 x model
#             flif-v1-mitbih-qa15vb (PE=1, 30): c8 / c32 x {model, _nml, _nqu, _nshuf, spkall_lif}
#             (spkall_lif = Spikformer(DE) on the same tokens: added after Codex design discussion N)
#     part B  stored protocol (VAL=0, 11 tokens, last-epoch test):
#             flif-v1-mitbih-qa15t  (PE=0, 12): {model, _nml, _nshuf, _nqu, _ntrep, spkall_lif} x seeds 123 / 1024
#             flif-v1-mitbih-qa15tb (PE=1, 18): {_nshuf, _ntrep} x seeds 42 / 7 / 2026 / 123 / 1024; {model, _nml, _nqu, spkall_lif} x 123 / 1024
#   judge     summarize_qa15.py --sha HEAD -> forecasting/results/flif-v1-qa15/
# Run from NSMT/ of a clean detached worktree at the pre-registration commit:
#   tmux new-session -d -s flif_qa15 "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/qa15_driver.sh <gpu slots>"
# QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit (check_qa15_cmd.sh). Every line goes to
# forecasting/results/flif-v1-qa15-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
GPUS=${1:-0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
PL=$F/results/flif-v1-qa15-pool.log
GM=flif-v1-mitbih-qa15-repro; SV=flif-v1-mitbih-qa15v; SVB=flif-v1-mitbih-qa15vb; ST=flif-v1-mitbih-qa15t; STB=flif-v1-mitbih-qa15tb
TAG=exp/nsmt-flif-neo-20261215-qa15-prereg
B=rd_pop_lif_memd
C8="PATCH=8 STRIDE=8"; C16="PATCH=16 STRIDE=8 LPAD=8"; C32="PATCH=32 STRIDE=8 LPAD=24"
SUITES="$SV:33 $SVB:30 $ST:12 $STB:18"
queue() {   # queue <stage> <file>
  : > "$2"
  local s c x
  if [ "$1" = 1 ]; then
    for c in ${B}_ntrep $B ${B}_nshuf ${B}_nml ${B}_nqu spkall_lif; do echo "COND=$c SUITE=$GM bash $RM 42"; done >> "$2"
    echo "COND=$B VAL=1 SUITE=$GM bash $RM 42" >> "$2"
    return
  fi
  for s in 42 7 2026; do                                  # part A, the token-by-token runs first (the longest)
    for x in "$C32" "$C8"; do
      echo "COND=$B $x PE=1 VAL=1 SUITE=$SVB bash $RM $s"
      echo "COND=${B}_nshuf $x PE=1 VAL=1 SUITE=$SVB bash $RM $s"
      echo "COND=$B $x VAL=1 SUITE=$SV bash $RM $s"
      echo "COND=${B}_nshuf $x VAL=1 SUITE=$SV bash $RM $s"
    done
    echo "COND=$B $C16 VAL=1 SUITE=$SV bash $RM $s"
  done >> "$2"
  for s in 42 7 2026 123 1024; do                         # part B (b): bias on, order-shuffled / per-token repeat
    echo "COND=${B}_ntrep PE=1 SUITE=$STB bash $RM $s"
    echo "COND=${B}_nshuf PE=1 SUITE=$STB bash $RM $s"
  done >> "$2"
  for s in 123 1024; do                                   # part B (c): seeds 123 / 1024
    echo "COND=${B}_ntrep SUITE=$ST bash $RM $s"
    echo "COND=$B PE=1 SUITE=$STB bash $RM $s"
    echo "COND=$B SUITE=$ST bash $RM $s"
    echo "COND=${B}_nshuf SUITE=$ST bash $RM $s"
    for c in ${B}_nml ${B}_nqu spkall_lif; do
      echo "COND=$c PE=1 SUITE=$STB bash $RM $s"
      echo "COND=$c SUITE=$ST bash $RM $s"
    done
  done >> "$2"
  for s in 42 7 2026; do                                  # part A, the controls without token-to-token state (shorter)
    for x in "$C32" "$C8"; do for c in ${B}_nml ${B}_nqu spkall_lif; do
      echo "COND=$c $x PE=1 VAL=1 SUITE=$SVB bash $RM $s"
      echo "COND=$c $x VAL=1 SUITE=$SV bash $RM $s"
    done; done
  done >> "$2"
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }; done
say() { echo "[qa15 $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$2" "$C/results/$1/raw.txt" 2>/dev/null); echo "${n:-0}"; }
mkdir -p "$QD" "$F/results"
for s in $GM $SV $SVB $ST $STB; do
  [ -e "$C/results/$s/raw.txt" ] && { say "STOP: classification/results/$s/raw.txt exists"; exit 1; }
  [ -e "$C/log/$s" ] && { say "STOP: classification/log/$s exists (earlier run artifacts)"; exit 1; }
done
[ -e "$F/results/flif-v1-qa15" ] && { say "STOP: forecasting/results/flif-v1-qa15 exists"; exit 1; }
clean() { [ -z "$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts)" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*')
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
[ "$(git rev-parse HEAD)" = "$(git rev-parse -q --verify "$TAG^{commit}")" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) is not the pre-registration tag $TAG"; exit 1; }
SHA=$(git rev-parse --short HEAD)
say "data sha256: $(cd "$DATA" && sha256sum 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv | tr '\n' ' ')"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$F" && "$PY" -B summarize_qa15.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: precheck failed"; exit 1; }
for st in 1 2; do
  Q=$QD/qa15-s$st-$TS.txt
  [ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$(case $st in 1) echo 7 ;; 2) echo 93 ;; esac); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  clean
  say "stage $st start: $N jobs, gpus $GPUS, sha $SHA, DATA $DATA"
  bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
  clean
  ok=1
  if [ $st = 1 ]; then L="$GM:7"; else L="$SUITES"; fi
  for x in $L; do su=${x%%:*}; w=${x##*:}
    r=$(cnt "$su" RESULT); k=$(cnt "$su" SKIP); say "$su: RESULT $r / $w, SKIP $k"; [ "$r" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
  [ $ok = 1 ] || { say "STOP: stage $st incomplete"; exit 1; }
  if [ $st = 1 ]; then
    (cd "$F" && "$PY" -B summarize_qa15.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed"; exit 1; }
  fi
  say "stage $st done"
done
(cd "$F" && "$PY" -B summarize_qa15.py --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summary / audit failed"; exit 1; }
say "ALL DONE"
