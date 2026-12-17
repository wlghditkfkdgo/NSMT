#!/usr/bin/env bash
# MODI 2026-12-17 (qa20 / E22; user decision 12-17 "우선 (b)를 해보고 결과를 보자"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-17;
#   Codex plan audit AH). Protocol (b) = the original NSMT checkpoint procedure: early stopping with patience 2 (the paper's value for
#   ETTh2 / ETTm2), one validation per epoch (VPE=1), test on the weights of the last epoch (RESULT last_*). Final ETT recipe otherwise.
#   F8 = rd_pop_lif_memd, F8y = F8 + SYNC=1 (SpikF step loss), D8 = spkall_lif (Spikformer(DE)), D8y = D8 + SYNC=1;
#   ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026 / 123 / 1024 = 80 runs (suite flif-v1-ett-qa20orig).
#   precheck  summarize_qa20.py --precheck (stored qa18 gate rows by content hash, data sha256); the code at HEAD differs from
#             d863521f3 only in the registered files
#   stage 1   reproduction gates (2 runs, PATIENCE / VPE unset = the qa18 settings): F8y and D8y ETTh2 H96 seed 42 = the stored
#             flif-v1-ett-qa18sync rows in every field but time_s / sha / dir, else nothing else runs (suite flif-v1-ett-qa20-repro)
#   stage 2   80 runs, one pool (ETTm2 and H720 first)
#   judge     summarize_qa20.py --sha HEAD -> forecasting/results/flif-v1-qa20/
# Run from NSMT/ of a clean detached worktree at the pre-registration commit:
#   tmux new-session -d -s flif_qa20 "bash nsmt_flif_v1/forecasting/scripts/qa20_driver.sh <gpu slots>"
# QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit (check_qa20_cmd.sh). Every line goes to
# forecasting/results/flif-v1-qa20-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL PMODE POP_TAUS PREFIX PT PUSE RB RES RX S SEQ SHA STRIDE SUITE SYNC T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
# slots: see the pre-registration entry for the 1-epoch smoke peak memory with 4 jobs on one GPU; stage 1 runs one job per GPU
GPUS=${1:-0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RD=nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh; RX=nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh
PL=$F/results/flif-v1-qa20-pool.log
GE=flif-v1-ett-qa20-repro; SB=flif-v1-ett-qa20orig
TAG=exp/nsmt-flif-neo-20261217-qa20-prereg
BASE=d863521f3
B=rd_pop_lif_memd; D=spkall_lif
FR="HWD=10 DROP=0.1"; PB="PATIENCE=2 VPE=1"
queue() {   # queue <stage> <file>
  : > "$2"
  local s ds pl
  if [ "$1" = 1 ]; then
    { echo "COND=$B $FR SYNC=1 SUITE=$GE bash $RD ETTh2 96 42"
      echo "COND=$D $FR SYNC=1 SUITE=$GE bash $RX ETTh2 96 42"; } >> "$2"
    return
  fi
  for ds in ETTm2 ETTh2; do
    for pl in 720 96; do
      for s in 42 7 2026 123 1024; do
        echo "COND=$B $FR $PB SUITE=$SB bash $RD $ds $pl $s"
        echo "COND=$B $FR SYNC=1 $PB SUITE=$SB bash $RD $ds $pl $s"
        echo "COND=$D $FR $PB SUITE=$SB bash $RX $ds $pl $s"
        echo "COND=$D $FR SYNC=1 $PB SUITE=$SB bash $RX $ds $pl $s"
      done
    done
  done >> "$2"
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
G1=$(echo "$GPUS" | tr ',' '\n' | awk 'NF && !s[$0]++' | paste -sd,)   # stage 1: one job per GPU
[ -s "$F/dataset/ETT-small/ETTh2.csv" ] && [ -s "$F/dataset/ETT-small/ETTm2.csv" ] || { echo "STOP: forecasting/dataset/ETT-small/ETTh2.csv / ETTm2.csv missing"; exit 1; }
say() { echo "[qa20 $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$2" "$F/results/$1/raw.txt" 2>/dev/null); echo "${n:-0}"; }   # cnt <suite> <prefix>
mkdir -p "$QD" "$F/results"
for s in $GE $SB; do
  [ -e "$F/results/$s/raw.txt" ] && { say "STOP: results/$s/raw.txt exists"; exit 1; }
  [ -e "$F/log/$s" ] && { say "STOP: log/$s exists (earlier run artifacts)"; exit 1; }
done
[ -e "$F/results/flif-v1-qa20" ] && { say "STOP: forecasting/results/flif-v1-qa20 exists"; exit 1; }
clean() { local t u   # a failing git command stops (it is not read as 'no changes')
  t=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || { say "STOP: git status failed"; exit 1; }
  [ -z "$t" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*') || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
[ "$(git rev-parse HEAD)" = "$(git rev-parse -q --verify "$TAG^{commit}")" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) is not the pre-registration tag $TAG"; exit 1; }
SHA=$(git rev-parse --short HEAD)
# code at HEAD = BASE + the registered files only (.py / .sh anywhere under NSMT/)
CH=$(git diff --name-only "$BASE" HEAD -- '*.py' '*.sh') || { say "STOP: git diff failed"; exit 1; }
ALLOW="NSMT/nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh NSMT/nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh NSMT/nsmt_flif_v1/forecasting/scripts/qa20_driver.sh NSMT/nsmt_flif_v1/forecasting/scripts/check_qa20_cmd.sh NSMT/nsmt_flif_v1/forecasting/summarize_qa20.py NSMT/nsmt_flif_v1/forecasting/test_summarize_qa20.py"
for f in $CH; do case " $ALLOW " in *" $f "*) ;; *) say "STOP: $f changed since $BASE (not a registered file)"; exit 1 ;; esac; done
say "code: $BASE + $(echo $CH | wc -w) registered files ($(echo $CH))"
say "data sha256: $(cd "$F/dataset/ETT-small" && sha256sum ETTh2.csv ETTm2.csv | tr '\n' ' ')"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$F" && "$PY" -I -B summarize_qa20.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: precheck failed"; exit 1; }
for st in 1 2; do
  Q=$QD/qa20-s$st-$TS.txt
  [ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$(case $st in 1) echo 2 ;; 2) echo 80 ;; esac); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  clean
  GS=$([ $st = 1 ] && echo "$G1" || echo "$GPUS")
  say "stage $st start: $N jobs, gpus $GS, sha $SHA"
  bash scripts/gpu_pool2.sh "$Q" "$GS" 2>&1 | tee -a "$PL"
  prc=${PIPESTATUS[0]}
  clean
  ok=1
  nf=$(grep -c 'DONE(rc=[1-9]' "$PL"); say "pool rc $prc, jobs with nonzero rc so far: $nf"
  [ "$prc" -eq 0 ] && [ "$nf" -eq 0 ] || ok=0
  if [ $st = 1 ]; then L="$GE:2"; else L="$SB:80"; fi
  for x in $L; do su=${x%%:*}; w=${x##*:}
    n=$(cnt "$su" RESULT); k=$(cnt "$su" SKIP); say "$su: RESULT $n / $w, SKIP $k"; [ "$n" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
  [ $ok = 1 ] || { say "STOP: stage $st incomplete"; exit 1; }
  if [ $st = 1 ]; then
    (cd "$F" && "$PY" -I -B summarize_qa20.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed"; exit 1; }
  fi
  say "stage $st done"
done
(cd "$F" && "$PY" -I -B summarize_qa20.py --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summary / audit failed"; exit 1; }
say "ALL DONE"
