#!/usr/bin/env bash
# MODI 2026-12-16 (user request 12-16 afternoon items 1 and 3; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-16; Codex plan audit AC).
#   PS  patch 32 with more tokens: ETT input 96, final recipe (HWD=10, DROP=0.1, bias off), F (rd_pop_lif_memd) and D (spkall_lif) at
#       patch 32 / stride 16 (default path, 6 tokens), 8 (10), 4 (18), 2 (34), 1 (66) x ETTh2 / ETTm2 x H96 / H720 x 3 seeds (120 runs),
#       against the stored P8 / S4 rows (F8, D8) and beside the stored qa17 P32 / S32 rows
#   SY  SpikF's temporal synchronization alone (SYNC=1 = --step_loss 1) on P8 / S4: F and D x the same 4 cells x 3 seeds (24 runs)
#   precheck  summarize_qa18.py --precheck: the stored rows the judge reuses load (seeds, sha, content hash), the config manifest is
#             well-formed, the code at HEAD differs from 9565bfd18 only in the registered change
#   stage 1   reproduction gates, seed 42 (3 runs, one per GPU; each row = its stored row in every field but time_s / sha / dir, else
#             nothing else runs): flif-v1-ett-qa18-repro  F8 ETTh2 H96 (stored flif-v1-ett-hdrop0.1h96), D8 ETTh2 H96
#             (flif-v1-ett-qa17p32), F32 / S32 ETTh2 H96 (flif-v1-ett-qa17p32)
#   stage 2   144 runs, one pool, seeds 42 / 7 / 2026 (most tokens and ETTm2 first): flif-v1-ett-qa18pstr 120, flif-v1-ett-qa18sync 24
#   judge     summarize_qa18.py --sha HEAD -> forecasting/results/flif-v1-qa18/
# Run from NSMT/ of a clean detached worktree at the pre-registration commit:
#   tmux new-session -d -s flif_qa18 "bash nsmt_flif_v1/forecasting/scripts/qa18_driver.sh <gpu slots>"
# QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit (check_qa18_cmd.sh). Every line goes to
# forecasting/results/flif-v1-qa18-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL PMODE POP_TAUS PREFIX PT PUSE RB RES RX S SEQ SHA STRIDE SUITE SYNC T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
# slots: see the pre-registration entry for the 1-epoch smoke peak memory with 4 jobs on one GPU; stage 1 runs one job per GPU
GPUS=${1:-0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RD=nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh; RX=nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh
PL=$F/results/flif-v1-qa18-pool.log
GE=flif-v1-ett-qa18-repro; SPS=flif-v1-ett-qa18pstr; SSY=flif-v1-ett-qa18sync
TAG=exp/nsmt-flif-neo-20261216-qa18-prereg
B=rd_pop_lif_memd; D=spkall_lif
FR="HWD=10 DROP=0.1"
pst() { [ "$1" = 16 ] && echo "PATCH=32" || echo "PATCH=32 STRIDE=$1"; }   # stride 16 = patch // 2: the runner's default path
queue() {   # queue <stage> <file>
  : > "$2"
  local s c ds pl st
  if [ "$1" = 1 ]; then
    { echo "COND=$B $FR SUITE=$GE bash $RD ETTh2 96 42"
      echo "COND=$D $FR SUITE=$GE bash $RX ETTh2 96 42"
      echo "COND=$B $FR PATCH=32 STRIDE=32 SUITE=$GE bash $RD ETTh2 96 42"; } >> "$2"
    return
  fi
  for st in 1 2; do                                        # most tokens first, ETTm2 before ETTh2
    for ds in ETTm2 ETTh2; do
      for s in 42 7 2026; do
        for pl in 720 96; do
          echo "COND=$B $FR $(pst $st) SUITE=$SPS bash $RD $ds $pl $s"
          echo "COND=$D $FR $(pst $st) SUITE=$SPS bash $RX $ds $pl $s"
        done
      done
    done
  done >> "$2"
  for ds in ETTm2 ETTh2; do
    for s in 42 7 2026; do
      for pl in 720 96; do
        for st in 4 8 16; do
          echo "COND=$B $FR $(pst $st) SUITE=$SPS bash $RD $ds $pl $s"
          echo "COND=$D $FR $(pst $st) SUITE=$SPS bash $RX $ds $pl $s"
        done
        echo "COND=$B $FR SYNC=1 SUITE=$SSY bash $RD $ds $pl $s"
        echo "COND=$D $FR SYNC=1 SUITE=$SSY bash $RX $ds $pl $s"
      done
    done
  done >> "$2"
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
G1=$(echo "$GPUS" | tr ',' '\n' | awk 'NF && !s[$0]++' | paste -sd,)   # stage 1: one job per GPU
[ -s "$F/dataset/ETT-small/ETTh2.csv" ] && [ -s "$F/dataset/ETT-small/ETTm2.csv" ] || { echo "STOP: forecasting/dataset/ETT-small/ETTh2.csv / ETTm2.csv missing"; exit 1; }
say() { echo "[qa18 $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$2" "$F/results/$1/raw.txt" 2>/dev/null); echo "${n:-0}"; }   # cnt <suite> <prefix>
mkdir -p "$QD" "$F/results"
for s in $GE $SPS $SSY; do
  [ -e "$F/results/$s/raw.txt" ] && { say "STOP: results/$s/raw.txt exists"; exit 1; }
  [ -e "$F/log/$s" ] && { say "STOP: log/$s exists (earlier run artifacts)"; exit 1; }
done
[ -e "$F/results/flif-v1-qa18" ] && { say "STOP: forecasting/results/flif-v1-qa18 exists"; exit 1; }
clean() { local t u   # a failing git command stops (it is not read as 'no changes')
  t=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || { say "STOP: git status failed"; exit 1; }
  [ -z "$t" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*') || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
[ "$(git rev-parse HEAD)" = "$(git rev-parse -q --verify "$TAG^{commit}")" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) is not the pre-registration tag $TAG"; exit 1; }
SHA=$(git rev-parse --short HEAD)
say "data sha256: $(cd "$F/dataset/ETT-small" && sha256sum ETTh2.csv ETTm2.csv | tr '\n' ' ')"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$F" && "$PY" -B summarize_qa18.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: precheck failed"; exit 1; }
for st in 1 2; do
  Q=$QD/qa18-s$st-$TS.txt
  [ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$(case $st in 1) echo 3 ;; 2) echo 144 ;; esac); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  clean
  GS=$([ $st = 1 ] && echo "$G1" || echo "$GPUS")
  say "stage $st start: $N jobs, gpus $GS, sha $SHA"
  bash scripts/gpu_pool2.sh "$Q" "$GS" 2>&1 | tee -a "$PL"
  prc=${PIPESTATUS[0]}
  clean
  ok=1
  nf=$(grep -c 'DONE(rc=[1-9]' "$PL"); say "pool rc $prc, jobs with nonzero rc so far: $nf"
  [ "$prc" -eq 0 ] && [ "$nf" -eq 0 ] || ok=0
  if [ $st = 1 ]; then L="$GE:3"; else L="$SPS:120 $SSY:24"; fi
  for x in $L; do su=${x%%:*}; w=${x##*:}
    n=$(cnt "$su" RESULT); k=$(cnt "$su" SKIP); say "$su: RESULT $n / $w, SKIP $k"; [ "$n" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
  [ $ok = 1 ] || { say "STOP: stage $st incomplete"; exit 1; }
  if [ $st = 1 ]; then
    (cd "$F" && "$PY" -B summarize_qa18.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
    [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed"; exit 1; }
  fi
  say "stage $st done"
done
(cd "$F" && "$PY" -B summarize_qa18.py --sha "$SHA") 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summary / audit failed"; exit 1; }
say "ALL DONE"
