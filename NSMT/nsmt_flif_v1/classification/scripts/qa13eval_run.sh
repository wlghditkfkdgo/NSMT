#!/bin/bash
# MODI 2026-12-13 (pre-registration docs/MODI_PROJECT_LOG.md 2026-12-13 17:00 KST, no-training part 1 of the qa13 requests):
# fillpos_eval.py (request 2) and causal_eval.py (request 4) on every key, sharded over the 4 GPUs next to the qa13 training pool,
# then the summaries. Run from a clean detached worktree of the registering commit (eval_sha = that commit).
# usage: bash nsmt_flif_v1/classification/scripts/qa13eval_run.sh      (env PY optional)
set -u
cd "$(dirname "$0")/.." || exit 1                                   # classification folder
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib
LOG=results/flif-v1-qa13eval-run.log
OUT=log/qa13eval
[ -e "$LOG" ] && { echo "STOP: $LOG exists"; exit 1; }
mkdir -p "$OUT"
say() { echo "[qa13eval $(date '+%F %T')] $*" | tee -a "$LOG"; }
git diff --quiet HEAD -- . ../forecasting ../../scripts || { say "STOP: tracked code differs from HEAD"; exit 1; }
u=$(git -C ../.. ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*')
[ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }
for d in results/flif-v1-mitbih-fillpos results/flif-v1-mitbih-causal ../forecasting/results/flif-v1-ett-fillpos ../forecasting/results/flif-v1-ett-causal; do
  [ -e "$d" ] && { say "STOP: $d exists"; exit 1; }
done
say "start sha $(git rev-parse --short=9 HEAD)"
JOBS=("0 fillpos_eval.py mb 0 3" "1 fillpos_eval.py mb 1 3" "2 fillpos_eval.py mb 2 3"
      "3 causal_eval.py mb 0 3" "0 causal_eval.py mb 1 3" "1 causal_eval.py mb 2 3"
      "2 fillpos_eval.py ett 0 4" "3 fillpos_eval.py ett 1 4" "0 fillpos_eval.py ett 2 4" "1 fillpos_eval.py ett 3 4"
      "2 causal_eval.py ett 0 4" "3 causal_eval.py ett 1 4" "0 causal_eval.py ett 2 4" "1 causal_eval.py ett 3 4")
pids=()
for j in "${JOBS[@]}"; do
  set -- $j
  CUDA_VISIBLE_DEVICES=$1 "$PY" -B "$2" --task "$3" --shard "$4" --nshard "$5" > "$OUT/${2%.py}-$3-shard$4of$5.out" 2>&1 &
  pids+=("$!:${2%.py} $3 shard $4/$5")
  say "launched ${2%.py} $3 shard $4/$5 on gpu $1 (pid $!)"
done
bad=0
for p in "${pids[@]}"; do
  wait "${p%%:*}"; rc=$?
  say "finished ${p#*:} rc=$rc"
  [ "$rc" -eq 0 ] || bad=1
done
[ "$bad" -eq 0 ] || { say "STOP: a shard failed (see $OUT)"; exit 1; }
for s in fillpos_eval causal_eval; do
  for t in mb ett; do
    "$PY" -B "$s.py" --summarize --task "$t" > "$OUT/$s-$t-summary.out" 2>&1 || { say "STOP: summary $s $t failed (see $OUT)"; exit 1; }
    say "summary $s $t done"
  done
done
say "ALL DONE"
