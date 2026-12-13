#!/bin/bash
# MODI 2026-12-13 (post-training diagnostics of the qa13 requests; pre-registered separately in docs/MODI_PROJECT_LOG.md before it runs):
# qa13_diag.py parts readout / pe / tok / teps / kd (report only, no verdicts) over the judge's audited selection of stored + qa13 runs,
# each part sharded over the 4 GPUs, then the summaries. Run from a clean detached worktree of the registering commit (eval_sha = that
# commit), AFTER the qa13 training pool has printed ALL DONE.
# usage (NSMT folder): RES=<forecasting results root> CLS=<classification results root> bash nsmt_flif_v1/classification/scripts/qa13diag_run.sh
#        (env PY optional; RES / CLS are the roots holding the pool's raw.txt files and run folders, read only)
set -u
: "${RES:?set RES (forecasting results root)}"
: "${CLS:?set CLS (classification results root)}"
# Codex I P3: RES / CLS resolved to absolute paths BEFORE the cd below (a relative path would otherwise point elsewhere)
[ -d "$RES" ] && [ -d "$CLS" ] || { echo "STOP: RES or CLS is not a directory"; exit 1; }
RES=$(realpath -e "$RES") && CLS=$(realpath -e "$CLS") || { echo "STOP: RES / CLS not resolvable"; exit 1; }
cd "$(dirname "$0")/.." || exit 1                                   # classification folder
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib
LOG=results/flif-v1-qa13diag-run.log
OUT=log/qa13diag
OUTD=../forecasting/results/flif-v1-qa13-diag
[ -e "$LOG" ] && { echo "STOP: $LOG exists"; exit 1; }
[ -e "$OUTD" ] && { echo "STOP: $OUTD exists"; exit 1; }
mkdir -p log || exit 1
mkdir "$OUT" || { echo "STOP: $OUT exists (another run or an earlier one; Codex I P3 lock)"; exit 1; }
say() { echo "[qa13diag $(date '+%F %T')] $*" | tee -a "$LOG"; }
git diff --quiet HEAD -- . ../forecasting ../../scripts || { say "STOP: tracked code differs from HEAD"; exit 1; }
u=$(git -C ../.. ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*')
[ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }
say "start sha $(git rev-parse --short=9 HEAD) RES=$RES CLS=$CLS"
PARTS=(readout pe tok teps kd)
NS=4
pids=()
for p in "${PARTS[@]}"; do
  for i in $(seq 0 $((NS - 1))); do
    CUDA_VISIBLE_DEVICES=$i "$PY" -B qa13_diag.py --part "$p" --shard "$i" --nshard "$NS" --res "$RES" --cls "$CLS" \
      > "$OUT/$p-shard${i}of$NS.out" 2>&1 &
    pids+=("$!:$p shard $i/$NS")
    say "launched $p shard $i/$NS on gpu $i (pid $!)"
  done
done
bad=0
for q in "${pids[@]}"; do
  wait "${q%%:*}"; rc=$?
  say "finished ${q#*:} rc=$rc"
  [ "$rc" -eq 0 ] || bad=1
done
[ "$bad" -eq 0 ] || { say "STOP: a shard failed (see $OUT)"; exit 1; }
for p in "${PARTS[@]}"; do
  "$PY" -B qa13_diag.py --summarize --part "$p" --res "$RES" --cls "$CLS" > "$OUT/$p-summary.out" 2>&1 \
    || { say "STOP: summary $p failed (see $OUT)"; exit 1; }
  say "summary $p done"
done
say "ALL DONE"
