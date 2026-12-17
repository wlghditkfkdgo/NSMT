#!/usr/bin/env bash
# MODI 2026-12-17 (qa19, user request 12-17 item 2; pre-registered in docs/MODI_PROJECT_LOG.md; revised after Codex AF): the K/V-fixed,
# norm-controlled query intervention on the 20 stored MIT-BIH checkpoints (qint_eval.py), 4 shards on GPUs 0-3, then the summary.
# No training. Stops unless HEAD is the registration tag's commit and no .py / .sh file below the classification folder is uncommitted.
# usage (NSMT folder): bash nsmt_flif_v1/classification/scripts/qa19_qint_run.sh      (env PY optional; console logs go to $LOGD, local)
set -u
TAG=exp/nsmt-flif-neo-20261217-qa19-prereg
cd "$(dirname "$0")/.." || { echo "STOP: cd failed" >&2; exit 1; }
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
LOGD=${LOGD:-log/flif-v1-mitbih-qint}
mkdir -p "$LOGD" || { echo "STOP: mkdir $LOGD failed" >&2; exit 1; }
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGD/driver.log"; }
[ -e results/flif-v1-mitbih-qint ] && { say "STOP: results/flif-v1-mitbih-qint exists"; exit 1; }
head=$(git rev-parse HEAD) || { say "STOP: git rev-parse HEAD failed"; exit 1; }
tagc=$(git rev-parse "$TAG^{commit}") || { say "STOP: tag $TAG not found"; exit 1; }
[ "$head" = "$tagc" ] || { say "STOP: HEAD $head is not the registration tag $TAG ($tagc)"; exit 1; }
dirty=$(git status --porcelain --untracked-files=all -- . | grep -E '\.(py|sh)$')
[ -z "$dirty" ] || { say "STOP: uncommitted code: $dirty"; exit 1; }
say "code: HEAD = $TAG = ${head:0:9}, no uncommitted .py / .sh"
"$PY" -I -B test_qint_eval.py > "$LOGD/test.out" 2>&1 || { say "STOP: test_qint_eval failed"; exit 1; }
say "tests: $(tail -1 "$LOGD/test.out")"
"$PY" -I -B qint_eval.py --preflight > "$LOGD/preflight.out" 2>&1 || { say "STOP: preflight failed (see $LOGD/preflight.out)"; exit 1; }
say "$(tail -1 "$LOGD/preflight.out")"
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i "$PY" -I -B qint_eval.py --shard $i --nshard 4 > "$LOGD/shard${i}of4.out" 2>&1 &
  pids+=($!)
done
say "started shards: ${pids[*]}"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ $fail -ne 0 ] && { say "STOP: a shard failed (see $LOGD)"; exit 1; }
"$PY" -I -B qint_eval.py --summarize > "$LOGD/summary.out" 2>&1 || { say "STOP: summary failed (see $LOGD/summary.out)"; exit 1; }
say "ALL DONE"
