#!/usr/bin/env bash
# MODI 2026-12-23 (qa26 / E26, stream e18br; revised after Codex plan audit AZ): training-free fixed-weight state interventions
# (e18br_eval.py). Run from NSMT/ in a clean worktree at the registration tag. Steps: provenance (HEAD = tag, no uncommitted code,
# no earlier output), checks (unit 232, batch paths 11, judge tests 56), then part A (9 E18 checkpoints) and part B (10 MIT-BIH + 12
# ETT checkpoints) as NPROC processes on GPU (NPROC 1: A then B in one process; NPROC >= 2: 1 process for A, NPROC - 1 for B), then the
# judge. The first failed job stops the others (Codex AZ P2-10).
# usage: GPU=<k> NPROC=<n> bash nsmt_flif_v1/classification/scripts/qa26_driver.sh      (both required; the coordinator assigns them)
set -euo pipefail
TAG=${TAG:-exp/nsmt-flif-neo-20261223-qa26-prereg}
: "${GPU:?set GPU=<index>}"
: "${NPROC:?set NPROC=<number of processes>}"
[[ "$NPROC" =~ ^[1-9][0-9]*$ ]] || { echo "STOP: NPROC ${NPROC}"; exit 1; }
PY="env LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib CUDA_VISIBLE_DEVICES=${GPU} /home/yschoi/.conda/envs/snn_recall/bin/python -B"
cd "$(dirname "$0")/.."                                    # the classification folder
head=$(git rev-parse --short=9 HEAD) || { echo "STOP: git failed"; exit 1; }
tagc=$(git rev-parse --short=9 "${TAG}^{commit}") || { echo "STOP: tag ${TAG} missing"; exit 1; }
[ "$head" = "$tagc" ] || { echo "STOP: HEAD ${head} is not ${TAG} (${tagc})"; exit 1; }
st=$(git status --porcelain --untracked-files=all -- . ../forecasting) || { echo "STOP: git status failed"; exit 1; }
dirty=$(printf '%s\n' "$st" | grep -E '\.(py|sh)$|qa26_ckpt_manifest\.json$' || true)
[ -z "$dirty" ] || { echo "STOP: uncommitted code: ${dirty}"; exit 1; }
R=../forecasting/results
for p in "$R/flif-v1-ett-qa26e18" "$R/flif-v1-qa26br-shards" "$R/flif-v1-qa26/flif-v1-qa26-decision.json" "$R/flif-v1-qa26-pool.log"; do
  [ ! -e "$p" ] || { echo "STOP: ${p} exists (a re-run needs a decision; nothing is appended or overwritten)"; exit 1; }
done
LOG=$R/flif-v1-qa26-pool.log
echo "start $(date '+%F %T') head ${head} gpu ${GPU} nproc ${NPROC}" | tee -a "$LOG"
$PY check_state_iv.py 2>&1 | tail -1 | tee -a "$LOG" | grep -q '^232 PASS, 0 FAIL$' || { echo "STOP: unit checks" | tee -a "$LOG"; exit 1; }
$PY check_e18br_paths.py 2>&1 | tail -1 | tee -a "$LOG" | grep -q '^11 PASS, 0 FAIL$' || { echo "STOP: batch path checks" | tee -a "$LOG"; exit 1; }
$PY test_e18br_judge.py 2>&1 | tail -1 | tee -a "$LOG" | grep -q '^56 PASS, 0 FAIL$' || { echo "STOP: judge tests" | tee -a "$LOG"; exit 1; }
pids=()
if [ "$NPROC" -eq 1 ]; then
  ( $PY e18br_eval.py --part A --shard 0 --nshard 1 && $PY e18br_eval.py --part B --shard 0 --nshard 1 ) > "$R/flif-v1-qa26-AB.console" 2>&1 & pids+=($!)
else
  NB=$((NPROC - 1))
  $PY e18br_eval.py --part A --shard 0 --nshard 1 > "$R/flif-v1-qa26-A.console" 2>&1 & pids+=($!)
  for ((i = 0; i < NB; i++)); do
    $PY e18br_eval.py --part B --shard "$i" --nshard "$NB" > "$R/flif-v1-qa26-B${i}.console" 2>&1 & pids+=($!)
  done
fi
bad=0
for _ in "${pids[@]}"; do
  if ! wait -n; then                                       # the first failure stops the remaining jobs
    bad=1
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
    break
  fi
done
wait || true
echo "pool done $(date '+%F %T') failed ${bad}" | tee -a "$LOG"
[ "$bad" -eq 0 ] || { echo "STOP: a job failed (see the consoles and any *.FAILED-* diagnostic file)" | tee -a "$LOG"; exit 1; }
mkdir -p "$R/flif-v1-qa26"
$PY e18br_eval.py --summarize "$R/flif-v1-qa26/flif-v1-qa26-decision.json" 2>&1 | tail -3 | tee -a "$LOG"
echo "end $(date '+%F %T')" | tee -a "$LOG"
