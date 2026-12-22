#!/usr/bin/env bash
# MODI 2026-12-23 (qa25 = X0; merged experiment priority approved 12-23; revised after the Codex plan audit BC): the K/V-fixed,
# norm-controlled query intervention of qa19 on the 24 stored ETT checkpoints (qint_eval_ett.py): an atomic run lock, tests, the parity
# check with the stored causal evaluation, preflight, the ETTm1 pregate (F and M ETTm1 H720, 32 windows, gates only), one shard per GPU
# listed in GPUS (the driver waits for every shard, then stops if any failed), then the summary (on the first GPU: it recomputes each
# row's base block). No training.
# Stops unless HEAD is the registration tag's commit and no .py / .sh file below the classification folder or the forecasting
# data_provider is uncommitted; a failing git status stops too.
# usage (NSMT folder): GPUS="0" bash nsmt_flif_v1/classification/scripts/qa25_qint_ett_run.sh
#   GPUS: 1-4 distinct GPU indices 0-3 separated by single spaces (default "0"); env PY optional; console logs go to $LOGD (local).
#   Lock: NSMT/scripts/queues/qa25_qint_ett.lock (a directory; removed when this driver exits; a stale one after a killed driver must
#   be removed by hand after checking that no qa25 process runs).
set -u
TAG=exp/nsmt-flif-neo-20261223-qa25-prereg
cd "$(dirname "$0")/.." || { echo "STOP: cd failed" >&2; exit 1; }
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
GPUS=${GPUS-0}
if ! [[ "$GPUS" =~ ^[0-3]( [0-3]){0,3}$ ]]; then echo "STOP: GPUS '$GPUS' (1-4 distinct indices 0-3, single spaces)" >&2; exit 1; fi
read -r -a GL <<< "$GPUS"
if [ "$(printf '%s\n' "${GL[@]}" | sort -u | wc -l)" -ne "${#GL[@]}" ]; then echo "STOP: GPUS '$GPUS' repeats an index" >&2; exit 1; fi
LOCK=../../scripts/queues/qa25_qint_ett.lock
[ -d ../../scripts/queues ] || { echo "STOP: ../../scripts/queues missing" >&2; exit 1; }
mkdir "$LOCK" 2>/dev/null || { echo "STOP: run lock $LOCK held (another qa25 driver, or a stale lock)" >&2; exit 1; }
trap 'rm -rf "$LOCK"' EXIT
echo "pid $$ $(date '+%F %T') GPUS=$GPUS" > "$LOCK/owner"
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
LOGD=${LOGD:-../forecasting/log/flif-v1-ett-qint}
RES=../forecasting/results/flif-v1-ett-qint
DP=../forecasting/data_provider
mkdir -p "$LOGD" || { echo "STOP: mkdir $LOGD failed" >&2; exit 1; }
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGD/driver.log"; }
[ -e "$RES" ] && { say "STOP: $RES exists"; exit 1; }
head=$(git rev-parse HEAD) || { say "STOP: git rev-parse HEAD failed"; exit 1; }
tagc=$(git rev-parse "$TAG^{commit}") || { say "STOP: tag $TAG not found"; exit 1; }
[ "$head" = "$tagc" ] || { say "STOP: HEAD $head is not the registration tag $TAG ($tagc)"; exit 1; }
st=$(git status --porcelain --untracked-files=all -- . "$DP") || { say "STOP: git status failed"; exit 1; }
dirty=$(printf '%s\n' "$st" | grep -E '\.(py|sh)"?( |$)')   # also quoted names and the old name of a rename
[ -z "$dirty" ] || { say "STOP: uncommitted code: $dirty"; exit 1; }
say "code: HEAD = $TAG = ${head:0:9}, no uncommitted .py / .sh (classification, data_provider); GPUS = $GPUS"
CUDA_VISIBLE_DEVICES= "$PY" -I -B test_qint_eval_ett.py > "$LOGD/test_ett.out" 2>&1 || { say "STOP: test_qint_eval_ett failed"; exit 1; }
say "tests (new): $(tail -1 "$LOGD/test_ett.out")"
CUDA_VISIBLE_DEVICES= "$PY" -I -B test_qint_eval.py > "$LOGD/test_qint.out" 2>&1 || { say "STOP: test_qint_eval failed"; exit 1; }
say "tests (qint_eval, reused): $(tail -1 "$LOGD/test_qint.out")"
CUDA_VISIBLE_DEVICES=${GL[0]} "$PY" -I -B check_qa25_parity.py > "$LOGD/parity.out" 2>&1 || { say "STOP: parity with the stored causal evaluation failed (see $LOGD/parity.out)"; exit 1; }
say "parity: $(tail -1 "$LOGD/parity.out")"
CUDA_VISIBLE_DEVICES= "$PY" -I -B qint_eval_ett.py --preflight > "$LOGD/preflight.out" 2>&1 || { say "STOP: preflight failed (see $LOGD/preflight.out)"; exit 1; }
say "$(tail -1 "$LOGD/preflight.out")"
CUDA_VISIBLE_DEVICES=${GL[0]} "$PY" -I -B qint_eval_ett.py --pregate > "$LOGD/pregate.out" 2>&1 || { say "STOP: ETTm1 pregate failed (see $LOGD/pregate.out); no shard started"; exit 1; }
say "$(tail -1 "$LOGD/pregate.out")"
NS=${#GL[@]}
pids=()
for i in "${!GL[@]}"; do
  CUDA_VISIBLE_DEVICES=${GL[$i]} "$PY" -I -B qint_eval_ett.py --shard "$i" --nshard "$NS" > "$LOGD/shard${i}of${NS}.out" 2>&1 &
  pids+=($!)
done
say "started shards: ${pids[*]}"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ $fail -ne 0 ] && { say "STOP: a shard failed (see $LOGD)"; exit 1; }
CUDA_VISIBLE_DEVICES=${GL[0]} "$PY" -I -B qint_eval_ett.py --summarize > "$LOGD/summary.out" 2>&1 || { say "STOP: summary failed (see $LOGD/summary.out)"; exit 1; }
say "ALL DONE"
