#!/usr/bin/env bash
# MODI 2026-12-23 (qa24 = X0-M + N64 paired score decomposition; pre-registered in docs/MODI_PROJECT_LOG.md): qint_eval_x0m.py on the
# 20 stored MIT-BIH checkpoints of qa19, one shard per GPU listed in $GPUS (unset: "0 1 2 3"; set but empty: STOP), then the summary.
# No training.
# Stops unless HEAD is the correction tag's commit (fix1; qint_eval_x0m.py checks that the pre-registration tag ..qa24-prereg and this
# tag differ only in the fixed files) and no .py / .sh file below the classification folder is uncommitted (git status itself failing
# also stops); stops if an earlier run's results, log or joint folder exists (the failed 01:48 run is kept, not mixed). The
# coordinator chooses the GPUs. Shards and the summary run with -X faulthandler (a crash leaves a Python traceback in the log).
# usage (NSMT folder): [GPUS="0 1 2 3"] bash nsmt_flif_v1/classification/scripts/qa24_x0m_run.sh
#   env PY (python), LOGD (console logs, local) optional. Results: results/flif-v1-mitbih-x0m/ (Git); per-beat npz:
#   log/flif-v1-mitbih-x0m/joint/ (local; sha256 in the rows).
set -u
TAG=exp/nsmt-flif-neo-20261223-qa24-fix1          # fix1: correction tag (the pre-registration tag is exp/nsmt-flif-neo-20261223-qa24-prereg)
cd "$(dirname "$0")/.." || { echo "STOP: cd failed" >&2; exit 1; }
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ -z "${GPUS+x}" ]; then GPUS="0 1 2 3"; fi          # unset -> default; an empty or blank value is an error below
read -r -a G <<< "$GPUS"
NS=${#G[@]}
if [ "$NS" -lt 1 ] || [ "$NS" -gt 4 ]; then echo "STOP: GPUS must list 1 to 4 devices ('$GPUS')" >&2; exit 1; fi
seen=" "
for g in "${G[@]}"; do
  case "$g" in 0|1|2|3) ;; *) echo "STOP: GPUS entry '$g' is not one of 0 1 2 3" >&2; exit 1 ;; esac
  case "$seen" in *" $g "*) echo "STOP: GPUS lists $g twice" >&2; exit 1 ;; esac
  seen="$seen$g "
done
LOGD=${LOGD:-log/flif-v1-mitbih-x0m}
[ -e results/flif-v1-mitbih-x0m ] && { echo "STOP: results/flif-v1-mitbih-x0m exists" >&2; exit 1; }
[ -e log/flif-v1-mitbih-x0m/joint ] && { echo "STOP: log/flif-v1-mitbih-x0m/joint exists" >&2; exit 1; }
[ -e "$LOGD" ] && { echo "STOP: $LOGD exists (an earlier run's logs; move it first)" >&2; exit 1; }
mkdir -p "$LOGD" || { echo "STOP: mkdir $LOGD failed" >&2; exit 1; }
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGD/driver.log"; }
head=$(git rev-parse HEAD) || { say "STOP: git rev-parse HEAD failed"; exit 1; }
tagc=$(git rev-parse "$TAG^{commit}") || { say "STOP: tag $TAG not found"; exit 1; }
[ "$head" = "$tagc" ] || { say "STOP: HEAD $head is not the correction tag $TAG ($tagc)"; exit 1; }
st=$(git status --porcelain --untracked-files=all -- .) || { say "STOP: git status failed"; exit 1; }
dirty=$(printf '%s\n' "$st" | grep -E '\.(py|sh)$')
[ -z "$dirty" ] || { say "STOP: uncommitted code: $dirty"; exit 1; }
say "code: HEAD = $TAG = ${head:0:9}, no uncommitted .py / .sh; GPUS = ${G[*]} ($NS shards)"
"$PY" -I -B test_qint_eval_x0m.py > "$LOGD/test_x0m.out" 2>&1 || { say "STOP: test_qint_eval_x0m failed"; exit 1; }
say "tests x0m: $(tail -1 "$LOGD/test_x0m.out")"
"$PY" -I -B test_qint_eval.py > "$LOGD/test_qa19.out" 2>&1 || { say "STOP: test_qint_eval (qa19) failed"; exit 1; }
say "tests qa19: $(tail -1 "$LOGD/test_qa19.out")"
"$PY" -I -B qint_eval_x0m.py --preflight > "$LOGD/preflight.out" 2>&1 || { say "STOP: preflight failed (see $LOGD/preflight.out)"; exit 1; }
say "$(tail -1 "$LOGD/preflight.out")"
pids=()
for i in $(seq 0 $((NS - 1))); do
  CUDA_VISIBLE_DEVICES=${G[$i]} "$PY" -X faulthandler -I -B qint_eval_x0m.py --shard "$i" --nshard "$NS" > "$LOGD/shard${i}of${NS}.out" 2>&1 &
  pids+=($!)
done
say "started shards: ${pids[*]}"
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[ $fail -ne 0 ] && { say "STOP: a shard failed (see $LOGD)"; exit 1; }
"$PY" -X faulthandler -I -B qint_eval_x0m.py --summarize > "$LOGD/summary.out" 2>&1 || { say "STOP: summary failed (see $LOGD/summary.out)"; exit 1; }
say "ALL DONE"
