#!/usr/bin/env bash
# MODI 2026-12-11 (user 12-11 "2. (a)와 (b) 진행 후 뚜렷한 결과가 안보인다면 (c) 진행"; pre-registered in docs/MODI_PROJECT_LOG.md
# 2026-12-11): probe (c), MIT-BIH part, classification/probe_mb.py. No training.
#   part p (recall probe + untrained control): F and M x 3 seeds, one process -> probe_mb.py --part p --summarize
#   part b (amnesic probe):                    F x 3 seeds, 3 shards          -> probe_mb.py --part b --summarize
# A shard or summary failure stops the driver. Run from NSMT/ of the checkout that holds the pre-registration commit:
#   tmux new-session -d -s flif_probec "bash nsmt_flif_v1/classification/scripts/probec_driver.sh 0,1,2"
# Every line goes to classification/results/flif-v1-mitbih-probec-pool.log (local). No commits and no code edits in this checkout
# while it runs. Core dumps are switched off (numpy's MKL crashed in the first smoke; the script uses torch linear algebra).
set -u
ulimit -c 0
GPUS=${1:-0,1,2}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
CL=$PWD/nsmt_flif_v1/classification; R=$CL/results; PL=$R/flif-v1-mitbih-probec-pool.log
say() { echo "[probec $(date '+%F %T')] $*" | tee -a "$PL"; }
[ -e "$R/flif-v1-mitbih-probec" ] && { say "STOP: $R/flif-v1-mitbih-probec exists"; exit 1; }
say "start: gpus $GPUS, sha $(git rev-parse --short HEAD)"
read -r -a G <<<"$(echo "$GPUS" | tr , ' ')"
[ ${#G[@]} -ge 3 ] || { say "STOP: 3 GPUs needed"; exit 1; }
pids=""
(cd "$CL" && CUDA_VISIBLE_DEVICES=${G[0]} "$PY" -B probe_mb.py --part p --shard 0/1 > "$R/flif-v1-mitbih-probec-p-shard0.log" 2>&1) & pids="$pids $!"
ok=1; for p in $pids; do wait $p || ok=0; done
tail -1 "$R/flif-v1-mitbih-probec-p-shard0.log" | tee -a "$PL"
[ $ok -eq 1 ] || { say "STOP: part p failed (see $R/flif-v1-mitbih-probec-p-shard0.log)"; exit 1; }
(cd "$CL" && CUDA_VISIBLE_DEVICES=${G[0]} "$PY" -B probe_mb.py --part p --summarize) > "$R/flif-v1-mitbih-probec-p-summary.log" 2>&1 \
  || { say "STOP: part p --summarize failed (see $R/flif-v1-mitbih-probec-p-summary.log)"; exit 1; }
grep -E "memory horizon|all checks passed" "$R/flif-v1-mitbih-probec-p-summary.log" | tee -a "$PL"
say "part p done"
pids=""
for i in 0 1 2; do
  (cd "$CL" && CUDA_VISIBLE_DEVICES=${G[$i]} "$PY" -B probe_mb.py --part b --shard $i/3 > "$R/flif-v1-mitbih-probec-b-shard$i.log" 2>&1) & pids="$pids $!"; done
ok=1; for p in $pids; do wait $p || ok=0; done
for i in 0 1 2; do tail -1 "$R/flif-v1-mitbih-probec-b-shard$i.log" | tee -a "$PL"; done
[ $ok -eq 1 ] || { say "STOP: part b shard failed (see $R/flif-v1-mitbih-probec-b-shard*.log)"; exit 1; }
(cd "$CL" && CUDA_VISIBLE_DEVICES=${G[0]} "$PY" -B probe_mb.py --part b --summarize) > "$R/flif-v1-mitbih-probec-b-summary.log" 2>&1 \
  || { say "STOP: part b --summarize failed (see $R/flif-v1-mitbih-probec-b-summary.log)"; exit 1; }
grep -E "^reading|all checks passed" "$R/flif-v1-mitbih-probec-b-summary.log" | tee -a "$PL"
say "part b done"
say "ALL DONE"
