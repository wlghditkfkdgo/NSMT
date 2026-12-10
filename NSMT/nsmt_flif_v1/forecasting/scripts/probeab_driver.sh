#!/usr/bin/env bash
# MODI 2026-12-11 (user 12-11 "2. (a)와 (b) 진행 후 뚜렷한 결과가 안보인다면 (c) 진행"; pre-registered in docs/MODI_PROJECT_LOG.md
# 2026-12-11): the two no-training add-ons to the Neocortex recall probe, classification/probe_ab.py.
#   part a (untrained-weights control): 4 shards (12 runs) -> probe_ab.py --part a --summarize
#   part b (amnesic probe):             4 shards (12 runs) -> probe_ab.py --part b --summarize
# A shard or summary failure stops the driver. Env PARTS (default "a b"): the parts to run (12-11 fix: "b" after part a was
# summarised separately). Run from NSMT/ of the worktree that holds the pre-registration commit:
#   tmux new-session -d -s flif_probeab "bash nsmt_flif_v1/forecasting/scripts/probeab_driver.sh 0,1,2,3"
# Every line goes to forecasting/results/flif-v1-ett-probeab-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
GPUS=${1:-0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; CL=$PWD/nsmt_flif_v1/classification; PL=$F/results/flif-v1-ett-probeab-pool.log
say() { echo "[probeab $(date '+%F %T')] $*" | tee -a "$PL"; }
PARTS=${PARTS:-a b}
for part in $PARTS; do s=$([ $part = a ] && echo flif-v1-ett-probeinit || echo flif-v1-ett-probeamn)
  [ -e "$F/results/$s" ] && { say "STOP: $F/results/$s exists"; exit 1; }; done
say "start: parts $PARTS, gpus $GPUS, sha $(git rev-parse --short HEAD)"
G4=$(echo "$GPUS" | tr , '\n' | awk '!s[$0]++' | head -4 | tr '\n' ' ')
for part in $PARTS; do
  say "part $part: 4 shards on GPUs $G4"
  i=0; pids=""
  for g in $G4 $G4; do [ $i -ge 4 ] && break
    (cd "$CL" && CUDA_VISIBLE_DEVICES=$g "$PY" -B probe_ab.py --part $part --shard $i/4 > "$F/results/flif-v1-ett-probeab-$part-shard$i.log" 2>&1) & pids="$pids $!"; i=$((i + 1)); done
  ok=1; for p in $pids; do wait $p || ok=0; done
  for j in 0 1 2 3; do tail -1 "$F/results/flif-v1-ett-probeab-$part-shard$j.log" | tee -a "$PL"; done
  [ $ok -eq 1 ] || { say "STOP: part $part shard failed (see $F/results/flif-v1-ett-probeab-$part-shard*.log)"; exit 1; }
  (cd "$CL" && "$PY" -B probe_ab.py --part $part --summarize) > "$F/results/flif-v1-ett-probeab-$part-summary.log" 2>&1
  [ $? -eq 0 ] || { say "STOP: part $part --summarize failed (see $F/results/flif-v1-ett-probeab-$part-summary.log)"; exit 1; }
  grep -E "Clear result|all checks passed" "$F/results/flif-v1-ett-probeab-$part-summary.log" | tee -a "$PL"
  say "part $part done"
done
say "ALL DONE"
