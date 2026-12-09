#!/usr/bin/env bash
# MODI 2026-12-10: resume of ordctl_driver.sh from its stage 3 (no training).
# Why: the driver stopped at 2026-12-10 03:11:38 ("STOP: order_eval_ordctl shard failed"): every shard died on `import timm`
# with "AttributeError: module 'torch' has no attribute 'fx'". The runners (run_ett_dual.sh:119, run_ett_mixer.sh:69) export
# LD_LIBRARY_PATH=<env>/lib before calling python; the driver's stages 3-5 did not, and without it torch 1.12 cannot load torch.fx
# (and PIL's libLerc needs GLIBCXX_3.4.29 from <env>/lib). The 12-09 smoke passed because my shell already had that path.
# This script runs stages 3-5 exactly as ordctl_driver.sh lines 60-74 (same python files, same arguments, same shard split,
# same output paths), with the runners' LD_LIBRARY_PATH rule added. No analysis code, rule or threshold changes.
# Run from NSMT/ of this checkout in tmux:  tmux new-session -d -s flif_ordctl "bash nsmt_flif_v1/forecasting/scripts/ordctl_resume_eval.sh <slots>"
set -u
GPUS=${1:-0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
F=$PWD/nsmt_flif_v1/forecasting; CL=$PWD/nsmt_flif_v1/classification
SU=flif-v1-ett-ordctl
PL=$F/results/flif-v1-ett-ordctl-pool.log
say() { echo "[ordctl resume $(date '+%F %T')] $*" | tee -a "$PL"; }
grep -q 'STOP: order_eval_ordctl shard failed' "$PL" || { say "STOP: the driver did not stop at stage 3; nothing to resume"; exit 1; }
r=$(grep -c '^RESULT' "$F/results/$SU/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$SU/raw.txt" 2>/dev/null)
{ [ "${r:-0}" -eq 30 ] && [ "${k:-0}" -eq 0 ]; } || { say "STOP: stage 2 not complete (RESULT ${r:-0}, SKIP ${k:-0})"; exit 1; }
for s in $SU-order $SU-probe; do ls "$F/results/$s"/shard* >/dev/null 2>&1 && { say "STOP: $F/results/$s has shard files"; exit 1; }; done
"$PY" -B -c "import torch, timm" || { say "STOP: import torch, timm still fails with LD_LIBRARY_PATH=$LD_LIBRARY_PATH"; exit 1; }
say "resume from stage 3 (stage 2 RESULT $r / 30, SKIP $k), LD_LIBRARY_PATH=$LD_LIBRARY_PATH, HEAD $(git rev-parse --short=9 HEAD)"
G4=$(echo "$GPUS" | tr , '\n' | awk '!s[$0]++' | head -4 | tr '\n' ' ')
for stage in order_eval_ordctl probe_recall; do
  say "stage $stage: 4 shards on GPUs $G4"
  i=0; pids=""
  for g in $G4 $G4; do [ $i -ge 4 ] && break
    (cd "$CL" && CUDA_VISIBLE_DEVICES=$g "$PY" -B $stage.py --shard $i/4 > "$F/results/$SU-$stage-shard$i.log" 2>&1) & pids="$pids $!"; i=$((i + 1)); done
  ok=1; for p in $pids; do wait $p || ok=0; done
  for j in 0 1 2 3; do tail -1 "$F/results/$SU-$stage-shard$j.log" | tee -a "$PL"; done
  [ $ok -eq 1 ] || { say "STOP: $stage shard failed (see $F/results/$SU-$stage-shard*.log)"; exit 1; }
  (cd "$CL" && "$PY" -B $stage.py --summarize) > "$F/results/$SU-$stage-summary.log" 2>&1
  [ $? -eq 0 ] || { say "STOP: $stage --summarize failed (see $F/results/$SU-$stage-summary.log)"; exit 1; }
  tail -1 "$F/results/$SU-$stage-summary.log" | tee -a "$PL"
done
(cd "$F" && "$PY" -B summarize_ordctl.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_ordctl.py failed; see above"; exit 1; }
say "ALL DONE"
