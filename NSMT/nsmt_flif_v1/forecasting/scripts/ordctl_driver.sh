#!/usr/bin/env bash
# MODI 2026-12-09 (user request 12-09 "3. 우선, 현재 예측 과제에서 최종 모델로 선택한 것에 대해 ETTh1/m1의 순서/기억대조를 돌려보자" and
# "2. ... accumulation aux를 '진단 도구로써' 사용해보자"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-09). Every training line:
# HWD=10 DROP=0.1 (the final forecasting recipe: end-to-end, body wd 0.06, head weights wd 10, dropout 0.1 on the head input), runner
# default patch 8 / stride 4, input 96.
#   1. reproduction gate (2 runs, suite flif-v1-ett-ordctl-repro): G1 rd_pop_lif_memd ETTh1 H96 seed 42 (stored flif-v1-ett-hdrop0.1h96),
#      G2 spkall_lif ETTh1 H720 seed 42 (stored flif-v1-ett-hd01-wo96); summarize_ordctl.py --gate-only must pass or nothing else runs.
#   2. pool, 30 runs (suite flif-v1-ett-ordctl; seeds 42 / 7 / 2026), longest first:
#      rd_pop_lif_memd_nshuf  ETTh1 / ETTm1 x H96 / H720      12   (order-shuffled Neocortex, retrained)
#      rd_pop_lif_memd_nml    ETTh1 / ETTm1 x H96 / H720      12   (memoryless Neocortex, retrained)
#      spkall_lif             ETTh1 / ETTm1 x H96              6   (Spikformer(DE); H720 = stored flif-v1-ett-hd01-wo96)
#      Stops unless the suite has 30 RESULT lines and SKIP 0.
#   3. order_eval_ordctl.py (4 shards, one per GPU of the slot list's first 4 entries) + --summarize   (test-time reliance, no training)
#   4. probe_recall.py (4 shards) + --summarize                                                        (frozen-state recall probe)
#   5. summarize_ordctl.py (results/flif-v1-ett-ordctl-summary.md / -decision.json).
# Run from NSMT/ of this checkout in tmux:  tmux new-session -d -s flif_ordctl "bash nsmt_flif_v1/forecasting/scripts/ordctl_driver.sh <slots>"
# Every line goes to forecasting/results/flif-v1-ett-ordctl-pool.log (local). No commits and no code edits in this checkout while it runs.
# QONLY=<file>: write both queues to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; CL=$PWD/nsmt_flif_v1/classification
SG=flif-v1-ett-ordctl-repro; SU=flif-v1-ett-ordctl
PL=$F/results/flif-v1-ett-ordctl-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q0=$QD/ordctl-repro-$TS.txt; Q=$QD/ordctl-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[ordctl $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
if [ -z "${QONLY:-}" ]; then
  for s in $SG $SU $SU-order $SU-probe; do [ -e "$F/results/$s/raw.txt" ] || [ -e "$F/results/$s/shard0of4.jsonl" ] && { say "STOP: $F/results/$s exists"; exit 1; }; done
fi
for q in "$Q0" "$Q"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
SF=nsmt_flif_v1/forecasting/scripts
: > "$Q0"
echo "COND=rd_pop_lif_memd SUITE=$SG HWD=10 DROP=0.1 bash $SF/run_ett_dual.sh ETTh1 96 42" >> "$Q0"
echo "COND=spkall_lif SUITE=$SG HWD=10 DROP=0.1 bash $SF/run_ett_mixer.sh ETTh1 720 42" >> "$Q0"
: > "$Q"
add() {   # add <cond> <ds> <horizon...>: 3 seeds per horizon
  local c=$1 ds=$2; shift 2; local rn=run_ett_dual.sh; [[ $c == spkall_* ]] && rn=run_ett_mixer.sh
  for pl in "$@"; do for s in 42 7 2026; do echo "COND=$c SUITE=$SU HWD=10 DROP=0.1 bash $SF/$rn $ds $pl $s" >> "$Q"; done; done
}
add rd_pop_lif_memd_nshuf ETTm1 720; add rd_pop_lif_memd_nml ETTm1 720
add rd_pop_lif_memd_nshuf ETTm1 96;  add rd_pop_lif_memd_nml ETTm1 96;  add spkall_lif ETTm1 96
add rd_pop_lif_memd_nshuf ETTh1 720; add rd_pop_lif_memd_nml ETTh1 720
add rd_pop_lif_memd_nshuf ETTh1 96;  add rd_pop_lif_memd_nml ETTh1 96;  add spkall_lif ETTh1 96
N=$(grep -c . "$Q"); [ "$N" -eq 30 ] || { say "STOP: queue has $N lines"; exit 1; }
for x in "rd_pop_lif_memd_nshuf 12" "rd_pop_lif_memd_nml 12" "spkall_lif 6"; do set -- $x
  n=$(grep -c "^COND=$1 SUITE=$SU HWD=10 DROP=0.1 " "$Q"); [ "$n" -eq "$2" ] || { say "STOP: queue has $n lines of $1 (want $2)"; exit 1; }; done
if [ -n "${QONLY:-}" ]; then cat "$Q0" "$Q" > "$QONLY"; rm -f "$Q0" "$Q"; echo "queues written to $QONLY (nothing run)"; exit 0; fi
say "stage 1 (reproduction gate) start: 2 jobs, sha $(git rev-parse --short HEAD)"
G2S=$(echo "$GPUS" | cut -d, -f1-2)
bash scripts/gpu_pool2.sh "$Q0" "$G2S" 2>&1 | tee -a "$PL"
(cd "$F" && "$PY" -B summarize_ordctl.py --gate-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 2 start: $N jobs, slots $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
r=$(grep -c '^RESULT' "$F/results/$SU/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$SU/raw.txt" 2>/dev/null)
say "stage 2: $SU RESULT ${r:-0} / 30, SKIP ${k:-0}"
{ [ "${r:-0}" -eq 30 ] && [ "${k:-0}" -eq 0 ]; } || { say "STOP: stage 2 incomplete, nothing else runs"; exit 1; }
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
