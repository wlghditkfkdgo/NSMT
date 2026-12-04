#!/usr/bin/env bash
# MODI 2026-12-04 (input-length test at the NSMT patch setting, patch 8 / stride 4; user decisions 12-04 "결정 1 (나)" and
# "결정 2 (나) ETTh1/m1 으로 진행"; pre-registered in docs/MODI_PROJECT_LOG.md).
#   1. reproduction gate (2 runs, input 96): rd_pop_lif_memd and spkall_lif ETTh1 H96 seed 42 (suite flif-v1-ett-lenp8-repro; stored:
#      flif-v1-ett-nswap); check_lenp8_repro.py must pass or nothing else runs.
#   2. pool, 48 runs: pop LIF (나) rd_pop_lif_memd (run_ett_dual.sh) and Spikformer(DE) spkall_lif (run_ett_mixer.sh), runner default
#      patch 8 / stride 4, ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026, SEQ=336 -> suite flif-v1-ett-lenp8-336 and SEQ=720 ->
#      flif-v1-ett-lenp8-720 (one suite per input length: the runners' stdout and run folder names do not carry SEQ). Longest first.
#      Stops unless each suite has RESULT 24 and SKIP 0.
#   3. head refit with weight decay 3 for the 36 pop LIF (나) runs (input 96 / 336 / 720), classification/head_refit_len.py, one shard
#      per GPU (the largest refit, ETTm1 input 720, holds about 20 GB of frozen features), output results/flif-v1-ett-lenp8-refit/.
#   4. summarize_lenp8.py (results/flif-v1-ett-lenp8-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_lenp8 "bash nsmt_flif_v1/forecasting/scripts/lenp8_driver.sh <train slots> <refit gpus>"
# Every line goes to forecasting/results/flif-v1-ett-lenp8-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write both queues to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; RG=${2:-0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"   # timm needs torch.fx (refit stage)
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification
S3=flif-v1-ett-lenp8-336; S7=flif-v1-ett-lenp8-720; SR=flif-v1-ett-lenp8-repro; RF=$F/results/flif-v1-ett-lenp8-refit
PL=$F/results/flif-v1-ett-lenp8-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q0=$QD/lenp8-repro-$TS.txt; Q=$QD/lenp8-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[lenp8 $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
if [ -z "${QONLY:-}" ]; then
  for s in $S3 $S7 $SR; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
  [ -e "$RF" ] && { say "STOP: $RF exists"; exit 1; }
fi
for q in "$Q0" "$Q"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
SF=nsmt_flif_v1/forecasting/scripts
: > "$Q0"
echo "COND=rd_pop_lif_memd SUITE=$SR bash $SF/run_ett_dual.sh ETTh1 96 42" >> "$Q0"
echo "COND=spkall_lif SUITE=$SR bash $SF/run_ett_mixer.sh ETTh1 96 42" >> "$Q0"
: > "$Q"
add() {   # add <cond> <ds> <seq>: 6 lines (H720 / H96 x seeds 42 / 7 / 2026)
  local rn=run_ett_dual.sh su=$S3; [[ $1 == spkall_* ]] && rn=run_ett_mixer.sh; [ "$3" -eq 720 ] && su=$S7
  for pl in 720 96; do for s in 42 7 2026; do echo "COND=$1 SUITE=$su SEQ=$3 bash $SF/$rn $2 $pl $s" >> "$Q"; done; done
}
# longest first (smoke timing: pop LIF (나) about 3.5x Spikformer(DE) per epoch; ETTm1 about 4x ETTh1)
add rd_pop_lif_memd ETTm1 720; add rd_pop_lif_memd ETTm1 336; add spkall_lif ETTm1 720; add rd_pop_lif_memd ETTh1 720
add spkall_lif ETTm1 336; add rd_pop_lif_memd ETTh1 336; add spkall_lif ETTh1 720; add spkall_lif ETTh1 336
N=$(grep -c . "$Q"); [ "$N" -eq 48 ] || { say "STOP: queue has $N lines"; exit 1; }
N3=$(grep -c "SUITE=$S3 SEQ=336 " "$Q"); N7=$(grep -c "SUITE=$S7 SEQ=720 " "$Q")
[ "$N3" -eq 24 ] && [ "$N7" -eq 24 ] || { say "STOP: queue has $N3 input-336 / $N7 input-720 lines"; exit 1; }
if [ -n "${QONLY:-}" ]; then cat "$Q0" "$Q" > "$QONLY"; rm -f "$Q0" "$Q"; echo "queues written to $QONLY (nothing run)"; exit 0; fi
say "stage 1 (reproduction gate) start: 2 jobs, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q0" "0,1" 2>&1 | tee -a "$PL"
(cd "$F" && "$PY" -B check_lenp8_repro.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 2 start: $N jobs, slots $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
ok=1
for s in $S3 $S7; do
  r=$(grep -c '^RESULT' "$F/results/$s/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$s/raw.txt" 2>/dev/null)
  say "stage 2: $s RESULT ${r:-0} / 24, SKIP ${k:-0}"
  { [ "${r:-0}" -eq 24 ] && [ "${k:-0}" -eq 0 ]; } || ok=0
done
[ $ok -eq 1 ] || { say "STOP: stage 2 incomplete, the refit and the summary are not run"; exit 1; }
IFS=, read -ra G <<< "$RG"; K=${#G[@]}
say "stage 3 (wd3 head refit, 36 runs) start: $K shards on gpus $RG, sha $(git rev-parse --short HEAD)"
for i in "${!G[@]}"; do
  ( cd "$C" && CUDA_VISIBLE_DEVICES=${G[$i]} "$PY" -B head_refit_len.py --shard "$i/$K" --out "$RF" >> "$PL.refit$i" 2>&1; say "refit shard $i rc=$?" ) &
done
wait
NR=$(ls "$RF"/run_L*.json 2>/dev/null | wc -l)
say "stage 3: refit files $NR / 36"
[ "$NR" -eq 36 ] || { say "STOP: $NR / 36 refit files (see $PL.refit*; rerunning head_refit_len.py skips finished runs)"; exit 1; }
(cd "$F" && "$PY" -B summarize_lenp8.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_lenp8.py failed"; exit 1; }
say "ALL DONE"
