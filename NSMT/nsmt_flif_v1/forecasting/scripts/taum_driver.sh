#!/usr/bin/env bash
# MODI 2026-11-30 ((나), user decision 11-30 "(나) 수행"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-30): Neocortex time constants
# matched to the token step at patch 32 / stride 16 (6 tokens), suite flif-v1-ett-taum.
#   1. pool, 60 runs (ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026; ETTm2 first), all PATCH=32 (stride 16):
#        rd_pop_lif_memd       PT=1.463,2.417,4.395,8.385   (나): tau' = 1 / (1 - (1 - 1/tau)^4), tau = 4 / 8 / 16 / 32
#        rd_pop_lif_memd_nml   PT=...                        its memoryless-Neocortex control (memory gain)
#        rd_pop_lif_memd_nshuf PT=...                        its order-shuffled-Neocortex control (order gain)
#        rd_lif_memd, rd_flif_memd                           LIF / f-LIF Neocortex (tau 2), the default neuron set
#      Stops unless RESULT 60 and SKIP 0.
#   2. no-training reliance evaluation (order_eval_taum.py, 4 shards on the GPUs) and 3. summarize_taum.py (summary.md, decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_taum "bash nsmt_flif_v1/forecasting/scripts/taum_driver.sh 0,1,2,3,0,1,2,3"
# Every line goes to forecasting/results/flif-v1-ett-taum-pool.log (local). No commits and no code edits while it runs.
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; SU=flif-v1-ett-taum; RS=$F/results/$SU; PL=$F/results/$SU-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q=$QD/taum-$TS.txt; PTV=1.463,2.417,4.395,8.385
say() { echo "[taum $(date '+%F %T')] $*" | tee -a "$PL"; }
mkdir -p "$QD"
[ -e "$RS/raw.txt" ] && { say "STOP: $RS/raw.txt exists"; exit 1; }
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
S=nsmt_flif_v1/forecasting/scripts
: > "$Q"
for ds in ETTm2 ETTh2; do for c in "rd_pop_lif_memd PT=$PTV" "rd_pop_lif_memd_nml PT=$PTV" "rd_pop_lif_memd_nshuf PT=$PTV" "rd_lif_memd" "rd_flif_memd"; do
  read -r cond pt <<<"$c"
  for pl in 96 720; do for s in 42 7 2026; do
    echo "COND=$cond SUITE=$SU PATCH=32${pt:+ $pt} bash $S/run_ett_dual.sh $ds $pl $s" >> "$Q"
  done; done
done; done
N=$(grep -c . "$Q"); [ "$N" -eq 60 ] || { say "STOP: queue has $N lines"; exit 1; }
say "stage 1 start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
r=$(grep -c '^RESULT' "$RS/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$RS/raw.txt" 2>/dev/null)
say "stage 1: RESULT ${r:-0} / 60, SKIP ${k:-0}"
if [ "${r:-0}" -ne 60 ] || [ "${k:-0}" -ne 0 ]; then say "STOP: stage 1 incomplete, later stages not run"; exit 1; fi
say "stage 2 (reliance evaluation, no training) start"
G=(${GPUS//,/ }); pids=()
for i in 0 1 2 3; do
  (cd "$C" && CUDA_VISIBLE_DEVICES=${G[$i]} "$PY" -B order_eval_taum.py --shard $i/4 >> "$F/results/$SU-order-shard$i.log" 2>&1) & pids+=($!)
done
ok=1; for p in "${pids[@]}"; do wait "$p" || ok=0; done
[ $ok = 1 ] || { say "STOP: reliance evaluation failed (see $SU-order-shard*.log)"; exit 1; }
(cd "$C" && "$PY" -B order_eval_taum.py --summarize) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: order_eval_taum.py --summarize failed"; exit 1; }
(cd "$F" && "$PY" -B summarize_taum.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_taum.py failed"; exit 1; }
say "ALL DONE"
