#!/usr/bin/env bash
# MODI 2026-12-04 (user request 12-04 "patch 32가 아닌 다른 patch 길이와 slide 조합에 대해서 wd 3을 적용해보고 싶은데"; no network
# training): head refit with weight decay 3 over the stored patch x stride combinations. Runs classification/head_refit_grid.py in one
# shard per GPU (the largest run needs about 20 GB), then forecasting/summarize_hwd3grid.py. Finished runs are skipped on a rerun.
# Lines go to forecasting/results/flif-v1-ett-hwd3grid-pool.log (+ .shard<i>; local). No commits and no code edits while it runs.
# usage (NSMT folder): bash nsmt_flif_v1/forecasting/scripts/hwd3grid_driver.sh [gpus, default 0,1,2,3]
set -u
GPUS=${1:-0,1,2,3}
[ -d nsmt_flif_v1/classification ] || { echo "run from NSMT/"; exit 1; }
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib     # timm needs torch.fx; it is loaded on this path (as the 12-02 refit)
OUT=$PWD/nsmt_flif_v1/forecasting/results/flif-v1-ett-hwd3grid
PL=$PWD/nsmt_flif_v1/forecasting/results/flif-v1-ett-hwd3grid-pool.log
say() { echo "[hwd3grid $(date '+%F %T')] $*" | tee -a "$PL"; }
IFS=, read -ra G <<< "$GPUS"; K=${#G[@]}
say "start: $K shards on gpus $GPUS, sha $(git rev-parse --short HEAD)"
cd nsmt_flif_v1/classification || exit 1
for i in "${!G[@]}"; do
  ( CUDA_VISIBLE_DEVICES=${G[$i]} "$PY" -B head_refit_grid.py --shard "$i/$K" --out "$OUT" >> "$PL.shard$i" 2>&1; say "shard $i rc=$?" ) &
done
wait
N=$(ls "$OUT"/run_*.json 2>/dev/null | wc -l)
say "run files $N / 264"
if [ "$N" -ne 264 ]; then say "STOP: $N / 264 run files (rerun the driver: finished runs are skipped)"; exit 1; fi
cd ../forecasting || exit 1
if "$PY" -B summarize_hwd3grid.py >> "$PL" 2>&1; then say "ALL DONE"; else say "STOP: summarize_hwd3grid.py failed (see the lines above)"; fi
