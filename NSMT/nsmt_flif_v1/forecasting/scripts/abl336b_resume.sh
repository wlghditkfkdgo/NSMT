#!/usr/bin/env bash
# MODI 2026-12-10: resume of abl336b_driver.sh after two hung runs (no analysis change).
# Why: at the 2026-12-09 19:3x disk-full event two stage-2 runs (rd_pop_lif_memd ETTm2 H720 seeds 42 / 2026, suite
# flif-v1-ett-abl336b-full) stopped writing (last file 19:33:00 / 18:58:57, best_log_0.csv at epoch 8 / 7) and slept for ~17 h:
# the main process and both DataLoader workers (spawned 19:32-19:33) waited in poll_schedule_timeout, GPUs at 0 %. I ended them by
# PID on 2026-12-10 12:49; the runner wrote SKIP(rc=143) for both and the driver stopped ("stage 2 incomplete"). Their partial run
# folders were moved to forecasting/log/hung-20261209/ (outside the runner's folder lookup).
# This script: (1) reruns exactly those two queue lines (copied from the pool log START lines) at the same HEAD; (2) checks that each
# SKIP line has exactly one later RESULT line with the same ds / pl / cond / seed, and that nothing else is missing or extra;
# (3) moves those two SKIP lines, verbatim, from raw.txt to raw_skipped_hung-20261209.txt (summarize_hwd.rows refuses any SKIP line);
# (4) runs summarize_abl336b.py exactly as abl336b_driver.sh does. Nothing else changes.
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_abl336b "bash nsmt_flif_v1/forecasting/scripts/abl336b_resume.sh 0,1"
set -u
GPUS=${1:-0,1}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
F=$PWD/nsmt_flif_v1/forecasting
SF3=flif-v1-ett-abl336b-full; SW3=flif-v1-ett-abl336b-wo
PL=$F/results/flif-v1-ett-abl336b-pool.log
RAW=$F/results/$SF3/raw.txt; SIDE=$F/results/$SF3/raw_skipped_hung-20261209.txt
Q=$F/scripts/queues/abl336b-rerun-20261210.txt
say() { echo "[abl336b resume $(date '+%F %T')] $*" | tee -a "$PL"; }
grep -q 'STOP: stage 2 incomplete, the summary is not run' "$PL" || { say "STOP: the driver did not stop at stage 2"; exit 1; }
[ -e "$SIDE" ] && { say "STOP: $SIDE exists"; exit 1; }
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
sk=$(grep '^SKIP' "$RAW" | sed -E 's/.* ds=([^ ]+) pl=([^ ]+) cond=([^ ]+) seed=([^ ]+) .*/\1 \2 \3 \4/' | sort | tr '\n' ';')
[ "$sk" = "ETTm2 720 rd_pop_lif_memd 2026;ETTm2 720 rd_pop_lif_memd 42;" ] || { say "STOP: unexpected SKIP lines: $sk"; exit 1; }
[ "$(grep -c '^SKIP(rc=143, no result)' "$RAW")" -eq 2 ] || { say "STOP: SKIP lines are not the two rc=143 lines"; exit 1; }
[ "$(grep -c '^RESULT' "$RAW")" -eq 4 ] || { say "STOP: $SF3 does not have 4 RESULT lines before the rerun"; exit 1; }
SF=nsmt_flif_v1/forecasting/scripts
: > "$Q"
for s in 42 2026; do echo "COND=rd_pop_lif_memd SUITE=$SF3 HWD=10 DROP=0.1 SEQ=336 bash $SF/run_ett_dual.sh ETTm2 720 $s" >> "$Q"; done
say "rerun of the 2 hung runs: slots $GPUS, HEAD $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
ok=1
for s in 42 2026; do
  n=$(grep '^RESULT' "$RAW" | grep -c " ds=ETTm2 pl=720 cond=rd_pop_lif_memd seed=$s ")
  [ "$n" -eq 1 ] || { say "rerun seed $s: $n RESULT lines (want 1)"; ok=0; }
done
[ "$(grep -c '^SKIP' "$RAW")" -eq 2 ] || { say "new SKIP lines in $RAW"; ok=0; }
[ $ok -eq 1 ] || { say "STOP: rerun incomplete; SKIP lines left in place"; exit 1; }
grep '^SKIP' "$RAW" > "$SIDE"; grep -v '^SKIP' "$RAW" > "$RAW.tmp" && mv "$RAW.tmp" "$RAW"
say "moved the 2 SKIP(rc=143) lines to $(basename "$SIDE"); $SF3 RESULT $(grep -c '^RESULT' "$RAW") / 6, SKIP $(grep -c '^SKIP' "$RAW")"
for x in "$SF3 6" "$SW3 6"; do set -- $x
  r=$(grep -c '^RESULT' "$F/results/$1/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$1/raw.txt" 2>/dev/null)
  say "stage 2: $1 RESULT ${r:-0} / $2, SKIP ${k:-0}"
  { [ "${r:-0}" -eq "$2" ] && [ "${k:-0}" -eq 0 ]; } || { say "STOP: stage 2 incomplete"; exit 1; }
done
(cd "$F" && "$PY" -B summarize_abl336b.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_abl336b.py failed (missing runs or a check); see above"; exit 1; }
say "ALL DONE"
