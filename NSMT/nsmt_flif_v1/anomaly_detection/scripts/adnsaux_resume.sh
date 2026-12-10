#!/usr/bin/env bash
# MODI 2026-12-10: resume of adnsaux_driver.sh after two hung runs (no analysis change).
# Why: at the 2026-12-09 19:3x disk-full event two stage-2 runs (rd_pop_lif_memd_nsaux PSM seeds 42 / 7, suite flif-v1-ad-nsaux)
# stopped writing (last files 19:32:35 / 19:32:36, best_log_0.csv at epoch 11) and slept for ~17 h: the main process and both
# DataLoader workers (spawned 19:32) waited in poll_schedule_timeout, GPUs at 0 %. I ended them by PID on 2026-12-10 12:49; the
# runner wrote SKIP(rc=143) for both and the driver stopped ("stage 2 incomplete"). Their partial run folders were moved to
# anomaly_detection/log/hung-20261209/ (outside the runner's folder lookup).
# This script: (1) reruns exactly those two queue lines (copied from the pool log START lines) at the same HEAD and DATA_ROOT;
# (2) checks that each SKIP line has exactly one later RESULT line with the same ds / cond / seed and nothing else is missing or extra;
# (3) moves those two SKIP lines, verbatim, from raw.txt to raw_skipped_hung-20261209.txt (the summarizers refuse any SKIP line);
# (4) runs summarize_adnsaux.py --part sfde exactly as adnsaux_driver.sh does (--part nsaux stays for after the merge).
# Run from NSMT/ of this worktree in tmux with the driver's DATA_ROOT:
#   tmux new-session -d -s flif_adnsaux "DATA_ROOT=... bash nsmt_flif_v1/anomaly_detection/scripts/adnsaux_resume.sh 2,3"
set -u
GPUS=${1:-2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
A=$PWD/nsmt_flif_v1/anomaly_detection
SS=flif-v1-ad-sfdecap; SN=flif-v1-ad-nsaux
PL=$A/results/flif-v1-ad-nsaux-pool.log
RAW=$A/results/$SN/raw.txt; SIDE=$A/results/$SN/raw_skipped_hung-20261209.txt
Q=$A/scripts/queues/adnsaux-rerun-20261210.txt
say() { echo "[adnsaux resume $(date '+%F %T')] $*" | tee -a "$PL"; }
[ -n "${DATA_ROOT:-}" ] && [ -d "$DATA_ROOT/PSM" ] || { say "STOP: DATA_ROOT not set or without PSM"; exit 1; }
grep -q "DATA_ROOT $DATA_ROOT\$" "$PL" || { say "STOP: DATA_ROOT differs from the driver's ($DATA_ROOT)"; exit 1; }
export DATA_ROOT
grep -q 'STOP: stage 2 incomplete, the summary is not run' "$PL" || { say "STOP: the driver did not stop at stage 2"; exit 1; }
[ -e "$SIDE" ] && { say "STOP: $SIDE exists"; exit 1; }
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
sk=$(grep '^SKIP' "$RAW" | sed -E 's/.* ds=([^ ]+) cond=([^ ]+) seed=([^ ]+) .*/\1 \2 \3/' | sort | tr '\n' ';')
[ "$sk" = "PSM rd_pop_lif_memd_nsaux 42;PSM rd_pop_lif_memd_nsaux 7;" ] || { say "STOP: unexpected SKIP lines: $sk"; exit 1; }
[ "$(grep -c '^SKIP(rc=143, no result)' "$RAW")" -eq 2 ] || { say "STOP: SKIP lines are not the two rc=143 lines"; exit 1; }
[ "$(grep -c '^RESULT' "$RAW")" -eq 4 ] || { say "STOP: $SN does not have 4 RESULT lines before the rerun"; exit 1; }
SF=nsmt_flif_v1/anomaly_detection/scripts
: > "$Q"
for s in 42 7; do echo "COND=rd_pop_lif_memd_nsaux SUITE=$SN EPOCHS=100 PATIENCE=3 bash $SF/run_ad_dual.sh PSM $s" >> "$Q"; done
say "rerun of the 2 hung runs: slots $GPUS, HEAD $(git rev-parse --short HEAD), DATA_ROOT $DATA_ROOT"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
ok=1
for s in 42 7; do
  n=$(grep '^RESULT' "$RAW" | grep -c " ds=PSM cond=rd_pop_lif_memd_nsaux seed=$s ")
  [ "$n" -eq 1 ] || { say "rerun seed $s: $n RESULT lines (want 1)"; ok=0; }
done
[ "$(grep -c '^SKIP' "$RAW")" -eq 2 ] || { say "new SKIP lines in $RAW"; ok=0; }
[ $ok -eq 1 ] || { say "STOP: rerun incomplete; SKIP lines left in place"; exit 1; }
grep '^SKIP' "$RAW" > "$SIDE"; grep -v '^SKIP' "$RAW" > "$RAW.tmp" && mv "$RAW.tmp" "$RAW"
say "moved the 2 SKIP(rc=143) lines to $(basename "$SIDE"); $SN RESULT $(grep -c '^RESULT' "$RAW") / 6, SKIP $(grep -c '^SKIP' "$RAW")"
for x in "$SS 9" "$SN 6"; do set -- $x
  r=$(grep -c '^RESULT' "$A/results/$1/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$A/results/$1/raw.txt" 2>/dev/null)
  say "stage 2: $1 RESULT ${r:-0} / $2, SKIP ${k:-0}"
  { [ "${r:-0}" -eq "$2" ] && [ "${k:-0}" -eq 0 ]; } || { say "STOP: stage 2 incomplete"; exit 1; }
done
(cd "$A" && "$PY" -B summarize_adnsaux.py --part sfde) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_adnsaux.py --part sfde failed (missing runs or a check); see above"; exit 1; }
say "ALL DONE (N part: summarize_adnsaux.py --part nsaux after the merge)"
