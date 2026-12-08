#!/usr/bin/env bash
# MODI 2026-12-08 (AD recipe test; user 12-08 "2. ETT에서 정한 recipe을 적용하고 성능 변화를 지켜보자", choices 19:10 "(나)" = NSMT's epoch
# caps with validation early stopping, "(A)" = after the ETT hd01 pool; pre-registered in docs/MODI_PROJECT_LOG.md). pop LIF (나)
# (rd_pop_lif_memd) only; NSMT's caps EPOCHS = SMD / MSL / PSM 100, SMAP 50, PATIENCE 3; the best-validation weights are tested.
#   1. reproduction gate (1 run, suite flif-v1-ad-hd01-repro): rd_pop_lif_memd SMD seed 42 at the 12-02 protocol (cap 10, no recipe;
#      stored: flif-v1-ad); summarize_adhd01.py --gate-only must pass or nothing else runs.
#   2. pool, 21 runs (seeds 42 / 7 / 2026), longest first (SMAP, PSM, MSL, SMD):
#      flif-v1-ad-hd01      HWD=10 DROP=0.1 (the ETT main recipe) x SMD / MSL / SMAP / PSM                     12
#      flif-v1-ad-nsmtcap   no recipe x MSL / SMAP / PSM (SMD no recipe at cap 100 = the stored flif-v1-ad-ep100 rows)  9
#      Stops unless both suites have their RESULT count and SKIP 0.
#   3. summarize_adhd01.py (results/flif-v1-ad-hd01-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_adhd01 "bash nsmt_flif_v1/anomaly_detection/scripts/adhd01_driver.sh <slots>"
# Every line goes to anomaly_detection/results/flif-v1-ad-hd01-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write both queues to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
A=$PWD/nsmt_flif_v1/anomaly_detection
SG=flif-v1-ad-hd01-repro; SR=flif-v1-ad-hd01; SN=flif-v1-ad-nsmtcap
PL=$A/results/flif-v1-ad-hd01-pool.log
QD=$A/scripts/queues; TS=$(date +%Y%m%d); Q0=$QD/adhd01-repro-$TS.txt; Q=$QD/adhd01-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[adhd01 $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD" "$A/results"
if [ -z "${QONLY:-}" ]; then
  for s in $SG $SR $SN; do [ -e "$A/results/$s/raw.txt" ] && { say "STOP: $A/results/$s/raw.txt exists"; exit 1; }; done
fi
for q in "$Q0" "$Q"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
SF=nsmt_flif_v1/anomaly_detection/scripts
: > "$Q0"
echo "COND=rd_pop_lif_memd SUITE=$SG bash $SF/run_ad_dual.sh SMD 42" >> "$Q0"
: > "$Q"
for ds in SMAP PSM MSL SMD; do
  E=100; [ $ds = SMAP ] && E=50
  for s in 42 7 2026; do echo "COND=rd_pop_lif_memd SUITE=$SR HWD=10 DROP=0.1 EPOCHS=$E PATIENCE=3 bash $SF/run_ad_dual.sh $ds $s" >> "$Q"; done
  [ $ds = SMD ] && continue
  for s in 42 7 2026; do echo "COND=rd_pop_lif_memd SUITE=$SN EPOCHS=$E PATIENCE=3 bash $SF/run_ad_dual.sh $ds $s" >> "$Q"; done
done
N=$(grep -c . "$Q"); [ "$N" -eq 21 ] || { say "STOP: queue has $N lines"; exit 1; }
for x in "$SR 12" "$SN 9"; do set -- $x
  n=$(grep -c " SUITE=$1 " "$Q"); [ "$n" -eq "$2" ] || { say "STOP: queue has $n lines of $1 (want $2)"; exit 1; }; done
if [ -n "${QONLY:-}" ]; then cat "$Q0" "$Q" > "$QONLY"; rm -f "$Q0" "$Q"; echo "queues written to $QONLY (nothing run)"; exit 0; fi
say "stage 1 (reproduction gate) start: 1 job, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q0" "0" 2>&1 | tee -a "$PL"
(cd "$A" && "$PY" -B summarize_adhd01.py --gate-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 2 start: $N jobs, slots $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
ok=1
for x in "$SR 12" "$SN 9"; do set -- $x
  r=$(grep -c '^RESULT' "$A/results/$1/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$A/results/$1/raw.txt" 2>/dev/null)
  say "stage 2: $1 RESULT ${r:-0} / $2, SKIP ${k:-0}"
  { [ "${r:-0}" -eq "$2" ] && [ "${k:-0}" -eq 0 ]; } || ok=0
done
[ $ok -eq 1 ] || { say "STOP: stage 2 incomplete, the summary is not run"; exit 1; }
(cd "$A" && "$PY" -B summarize_adhd01.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_adhd01.py failed (missing runs or a check); see above"; exit 1; }
say "ALL DONE"
