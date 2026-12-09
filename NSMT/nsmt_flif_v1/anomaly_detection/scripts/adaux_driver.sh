#!/usr/bin/env bash
# MODI 2026-12-09 (user request 12-09 "2. head wd 10 + head dropout 0.1 을 [pop LIF (나) + aux]에 적용하고 NSMT 상한으로 AD를 측정해줘. 주요
# 데이터셋 두 개만 골라서 실험을 진행하고 결과를 비교해줘."; pre-registered in docs/MODI_PROJECT_LOG.md). pop LIF (나) + aux
# (rd_pop_lif_memd_acc) on SMD and PSM; NSMT's cap EPOCHS = 100, PATIENCE 3; the best-validation weights are tested.
#   1. reproduction gate (1 run, suite flif-v1-ad-aux-repro): rd_pop_lif_memd_acc SMD seed 42 at the 12-02 protocol (cap 10, no recipe;
#      stored: flif-v1-ad); summarize_adaux.py --gate-only must pass or nothing else runs.
#   2. pool, 9 runs (seeds 42 / 7 / 2026), longest first (PSM, SMD):
#      flif-v1-ad-auxhd01   HWD=10 DROP=0.1 (the ETT main recipe) x PSM / SMD                                     6
#      flif-v1-ad-auxcap    no recipe x PSM (SMD no recipe at cap 100 = the stored flif-v1-ad-ep100 aux rows)     3
#      Stops unless both suites have their RESULT count and SKIP 0.
#   3. summarize_adaux.py (results/flif-v1-ad-aux-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_adaux "bash nsmt_flif_v1/anomaly_detection/scripts/adaux_driver.sh <slots>"
# Every line goes to anomaly_detection/results/flif-v1-ad-aux-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write both queues to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-2,3,2,3}; GG=${GATE_GPU:-2}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
A=$PWD/nsmt_flif_v1/anomaly_detection
SG=flif-v1-ad-aux-repro; SR=flif-v1-ad-auxhd01; SN=flif-v1-ad-auxcap
PL=$A/results/flif-v1-ad-aux-pool.log
QD=$A/scripts/queues; TS=$(date +%Y%m%d); Q0=$QD/adaux-repro-$TS.txt; Q=$QD/adaux-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[adaux $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD" "$A/results"
if [ -z "${QONLY:-}" ]; then
  for s in $SG $SR $SN; do [ -e "$A/results/$s/raw.txt" ] && { say "STOP: $A/results/$s/raw.txt exists"; exit 1; }; done
fi
for q in "$Q0" "$Q"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
SF=nsmt_flif_v1/anomaly_detection/scripts
: > "$Q0"
echo "COND=rd_pop_lif_memd_acc SUITE=$SG bash $SF/run_ad_dual.sh SMD 42" >> "$Q0"
: > "$Q"
for ds in PSM SMD; do
  for s in 42 7 2026; do echo "COND=rd_pop_lif_memd_acc SUITE=$SR HWD=10 DROP=0.1 EPOCHS=100 PATIENCE=3 bash $SF/run_ad_dual.sh $ds $s" >> "$Q"; done
  [ $ds = SMD ] && continue
  for s in 42 7 2026; do echo "COND=rd_pop_lif_memd_acc SUITE=$SN EPOCHS=100 PATIENCE=3 bash $SF/run_ad_dual.sh $ds $s" >> "$Q"; done
done
N=$(grep -c . "$Q"); [ "$N" -eq 9 ] || { say "STOP: queue has $N lines"; exit 1; }
for x in "$SR 6" "$SN 3"; do set -- $x
  n=$(grep -c " SUITE=$1 " "$Q"); [ "$n" -eq "$2" ] || { say "STOP: queue has $n lines of $1 (want $2)"; exit 1; }; done
if [ -n "${QONLY:-}" ]; then cat "$Q0" "$Q" > "$QONLY"; rm -f "$Q0" "$Q"; echo "queues written to $QONLY (nothing run)"; exit 0; fi
say "stage 1 (reproduction gate) start: 1 job, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q0" "$GG" 2>&1 | tee -a "$PL"
(cd "$A" && "$PY" -B summarize_adaux.py --gate-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 2 start: $N jobs, slots $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
ok=1
for x in "$SR 6" "$SN 3"; do set -- $x
  r=$(grep -c '^RESULT' "$A/results/$1/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$A/results/$1/raw.txt" 2>/dev/null)
  say "stage 2: $1 RESULT ${r:-0} / $2, SKIP ${k:-0}"
  { [ "${r:-0}" -eq "$2" ] && [ "${k:-0}" -eq 0 ]; } || ok=0
done
[ $ok -eq 1 ] || { say "STOP: stage 2 incomplete, the summary is not run"; exit 1; }
(cd "$A" && "$PY" -B summarize_adaux.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_adaux.py failed (missing runs or a check); see above"; exit 1; }
say "ALL DONE"
