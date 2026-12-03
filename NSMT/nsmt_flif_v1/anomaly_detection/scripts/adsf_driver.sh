#!/usr/bin/env bash
# MODI 2026-12-03 (AD, Spikformer(DE) without relative position bias; user request 12-03 "SF-DE 모델(PE없음)과 비교하면 성능 차이가
# 어떻게 되는지 popLIF(나)와 그것의 +aux 모델 기준으로 비교해줘"; pre-registered in docs/MODI_PROJECT_LOG.md).
#   1. pool, 22 jobs (scripts/run_ad_dual.sh):
#      - reproduction gate: rd_pop_lif_memd (pop LIF (나)) SMD seed 42, suite flif-v1-ad-sfde-repro (first: the shortest run);
#      - spkall_lif (Spikformer(DE), --ssa_pe 0, RELIANCE 0) x SMAP / MSL / PSM / SMD x seeds 42 / 7 / 2026, the 12-02 AD protocol
#        unchanged (10 epochs, patience 3), suite flif-v1-ad-sfde;
#      - epoch-cap pilot (user question 12-03 "'학습 상한'을 늘리면 성능이 더 괜찮아 질수도 있겠는데?", option (나)): rd_pop_lif_memd /
#        rd_pop_lif_memd_acc / spkall_lif x SMD x seeds 42 / 7 / 2026 with NSMT's own cap EPOCHS=100 (patience 3), suite flif-v1-ad-ep100.
#      Order: gate, SMAP, the pilot, MSL, PSM, SMD (longest first). Stops unless RESULT 12 + 1 + 9 and SKIP 0.
#   2. summarize_adsf.py --repro-only (the gate), then summarize_adsf.py (results/flif-v1-adsf-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_adsf "bash nsmt_flif_v1/anomaly_detection/scripts/adsf_driver.sh <gpu slots>"
# Every line goes to anomaly_detection/results/flif-v1-adsf-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write the queue to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
A=$PWD/nsmt_flif_v1/anomaly_detection
SE=flif-v1-ad-sfde; SER=flif-v1-ad-sfde-repro; SEP=flif-v1-ad-ep100; PL=$A/results/flif-v1-adsf-pool.log
QD=$A/scripts/queues; TS=$(date +%Y%m%d); Q=$QD/adsf-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[adsf $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD" "$A/results"
if [ -z "${QONLY:-}" ]; then
  for s in $SE $SER $SEP; do [ -e "$A/results/$s/raw.txt" ] && { say "STOP: $A/results/$s/raw.txt exists"; exit 1; }; done
fi
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
SF=nsmt_flif_v1/anomaly_detection/scripts
: > "$Q"
echo "COND=rd_pop_lif_memd SUITE=$SER bash $SF/run_ad_dual.sh SMD 42" >> "$Q"
for s in 42 7 2026; do echo "COND=spkall_lif SUITE=$SE bash $SF/run_ad_dual.sh SMAP $s" >> "$Q"; done
for c in rd_pop_lif_memd rd_pop_lif_memd_acc spkall_lif; do for s in 42 7 2026; do
  echo "COND=$c SUITE=$SEP EPOCHS=100 PATIENCE=3 bash $SF/run_ad_dual.sh SMD $s" >> "$Q"; done; done
for ds in MSL PSM SMD; do for s in 42 7 2026; do
  echo "COND=spkall_lif SUITE=$SE bash $SF/run_ad_dual.sh $ds $s" >> "$Q"; done; done
N=$(grep -c . "$Q"); [ "$N" -eq 22 ] || { say "STOP: queue has $N lines"; exit 1; }
if [ -n "${QONLY:-}" ]; then cp "$Q" "$QONLY"; rm -f "$Q"; echo "queue written to $QONLY (nothing run)"; exit 0; fi
say "pool start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
r=$(grep -c '^RESULT' "$A/results/$SE/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$A/results/$SE/raw.txt" 2>/dev/null)
r2=$(grep -c '^RESULT' "$A/results/$SER/raw.txt" 2>/dev/null); k2=$(grep -c '^SKIP' "$A/results/$SER/raw.txt" 2>/dev/null)
r3=$(grep -c '^RESULT' "$A/results/$SEP/raw.txt" 2>/dev/null); k3=$(grep -c '^SKIP' "$A/results/$SEP/raw.txt" 2>/dev/null)
say "pool: $SE RESULT ${r:-0} / 12, SKIP ${k:-0}; $SER RESULT ${r2:-0} / 1, SKIP ${k2:-0}; $SEP RESULT ${r3:-0} / 9, SKIP ${k3:-0}"
if [ "${r:-0}" -ne 12 ] || [ "${k:-0}" -ne 0 ] || [ "${r2:-0}" -ne 1 ] || [ "${k2:-0}" -ne 0 ] || [ "${r3:-0}" -ne 9 ] || [ "${k3:-0}" -ne 0 ]; then say "STOP: pool incomplete, the summary is not run"; exit 1; fi
(cd "$A" && "$PY" -B summarize_adsf.py --repro-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, no verdicts"; exit 1; }
(cd "$A" && "$PY" -B summarize_adsf.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_adsf.py failed"; exit 1; }
say "ALL DONE"
