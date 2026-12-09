#!/usr/bin/env bash
# MODI 2026-12-09 (user 12-09 "1. (a)로 진행하자" = Spikformer(DE) at NSMT's epoch caps, NSMT lr; "2. AD aux를 기존 NSMT 것으로 하는 것에
# 대해서: - 설계상 논리적으로 타당한지 검증해줘. - 발화가 어떻게 달라지는 지 실험을 통해 분석해줘."; pre-registered in docs/MODI_PROJECT_LOG.md).
#   1. reproduction gates (2 runs, suite flif-v1-ad-nsaux-repro), at the 12-02 protocol (cap 10, no recipe): rd_pop_lif_memd SMD 42 vs the
#      stored flif-v1-ad row and spkall_lif SMD 42 vs the stored flif-v1-ad-sfde row (the modified train_ad.py / run_ad_dual.sh leave both
#      default paths unchanged); summarize_adnsaux.py --gate-only must pass or nothing else runs.
#   2. pool, 15 runs (seeds 42 / 7 / 2026), longest first:
#      flif-v1-ad-sfdecap  spkall_lif (Spikformer(DE)) at NSMT caps: SMAP (EPOCHS 50), PSM, MSL (EPOCHS 100), PATIENCE 3        9
#                          (SMD at cap 100 = the stored flif-v1-ad-ep100 spkall_lif rows, reused)
#      flif-v1-ad-nsaux    rd_pop_lif_memd_nsaux (pop LIF (나) + NSMT's own AD aux, per-dataset NSMT alpha / keep_ratio):          6
#                          PSM, SMD, EPOCHS 100, PATIENCE 3, no recipe
#      Stops unless both suites have their RESULT count and SKIP 0.
#   3. summarize_adnsaux.py --part sfde (S verdict; every input is in this worktree or stored). The N part (NSMT aux vs none / vs the
#      accumulation aux) needs the PSM rows of flif-v1-ad-auxcap from the other pool: run summarize_adnsaux.py --part nsaux after that
#      pool has finished and its results are merged.
# Run from NSMT/ (worktree wt-nsmt-adnsaux) in tmux with DATA_ROOT set to the main worktree's NSMT/anomaly_detection/dataset:
#   tmux new-session -d -s flif_adnsaux "DATA_ROOT=... bash nsmt_flif_v1/anomaly_detection/scripts/adnsaux_driver.sh <slots>"
# Every line goes to anomaly_detection/results/flif-v1-ad-nsaux-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write both queues to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,0,1,2,3}; GG=${GATE_GPUS:-0,1}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
A=$PWD/nsmt_flif_v1/anomaly_detection
SG=flif-v1-ad-nsaux-repro; SS=flif-v1-ad-sfdecap; SN=flif-v1-ad-nsaux
PL=$A/results/flif-v1-ad-nsaux-pool.log
QD=$A/scripts/queues; TS=$(date +%Y%m%d); Q0=$QD/adnsaux-repro-$TS.txt; Q=$QD/adnsaux-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[adnsaux $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD" "$A/results"
if [ -z "${QONLY:-}" ]; then
  for s in $SG $SS $SN; do [ -e "$A/results/$s/raw.txt" ] && { say "STOP: $A/results/$s/raw.txt exists"; exit 1; }; done
  [ -n "${DATA_ROOT:-}" ] && [ -d "$DATA_ROOT/SMD" ] || { say "STOP: DATA_ROOT not set or without SMD"; exit 1; }
fi
for q in "$Q0" "$Q"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
SF=nsmt_flif_v1/anomaly_detection/scripts
: > "$Q0"
echo "COND=rd_pop_lif_memd SUITE=$SG bash $SF/run_ad_dual.sh SMD 42" >> "$Q0"
echo "COND=spkall_lif SUITE=$SG bash $SF/run_ad_dual.sh SMD 42" >> "$Q0"
: > "$Q"
for s in 42 7 2026; do echo "COND=spkall_lif SUITE=$SS EPOCHS=50 PATIENCE=3 bash $SF/run_ad_dual.sh SMAP $s" >> "$Q"; done
for s in 42 7 2026; do echo "COND=rd_pop_lif_memd_nsaux SUITE=$SN EPOCHS=100 PATIENCE=3 bash $SF/run_ad_dual.sh PSM $s" >> "$Q"; done
for ds in PSM MSL; do
  for s in 42 7 2026; do echo "COND=spkall_lif SUITE=$SS EPOCHS=100 PATIENCE=3 bash $SF/run_ad_dual.sh $ds $s" >> "$Q"; done
done
for s in 42 7 2026; do echo "COND=rd_pop_lif_memd_nsaux SUITE=$SN EPOCHS=100 PATIENCE=3 bash $SF/run_ad_dual.sh SMD $s" >> "$Q"; done
N=$(grep -c . "$Q"); [ "$N" -eq 15 ] || { say "STOP: queue has $N lines"; exit 1; }
for x in "$SS 9" "$SN 6"; do set -- $x
  n=$(grep -c " SUITE=$1 " "$Q"); [ "$n" -eq "$2" ] || { say "STOP: queue has $n lines of $1 (want $2)"; exit 1; }; done
if [ -n "${QONLY:-}" ]; then cat "$Q0" "$Q" > "$QONLY"; rm -f "$Q0" "$Q"; echo "queues written to $QONLY (nothing run)"; exit 0; fi
export DATA_ROOT
say "stage 1 (reproduction gates) start: 2 jobs, sha $(git rev-parse --short HEAD), DATA_ROOT $DATA_ROOT"
bash scripts/gpu_pool2.sh "$Q0" "$GG" 2>&1 | tee -a "$PL"
(cd "$A" && "$PY" -B summarize_adnsaux.py --gate-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 2 start: $N jobs, slots $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
ok=1
for x in "$SS 9" "$SN 6"; do set -- $x
  r=$(grep -c '^RESULT' "$A/results/$1/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$A/results/$1/raw.txt" 2>/dev/null)
  say "stage 2: $1 RESULT ${r:-0} / $2, SKIP ${k:-0}"
  { [ "${r:-0}" -eq "$2" ] && [ "${k:-0}" -eq 0 ]; } || ok=0
done
[ $ok -eq 1 ] || { say "STOP: stage 2 incomplete, the summary is not run"; exit 1; }
(cd "$A" && "$PY" -B summarize_adnsaux.py --part sfde) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_adnsaux.py --part sfde failed (missing runs or a check); see above"; exit 1; }
say "ALL DONE (N part: summarize_adnsaux.py --part nsaux after the flif-v1-ad-aux pool and the merge)"
