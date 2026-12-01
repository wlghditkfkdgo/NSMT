#!/usr/bin/env bash
# MODI 2026-12-02 (Neocortex neuron swap, plan 1-snuggly-galaxy.md; user decisions 12-01 / 12-02; pre-registered in
# docs/MODI_PROJECT_LOG.md).
#   1. reproduction gate (2 runs): rd_pop_lif_memd ETTh1 H96 seed 42 PATCH=32 (suite flif-v1-ett-nswap-repro; stored: flif-v1-ett-m1)
#      and MIT-BIH seed 42 (flif-v1-mitbih-nswap-repro; stored: flif-v1-mitbih-rd); check_nswap_repro.py must pass or nothing else runs.
#   2. pool, 150 runs, seeds 42 / 7 / 2026:
#        part 1 (patch 32 / stride 16): rd_dh_memd and rd_pop_lif_memd_ltau TAULR=0.02, ETT ETTh1 / ETTm1 x H96 / H720 (PATCH=32)
#               and MIT-BIH (patch 32 = default)                                                                              30
#        part 2 (patch / stride 8 / 4 and 16 / 8): rd_selflif_memd, rd_flif7_memd, rd_pop_lif_memd (run_ett_dual.sh /
#               run_mitbih4.sh), spkall_lif (ETT: run_ett_mixer.sh); ETT 8 / 4 = no PATCH (dataset default 8), 16 / 8 = PATCH=16;
#               MIT-BIH PATCH=8 / PATCH=16                                                                                     120
#      ETT rows -> suite flif-v1-ett-nswap, MIT-BIH rows -> flif-v1-mitbih-nswap. Longest first (order from the smoke timing).
#      Stops unless RESULT 120 + 30 and SKIP 0.
#   3. summarize_nswap.py (results/flif-v1-nswap-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_nswap "bash nsmt_flif_v1/forecasting/scripts/nswap_driver.sh <gpu slots>"
# Every line goes to forecasting/results/flif-v1-nswap-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write both queues to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification
SE=flif-v1-ett-nswap; SM=flif-v1-mitbih-nswap; SER=flif-v1-ett-nswap-repro; SMR=flif-v1-mitbih-nswap-repro; PL=$F/results/flif-v1-nswap-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q0=$QD/nswap-repro-$TS.txt; Q=$QD/nswap-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[nswap $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
if [ -z "${QONLY:-}" ]; then
  for s in $SE $SER; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
  for s in $SM $SMR; do [ -e "$C/results/$s/raw.txt" ] && { say "STOP: $C/results/$s/raw.txt exists"; exit 1; }; done
fi
for q in "$Q0" "$Q"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
SF=nsmt_flif_v1/forecasting/scripts; SC=nsmt_flif_v1/classification/scripts
: > "$Q0"
echo "COND=rd_pop_lif_memd SUITE=$SER PATCH=32 bash $SF/run_ett_dual.sh ETTh1 96 42" >> "$Q0"
echo "COND=rd_pop_lif_memd SUITE=$SMR bash $SC/run_mitbih4.sh 42" >> "$Q0"
: > "$Q"
ett() {   # ett <env words> <cond>: 12 lines (ETTh1 / ETTm1 x H96 / H720 x seeds); spkall_* go to the mixer runner
  local rn=run_ett_dual.sh; [[ $2 == spkall_* ]] && rn=run_ett_mixer.sh
  for ds in ${DSS:-ETTm1 ETTh1}; do for pl in 96 720; do for s in 42 7 2026; do
    echo "COND=$2 SUITE=$SE${1:+ $1} bash $SF/$rn $ds $pl $s" >> "$Q"; done; done; done
}
mit() { for s in 42 7 2026; do echo "COND=$2 SUITE=$SM${1:+ $1} bash $SC/run_mitbih4.sh $s" >> "$Q"; done; }
# order: longest first (memory+f-LIF / f-LIF at 46 and 24 tokens, then 23 / 12 tokens, then the rest)
for c in rd_selflif_memd rd_flif7_memd; do mit "PATCH=8" $c; DSS=ETTm1 ett "" $c; done
for c in rd_selflif_memd rd_flif7_memd; do mit "PATCH=16" $c; DSS=ETTm1 ett "PATCH=16" $c; DSS=ETTh1 ett "" $c; done
for c in rd_pop_lif_memd spkall_lif; do mit "PATCH=8" $c; DSS=ETTm1 ett "" $c; done
mit "" rd_dh_memd; mit "TAULR=0.02" rd_pop_lif_memd_ltau
DSS=ETTm1 ett "PATCH=32" rd_dh_memd; DSS=ETTm1 ett "PATCH=32 TAULR=0.02" rd_pop_lif_memd_ltau
for c in rd_pop_lif_memd spkall_lif; do mit "PATCH=16" $c; DSS=ETTm1 ett "PATCH=16" $c; DSS=ETTh1 ett "" $c; done
for c in rd_selflif_memd rd_flif7_memd rd_pop_lif_memd spkall_lif; do DSS=ETTh1 ett "PATCH=16" $c; done
DSS=ETTh1 ett "PATCH=32" rd_dh_memd; DSS=ETTh1 ett "PATCH=32 TAULR=0.02" rd_pop_lif_memd_ltau
N=$(grep -c . "$Q"); [ "$N" -eq 150 ] || { say "STOP: queue has $N lines"; exit 1; }
NE=$(grep -c "SUITE=$SE " "$Q"); NM=$(grep -c "SUITE=$SM " "$Q")
[ "$NE" -eq 120 ] && [ "$NM" -eq 30 ] || { say "STOP: queue has $NE ETT / $NM MIT-BIH lines"; exit 1; }
if [ -n "${QONLY:-}" ]; then cat "$Q0" "$Q" > "$QONLY"; rm -f "$Q0" "$Q"; echo "queues written to $QONLY (nothing run)"; exit 0; fi
say "stage 1 (reproduction gate) start: 2 jobs, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q0" "0,1" 2>&1 | tee -a "$PL"
(cd "$F" && "$PY" -B check_nswap_repro.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 2 start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
r=$(grep -c '^RESULT' "$F/results/$SE/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$SE/raw.txt" 2>/dev/null)
rm_=$(grep -c '^RESULT' "$C/results/$SM/raw.txt" 2>/dev/null); km=$(grep -c '^SKIP' "$C/results/$SM/raw.txt" 2>/dev/null)
say "stage 2: $SE RESULT ${r:-0} / 120, SKIP ${k:-0}; $SM RESULT ${rm_:-0} / 30, SKIP ${km:-0}"
if [ "${r:-0}" -ne 120 ] || [ "${k:-0}" -ne 0 ] || [ "${rm_:-0}" -ne 30 ] || [ "${km:-0}" -ne 0 ]; then say "STOP: stage 2 incomplete, the summary is not run"; exit 1; fi
(cd "$F" && "$PY" -B summarize_nswap.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_nswap.py failed"; exit 1; }
say "ALL DONE"
