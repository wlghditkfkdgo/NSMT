#!/usr/bin/env bash
# MODI 2026-12-09 (user request 12-09 "4. ETTh2/m2 입력 336 ablation을 진행해보자."; pre-registered in docs/MODI_PROJECT_LOG.md): the 12-08
# Neocortex-removal ablation at input 336 on ETTh2 / ETTm2. Every training line: SEQ=336 HWD=10 DROP=0.1 (the main recipe), H720,
# runner default patch 8 / stride 4.
#   1. reproduction gate (2 runs, suite flif-v1-ett-abl336b-repro): G1 rd_pop_lif_memd SEQ=336 ETTh1 H720 seed 42 (stored:
#      flif-v1-ett-hd01-full336), G2 spkall_lif SEQ=336 ETTh1 H720 seed 42 (stored: flif-v1-ett-hd01-wo336), both with the recipe;
#      summarize_abl336b.py --gate-only must pass or nothing else runs.
#   2. pool, 12 runs (seeds 42 / 7 / 2026), longest first:
#      flif-v1-ett-abl336b-full  rd_pop_lif_memd SEQ=336, H720 x ETTm2 / ETTh2 (run_ett_dual.sh)                   6
#      flif-v1-ett-abl336b-wo    spkall_lif SEQ=336, H720 x ETTm2 / ETTh2 (run_ett_mixer.sh)                       6
#      Stops unless both suites have their RESULT count and SKIP 0.
#   3. summarize_abl336b.py (results/flif-v1-ett-abl336b-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_abl336b "bash nsmt_flif_v1/forecasting/scripts/abl336b_driver.sh <train slots>"
# Every line goes to forecasting/results/flif-v1-ett-abl336b-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write both queues to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,0,1}; GG=${GATE_GPUS:-0,1}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting
SG=flif-v1-ett-abl336b-repro; SF3=flif-v1-ett-abl336b-full; SW3=flif-v1-ett-abl336b-wo
PL=$F/results/flif-v1-ett-abl336b-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q0=$QD/abl336b-repro-$TS.txt; Q=$QD/abl336b-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[abl336b $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
if [ -z "${QONLY:-}" ]; then
  for s in $SG $SF3 $SW3; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
fi
for q in "$Q0" "$Q"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
SF=nsmt_flif_v1/forecasting/scripts
: > "$Q0"
echo "COND=rd_pop_lif_memd SUITE=$SG HWD=10 DROP=0.1 SEQ=336 bash $SF/run_ett_dual.sh ETTh1 720 42" >> "$Q0"
echo "COND=spkall_lif SUITE=$SG HWD=10 DROP=0.1 SEQ=336 bash $SF/run_ett_mixer.sh ETTh1 720 42" >> "$Q0"
: > "$Q"
add() {   # add <cond> <ds>: 3 seeds, H720, input 336
  local c=$1 ds=$2 rn=run_ett_dual.sh su=$SF3
  [ "$c" = spkall_lif ] && { rn=run_ett_mixer.sh; su=$SW3; }
  for s in 42 7 2026; do echo "COND=$c SUITE=$su HWD=10 DROP=0.1 SEQ=336 bash $SF/$rn $ds 720 $s" >> "$Q"; done
}
# longest first (stored input-336 run times: pop LIF (나) ETTm1 5135-7130 s, ETTh1 1052-1434 s; Spikformer(DE) ETTm1 1187-2183 s, ETTh1 429-634 s)
add rd_pop_lif_memd ETTm2; add spkall_lif ETTm2; add rd_pop_lif_memd ETTh2; add spkall_lif ETTh2
N=$(grep -c . "$Q"); [ "$N" -eq 12 ] || { say "STOP: queue has $N lines"; exit 1; }
for x in "$SF3 6" "$SW3 6"; do set -- $x
  n=$(grep -c " SUITE=$1 HWD=10 DROP=0.1 SEQ=336 " "$Q"); [ "$n" -eq "$2" ] || { say "STOP: queue has $n lines of $1 (want $2)"; exit 1; }; done
if [ -n "${QONLY:-}" ]; then cat "$Q0" "$Q" > "$QONLY"; rm -f "$Q0" "$Q"; echo "queues written to $QONLY (nothing run)"; exit 0; fi
say "stage 1 (reproduction gate) start: 2 jobs, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q0" "$GG" 2>&1 | tee -a "$PL"
(cd "$F" && "$PY" -B summarize_abl336b.py --gate-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 2 start: $N jobs, slots $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
ok=1
for x in "$SF3 6" "$SW3 6"; do set -- $x
  r=$(grep -c '^RESULT' "$F/results/$1/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$1/raw.txt" 2>/dev/null)
  say "stage 2: $1 RESULT ${r:-0} / $2, SKIP ${k:-0}"
  { [ "${r:-0}" -eq "$2" ] && [ "${k:-0}" -eq 0 ]; } || ok=0
done
[ $ok -eq 1 ] || { say "STOP: stage 2 incomplete, the summary is not run"; exit 1; }
(cd "$F" && "$PY" -B summarize_abl336b.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_abl336b.py failed (missing runs or a check); see above"; exit 1; }
say "ALL DONE"
