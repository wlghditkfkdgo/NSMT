#!/usr/bin/env bash
# MODI 2026-12-08 (main recipe = head wd 10 + head dropout 0.1, user decision 12-08 "(나) dropout 0.1로 진행하자"; stage 2 of the 16-cell
# ETT table + the Neocortex-removal ablation with that recipe; pre-registered in docs/MODI_PROJECT_LOG.md). Every training line:
# HWD=10 DROP=0.1 (end-to-end, body wd 0.06, head weights wd 10, dropout 0.1 on the head input), runner default patch 8 / stride 4.
#   1. reproduction gate (2 runs, suite flif-v1-ett-hd01-repro): G1 rd_pop_lif_memd HWD=10 DROP=0.1 ETTh1 H96 seed 42 (stored:
#      flif-v1-ett-hdrop0.1h96), G2 spkall_lif ETTh1 H96 seed 42 without HWD / DROP (stored: flif-v1-ett-hwd-repro);
#      summarize_hd01.py --gate-only must pass or nothing else runs.
#   2. pool, 60 runs (seeds 42 / 7 / 2026), longest first:
#      flif-v1-ett-hd01-mid      rd_pop_lif_memd input 96, H192 / H336 x ETTh1 / ETTh2 / ETTm1 / ETTm2           24
#      flif-v1-ett-hd01-full336  rd_pop_lif_memd SEQ=336, H720 x ETTh1 / ETTm1                                      6
#      flif-v1-ett-hd01-full720  rd_pop_lif_memd SEQ=720, H720 x ETTh1 / ETTm1                                      6
#      flif-v1-ett-hd01-wo96     spkall_lif input 96, H720 x 4 datasets (run_ett_mixer.sh)                         12
#      flif-v1-ett-hd01-wo336    spkall_lif SEQ=336, H720 x ETTh1 / ETTm1                                           6
#      flif-v1-ett-hd01-wo720    spkall_lif SEQ=720, H720 x ETTh1 / ETTm1                                           6
#      (one suite per model x input length: DROP and SEQ are not in the runners' stdout names or run folders)
#      Stops unless every suite has its RESULT count and SKIP 0.
#   3. summarize_hd01.py (results/flif-v1-ett-hd01-summary.md / -decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_hd01 "bash nsmt_flif_v1/forecasting/scripts/hd01_driver.sh <train slots>"
# Every line goes to forecasting/results/flif-v1-ett-hd01-pool.log (local). No commits and no code edits while it runs.
# QONLY=<file>: write both queues to <file> and stop (command check; nothing runs).
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting
SG=flif-v1-ett-hd01-repro; SM=flif-v1-ett-hd01-mid; F3=flif-v1-ett-hd01-full336; F7=flif-v1-ett-hd01-full720
W9=flif-v1-ett-hd01-wo96; W3=flif-v1-ett-hd01-wo336; W7=flif-v1-ett-hd01-wo720
PL=$F/results/flif-v1-ett-hd01-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q0=$QD/hd01-repro-$TS.txt; Q=$QD/hd01-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[hd01 $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
if [ -z "${QONLY:-}" ]; then
  for s in $SG $SM $F3 $F7 $W9 $W3 $W7; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
fi
for q in "$Q0" "$Q"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
SF=nsmt_flif_v1/forecasting/scripts
: > "$Q0"
echo "COND=rd_pop_lif_memd SUITE=$SG HWD=10 DROP=0.1 bash $SF/run_ett_dual.sh ETTh1 96 42" >> "$Q0"
echo "COND=spkall_lif SUITE=$SG bash $SF/run_ett_mixer.sh ETTh1 96 42" >> "$Q0"
: > "$Q"
add() {   # add <cond> <ds> <input length> <horizon...>: 3 seeds per horizon
  local c=$1 ds=$2 sq=$3 rn=run_ett_dual.sh su; shift 3
  if [ "$c" = spkall_lif ]; then rn=run_ett_mixer.sh; case $sq in 96) su=$W9 ;; 336) su=$W3 ;; 720) su=$W7 ;; esac
  else case $sq in 96) su=$SM ;; 336) su=$F3 ;; 720) su=$F7 ;; esac; fi
  local sx=""; [ "$sq" = 96 ] || sx=" SEQ=$sq"
  for pl in "$@"; do for s in 42 7 2026; do echo "COND=$c SUITE=$su HWD=10 DROP=0.1$sx bash $SF/$rn $ds $pl $s" >> "$Q"; done; done
}
# longest first (stored run times: pop LIF (나) ETTm1 input 720 about 5 h, input 336 about 2 h; Spikformer(DE) about 3-6x faster)
add rd_pop_lif_memd ETTm1 720 720; add rd_pop_lif_memd ETTm1 336 720; add rd_pop_lif_memd ETTh1 720 720
add rd_pop_lif_memd ETTm1 96 192 336; add rd_pop_lif_memd ETTm2 96 192 336
add spkall_lif ETTm1 720 720; add spkall_lif ETTm1 336 720; add rd_pop_lif_memd ETTh1 336 720
add spkall_lif ETTm1 96 720; add spkall_lif ETTm2 96 720; add rd_pop_lif_memd ETTh1 96 192 336
add spkall_lif ETTh1 720 720; add spkall_lif ETTh1 336 720; add spkall_lif ETTh1 96 720
add rd_pop_lif_memd ETTh2 96 192 336; add spkall_lif ETTh2 96 720
N=$(grep -c . "$Q"); [ "$N" -eq 60 ] || { say "STOP: queue has $N lines"; exit 1; }
for x in "$SM 24" "$F3 6" "$F7 6" "$W9 12" "$W3 6" "$W7 6"; do set -- $x
  n=$(grep -c " SUITE=$1 HWD=10 DROP=0.1" "$Q"); [ "$n" -eq "$2" ] || { say "STOP: queue has $n lines of $1 (want $2)"; exit 1; }; done
if [ -n "${QONLY:-}" ]; then cat "$Q0" "$Q" > "$QONLY"; rm -f "$Q0" "$Q"; echo "queues written to $QONLY (nothing run)"; exit 0; fi
say "stage 1 (reproduction gate) start: 2 jobs, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q0" "0,1" 2>&1 | tee -a "$PL"
(cd "$F" && "$PY" -B summarize_hd01.py --gate-only) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 2 start: $N jobs, slots $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
ok=1
for x in "$SM 24" "$F3 6" "$F7 6" "$W9 12" "$W3 6" "$W7 6"; do set -- $x
  r=$(grep -c '^RESULT' "$F/results/$1/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$1/raw.txt" 2>/dev/null)
  say "stage 2: $1 RESULT ${r:-0} / $2, SKIP ${k:-0}"
  { [ "${r:-0}" -eq "$2" ] && [ "${k:-0}" -eq 0 ]; } || ok=0
done
[ $ok -eq 1 ] || { say "STOP: stage 2 incomplete, the summary is not run"; exit 1; }
(cd "$F" && "$PY" -B summarize_hd01.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_hd01.py failed (missing runs or a check); see above"; exit 1; }
say "ALL DONE"
