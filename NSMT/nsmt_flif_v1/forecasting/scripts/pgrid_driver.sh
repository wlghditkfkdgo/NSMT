#!/usr/bin/env bash
# MODI 2026-11-29 (user request 11-29 "입력 96에서 적절한 patch 길이와 slide를 탐색해보자"; answers: full grid, Spikformer(DE) only at the
# chosen setting, adopt only past the test adoption bar): patch length x token step grid of the tuned pop LIF (나), suite
# flif-v1-ett-pgrid (pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-29).
#   1. pool, 180 runs: rd_pop_lif_memd at the 15 new (P, S) points (P in 8 12 16 24 32 48, S in P/4 P/2 P; (8, 4), (16, 8), (32, 16)
#      exist) x ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026; ETTm2 first, more tokens first. Stops unless RESULT 180 and SKIP 0.
#   2. summarize_pgrid.py --stage select (validation only) -> stage-2 queue: Spikformer(DE) at the chosen point where it has no rows (0-12)
#   3. pool stage 2, then summarize_pgrid.py --stage final (summary.md, decision.json).
# Run from NSMT/ in tmux:
#   tmux new-session -d -s flif_pgrid "bash nsmt_flif_v1/forecasting/scripts/pgrid_driver.sh 0,1,2,3,0,1,2,3"
# Every line goes to forecasting/results/flif-v1-ett-pgrid-pool.log (local). No commits and no code edits while it runs.
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; SU=flif-v1-ett-pgrid; RS=$F/results/$SU; PL=$F/results/$SU-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q1=$QD/pgrid-1-$TS.txt; Q2=$QD/pgrid-2-$TS.txt
say() { echo "[pgrid $(date '+%F %T')] $*" | tee -a "$PL"; }
mkdir -p "$QD"
[ -e "$RS/raw.txt" ] && { say "STOP: $RS/raw.txt exists"; exit 1; }
for q in "$Q1" "$Q2"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
S=nsmt_flif_v1/forecasting/scripts
: > "$Q1"
for ds in ETTm2 ETTh2; do
  for ps in $(for P in 8 12 16 24 32 48; do for X in $((P / 4)) $((P / 2)) $P; do
                case "$P/$X" in 8/4|16/8|32/16) continue ;; esac; echo "$(( (96 - P) / X + 2 )):$P:$X"; done; done | sort -t: -k1,1nr); do
    IFS=: read -r n P X <<<"$ps"; st=""; [ $((X * 2)) -ne $P ] && st=" STRIDE=$X"
    for pl in 96 720; do for s in 42 7 2026; do
      echo "COND=rd_pop_lif_memd SUITE=$SU PATCH=$P$st bash $S/run_ett_dual.sh $ds $pl $s" >> "$Q1"
    done; done
  done
done
N=$(grep -c . "$Q1"); [ "$N" -eq 180 ] || { say "STOP: queue has $N lines"; exit 1; }
pool() {   # pool <stage> <queue> <expected RESULT total>
  local n r k; n=$(grep -c . "$2")
  if [ "$n" -eq 0 ]; then say "stage $1: no jobs"; return; fi
  say "stage $1 start: $n jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
  bash scripts/gpu_pool2.sh "$2" "$GPUS" 2>&1 | tee -a "$PL"
  r=$(grep -c '^RESULT' "$RS/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$RS/raw.txt" 2>/dev/null)
  say "stage $1: RESULT ${r:-0} / $3, SKIP ${k:-0}"
  if [ "${r:-0}" -ne "$3" ] || [ "${k:-0}" -ne 0 ]; then say "STOP: stage $1 incomplete, later stages not run"; exit 1; fi
}
sel() {
  (cd "$F" && "$PY" summarize_pgrid.py "$@") 2>&1 | tee -a "$PL"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_pgrid.py $* failed"; exit 1; }
}
pool 1 "$Q1" 180
sel --stage select --queue "$Q2"; N2=$(grep -c . "$Q2")
pool 2 "$Q2" $((180 + N2))
sel --stage final
say "ALL DONE"
