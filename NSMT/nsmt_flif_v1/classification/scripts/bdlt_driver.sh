#!/usr/bin/env bash
# MODI 2026-11-30 (user decision 11-30 "1. 둘 다 2. 평균, 합, 방향별 BN 후 합, 방향마다 채널 절반 concat, 채널별 gate 3. MIT-BIH, ETT 일부 먼저
# 진행 4. 뻄 5. 역방향 입력 투영 공유"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-30): MUX-free bidirectional Neocortex (5 membrane
# merges, reverse direction on the shared input projection) and learnable-tau Neocortex, each against the stored unidirectional fixed-tau
# model and Spikformer(DE).
#   1. pool, 111 runs (reproductions first, then ETT, then MIT-BIH):
#        reproductions  rd_pop_lif_memd ETTh2 H96 seed 42 (patch 32), rd_pop_lif_memd / rd_lif_memd MIT-BIH seed 42             (3)
#        ETT            rd_pop_lif_memd_<v> x ETTm2 / ETTh2 x H96 / H720 x seeds 42 / 7 / 2026, patch 32   suite flif-v1-ett-bdlt  (72)
#        MIT-BIH        rd_<pop_lif|lif>_memd_<v> x seeds 42 / 7 / 2026                                     suite flif-v1-mitbih-bdlt (36)
#      v = bdmean bdsum bdbnsum bdhalf bdgate ltau. Stops unless ETT RESULT 73 / MIT-BIH RESULT 38 and SKIP 0.
#   2. tau_report_bdlt.py (learned time constants, CPU) and 3. summarize_bdlt.py (summary.md, decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_bdlt "bash nsmt_flif_v1/classification/scripts/bdlt_driver.sh 0,1,2,3,0,1,2,3"
# QONLY=<file>: write the queue to <file> and exit (for check_bdlt_cmd.sh). Every line goes to
# classification/results/flif-v1-cls-bdlt-pool.log (local). No commits and no code edits while it runs.
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
C=$PWD/nsmt_flif_v1/classification; F=$PWD/nsmt_flif_v1/forecasting; QD=$C/scripts/queues; TS=$(date +%Y%m%d)
SM=flif-v1-mitbih-bdlt; SE=flif-v1-ett-bdlt; PL=$C/results/flif-v1-cls-bdlt-pool.log
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; RE=nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh
V="bdmean bdsum bdbnsum bdhalf bdgate ltau"
queue() {
  : > "$1"
  echo "COND=rd_pop_lif_memd SUITE=$SE PATCH=32 bash $RE ETTh2 96 42" >> "$1"
  echo "COND=rd_pop_lif_memd SUITE=$SM bash $RM 42" >> "$1"
  echo "COND=rd_lif_memd SUITE=$SM bash $RM 42" >> "$1"
  for ds in ETTm2 ETTh2; do for v in $V; do for pl in 96 720; do for s in 42 7 2026; do
    echo "COND=rd_pop_lif_memd_$v SUITE=$SE PATCH=32 bash $RE $ds $pl $s" >> "$1"
  done; done; done; done
  for n in pop_lif lif; do for v in $V; do for s in 42 7 2026; do
    echo "COND=rd_${n}_memd_$v SUITE=$SM bash $RM $s" >> "$1"
  done; done; done
}
if [ -n "${QONLY:-}" ]; then queue "$QONLY"; exit 0; fi
say() { echo "[bdlt $(date '+%F %T')] $*" | tee -a "$PL"; }
mkdir -p "$QD"; Q=$QD/bdlt-$TS.txt
[ -e "$C/results/$SM/raw.txt" ] && { say "STOP: results/$SM/raw.txt exists"; exit 1; }
[ -e "$F/results/$SE/raw.txt" ] && { say "STOP: forecasting results/$SE/raw.txt exists"; exit 1; }
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
queue "$Q"
N=$(grep -c . "$Q"); [ "$N" -eq 111 ] || { say "STOP: queue has $N lines"; exit 1; }
say "stage 1 start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
rm_=$(grep -c '^RESULT' "$C/results/$SM/raw.txt" 2>/dev/null); km=$(grep -c '^SKIP' "$C/results/$SM/raw.txt" 2>/dev/null)
re_=$(grep -c '^RESULT' "$F/results/$SE/raw.txt" 2>/dev/null); ke=$(grep -c '^SKIP' "$F/results/$SE/raw.txt" 2>/dev/null)
say "stage 1: ETT RESULT ${re_:-0} / 73, SKIP ${ke:-0}; MIT-BIH RESULT ${rm_:-0} / 38, SKIP ${km:-0}"
if [ "${re_:-0}" -ne 73 ] || [ "${ke:-0}" -ne 0 ] || [ "${rm_:-0}" -ne 38 ] || [ "${km:-0}" -ne 0 ]; then
  say "STOP: stage 1 incomplete, later stages not run"; exit 1; fi
(cd "$C" && "$PY" -B tau_report_bdlt.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: tau_report_bdlt.py failed"; exit 1; }
(cd "$C" && "$PY" -B summarize_bdlt.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_bdlt.py failed"; exit 1; }
say "ALL DONE"
