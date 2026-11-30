#!/usr/bin/env bash
# MODI 2026-11-30 (user decision 11-30 "1. [16 run + 학습 없는 의존도 평가] 진행"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-30):
# Neocortex memory / order controls of the base pop LIF (na) (query pop LIF msn SpikeDE, Neocortex membrane as the queries) on MIT-BIH
# and Sleep-EDF, where the base passes Spikformer(DE) (11-29 rd batch).
#   1. pool, 18 runs (Sleep first):
#        Sleep-EDF  q_pop_lif_memd_nml / q_pop_lif_memd_nshuf x folds 0-4, lr 0.003      suite flif-v1-sleep-ctl     (10)
#                   q_pop_lif_memd fold 0 (reproduction of the stored flif-v1-sleep5 run)                            (1)
#        MIT-BIH    rd_pop_lif_memd_nml / rd_pop_lif_memd_nshuf x seeds 42 / 7 / 2026      suite flif-v1-mitbih-ctl    (6)
#                   rd_pop_lif_memd seed 42 (reproduction of the stored flif-v1-mitbih-rd run)                       (1)
#      _nml = memoryless Neocortex (no state crosses tokens), _nshuf = the Neocortex reads the tokens in a shuffled order.
#      Stops unless Sleep RESULT 11 / MIT-BIH RESULT 7 and SKIP 0.
#   2. no-training reliance evaluation (order_eval_ctl.py, 4 shards on the GPUs) and 3. summarize_ctl.py (summary.md, decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_ctl "bash nsmt_flif_v1/classification/scripts/ctl_driver.sh 0,1,2,3,0,1,2,3"
# QONLY=<file>: write the queue to <file> and exit (for check_ctl_cmd.sh). Every line goes to
# classification/results/flif-v1-cls-ctl-pool.log (local). No commits and no code edits while it runs.
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
C=$PWD/nsmt_flif_v1/classification; QD=$C/scripts/queues; TS=$(date +%Y%m%d)
SM=flif-v1-mitbih-ctl; SL=flif-v1-sleep-ctl; PL=$C/results/flif-v1-cls-ctl-pool.log
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; RS=nsmt_flif_v1/classification/scripts/run_sleep.sh
queue() {
  : > "$1"
  for f in 0 1 2 3 4; do for c in q_pop_lif_memd_nml q_pop_lif_memd_nshuf; do echo "SUITE=$SL LR=0.003 bash $RS $c $f" >> "$1"; done; done
  echo "SUITE=$SL LR=0.003 bash $RS q_pop_lif_memd 0" >> "$1"
  for s in 42 7 2026; do for c in rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf; do echo "COND=$c SUITE=$SM bash $RM $s" >> "$1"; done; done
  echo "COND=rd_pop_lif_memd SUITE=$SM bash $RM 42" >> "$1"
}
if [ -n "${QONLY:-}" ]; then queue "$QONLY"; exit 0; fi
say() { echo "[ctl $(date '+%F %T')] $*" | tee -a "$PL"; }
mkdir -p "$QD"; Q=$QD/ctl-$TS.txt
for s in $SM $SL; do [ -e "$C/results/$s/raw.txt" ] && { say "STOP: results/$s/raw.txt exists"; exit 1; }; done
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
queue "$Q"
N=$(grep -c . "$Q"); [ "$N" -eq 18 ] || { say "STOP: queue has $N lines"; exit 1; }
say "stage 1 start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
rm_=$(grep -c '^RESULT' "$C/results/$SM/raw.txt" 2>/dev/null); km=$(grep -c '^SKIP' "$C/results/$SM/raw.txt" 2>/dev/null)
rs_=$(grep -c '^RESULT' "$C/results/$SL/raw.txt" 2>/dev/null); ks=$(grep -c '^SKIP' "$C/results/$SL/raw.txt" 2>/dev/null)
say "stage 1: Sleep RESULT ${rs_:-0} / 11, SKIP ${ks:-0}; MIT-BIH RESULT ${rm_:-0} / 7, SKIP ${km:-0}"
if [ "${rs_:-0}" -ne 11 ] || [ "${ks:-0}" -ne 0 ] || [ "${rm_:-0}" -ne 7 ] || [ "${km:-0}" -ne 0 ]; then
  say "STOP: stage 1 incomplete, later stages not run"; exit 1; fi
say "stage 2 (reliance evaluation, no training) start"
G=(${GPUS//,/ }); pids=()
for i in 0 1 2 3; do
  (cd "$C" && CUDA_VISIBLE_DEVICES=${G[$i]} "$PY" -B order_eval_ctl.py --shard $i/4 >> "$C/results/flif-v1-cls-ctl-order-shard$i.log" 2>&1) & pids+=($!)
done
ok=1; for p in "${pids[@]}"; do wait "$p" || ok=0; done
[ $ok = 1 ] || { say "STOP: reliance evaluation failed (see flif-v1-cls-ctl-order-shard*.log)"; exit 1; }
(cd "$C" && "$PY" -B order_eval_ctl.py --summarize) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: order_eval_ctl.py --summarize failed"; exit 1; }
(cd "$C" && "$PY" -B summarize_ctl.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_ctl.py failed"; exit 1; }
say "ALL DONE"
