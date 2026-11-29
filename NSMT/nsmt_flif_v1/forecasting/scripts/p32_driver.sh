#!/usr/bin/env bash
# MODI 2026-11-29 (user request 11-29 "1. 1번을 진행하고 2. 튜닝한 pop LIF (나) 에 대해서 Neocortex 도입 배경의 근거(순서, 기억 등)의 근거가
# 될 수 있는 실험을 진행하자"): the patch-32 batch, suite flif-v1-ett-p32 (pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-29).
#   1. pool, 48 runs (ETTm2 first): Spikformer(DE) spkall_lif (run_ett_mixer.sh) and pop LIF (나)+aux rd_pop_lif_memd_acc, the memoryless
#      Neocortex rd_pop_lif_memd_nml and the order-shuffled Neocortex rd_pop_lif_memd_nshuf (run_ett_dual.sh), all PATCH=32,
#      x ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026. Stops unless RESULT 48 and SKIP 0.
#   2. classification/order_eval_p32.py on 4 GPUs (60 stored models, no training), then --summarize.
#   3. forecasting/summarize_p32.py (summary.md, decision.json).
# Run from NSMT/ in tmux:
#   tmux new-session -d -s flif_p32 "bash nsmt_flif_v1/forecasting/scripts/p32_driver.sh 0,1,2,3,0,1,2,3"
# Every line goes to forecasting/results/flif-v1-ett-p32-pool.log (local). No commits and no code edits while it runs.
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; SU=flif-v1-ett-p32; RS=$F/results/$SU; PL=$F/results/$SU-pool.log
QD=$F/scripts/queues; Q=$QD/p32-$(date +%Y%m%d).txt
say() { echo "[p32 $(date '+%F %T')] $*" | tee -a "$PL"; }
mkdir -p "$QD"
[ -e "$RS/raw.txt" ] && { say "STOP: $RS/raw.txt exists"; exit 1; }
[ -e "$F/results/$SU-order" ] && { say "STOP: $F/results/$SU-order exists"; exit 1; }
[ -s "$Q" ] && { say "STOP: queue $Q not empty"; exit 1; }
S=nsmt_flif_v1/forecasting/scripts
: > "$Q"
for ds in ETTm2 ETTh2; do for pl in 96 720; do for s in 42 7 2026; do
  echo "COND=spkall_lif SUITE=$SU PATCH=32 bash $S/run_ett_mixer.sh $ds $pl $s" >> "$Q"
  for c in rd_pop_lif_memd_acc rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf; do
    echo "COND=$c SUITE=$SU PATCH=32 bash $S/run_ett_dual.sh $ds $pl $s" >> "$Q"
  done
done; done; done
N=$(grep -c . "$Q"); [ "$N" -eq 48 ] || { say "STOP: queue has $N lines"; exit 1; }
say "pool start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
r=$(grep -c '^RESULT' "$RS/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$RS/raw.txt" 2>/dev/null)
say "pool: RESULT ${r:-0} / 48, SKIP ${k:-0}"
if [ "${r:-0}" -ne 48 ] || [ "${k:-0}" -ne 0 ]; then say "STOP: pool incomplete, evaluation not run"; exit 1; fi
say "order / memory evaluation start (4 shards)"
pids=(); for g in 0 1 2 3; do
  (cd "$C" && CUDA_VISIBLE_DEVICES=$g "$PY" order_eval_p32.py --shard $g/4 > "$F/results/$SU-order-shard$g.log" 2>&1) & pids+=($!)
done
bad=0; for i in 0 1 2 3; do wait "${pids[$i]}" || bad=1; grep -q 'all checks passed' "$F/results/$SU-order-shard$i.log" || bad=1; done
if [ $bad -ne 0 ]; then say "STOP: order evaluation failed (see $SU-order-shard*.log)"; exit 1; fi
(cd "$C" && "$PY" order_eval_p32.py --summarize) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: order_eval_p32.py --summarize failed"; exit 1; }
(cd "$F" && "$PY" summarize_p32.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_p32.py failed"; exit 1; }
say "ALL DONE"
