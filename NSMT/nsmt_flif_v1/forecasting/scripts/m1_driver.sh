#!/usr/bin/env bash
# MODI 2026-12-01 (user request 12-01 "2. pop LIF (나)는 ETTm1/h1에서 실험. test 결과로 '시간 순서 사용'에 대해 비교 + head가 순서를 못 보게
# 하는 시험도 진행(m1 vs. m2) 3. learned τ: ... soma learned τ 에서, patch 길이+slide를 다르게 해서 추가 실험 진행"; pre-registered in
# docs/MODI_PROJECT_LOG.md 2026-12-01).
#   1. reproduction gate (suite flif-v1-ett-m1-repro, 3 runs): rd_pop_lif_memd ETTh2 H96 seed 42 at patch / stride 8 / 4, 32 / 8, 32 / 16;
#      check_m1_repro.py must pass (string-identical to the stored runs) or nothing else runs.
#   2. pool, 132 runs (seeds 42 / 7 / 2026, H96 / H720, all PATCH=32 except part C):
#        A suite flif-v1-ett-m1  ETTh1 / ETTm1, flat head:  rd_pop_lif_memd, _nml, _nshuf (run_ett_dual.sh), spkall_lif (run_ett_mixer.sh) 48
#        B suite flif-v1-ett-m1  ETTm1 / ETTm2, HEAD=mean:  the same four                                                    48
#        C suite flif-v1-ett-ltaup ETTh2 / ETTm2: rd_pop_lif_memd_ltau at (no PATCH) 8 / 4, PATCH=16 16 / 8, PATCH=32 STRIDE=8 36
#      longest first (part C ETTm2 8 / 4, then the ETTm runs, then ETTh). Stops unless RESULT 96 + 36 and SKIP 0.
#   3. no-training reliance evaluation (order_eval_m1.py, 4 shards), 4. summarize_m1.py (summary.md, decision.json).
# Run from NSMT/ in tmux:  tmux new-session -d -s flif_m1 "bash nsmt_flif_v1/forecasting/scripts/m1_driver.sh 0,1,2,3,0,1,2,3"
# Every line goes to forecasting/results/flif-v1-ett-m1-pool.log (local). No commits and no code edits while it runs.
set -u
GPUS=${1:-0,1,2,3,0,1,2,3}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification
SU=flif-v1-ett-m1; SUC=flif-v1-ett-ltaup; SUR=flif-v1-ett-m1-repro; PL=$F/results/$SU-pool.log
QD=$F/scripts/queues; TS=$(date +%Y%m%d); Q0=$QD/m1-repro-$TS.txt; Q=$QD/m1-$TS.txt
say() { if [ -n "${QONLY:-}" ]; then echo "$*"; else echo "[m1 $(date '+%F %T')] $*" | tee -a "$PL"; fi; }
mkdir -p "$QD"
for s in $SU $SUC $SUR; do [ -e "$F/results/$s/raw.txt" ] && { say "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
for q in "$Q0" "$Q"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
S=nsmt_flif_v1/forecasting/scripts
: > "$Q0"
for e in "" "PATCH=32 STRIDE=8" "PATCH=32"; do
  echo "COND=rd_pop_lif_memd SUITE=$SUR${e:+ $e} bash $S/run_ett_dual.sh ETTh2 96 42" >> "$Q0"
done
: > "$Q"
add() { local rn=run_ett_dual.sh; [[ $1 == COND=spkall_* ]] && rn=run_ett_mixer.sh; echo "$1 bash $S/$rn $2 $3 $4" >> "$Q"; }   # Spikformer(DE): mixer runner
for pl in 96 720; do for s in 42 7 2026; do add "COND=rd_pop_lif_memd_ltau SUITE=$SUC" ETTm2 $pl $s; done; done   # C 8 / 4, ETTm2 (longest)
for ds in ETTm1 ETTm2; do for c in rd_pop_lif_memd rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf spkall_lif; do
  for pl in 96 720; do for s in 42 7 2026; do
    [ $ds = ETTm1 ] && add "COND=$c SUITE=$SU PATCH=32" $ds $pl $s                                                  # A, ETTm1
    add "COND=$c SUITE=$SU PATCH=32 HEAD=mean" $ds $pl $s                                                            # B
  done; done
done; done
for e in "PATCH=16" "PATCH=32 STRIDE=8"; do for pl in 96 720; do for s in 42 7 2026; do
  add "COND=rd_pop_lif_memd_ltau SUITE=$SUC $e" ETTm2 $pl $s                                                         # C, ETTm2
done; done; done
for c in rd_pop_lif_memd rd_pop_lif_memd_nml rd_pop_lif_memd_nshuf spkall_lif; do for pl in 96 720; do for s in 42 7 2026; do
  add "COND=$c SUITE=$SU PATCH=32" ETTh1 $pl $s                                                                      # A, ETTh1
done; done; done
for e in "" "PATCH=16" "PATCH=32 STRIDE=8"; do for pl in 96 720; do for s in 42 7 2026; do
  add "COND=rd_pop_lif_memd_ltau SUITE=$SUC${e:+ $e}" ETTh2 $pl $s                                                   # C, ETTh2
done; done; done
N=$(grep -c . "$Q"); [ "$N" -eq 132 ] || { say "STOP: queue has $N lines"; exit 1; }
if [ -n "${QONLY:-}" ]; then cat "$Q0" "$Q" > "$QONLY"; rm -f "$Q0" "$Q"; echo "queues written to $QONLY (nothing run)"; exit 0; fi   # command check
say "stage 1 (reproduction gate) start: 3 jobs, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q0" "0,1,2" 2>&1 | tee -a "$PL"
(cd "$F" && "$PY" -B check_m1_repro.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
say "stage 2 start: $N jobs, gpus $GPUS, sha $(git rev-parse --short HEAD)"
bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee -a "$PL"
r=$(grep -c '^RESULT' "$F/results/$SU/raw.txt" 2>/dev/null); k=$(grep -c '^SKIP' "$F/results/$SU/raw.txt" 2>/dev/null)
rc=$(grep -c '^RESULT' "$F/results/$SUC/raw.txt" 2>/dev/null); kc=$(grep -c '^SKIP' "$F/results/$SUC/raw.txt" 2>/dev/null)
say "stage 2: $SU RESULT ${r:-0} / 96, SKIP ${k:-0}; $SUC RESULT ${rc:-0} / 36, SKIP ${kc:-0}"
if [ "${r:-0}" -ne 96 ] || [ "${k:-0}" -ne 0 ] || [ "${rc:-0}" -ne 36 ] || [ "${kc:-0}" -ne 0 ]; then say "STOP: stage 2 incomplete, later stages not run"; exit 1; fi
say "stage 3 (reliance evaluation, no training) start"
G=(${GPUS//,/ }); pids=()
for i in 0 1 2 3; do
  (cd "$C" && CUDA_VISIBLE_DEVICES=${G[$i]} "$PY" -B order_eval_m1.py --shard $i/4 >> "$F/results/$SU-order-shard$i.log" 2>&1) & pids+=($!)
done
ok=1; for p in "${pids[@]}"; do wait "$p" || ok=0; done
[ $ok = 1 ] || { say "STOP: reliance evaluation failed (see $SU-order-shard*.log)"; exit 1; }
(cd "$C" && "$PY" -B order_eval_m1.py --summarize) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: order_eval_m1.py --summarize failed"; exit 1; }
(cd "$F" && "$PY" -B summarize_m1.py) 2>&1 | tee -a "$PL"
[ "${PIPESTATUS[0]}" -eq 0 ] || { say "STOP: summarize_m1.py failed"; exit 1; }
say "ALL DONE"
