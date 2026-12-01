#!/usr/bin/env bash
# exnsmt_driver.sh (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG pre-registration "Exchange rerun with NSMT exchange_96.sh settings";
# user 12-01 "원래 NSMT 실험의 예측 폴더에 들어가면 해당 데이터셋의 실험 script가 있어. 그 파일에서 하이퍼파라미터 세팅을 참고해서 다시
# 실험해"): a copy of exorder_driver.sh with the NSMT script's settings (run_fc_spk.sh HP=nsmt: lr 5e-4, patience 3, keep_ratio 0.2,
# alpha 0.9): 4 arms x H {96, 192, 336, 720} x seeds {42, 7, 2026} = 48 runs, suite flif-v1-fc-exchange-nsmt:
#   queue -> gpu_pool2.sh -> RESULT 48 / SKIP 0 / one sha = HEAD -> predict_exnsmt.py --stage check (report only)
#   -> energy_recount_ett.py -> summarize_exnsmt.py --stage select -> order_eval_fc.py (check-exorder-20261201 copy, generic) on the
#   4 tags (no training) -> summarize_exnsmt.py --stage final -> recheck_exnsmt.py -> "driver end".
#   Fail closed: any failure stops the driver ("STOP: ...").
# usage (from NSMT/): SLOTS=0,1,2,3,0,1,2,3 nohup bash cinc_mixer_v1/scripts/exnsmt_driver.sh > /dev/null 2>&1 &
set -u
N="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
C="$N/cinc_mixer_v1"
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
SLOTS=${SLOTS:-0,1,2,3,0,1,2,3}
SU=flif-v1-fc-exchange-nsmt; R="$C/results/$SU"; mkdir -p "$R"; LOGF="$R/driver.log"
O="$C/results/check-exnsmt-20261201"; OE="$C/results/check-exorder-20261201/order_eval_fc.py"
say() { echo "[$(date '+%F %T')] $*" >> "$LOGF"; }
die() { say "STOP: $*"; exit 1; }
cnt() { local n; n=$(grep -c "^$1" "$R/raw.txt" 2>/dev/null); echo "${n:-0}"; }
[ -e "$R/raw.txt" ] && die "$R/raw.txt exists (fresh suite expected)"
for f in selected.json summary_exnsmt.json recheck_exnsmt.txt order_base.json stop_check.txt; do [ -e "$O/$f" ] && die "$O/$f exists"; done
HEAD=$(cd "$N" && git rev-parse --short HEAD)
[ -z "$(cd "$N" && git status --porcelain -- cinc_mixer_v1/*.py cinc_mixer_v1/data_provider cinc_mixer_v1/scripts/run_fc_spk.sh cinc_mixer_v1/scripts/exnsmt_driver.sh cinc_mixer_v1/results/check-exorder-20261201 cinc_mixer_v1/results/check-exnsmt-20261201)" ] || die "uncommitted changes in the run code"
Q="$C/scripts/queues/$SU-$(date +%Y%m%d).txt"
[ -s "$Q" ] && die "queue $Q exists"
: > "$Q"
for pl in 720 336 192 96; do for s in 42 7 2026; do
  echo "SUITE=$SU COND=spkmx_lif_muxlin_iand LR=0.0005 HP=nsmt bash cinc_mixer_v1/scripts/run_fc_spk.sh Exchange $pl $s" >> "$Q"
  echo "SUITE=$SU COND=spkmx_lif_muxlin_iand LR=0.0005 HP=nsmt TMEM=off bash cinc_mixer_v1/scripts/run_fc_spk.sh Exchange $pl $s" >> "$Q"
  echo "SUITE=$SU COND=spk_ssa LR=0.0005 HP=nsmt bash cinc_mixer_v1/scripts/run_fc_spk.sh Exchange $pl $s" >> "$Q"
  echo "SUITE=$SU COND=spk_ssa LR=0.0005 HP=nsmt SSAPE=0 bash cinc_mixer_v1/scripts/run_fc_spk.sh Exchange $pl $s" >> "$Q"
done; done
[ "$(grep -c . "$Q")" -eq 48 ] && [ "$(sort -u "$Q" | grep -c .)" -eq 48 ] || die "queue: $(grep -c . "$Q") lines or duplicates"
say "driver start (slots $SLOTS, HEAD $HEAD): 48 jobs ${Q#$N/}"
(cd "$N" && bash scripts/gpu_pool2.sh "${Q#$N/}" "$SLOTS") > "$R/pool_log.txt" 2>&1
nr=$(cnt RESULT); ns=$(cnt SKIP)
say "pool done: RESULT $nr (want 48), SKIP $ns (want 0)"
[ "$nr" -eq 48 ] && [ "$ns" -eq 0 ] || die "suite incomplete"
shas=$(grep '^RESULT' "$R/raw.txt" | grep -oE 'sha=[0-9a-f]+' | sort -u | tr '\n' ' ')
[ "$shas" = "sha=$HEAD " ] || die "sha labels: $shas (want sha=$HEAD)"
(cd "$C" && $PY -B -u results/check-exnsmt-20261201/predict_exnsmt.py --stage check > "$O/stop_check.txt" 2>&1)
say "stopping prediction (report only): $(tail -1 "$O/stop_check.txt")"
(cd "$C" && CUDA_VISIBLE_DEVICES=${SLOTS%%,*} OMP_NUM_THREADS=4 $PY -B -W ignore -u energy_recount_ett.py --suite $SU >> "$LOGF" 2>&1) || die "energy recount failed"
(cd "$C" && $PY -B -u results/check-exnsmt-20261201/summarize_exnsmt.py --stage select --sha $HEAD >> "$LOGF" 2>&1) || die "selection failed"
i=0; pids=""
for arm in base memoryless sfde sfde_pe0; do
  tag=$($PY -c "import json,sys; print(json.load(open('$O/selected.json'))['selected']['$arm']['tag'])") || die "no tag for $arm"
  g=$(echo "$SLOTS" | cut -d, -f$((i % 4 + 1))); i=$((i + 1))
  (cd "$C" && CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -B -W ignore -u "$OE" --suite $SU --tag $tag \
     --out "$O/order_$arm.json" > "$O/order_$arm.txt" 2>&1) &
  pids="$pids $!"
done
for p in $pids; do wait $p || die "order eval failed (pid $p)"; done
say "order eval done"
(cd "$C" && $PY -B -u results/check-exnsmt-20261201/summarize_exnsmt.py --stage final --sha $HEAD >> "$LOGF" 2>&1) || die "final summary failed"
(cd "$C" && $PY -B -u results/check-exnsmt-20261201/recheck_exnsmt.py > "$O/recheck_exnsmt.txt" 2>&1) || die "recheck failed"
grep -q 'ALL CHECKS PASSED' "$O/recheck_exnsmt.txt" || die "recheck: not all checks passed"
say "driver end"
