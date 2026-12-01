#!/usr/bin/env bash
# sleephm_driver.sh (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG pre-registration "Sleep-EDF SpkMixer order test (가) + ETT token-mean
# head (나)"; user 12-01 "(가)/(나) 진행"): one pool for both suites, then the evaluations without training:
#   queue (Sleep first: 5 arms x lr {0.001, 0.003} x folds 0-4 = 50 runs, suite flif-v1-sleep-spk; then ETT: 4 arms x head {flat, mean}
#   x ETTh1 / ETTm1 x H {96, 720} x seeds {42, 7, 2026} = 96 runs, suite flif-v1-ett-hmean, ETTm1 / H720 first)
#   -> gpu_pool2.sh -> RESULT 50 + 96 / SKIP 0 / one sha = HEAD
#   -> summarize_sleepspk.py --stage select -> order_eval_sleep.py on the selected tags of base / memoryless / sfde / sfde_pe0
#   -> summarize_sleepspk.py --stage final
#   -> order_eval_hm.py on the 8 (arm, head) tag pairs -> summarize_etthmean.py
#   -> recheck_sleephm.py -> "driver end".   Fail closed: any failure stops the driver ("STOP: ...").
# usage (from NSMT/): SLOTS=0,1,2,3,0,1,2,3 nohup bash cinc_mixer_v1/scripts/sleephm_driver.sh > /dev/null 2>&1 &
set -u
N="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
C="$N/cinc_mixer_v1"
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
SLOTS=${SLOTS:-0,1,2,3,0,1,2,3}
SA=flif-v1-sleep-spk; SB=flif-v1-ett-hmean
RA="$C/results/$SA"; RB="$C/results/$SB"; mkdir -p "$RA" "$RB"; LOGF="$RA/driver.log"
O="$C/results/check-sleephm-20261201"
say() { echo "[$(date '+%F %T')] $*" >> "$LOGF"; }
die() { say "STOP: $*"; exit 1; }
cnt() { local n; n=$(grep -c "^$1" "$2/raw.txt" 2>/dev/null); echo "${n:-0}"; }
for r in "$RA" "$RB"; do [ -e "$r/raw.txt" ] && die "$r/raw.txt exists (fresh suite expected)"; done
for f in selected.json summary_sleepspk.json summary_etthmean.json recheck_sleephm.txt order_base.json order_base_mean.json; do
  [ -e "$O/$f" ] && die "$O/$f exists"; done
HEAD=$(cd "$N" && git rev-parse --short HEAD)
[ -z "$(cd "$N" && git status --porcelain -- cinc_mixer_v1/*.py cinc_mixer_v1/data_provider cinc_mixer_v1/scripts/run_sleep_spk.sh cinc_mixer_v1/scripts/run_fc_spk.sh cinc_mixer_v1/scripts/sleephm_driver.sh cinc_mixer_v1/results/check-sleephm-20261201)" ] || die "uncommitted changes in the run code"
Q="$C/scripts/queues/sleephm-$(date +%Y%m%d).txt"
[ -s "$Q" ] && die "queue $Q exists"
: > "$Q"
for lr in 0.003 0.001; do for f in 0 1 2 3 4; do for arm in base memoryless cshuf sfde sfde_pe0; do
  echo "SUITE=$SA LR=$lr bash cinc_mixer_v1/scripts/run_sleep_spk.sh $arm $f" >> "$Q"
done; done; done
for ds in ETTm1 ETTh1; do
  [ $ds = ETTh1 ] && lr=0.0005 || lr=0.001
  for pl in 720 96; do for s in 42 7 2026; do for hd in mean flat; do
    echo "SUITE=$SB COND=spkmx_lif_muxlin_iand LR=$lr HP=nsmt HEAD=$hd bash cinc_mixer_v1/scripts/run_fc_spk.sh $ds $pl $s" >> "$Q"
    echo "SUITE=$SB COND=spkmx_lif_muxlin_iand LR=$lr HP=nsmt HEAD=$hd TMEM=off bash cinc_mixer_v1/scripts/run_fc_spk.sh $ds $pl $s" >> "$Q"
    echo "SUITE=$SB COND=spk_ssa LR=$lr HP=nsmt HEAD=$hd bash cinc_mixer_v1/scripts/run_fc_spk.sh $ds $pl $s" >> "$Q"
    echo "SUITE=$SB COND=spk_ssa LR=$lr HP=nsmt HEAD=$hd SSAPE=0 bash cinc_mixer_v1/scripts/run_fc_spk.sh $ds $pl $s" >> "$Q"
  done; done; done
done
[ "$(grep -c . "$Q")" -eq 146 ] && [ "$(sort -u "$Q" | grep -c .)" -eq 146 ] || die "queue: $(grep -c . "$Q") lines or duplicates"
say "driver start (slots $SLOTS, HEAD $HEAD): 146 jobs ${Q#$N/}"
(cd "$N" && bash scripts/gpu_pool2.sh "${Q#$N/}" "$SLOTS") > "$RA/pool_log.txt" 2>&1
na=$(cnt RESULT "$RA"); sa=$(cnt SKIP "$RA"); nb=$(cnt RESULT "$RB"); sb=$(cnt SKIP "$RB")
say "pool done: Sleep RESULT $na (want 50) SKIP $sa, ETT RESULT $nb (want 96) SKIP $sb"
[ "$na" -eq 50 ] && [ "$sa" -eq 0 ] && [ "$nb" -eq 96 ] && [ "$sb" -eq 0 ] || die "suites incomplete"
shas=$(cat "$RA/raw.txt" "$RB/raw.txt" | grep '^RESULT' | grep -oE 'sha=[0-9a-f]+' | sort -u | tr '\n' ' ')
[ "$shas" = "sha=$HEAD " ] || die "sha labels: $shas (want sha=$HEAD)"
(cd "$C" && $PY -B -u results/check-sleephm-20261201/summarize_sleepspk.py --stage select --sha $HEAD >> "$LOGF" 2>&1) || die "Sleep selection failed"
i=0; pids=""
for arm in base memoryless sfde sfde_pe0; do
  tag=$($PY -c "import json; print(json.load(open('$O/selected.json'))['selected']['$arm']['tag'])") || die "no tag for $arm"
  g=$(echo "$SLOTS" | cut -d, -f$((i % 4 + 1))); i=$((i + 1))
  (cd "$C" && CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -B -W ignore -u results/check-sleephm-20261201/order_eval_sleep.py --suite $SA --tag $tag \
     --out "$O/order_$arm.json" > "$O/order_$arm.txt" 2>&1) &
  pids="$pids $!"
done
for p in $pids; do wait $p || die "Sleep order eval failed (pid $p)"; done
say "Sleep order eval done"
(cd "$C" && $PY -B -u results/check-sleephm-20261201/summarize_sleepspk.py --stage final --sha $HEAD >> "$LOGF" 2>&1) || die "Sleep final summary failed"
i=0; pids=""
for arm in base memoryless sfde sfde_pe0; do for hd in flat mean; do
  case $arm in base) c=spkmx_lif_muxlin_iand; sf="" ;; memoryless) c=spkmx_lif_muxlin_iand; sf=_tmoff ;; sfde) c=spk_ssa; sf=_nalif ;; sfde_pe0) c=spk_ssa; sf=_nalif_pe0 ;; esac
  hs=""; [ $hd = mean ] && hs=_hmean
  tags="${c}_lr0.0005_L2${sf}_nsmt${hs},${c}_lr0.001_L2${sf}_nsmt${hs}"
  g=$(echo "$SLOTS" | cut -d, -f$((i % 8 + 1))); i=$((i + 1))
  (cd "$C" && CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 $PY -B -W ignore -u results/check-sleephm-20261201/order_eval_hm.py --suite $SB --tags $tags \
     --out "$O/order_${arm}_$hd.json" > "$O/order_${arm}_$hd.txt" 2>&1) &
  pids="$pids $!"
done; done
for p in $pids; do wait $p || die "ETT order eval failed (pid $p)"; done
say "ETT order eval done"
(cd "$C" && $PY -B -u results/check-sleephm-20261201/summarize_etthmean.py --sha $HEAD >> "$LOGF" 2>&1) || die "ETT summary failed"
(cd "$C" && $PY -B -u results/check-sleephm-20261201/recheck_sleephm.py > "$O/recheck_sleephm.txt" 2>&1) || die "recheck failed"
grep -q 'ALL CHECKS PASSED' "$O/recheck_sleephm.txt" || die "recheck: not all checks passed"
say "driver end"
