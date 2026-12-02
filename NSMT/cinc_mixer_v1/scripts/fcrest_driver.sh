#!/usr/bin/env bash
# fcrest_driver.sh (2026-12-02, exp/f-lif-pop-v3; PROJECT_LOG pre-registration "remaining NSMT forecasting datasets"; user 12-02 "같은
# 방식으로 NSMT 원문에서 보고한 남은 예측 데이터셋에 대해서 실험을 진행하고 test값을 SNN baseline들과 비교" + "예측 데이터셋 4개 실험 후
# DNN baseline들과 비교" + "NSMT 원문 설정"):
#   (1) training: LIF SpkMixer (muxlin, IAND) with the NSMT script settings (run_fc_spk.sh HP=nsmt) on Weather / Electricity / Traffic
#       x H {96, 192, 336, 720} x seeds {42, 7, 2026} = 36 runs, suite flif-v1-fc-rest-nsmt; slowest first;
#       -> RESULT 36 / SKIP 0 / one sha = HEAD
#   (2) head refit (fc_hrefit.py, arms keep / 3) of these 36 runs and of the 12 Exchange base runs of 12-01 (suite
#       flif-v1-fc-exchange-nsmt, tag spkmx_lif_muxlin_iand_lr0.0005_L2_nsmt; no new training) -> 48 refit JSONs
#   -> "driver end". The summary (summarize_fcrest.py) is run after the driver, by the pre-registered rules.
#   Fail closed: any failure stops the driver ("STOP: ...").
# usage (from NSMT/): SLOTS=0,1,2,3,0,1,2,3 RSLOTS=0,1,2,3 nohup bash cinc_mixer_v1/scripts/fcrest_driver.sh > /dev/null 2>&1 &
set -u
N="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
C="$N/cinc_mixer_v1"
SLOTS=${SLOTS:-0,1,2,3,0,1,2,3}; RSLOTS=${RSLOTS:-0,1,2,3}
SU=flif-v1-fc-rest-nsmt; R="$C/results/$SU"; mkdir -p "$R"; LOGF="$R/driver.log"
O="$C/results/check-fcrest-20261202"
EXSU=flif-v1-fc-exchange-nsmt; EXTAG=spkmx_lif_muxlin_iand_lr0.0005_L2_nsmt
say() { echo "[$(date '+%F %T')] $*" >> "$LOGF"; }
die() { say "STOP: $*"; exit 1; }
cnt() { local n; n=$(grep -c "^$1" "$R/raw.txt" 2>/dev/null); echo "${n:-0}"; }
[ -e "$R/raw.txt" ] && die "$R/raw.txt exists (fresh suite expected)"
[ -e "$O/refit" ] && die "$O/refit exists"
HEAD=$(cd "$N" && git rev-parse --short HEAD)
[ -z "$(cd "$N" && git status --porcelain -- cinc_mixer_v1/*.py cinc_mixer_v1/data_provider cinc_mixer_v1/scripts/run_fc_spk.sh cinc_mixer_v1/scripts/fcrest_driver.sh cinc_mixer_v1/results/check-fcrest-20261202)" ] || die "uncommitted changes in the run code"
[ "$(grep -c "^RESULT.* tag=$EXTAG " "$C/results/$EXSU/raw.txt")" -eq 12 ] || die "Exchange base runs: not 12"
Q="$C/scripts/queues/$SU-$(date +%Y%m%d).txt"; RQ="$C/scripts/queues/$SU-refit-$(date +%Y%m%d).txt"
[ -s "$Q" ] && die "queue $Q exists"; [ -s "$RQ" ] && die "queue $RQ exists"
: > "$Q"
for pl in 720 336 192 96; do for ds in Traffic Electricity; do for s in 42 7 2026; do
  echo "SUITE=$SU COND=spkmx_lif_muxlin_iand LR=0.0005 HP=nsmt bash cinc_mixer_v1/scripts/run_fc_spk.sh $ds $pl $s" >> "$Q"
done; done; done
for pl in 720 336 192 96; do for s in 42 7 2026; do
  echo "SUITE=$SU COND=spkmx_lif_muxlin_iand LR=0.0005 HP=nsmt bash cinc_mixer_v1/scripts/run_fc_spk.sh Weather $pl $s" >> "$Q"
done; done
[ "$(grep -c . "$Q")" -eq 36 ] && [ "$(sort -u "$Q" | grep -c .)" -eq 36 ] || die "queue: $(grep -c . "$Q") lines or duplicates"
say "driver start (slots $SLOTS, refit slots $RSLOTS, HEAD $HEAD): 36 training jobs ${Q#$N/}"
(cd "$N" && bash scripts/gpu_pool2.sh "${Q#$N/}" "$SLOTS") > "$R/pool_log.txt" 2>&1
nr=$(cnt RESULT); ns=$(cnt SKIP)
say "training pool done: RESULT $nr (want 36), SKIP $ns (want 0)"
[ "$nr" -eq 36 ] && [ "$ns" -eq 0 ] || die "suite incomplete"
shas=$(grep '^RESULT' "$R/raw.txt" | grep -oE 'sha=[0-9a-f]+' | sort -u | tr '\n' ' ')
[ "$shas" = "sha=$HEAD " ] || die "sha labels: $shas (want sha=$HEAD)"
: > "$RQ"
for pl in 720 336 192 96; do for s in 42 7 2026; do
  for ds in Traffic Electricity Weather; do
    m=$(grep -E "^RESULT .* ds=$ds pl=$pl .* seed=$s " "$R/raw.txt")
    [ "$(printf '%s\n' "$m" | grep -c '^RESULT')" -eq 1 ] || die "not exactly one RESULT line for $ds $pl $s"
    L0=$(printf '%s\n' "$m" | grep -oE ' tag=[^ ]+' | cut -d= -f2)
    [ -n "$L0" ] || die "no tag for $ds $pl $s"
    echo "bash cinc_mixer_v1/results/check-fcrest-20261202/run_fc_hrefit.sh $SU $L0 $ds $pl $s" >> "$RQ"
  done
  echo "bash cinc_mixer_v1/results/check-fcrest-20261202/run_fc_hrefit.sh $EXSU $EXTAG Exchange $pl $s" >> "$RQ"
done; done
[ "$(grep -c . "$RQ")" -eq 48 ] && [ "$(sort -u "$RQ" | grep -c .)" -eq 48 ] || die "refit queue: $(grep -c . "$RQ") lines or duplicates"
say "refit start: 48 jobs ${RQ#$N/}"
(cd "$N" && bash scripts/gpu_pool2.sh "${RQ#$N/}" "$RSLOTS") > "$R/refit_pool_log.txt" 2>&1
nok=$(grep -c '^REFIT_OK' "$O/refit/refit_log.txt" 2>/dev/null); nok=${nok:-0}
nj=$(ls "$O"/refit/*.json 2>/dev/null | grep -c .)
say "refit done: REFIT_OK $nok (want 48), JSON $nj (want 48)"
[ "$nok" -eq 48 ] && [ "$nj" -eq 48 ] || die "refit incomplete"
say "driver end"
