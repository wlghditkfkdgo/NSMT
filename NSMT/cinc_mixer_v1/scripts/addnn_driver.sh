#!/usr/bin/env bash
# addnn_driver.sh (2026-11-29, exp/f-lif-pop-v3; PROJECT_LOG DNN-baseline pre-registration): the five TSLib DNN baselines in our AD
# pipeline (run_ad_dnn.sh -> train_ad.py --dnn), 5 models x MSL / SMAP / PSM x seeds 42 / 7 / 2026 = 45 runs, original settings, no
# tuning. queue (SMAP, PSM, MSL; FEDformer first) -> gpu_pool2.sh -> RESULT 45 / SKIP 0 / one sha = HEAD -> summarize_addnn.py ->
# recheck_addnn.py -> "driver end". Fails closed ("STOP: ...").
# usage (from NSMT/): SLOTS=0,1,2,3,0,1,2,3 nohup bash cinc_mixer_v1/scripts/addnn_driver.sh > /dev/null 2>&1 &
set -u
N="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
C="$N/cinc_mixer_v1"
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
SLOTS=${SLOTS:-0,1,2,3,0,1,2,3}
SU=flif-v1-ad-dnn; R="$C/results/$SU"; mkdir -p "$R"; LOGF="$R/driver.log"
O="$C/results/check-addnn-20261129"
say() { echo "[$(date '+%F %T')] $*" >> "$LOGF"; }
die() { say "STOP: $*"; exit 1; }
cnt() { local n; n=$(grep -c "^$1" "$R/raw.txt" 2>/dev/null); echo "${n:-0}"; }
[ -e "$R/raw.txt" ] && die "$R/raw.txt exists (fresh suite expected)"
for f in summary_addnn.json recheck_addnn.txt; do [ -e "$O/$f" ] && die "$O/$f exists"; done
HEAD=$(cd "$N" && git rev-parse --short HEAD)
[ -z "$(cd "$N" && git status --porcelain -- cinc_mixer_v1/train_ad.py cinc_mixer_v1/scripts/run_ad_dnn.sh anomaly_detection/DNN_baseline)" ] || die "uncommitted changes in the run code"
D=$(date +%Y%m%d); Q="$C/scripts/queues/$SU-$D.txt"
[ -s "$Q" ] && die "queue $Q exists"
for ds in SMAP PSM MSL; do for m in FEDformer Autoformer Informer ETSformer PatchTST; do for s in 42 7 2026; do
  echo "SUITE=$SU COND=dnn_$m bash cinc_mixer_v1/scripts/run_ad_dnn.sh $ds $s"; done; done; done > "$Q"
n=$(grep -c . "$Q")
[ "$n" -eq 45 ] && [ "$(sort -u "$Q" | grep -c .)" -eq 45 ] || die "queue: $n lines or duplicates"
say "driver start (slots $SLOTS, HEAD $HEAD): $n runs ${Q#$N/}"
(cd "$N" && bash scripts/gpu_pool2.sh "${Q#$N/}" "$SLOTS") > "$R/pool_log.txt" 2>&1
r=$(cnt RESULT); k=$(cnt SKIP)
say "pool done: RESULT $r (want 45), SKIP $k (want 0)"
[ "$r" -eq 45 ] && [ "$k" -eq 0 ] || die "suite incomplete"
shas=$(grep '^RESULT' "$R/raw.txt" | grep -oE 'sha=[0-9a-f]+' | sort -u | tr '\n' ' ')
[ "$shas" = "sha=$HEAD " ] || die "sha labels: $shas (want sha=$HEAD)"
(cd "$C" && $PY -B -u results/check-addnn-20261129/summarize_addnn.py >> "$LOGF" 2>&1) || die "summary failed"
(cd "$C" && $PY -B -u results/check-addnn-20261129/recheck_addnn.py > "$O/recheck_addnn.txt" 2>&1) || die "recheck failed"
grep -q 'ALL CHECKS PASSED' "$O/recheck_addnn.txt" || die "recheck: not all checks passed"
say "driver end"
