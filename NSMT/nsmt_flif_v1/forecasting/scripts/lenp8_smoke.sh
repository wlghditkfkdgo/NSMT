#!/usr/bin/env bash
# MODI 2026-12-04 (input-length test at patch 8 / stride 4, user decisions 12-04 "결정 2 (나) ETTh1/m1 으로 진행"): training smoke,
# 1 epoch (EPOCHS=1), the four heaviest / most different commands of the batch, one per GPU, in throw-away suites
# smoke-lenp8-336-<date> / smoke-lenp8-720-<date>:
#   GPU 0  pop LIF (나) rd_pop_lif_memd  ETTm1 H720 seed 42 SEQ=720  (run_ett_dual.sh)
#   GPU 1  Spikformer(DE) spkall_lif     ETTm1 H720 seed 42 SEQ=720  (run_ett_mixer.sh)
#   GPU 2  pop LIF (나)                   ETTh1 H96  seed 42 SEQ=336
#   GPU 3  Spikformer(DE)                 ETTh1 H96  seed 42 SEQ=336
# Peak GPU memory per GPU is sampled every 5 s with nvidia-smi while the four run (other users' memory included: GPUs must be idle).
# Output: forecasting/results/checks-lenp8/smoke_train.txt. Run from NSMT/:  bash nsmt_flif_v1/forecasting/scripts/lenp8_smoke.sh
set -u
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; SF=nsmt_flif_v1/forecasting/scripts; TS=$(date +%Y%m%d)
O=$F/results/checks-lenp8; mkdir -p "$O"; OUT=$O/smoke_train.txt
S3=smoke-lenp8-336-$TS; S7=smoke-lenp8-720-$TS
for s in $S3 $S7; do [ -e "$F/results/$s/raw.txt" ] && { echo "STOP: $F/results/$s/raw.txt exists"; exit 1; }; done
echo "[lenp8 smoke $(date '+%F %T')] start, sha $(git rev-parse --short HEAD)" | tee "$OUT"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tee -a "$OUT"
COND=rd_pop_lif_memd SUITE=$S7 SEQ=720 EPOCHS=1 bash $SF/run_ett_dual.sh ETTm1 720 42 0 > "$O/smoke_pop_ETTm1_720_L720.log" 2>&1 &
COND=spkall_lif SUITE=$S7 SEQ=720 EPOCHS=1 bash $SF/run_ett_mixer.sh ETTm1 720 42 1 > "$O/smoke_sf_ETTm1_720_L720.log" 2>&1 &
COND=rd_pop_lif_memd SUITE=$S3 SEQ=336 EPOCHS=1 bash $SF/run_ett_dual.sh ETTh1 96 42 2 > "$O/smoke_pop_ETTh1_96_L336.log" 2>&1 &
COND=spkall_lif SUITE=$S3 SEQ=336 EPOCHS=1 bash $SF/run_ett_mixer.sh ETTh1 96 42 3 > "$O/smoke_sf_ETTh1_96_L336.log" 2>&1 &
PIDS="$(jobs -p)"
declare -A PK=([0]=0 [1]=0 [2]=0 [3]=0)
while true; do
  alive=0; for p in $PIDS; do kill -0 "$p" 2>/dev/null && alive=1; done
  while IFS=', ' read -r i m _; do [ "$m" -gt "${PK[$i]}" ] && PK[$i]=$m; done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
  [ $alive -eq 0 ] && break; sleep 5
done
wait
echo "[lenp8 smoke $(date '+%F %T')] done; peak MiB per GPU: 0 ${PK[0]} 1 ${PK[1]} 2 ${PK[2]} 3 ${PK[3]}" | tee -a "$OUT"
for s in $S3 $S7; do grep -h '^RESULT\|^SKIP' "$F/results/$s/raw.txt" 2>/dev/null | tee -a "$OUT"; done
echo "[lenp8 smoke] END" | tee -a "$OUT"
