#!/usr/bin/env bash
# MODI 2026-12-05 (head weight decay, user decisions 12-05): training smoke, 1 epoch (EPOCHS=1), one command per GPU, throw-away suite
# smoke-hwd-<date>:
#   GPU 0  pop LIF (나) rd_pop_lif_memd  ETTm1 H720 seed 42 HWD=3    (heaviest cell of stage 1)
#   GPU 1  pop LIF (나)                   ETTh2 H96  seed 42 HWD=0.3  (1 Neocortex layer, 100-epoch dataset)
#   GPU 2  pop LIF (나)                   ETTh1 H96  seed 42 (HWD unset: default path, epoch-0 row vs the stored flif-v1-ett-nswap run)
#   GPU 3  Spikformer(DE) spkall_lif     ETTh1 H96  seed 42 HWD=1    (run_ett_mixer.sh, for the ablation)
# Peak GPU memory per GPU is sampled every 5 s with nvidia-smi (GPUs must be idle). Output: forecasting/results/checks-hwd/smoke_train.txt.
# Run from NSMT/:  bash nsmt_flif_v1/forecasting/scripts/hwd_smoke.sh
set -u
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; SF=nsmt_flif_v1/forecasting/scripts; TS=$(date +%Y%m%d)
O=$F/results/checks-hwd; mkdir -p "$O"; OUT=$O/smoke_train.txt
SU=smoke-hwd-$TS
[ -e "$F/results/$SU/raw.txt" ] && { echo "STOP: $F/results/$SU/raw.txt exists"; exit 1; }
echo "[hwd smoke $(date '+%F %T')] start, sha $(git rev-parse --short HEAD)" | tee "$OUT"
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tee -a "$OUT"
COND=rd_pop_lif_memd SUITE=$SU EPOCHS=1 HWD=3 bash $SF/run_ett_dual.sh ETTm1 720 42 0 > "$O/smoke_pop_ETTm1_720_hwd3.log" 2>&1 &
COND=rd_pop_lif_memd SUITE=$SU EPOCHS=1 HWD=0.3 bash $SF/run_ett_dual.sh ETTh2 96 42 1 > "$O/smoke_pop_ETTh2_96_hwd0.3.log" 2>&1 &
COND=rd_pop_lif_memd SUITE=$SU EPOCHS=1 bash $SF/run_ett_dual.sh ETTh1 96 42 2 > "$O/smoke_pop_ETTh1_96_default.log" 2>&1 &
COND=spkall_lif SUITE=$SU EPOCHS=1 HWD=1 bash $SF/run_ett_mixer.sh ETTh1 96 42 3 > "$O/smoke_sf_ETTh1_96_hwd1.log" 2>&1 &
PIDS="$(jobs -p)"
declare -A PK=([0]=0 [1]=0 [2]=0 [3]=0)
while true; do
  alive=0; for p in $PIDS; do kill -0 "$p" 2>/dev/null && alive=1; done
  while IFS=', ' read -r i m _; do [ "$m" -gt "${PK[$i]}" ] && PK[$i]=$m; done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
  [ $alive -eq 0 ] && break; sleep 5
done
wait
echo "[hwd smoke $(date '+%F %T')] done; peak MiB per GPU: 0 ${PK[0]} 1 ${PK[1]} 2 ${PK[2]} 3 ${PK[3]}" | tee -a "$OUT"
grep -h '^RESULT\|^SKIP' "$F/results/$SU/raw.txt" 2>/dev/null | tee -a "$OUT"
echo "[hwd smoke] END" | tee -a "$OUT"
