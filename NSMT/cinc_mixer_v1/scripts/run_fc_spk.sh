#!/usr/bin/env bash
# run_fc_spk.sh (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG "Exchange order test" pre-registration; user 12-01 "가장 빠르게 '순서 주장'을
# 뒷받침할 수 있는 데이터셋으로 실험을 진행하자"): one forecasting run on a non-ETT dataset of the NSMT paper. A new file so that the
# training lines of run_ett_spk.sh stay unchanged; the training line below is run_ett_spk.sh's with the dataset arguments of TSLib's
# 'custom' loader (70 / 10 / 20 % split, per-channel standard scaling on the train part, features M).
# usage: COND=<cond> run_fc_spk.sh <DS: Exchange> <PL> <seed> <gpu>
#   COND: spkmx_lif_muxlin_iand   LIF SpkMixer (muxlin fusion, IAND residual), as the ETT base
#         spk_ssa                 SF-de (Spikformer-style SSA with relative position bias, spikeDE LIF everywhere = run_ett_spk.sh
#                                 COND=spk_ssa NALL=lif; tag suffix _nalif as there)
#   env:  SUITE LR (0.0005) EPOCHS PATIENCE (10) RES LOG PY THREADS
#         TMEM=off  -> --token_memory off (every token-axis neuron of the mixer resets after each token; tag _tmoff; SpkMixer only)
#         SSAPE=0   -> --ssa_pe 0 (no relative position bias in the SSA; tag _pe0; spk_ssa only)
#   per-dataset values: the NSMT paper's own script for the dataset (main tree nsmt_base/forecasting/scripts/upstream_<ds>_96.sh),
#   as run_ett_spk.sh took NSMT Table 13 for ETT: Exchange patch 24, emb 128, heads 8, mlp 2, time_layers (mixer layers per
#   direction) 2, batch 64, 50 epochs. Kept from run_ett_spk.sh: blocks 1, tau 2, weight decay 0.06, patience 10 (NSMT script: 3),
#   L1 loss, ReduceLROnPlateau, best-validation weights tested, seq_len 96, label_len 48.
#   HP=nsmt (added 12-01 18:36, user "원래 NSMT 실험의 예측 폴더 ... 해당 데이터셋의 실험 script ... 하이퍼파라미터 세팅을 참고해서 다시
#         실험해"): every argument of the NSMT script forecasting/scripts/exchange_96.sh -> LR must be 0.0005, patience 3,
#         --keep_ratio 0.2 --alpha 0.9 (both unused by these two models in forecasting; passed so the arguments match the script);
#         tag suffix _nsmt. Without HP the command is unchanged.
#   2026-12-01 21:40 (PROJECT_LOG "ETT token-mean head" pre-registration; user 12-01 "(가)/(나) 진행"):
#     DS ETTh1 / ETTm1 (HP=nsmt only): ETT-small loader (--data ETTh1 / ETTm1, the 12 / 4 / 4-month split of run_ett_spk.sh) with
#       every argument of the NSMT scripts nsmt_base/forecasting/scripts/upstream_ETTh1_96.sh / upstream_ETTm1_96.sh:
#       ETTh1 patch 8, emb 32, heads 2, mlp 1, time_layers 2, lr 5e-4, keep_ratio 0.25, alpha 0.8;
#       ETTm1 patch 8, emb 64, heads 8, mlp 1, time_layers 2, lr 1e-3, alpha 0.5, keep_ratio 0.2 (the script loops over
#       0.1 / 0.15 / 0.2 / 0.3; unused by these two models in forecasting, as alpha); both batch 64, 50 epochs, patience 3.
#     HEAD=mean -> --fc_head mean (forecast head Linear(D -> H) on the token mean: order-blind head), tag suffix _hmean; any DS.
#     Without HEAD and for DS Exchange the command is unchanged.
#   2026-12-02 22:5x (PROJECT_LOG "remaining NSMT forecasting datasets" pre-registration; user 12-02 "같은 방식으로 NSMT 원문에서 보고한
#   남은 예측 데이터셋에 대해서 실험을 진행"; settings = "NSMT 원문 설정"): DS Weather / Electricity / Traffic (HP=nsmt only), 'custom'
#   loader, every argument of the NSMT scripts nsmt_base/forecasting/scripts/upstream_<ds>_96.sh:
#       Weather     patch 8,  emb 128, heads 8,  mlp 6 (script: --mlp_ratio 6), time_layers 1, batch 32, keep_ratio 0.15, alpha 0.1
#       Electricity patch 24, emb 512, heads 16, mlp 1.5, time_layers 3, batch 8,  keep_ratio 0.25, alpha 0.1
#       Traffic     patch 32, emb 512, heads 8,  mlp 2,   time_layers 2, batch 4,  keep_ratio 0.25, alpha 0.5
#     all lr 5e-4, 50 epochs, patience 2. Batch size and the HP=nsmt patience are now per-dataset variables (BS, NPAT); for Exchange /
#     ETTh1 / ETTm1 they keep 64 and 3, so those commands are unchanged. The RESULT line gains bs=<batch> at its end.
set -u
DS=${1:?}; PL=${2:?}; S=${3:?}; GPU=${4:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # cinc_mixer_v1
R="$(cd "$W/../.." && pwd)"                            # worktree root
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
COND=${COND:?}
BS=""; NPAT=""                                                   # 2026-12-02: set per dataset below, never taken from the environment
case $DS in
  Exchange) ROOT="$W/../forecasting/dataset/exchange"; CSVF=exchange.csv; PATCH=24; EMB=128; NH=8; MLPR=2; L0=2; E=50
            DTYPE=custom; NLR=0.0005; NXA="--keep_ratio 0.2 --alpha 0.9" ;;
  Weather|Electricity|Traffic) [ "${HP:-own}" = nsmt ] || { echo "$DS: HP=nsmt only"; exit 1; }   # 2026-12-02
            DTYPE=custom; NLR=0.0005; E=50; NPAT=2
            case $DS in
              Weather)     ROOT="$W/../forecasting/dataset/weather"; CSVF=weather.csv; PATCH=8; EMB=128; NH=8; MLPR=6; L0=1; BS=32
                           NXA="--keep_ratio 0.15 --alpha 0.1" ;;
              Electricity) ROOT="$W/../forecasting/dataset/electricity"; CSVF=electricity.csv; PATCH=24; EMB=512; NH=16; MLPR=1.5; L0=3; BS=8
                           NXA="--keep_ratio 0.25 --alpha 0.1" ;;
              Traffic)     ROOT="$W/../forecasting/dataset/traffic"; CSVF=traffic.csv; PATCH=32; EMB=512; NH=8; MLPR=2; L0=2; BS=4
                           NXA="--keep_ratio 0.25 --alpha 0.5" ;;
            esac ;;
  ETTh1|ETTm1) [ "${HP:-own}" = nsmt ] || { echo "$DS: HP=nsmt only"; exit 1; }
            ROOT="$W/../forecasting/dataset/ETT-small"; CSVF=$DS.csv; PATCH=8; MLPR=1; L0=2; E=50; DTYPE=$DS
            if [ $DS = ETTh1 ]; then EMB=32; NH=2; NLR=0.0005; NXA="--keep_ratio 0.25 --alpha 0.8"
            else EMB=64; NH=8; NLR=0.001; NXA="--keep_ratio 0.2 --alpha 0.5"; fi ;;
  *) echo "bad dataset $DS (Exchange | ETTh1 | ETTm1 | Weather | Electricity | Traffic)"; exit 1 ;;
esac
BS=${BS:-64}; NPAT=${NPAT:-3}                                    # 2026-12-02: per-dataset batch / NSMT patience (old datasets 64 / 3)
case $PL in 96|192|336|720) ;; *) echo "bad PL $PL"; exit 1 ;; esac
case $COND in
  spkmx_lif_muxlin_iand) CF="--model spkMixer --mixer lif --mixer_comb muxlin --connect_f IAND --hippo_T 4" ;;
  spk_ssa) CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif" ;;
  *) echo "bad cond $COND"; exit 1 ;;
esac
LR=${LR:-0.0005}
case $LR in 0.0001|0.00025|0.0005|0.001) ;; *) echo "bad LR $LR (0.0001|0.00025|0.0005|0.001)"; exit 1 ;; esac
TAGC="${COND}_lr${LR}_L${L0}"
[ "$COND" = spk_ssa ] && TAGC="${TAGC}_nalif"
XA=""
case ${TMEM:-on} in on) ;; off) [ "$COND" = spk_ssa ] && { echo "TMEM: SpkMixer only"; exit 1; }; XA="$XA --token_memory off"; TAGC="${TAGC}_tmoff" ;;
  *) echo "bad TMEM"; exit 1 ;; esac
case ${SSAPE:-1} in 1) ;; 0) [ "$COND" = spk_ssa ] || { echo "SSAPE: spk_ssa only"; exit 1; }; XA="$XA --ssa_pe 0"; TAGC="${TAGC}_pe0" ;;
  *) echo "bad SSAPE"; exit 1 ;; esac
PDEF=10
case ${HP:-own} in
  own) ;;
  nsmt) [ "$LR" = $NLR ] || { echo "HP=nsmt: LR must be $NLR (NSMT script of $DS)"; exit 1; }
        [ -z "${PATIENCE:-}" ] || { echo "HP=nsmt fixes patience $NPAT"; exit 1; }
        PDEF=$NPAT; XA="$XA $NXA"; TAGC="${TAGC}_nsmt" ;;
  *) echo "bad HP"; exit 1 ;;
esac
case ${HEAD:-flat} in flat) ;; mean) XA="$XA --fc_head mean"; TAGC="${TAGC}_hmean" ;; *) echo "bad HEAD"; exit 1 ;; esac   # 2026-12-01
E=${EPOCHS:-$E}; P=${PATIENCE:-$PDEF}
SUITE=${SUITE:-flif-v1-fc-$(date +%Y%m%d)}
RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}
mkdir -p "$RES" "$LOG"; RES="$(cd "$RES" && pwd)"; LOG="$(cd "$LOG" && pwd)"
SHA=$(cd "$R" && git rev-parse --short HEAD); TS=$(date +%Y%m%d)
OUT=$LOG/fc_${DS}_p${PL}_${TAGC}_seed${S}_${TS}_${SHA}.stdout; t0=$(date +%s)
(cd "$W" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./train_forecast.py \
  --log_dir "$LOG/$DS/p$PL" --seed $S -s -nd 0 --gating attn --no-bias --scheduler reduce -e $E --warm_up_epoch 0 \
  --layers 1 --tau 2.0 --weight_decay 0.06 --patience $P \
  --data $DTYPE --data_path $CSVF --root_path "$ROOT" --seq_len 96 --pred_len $PL --features M --target OT \
  --patch_size $PATCH -emb $EMB -nh $NH --mlp_ratios $MLPR --time_layers $L0 -lr $LR -bs $BS \
  $CF$XA --tag $TAGC seed$S > "$OUT" 2>&1)
RC=$?
D=$(ls -td "$LOG/$DS/p$PL"/*/*"+${TAGC}+seed${S}+"*"+epoch+${E}+"*/seed${S}_* 2>/dev/null | head -1)
CSV="$D/log/final+result.csv"; LCSV="$D/log/last/final+result.csv"
if [ $RC -ne 0 ] || [ ! -s "$CSV" ]; then echo "SKIP(rc=$RC, no result) ds=$DS pl=$PL cond=$COND tag=$TAGC seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; fi
VALS=$($PY - "$CSV" "$LCSV" <<'EOF'
import csv, sys
b = next(csv.DictReader(open(sys.argv[1]))); l = next(csv.DictReader(open(sys.argv[2])))
keys = [k for k in b if k not in ('weights',)]
print(' '.join(f'{k}={b[k]}' for k in keys) + ' ' + ' '.join(f'last_{k}={l[k]}' for k in ('mse', 'mae')))
EOF
)
[ -z "$VALS" ] && { echo "SKIP(result parse failed) ds=$DS pl=$PL cond=$COND tag=$TAGC seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
BE=$(cat "$D/log/best_epoch.txt" 2>/dev/null | tr ' ' ':')
PAR=$(grep -a 'number of parameters' "$OUT" | grep -oE 'parameters : [0-9]+' | grep -oE '[0-9]+'); t1=$(date +%s)
echo "RESULT exp=cinc_mixer_v1_fc_spkmux ds=$DS pl=$PL cond=$COND tag=$TAGC lr=$LR layers=$L0 patch=$PATCH emb=$EMB mlpr=$MLPR blocks=1 wd=0.06 seed=$S $VALS best_epoch_val_epochs=$BE params=$PAR time_s=$((t1-t0)) sha=$SHA dir=$D bs=$BS" | tee -a "$RES/raw.txt"
