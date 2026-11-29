#!/usr/bin/env bash
# run_ad_dnn.sh (2026-11-29, branch exp/f-lif-pop-v3; PROJECT_LOG DNN-baseline pre-registration): one anomaly-detection run of a
# TSLib DNN baseline (NSMT/anomaly_detection/DNN_baseline, TSLib commit 2665a31) with the SpkMixer's pipeline (train_ad.py --dnn):
# same loaders, training loop (AdamW + ReduceLROnPlateau + early stopping on the validation MSE, best-validation weights tested),
# scores, threshold and metrics as run_ad_spk.sh. User 11-29: no tuning, the original settings: learning rate, batch size,
# epochs, patience, anomaly ratio and window are read from DNN_baseline/settings.py (TSLib run.py defaults + AD scripts) and
# passed explicitly; weight decay 0 (TSLib Adam = AdamW with weight decay 0); train_ad.py checks them again (fails closed).
# usage: COND=dnn_<ETSformer|PatchTST|Informer|Autoformer|FEDformer> run_ad_dnn.sh <DS: MSL|SMAP|PSM> <seed> <gpu>
#   env: SUITE RES LOG PY THREADS DATA_ROOT
set -u
DS=${1:?}; S=${2:?}; GPU=${3:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # cinc_mixer_v1
R="$(cd "$W/../.." && pwd)"                            # worktree root
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
DATA_ROOT=${DATA_ROOT:-/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/anomaly_detection/dataset}
COND=${COND:?}
case $COND in dnn_ETSformer|dnn_PatchTST|dnn_Informer|dnn_Autoformer|dnn_FEDformer) M=${COND#dnn_} ;; *) echo "bad cond $COND"; exit 1 ;; esac
case $DS in MSL|SMAP|PSM) ;; *) echo "bad dataset $DS (MSL / SMAP / PSM)"; exit 1 ;; esac
SET=$(cd "$W/../anomaly_detection" && $PY -I -c "
import sys; sys.path.insert(0, '.')
from DNN_baseline.settings import configs, TSLIB_COMMIT
c = configs('$M', '$DS')
print(c.learning_rate, c.batch_size, c.train_epochs, c.patience, c.anomaly_ratio, c.seq_len, TSLIB_COMMIT[:7])") || { echo "settings lookup failed"; exit 1; }
read LR BS E P AR SL TC <<< "$SET"
TAGC="${COND}_tslib${TC}"
SUITE=${SUITE:-flif-v1-ad-dnn-$(date +%Y%m%d)}
RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}
mkdir -p "$RES" "$LOG"; RES="$(cd "$RES" && pwd)"; LOG="$(cd "$LOG" && pwd)"
SHA=$(cd "$R" && git rev-parse --short HEAD); TS=$(date +%Y%m%d)
OUT=$LOG/ad_${DS}_${TAGC}_seed${S}_${TS}_${SHA}.stdout; t0=$(date +%s)
(cd "$W" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./train_ad.py \
  --log_dir "$LOG/$DS" --seed $S -s -nd 0 --scheduler reduce -e $E --warm_up_epoch 0 --weight_decay 0 --patience $P \
  --anomaly_ratio $AR --data $DS --root_path "$DATA_ROOT/$DS" --seq_len $SL -lr $LR -bs $BS \
  --model dnn --dnn $M --tag $TAGC seed$S > "$OUT" 2>&1)
RC=$?
D=$(ls -td "$LOG/$DS"/*/*"+${TAGC}+seed${S}+"*"+epoch+${E}+"*/seed${S}_* 2>/dev/null | head -1)
CSV="$D/log/final+result.csv"
if [ $RC -ne 0 ] || [ ! -s "$CSV" ]; then echo "SKIP(rc=$RC, no result) ds=$DS cond=$COND tag=$TAGC seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; fi
VALS=$($PY - "$CSV" <<'EOF'
import csv, sys
b = next(csv.DictReader(open(sys.argv[1])))
print(' '.join(f'{k}={v}' for k, v in b.items() if k != 'weights'))
EOF
)
[ -z "$VALS" ] && { echo "SKIP(result parse failed) ds=$DS cond=$COND tag=$TAGC seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
PAR=$(grep -a 'number of parameters' "$OUT" | grep -oE 'parameters : [0-9]+' | grep -oE '[0-9]+'); t1=$(date +%s)
echo "RESULT exp=cinc_mixer_v1_ad_dnn ds=$DS cond=$COND tag=$TAGC lr=$LR bs=$BS epochs=$E holdout=0 seed=$S $VALS params=$PAR time_s=$((t1-t0)) sha=$SHA dir=$D" | tee -a "$RES/raw.txt"
