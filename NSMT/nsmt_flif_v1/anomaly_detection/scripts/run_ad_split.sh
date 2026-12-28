#!/usr/bin/env bash
# MODI 2026-12-28 (qa38 / E40 part 2; pre-registered in docs/MODI_PROJECT_LOG.md): one anomaly-detection run on the clean split
# (classification/ad_split.py): training (train_ad_split.py, the test files closed), then the test in a second process (eval_ad_split.py).
# usage: COND=<cond> run_ad_split.sh <DS: SMD|MSL|SMAP|PSM> <seed> <gpu>
#   COND: rd_pop_lif_memd      NSMT (F): the model of run_ad_dual.sh, unchanged
#         rd_pop_lif_memd_nml  the same with the Neocortex state reset at every patch (--neo_memoryless) in training, validation and test
#         spkall_lif           Spikformer(DE) without relative position bias, as run_ad_dual.sh
#   Model and training options per dataset = run_ad_dual.sh (check_qa38_ad_cmd.py compares the command lines). Epochs: NSMT's own caps
#   (SMD / MSL / PSM 100, SMAP 50), early stopping on the validation MSE (patience 3).
#   env: SUITE RES LOG PY THREADS DATA_ROOT EPOCHS PATIENCE SPLIT (clean | legacy; legacy = training only, the reproduction gate)
#        RUN_DIR (evaluate this finished run; no training)
set -u
DS=${1:?}; S=${2:?}; GPU=${3:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
C="$(cd "$W/../classification" && pwd)"
R="$(cd "$W/../.." && pwd)"
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
DATA_ROOT=${DATA_ROOT:-$R/anomaly_detection/dataset}
COND=${COND:?}
BASE="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd"
case $COND in
  rd_pop_lif_memd)     CF="$BASE" ;;
  rd_pop_lif_memd_nml) CF="$BASE --neo_memoryless" ;;
  spkall_lif)          CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif" ;;
  *) echo "bad cond $COND (rd_pop_lif_memd | rd_pop_lif_memd_nml | spkall_lif)"; exit 1 ;;
esac
case $DS in                       # patch emb heads mlp neocortex-layers lr batch (run_ad_dual.sh) | anomaly ratio, epoch cap (NSMT AD scripts)
  SMD)  HP="--patch_size 8  -emb 32  -nh 8 --mlp_ratios 4 --time_layers 2 -lr 0.0005 -bs 128"; AR=0.5; CAP=100 ;;
  MSL)  HP="--patch_size 12 -emb 64  -nh 8 --mlp_ratios 4 --time_layers 4 -lr 0.0005 -bs 128"; AR=1;   CAP=100 ;;
  SMAP) HP="--patch_size 8  -emb 128 -nh 8 --mlp_ratios 2 --time_layers 2 -lr 0.0005 -bs 64";  AR=1;   CAP=50 ;;
  PSM)  HP="--patch_size 16 -emb 64  -nh 8 --mlp_ratios 4 --time_layers 4 -lr 0.0001 -bs 256"; AR=1;   CAP=100 ;;
  *) echo "bad dataset $DS (SMD | MSL | SMAP | PSM)"; exit 1 ;;
esac
[[ $S =~ ^[0-9]+$ ]] || { echo "bad seed $S"; exit 1; }
E=${EPOCHS:-$CAP}; P=${PATIENCE:-3}; SPLIT=${SPLIT:-clean}
[[ $E =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS: a positive integer"; exit 1; }
[[ $P =~ ^[1-9][0-9]*$ ]] || { echo "PATIENCE: a positive integer"; exit 1; }
[ "$SPLIT" = clean ] || [ "$SPLIT" = legacy ] || { echo "SPLIT: clean or legacy"; exit 1; }
[ -d "$DATA_ROOT/$DS" ] || { echo "no data folder $DATA_ROOT/$DS"; exit 1; }
DATA_ROOT="$(cd "$DATA_ROOT" && pwd -P)"
TAG=${COND}_${SPLIT}_ep${E}_pt${P}
SUITE=${SUITE:-flif-v1-ad-split-$(date +%Y%m%d)}
RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}
mkdir -p "$RES" "$LOG"; RES="$(cd "$RES" && pwd)"; LOG="$(cd "$LOG" && pwd)"
SHA=$(cd "$R" && git rev-parse --short HEAD); t0=$(date +%s)
OUT=$RES/train.stdout; EOUT=$RES/eval.stdout
D=${RUN_DIR:-}
if [ -z "$D" ]; then
  (cd "$C" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./train_ad_split.py \
    --log_dir "$LOG/$DS" --seed $S -s -nd 0 --gating attn --no-bias --scheduler reduce -e $E --warm_up_epoch 0 \
    --layers 1 --tau 2.0 --weight_decay 0.06 --patience $P --split $SPLIT \
    --data $DS --root_path "$DATA_ROOT/$DS" --seq_len 100 \
    $HP $CF --ssa_pe 0 --wd_exclude_1d 1 --tag $TAG seed$S > "$OUT" 2>&1)
  RC=$?
  D=$(sed -n 's/^training done in .* run \(\/.*\)$/\1/p' "$OUT" | tail -1)
  if [ $RC -ne 0 ] || [ ! -s "$D/log/selection.json" ]; then echo "SKIP(training rc=$RC) ds=$DS cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; fi
fi
echo "$D" > "$RES/run_dir.txt"
[ "$SPLIT" = legacy ] && { echo "TRAINED ds=$DS cond=$COND seed=$S split=legacy dir=$D"; exit 0; }
(cd "$C" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./eval_ad_split.py --run "$D" --root_path "$DATA_ROOT/$DS" > "$EOUT" 2>&1)
RC=$?
if [ $RC -ne 0 ] || [ ! -s "$D/log/eval.json" ]; then echo "SKIP(test rc=$RC) ds=$DS cond=$COND seed=$S out=$EOUT" | tee -a "$RES/raw.txt"; exit 1; fi
VALS=$($PY - "$D/log/final+result.csv" <<'PYEOF'
import csv, sys
b = next(csv.DictReader(open(sys.argv[1])))
print(' '.join(f'{k}={v}' for k, v in b.items() if k not in ('data', 'seed')))
PYEOF
)
[ -z "$VALS" ] && { echo "SKIP(result parse failed) ds=$DS cond=$COND seed=$S out=$EOUT" | tee -a "$RES/raw.txt"; exit 1; }
PAR=$(grep -aoE 'number of parameters : [0-9]+  tokens [0-9]+' "$OUT" 2>/dev/null | awk '{print "params="$5" tokens="$7}')
echo "RESULT exp=nsmt_flif_v1_ad_split ds=$DS cond=$COND seed=$S split=$SPLIT ar=$AR epochs=$E patience=$P $VALS $PAR time_s=$(($(date +%s)-t0)) pe=0 wdx=1 sha=$SHA dir=$D" | tee -a "$RES/raw.txt"
