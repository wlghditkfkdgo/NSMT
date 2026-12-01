#!/usr/bin/env bash
# run_sleep_spk.sh (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG "Sleep-EDF SpkMixer order test" pre-registration; user 12-01 "(가)/(나)
# 진행"): one Sleep-EDF-20 run of the LIF SpkMixer or of SF-de with train_rhythm.py of this folder. The data, splits, context and
# training line are those of the other session's Sleep runs (exp/nsmt-flif-neo bda15a523 nsmt_flif_v1/classification/scripts/
# run_sleep.sh; MODI_PROJECT_LOG 2026-11-26): data SLEEPEDF = the 60-bin spectrum of every 30-s Fpz-Cz epoch, a sample = the target
# epoch and the 15 epochs before it in the same night (ctx 16), one token per epoch (patch 1, token step 1, 16 tokens); the head reads
# the LAST token (= the target epoch; --cls_read last), so the context reaches the head only through the token mixer; 5 subject
# folds (test 4 subjects, validation the next 2, training 14), seed 42, 30 epochs, batch 64, AdamW wd 1e-4, timm cosine (max_lr
# 0.005), plain CE, emb 384, 8 heads, mlp 1, 1 block, 2 mixer layers per direction, tau 2, T_h 4; selection = validation macro-F1.
# usage (from NSMT/, the pool appends the gpu): SUITE=<suite> LR=<lr> bash cinc_mixer_v1/scripts/run_sleep_spk.sh <arm> <fold> <gpu>
#   arm: base        LIF SpkMixer (muxlin fusion, IAND residual), the MIT-BIH base structure
#        memoryless  the same with --token_memory off (every token-axis neuron of the mixer resets after each token: no context)
#        cshuf       the same as base, context epochs in a random order per sample (--ctx_shuffle; target last; train / val / test)
#        sfde        SF-de (Spikformer-style SSA with relative position bias, spikeDE LIF everywhere)
#        sfde_pe0    SF-de without the position bias (--ssa_pe 0; order-blind over the context)
#   env: SEED (42), EPOCHS (30; smoke only), BS (64; smoke only), PY, THREADS, RES, LOG
# Writes one RESULT (or SKIP) line to cinc_mixer_v1/results/<suite>/raw.txt.
set -u
ARM=${1:?}; FOLD=${2:?}; GPU=${3:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # cinc_mixer_v1
R="$(cd "$W/../.." && pwd)"                            # worktree root
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
S=${SEED:-42}; EP=${EPOCHS:-30}; BS=${BS:-64}; LR=${LR:?LR}; SUITE=${SUITE:?SUITE}
case $LR in 0.001|0.003) ;; *) echo "bad LR $LR (0.001|0.003)"; exit 2 ;; esac
case $FOLD in 0|1|2|3|4) ;; *) echo "bad fold $FOLD"; exit 2 ;; esac
SPK="--model spkMixer --mixer lif --mixer_comb muxlin --connect_f IAND --hippo_T 4"
SSA="--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif"
case $ARM in
  base)       CF="$SPK" ;;
  memoryless) CF="$SPK --token_memory off" ;;
  cshuf)      CF="$SPK --ctx_shuffle" ;;
  sfde)       CF="$SSA" ;;
  sfde_pe0)   CF="$SSA --ssa_pe 0" ;;
  *) echo "bad arm $ARM"; exit 2 ;;
esac
TAGC="sl_${ARM}_lr${LR}"
RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}; mkdir -p "$RES" "$LOG"
SHA=$(cd "$R" && git rev-parse --short HEAD); TS=$(date +%Y%m%d)
OUT=$LOG/SLEEPEDF_${TAGC}_f${FOLD}_seed${S}_ep${EP}_bs${BS}_${TS}_${SHA}.stdout; t0=$(date +%s)
[ -e "$OUT" ] && { echo "SKIP(stdout exists) arm=$ARM fold=$FOLD seed=$S lr=$LR out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
(cd "$W" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./train_rhythm.py \
  --data SLEEPEDF --fold $FOLD --ctx_epochs 16 --seed $S --log_dir "$LOG/SLEEPEDF" --gating attn -s -nd 0 --warm_up_epoch 0 \
  -emb 384 -nh 8 --mlp_ratios 1 --layers 1 --time_layers 2 --keep_ratio 0.15 --alpha 0 --tau 2.0 --no-bias \
  --patch_size 1 --token_step 1 --cls_read last \
  --scheduler cosine -bs $BS --eval_bs 256 -lr $LR --weight_decay 1e-4 --max_lr 0.005 -e $EP $CF --tag $TAGC seed$S bs$BS > "$OUT" 2>&1)
RC=$?
D=$(ls -td "$LOG/SLEEPEDF"/*/*"+${TAGC}+seed${S}+bs${BS}+"*"+epoch+${EP}+lr+${LR}+"*/seed${S}_*_f${FOLD}_ctx16* 2>/dev/null | head -1)
CSV="$D/log/final+result.csv"; LCSV="$D/log/last/final+result.csv"
if [ $RC -ne 0 ] || [ ! -s "$CSV" ]; then echo "SKIP(rc=$RC, no result) arm=$ARM fold=$FOLD seed=$S lr=$LR out=$OUT" | tee -a "$RES/raw.txt"; exit 1; fi
VALS=$($PY - "$CSV" "$LCSV" <<'PYEOF'
import csv, sys
b = next(csv.DictReader(open(sys.argv[1]))); l = next(csv.DictReader(open(sys.argv[2])))
print(' '.join(f'{k}={v}' for k, v in b.items() if k != 'weights') + ' ' + ' '.join(f'last_{k}={l[k]}' for k in ('score', 'acc', 'macro_f1')))
PYEOF
)
[ -z "$VALS" ] && { echo "SKIP(result parse failed) arm=$ARM fold=$FOLD seed=$S lr=$LR out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
BE=$(tr ' ' ':' < "$D/log/best_epoch.txt" 2>/dev/null)
PAR=$(grep -a 'number of parameters' "$OUT" | grep -oE 'parameters : [0-9]+' | grep -oE '[0-9]+'); t1=$(date +%s)
echo "RESULT exp=cinc_mixer_v1_sleep data=SLEEPEDF arm=$ARM tag=$TAGC fold=$FOLD seed=$S lr=$LR bs=$BS epochs=$EP $VALS best_epoch_val=$BE params=$PAR time_s=$((t1-t0)) sha=$SHA dir=$D out=$OUT" | tee -a "$RES/raw.txt"
