#!/bin/bash
# MODI 2026-12-23 (qa28 X+; pre-registration draft in the deliverable folder, log entry by the coordinator): one training run of the
#   synthetic known-address retrieval task (xplus_data.py, train_xplus.py). COND = F (rd_pop_lif_memd recipe) | M (+ --neo_memoryless) |
#   L (+ --neo_late_fuse 1); S = training seed; DSEED = data seed (1 = registered; anything else only in a scratch-qa28-* suite);
#   EPOCHS (30 = registered; other values only in a scratch-qa28-* suite). The MIT-BIH recipe of run_mitbih4.sh (lr 0.01, cosine,
#   AdamW, WDX = 1, alpha 0, no relative bias, 1 block, 2 Neocortex layers, T_h 4) with -emb 128, 8 tokens of 32 samples
#   (--patch_size 32 --token_step 32), --head_pool last, -bs 256. Appends one RESULT line (or SKIP) to $RES/raw.txt.
set -u
W=$(cd "$(dirname "$0")/.." && pwd); R=$(cd "$W/../../.." && pwd)
PY=${PY:-"env LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib /home/yschoi/.conda/envs/snn_recall/bin/python -B"}
COND=${COND:-}; S=${S:-}; GPU=${GPU:-}; DSEED=${DSEED:-1}; EPOCHS=${EPOCHS:-30}
SUITE=${SUITE:-flif-v1-xplus-qa28}
case $COND in F) CX="" ;; M) CX=" --neo_memoryless" ;; L) CX=" --neo_late_fuse 1" ;; *) echo "COND: F | M | L"; exit 1 ;; esac
[[ $S =~ ^(0|[1-9][0-9]*)$ ]] || { echo "S: a whole number (training seed)"; exit 1; }
[[ $GPU =~ ^[0-9]$ ]] || { echo "GPU: one device index 0-9"; exit 1; }
[[ $DSEED =~ ^[1-9][0-9]*$ ]] || { echo "DSEED: a positive whole number (1 = registered)"; exit 1; }
[[ $EPOCHS =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS: a positive whole number (30 = registered)"; exit 1; }
if { [ "$DSEED" != 1 ] || [ "$EPOCHS" != 30 ]; } && [[ $SUITE != scratch-qa28-* ]]; then echo "DSEED != 1 or EPOCHS != 30: scratch-qa28-* suites only"; exit 1; fi
if [ "$DSEED" = 1 ] && [[ $SUITE == scratch-qa28-pilot* ]]; then echo "pilot suites use a pilot data seed (not 1)"; exit 1; fi
RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}
mkdir -p "$RES" "$LOG"; RES="$(cd "$RES" && pwd)"; LOG="$(cd "$LOG" && pwd)"
SHA=$(cd "$R" && git rev-parse --short=9 HEAD 2>/dev/null || echo nogit); TS=$(date +%Y%m%d)
TG=xplus_${COND}_d${DSEED}_e${EPOCHS}
OUT=$LOG/${TG}_seed${S}_${TS}_${SHA}.stdout
(cd "$W" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./train_xplus.py --xp_data_seed $DSEED \
  --model myModel --seed $S --log_dir "$LOG/XPLUS" --gating attn --attn SSA -s --print_epoch 1 -nd 0 \
  -e $EPOCHS --warm_up_epoch 0 --num_channels 1 -bs 256 -lr 0.01 --max_lr 0.005 -emb 128 -nh 8 --mlp_ratios 1 \
  --layers 1 --keep_ratio 0.15 --time_layers 2 --alpha 0 --patch_size 32 --no-bias --scheduler cosine \
  --data XPLUS --seq_len 256 --num_classes 4 --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn \
  --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd${CX} --ssa_pe 0 --wd_exclude_1d 1 \
  --token_step 32 --head_pool last --tag $TG seed$S > "$OUT" 2>&1)
RC=$?
L1=$(grep '^RESULT ' "$OUT" 2>/dev/null | tail -1)
if [ $RC -ne 0 ] || [ -z "$L1" ]; then echo "SKIP(rc=$RC) cond=$COND seed=$S dseed=$DSEED out=$OUT" | tee -a "$RES/raw.txt"; exit 1; fi
echo "$L1 sha='$SHA' out='$OUT'" | tee -a "$RES/raw.txt"
