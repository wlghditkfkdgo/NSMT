#!/usr/bin/env bash
# MODI 2026-12-23 (qa30, part 2; pre-registration draft): one SHD run of the pop LIF memd query model F or a control, speaker-9 validation
# (train_shd_qa30.py). New runner; run_rhythm.sh (stage 9) is not used and not changed.
# usage: COND=<F|M|S|P|L|D|Q0|Q1|Q2|Km|Kms|S2|S2q> [PE=0|1] [SUITE=...] [EPOCHS=50] run_shd_qa30.sh <seed> <gpu>
#   F  pop LIF (na) memd query = MIT-BIH rd_pop_lif_memd: Neocortex pop LIF (4 non-resetting branches tau 4/8/16/32 + LIF soma, mix 0.5),
#      last-layer pre-reset soma membrane -> BN -> attention query; hippocampus T_h = 4, spikeDE LIF everywhere, neo_grad 1
#   M  F with --neo_memoryless (every token alone, one step)            S  F with --neo_shuffle (Neocortex order shuffled, outputs put back)
#   P  M + --neo_qpos 1 (learned absolute position on the membrane)      L  F with --neo_late_fuse 1 (q from the current token, state late)
#   D  Spikformer(DE): --hippo_ssa, T_h = 4, spikeDE LIF (no Neocortex; no --neo_linrec: it has no population neuron)
#   MODI 2026-12-23 (qa31 / E33, dendrite proposal stage 1): Q0 / Q1 / Q2 = F with --neo_qform soma_proj / branch_proj /
#      branch_proj_lif (query = BN(Linear(D, D)(soma membrane)) / BN(Linear(4D, D)(the last layer's 4 branch states)) / Q1 + a query
#      LIF over the T_h steps); every other condition unchanged. Q0 / Q1 / Q2 need SUITE (not flif-v1-shd-qa30*), RES / LOG not there.
#   MODI 2026-12-24 (qa32 / E34, keys from the Neocortex membrane): Km / Kms = F with --neo_key_mem graded / lif (key = BN(k_linear(the
#      soma membrane the query reads)) once per token, graded copies / the key LIF over the T_h copies); values stay hippocampus. Km / Kms
#      need SUITE (not flif-v1-shd-qa30* / flif-v1-shd-qa31*), RES / LOG not there.
#   MODI 2026-12-24 (qa33 / E35): HT=1|2 (F and D only; unset = T_h 4, unchanged) sets --hippo_T; CAUSAL=1 (F and D only, PE=0, HT
#      unset; unset = no mask, unchanged) adds --attn_causal 1 (every attention block keeps key tokens j <= query token i). The tag,
#      stdout name and run folder carry them (_ht<T> / _cz). HT / CAUSAL runs need SUITE (not flif-v1-shd-qa30* / qa31* / qa32*), RES /
#      LOG not inside those folders (normalized path). RESULT / SKIP lines then carry hippo_T=<T> / causal=1 after pe=; without HT /
#      CAUSAL the lines are unchanged. Every command line accepted before is produced unchanged (check_qa33_cmd.sh).
#   MODI 2026-12-24 (qa35 / E37, dendrite proposal stage 2): S2 / S2q = the soma-free Neocortex (--neo_dend graded / lif: every
#      Neocortex site 4 self-firing branches tau 4/8/16/32, subtractive reset, no soma; query = BN(Linear(4D, D)(the last layer's 4 branch
#      pre-reset membranes)), graded / + a query LIF over the T_h steps); F's other options, WITHOUT --neo_linrec (firing branches have no
#      linear recurrence: the sequential loop). S2 / S2q need SUITE (not flif-v1-shd-qa30* / qa31* / qa32* / qa33*), RES / LOG not there.
#   F / M / S / P / L run with --neo_linrec 1 (exact linear recurrence of the population branches; checked: check_qa30_linrec.py).
#   PE: 0 (default) = no relative position bias (--ssa_pe 0), the registered setting; 1 = the bias on (not registered in qa30: the bias
#       arm was a follow-up candidate after Codex BD; kept for the stored smoke row F_pe1; registered later for F / D in qa33 / E35
#       part B). No other position code anywhere.
#   common: SHD 10 ms x 1 s -> 100 tokens of 700 counts (patch 1, step 1, no padding), D 128, 8 heads, 1 block, 2 Neocortex layers, mlp 1,
#           batch 32, AdamW lr 1e-3 wd 1e-4 (BN / bias / 1-D parameters without decay), timm cosine (warmup 10 of 50 epochs), plain CE,
#           no aux loss (--alpha 0, --keep_ratio 0), checkpoint = best validation accuracy (speaker 9), tested once.
set -u
S=${1:?seed}; GPU=${2:?gpu}
[[ $S =~ ^(0|[1-9][0-9]*)$ ]] || { echo "seed: a whole number"; exit 1; }
[[ $GPU =~ ^[0-9]$ ]] || { echo "gpu: one digit"; exit 1; }
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; R="$(cd "$W/../.." && pwd)"
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
COND=${COND:?COND=F|M|S|P|L|D|Q0|Q1|Q2|Km|Kms|S2|S2q}
NEOF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd --neo_linrec 1"
case $COND in
  F) CF="$NEOF" ;;
  M) CF="$NEOF --neo_memoryless" ;;
  S) CF="$NEOF --neo_shuffle" ;;
  P) CF="$NEOF --neo_memoryless --neo_qpos 1" ;;
  L) CF="$NEOF --neo_late_fuse 1" ;;
  D) CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif" ;;
  Q0) CF="$NEOF --neo_qform soma_proj" ;;   # MODI 2026-12-23 (qa31)
  Q1) CF="$NEOF --neo_qform branch_proj" ;;
  Q2) CF="$NEOF --neo_qform branch_proj_lif" ;;
  Km) CF="$NEOF --neo_key_mem graded" ;;   # MODI 2026-12-24 (qa32)
  Kms) CF="$NEOF --neo_key_mem lif" ;;
  S2) CF="${NEOF% --neo_linrec 1} --neo_dend graded" ;;   # MODI 2026-12-24 (qa35)
  S2q) CF="${NEOF% --neo_linrec 1} --neo_dend lif" ;;
  *) echo "bad cond $COND (F|M|S|P|L|D|Q0|Q1|Q2|Km|Kms|S2|S2q)"; exit 1 ;;
esac
PE=${PE:-0}
if [ "$PE" != 0 ] && [ "$PE" != 1 ]; then echo "PE: 0 (default, no relative position bias) or 1"; exit 1; fi
PEF=""; [ "$PE" = 0 ] && PEF="--ssa_pe 0"
HT=${HT:-}; CAUSAL=${CAUSAL:-}            # MODI 2026-12-24 (qa33): unset = unchanged
if [ -n "$HT" ]; then
  [ "$HT" = 1 ] || [ "$HT" = 2 ] || { echo "HT: 1 or 2 (unset = T_h 4)"; exit 1; }
  [ "$COND" = F ] || [ "$COND" = D ] || { echo "HT: F and D only"; exit 1; }
  [ "$(grep -o -- '--hippo_T [0-9]*' <<< "$CF" | wc -l)" = 1 ] && [[ " $CF " == *" --hippo_T 4 "* ]] || { echo "HT: --hippo_T 4 not exactly once in the condition"; exit 1; }
  CF="${CF/ --hippo_T 4 / --hippo_T $HT }"; CF="${CF/#--hippo_T 4 /--hippo_T $HT }"   # MODI 2026-12-24 (qa33, Codex BV P2): whole token only
  [ "$(grep -o -- '--hippo_T [0-9]*' <<< "$CF")" = "--hippo_T $HT" ] || { echo "HT: --hippo_T $HT not set exactly once"; exit 1; }
fi
if [ -n "$CAUSAL" ]; then
  [ "$CAUSAL" = 1 ] || { echo "CAUSAL: 1 (unset = no mask)"; exit 1; }
  { [ "$COND" = F ] || [ "$COND" = D ]; } && [ "$PE" = 0 ] && [ -z "$HT" ] || { echo "CAUSAL: F and D only, with PE=0 and HT unset"; exit 1; }
  CF="$CF --attn_causal 1"
fi
if [ -n "$HT$CAUSAL" ]; then                # own suite, never the stored qa30 / qa31 / qa32 folders (normalized path)
  case ${SUITE:-} in ''|flif-v1-shd-qa30*|flif-v1-shd-qa31*|flif-v1-shd-qa32*) echo "SUITE: HT / CAUSAL need their own suite (not flif-v1-shd-qa30* / qa31* / qa32*)"; exit 1 ;; esac
  for v in "${RES:-}" "${LOG:-}"; do
    [ -z "$v" ] && continue
    rv=$(realpath -m -- "$v") || { echo "RES / LOG: realpath failed"; exit 1; }
    case "$rv/" in */flif-v1-shd-qa30*/*|*/flif-v1-shd-qa31*/*|*/flif-v1-shd-qa32*/*) echo "RES / LOG: not in the stored qa30 / qa31 / qa32 folders for HT / CAUSAL"; exit 1 ;; esac
  done
fi
EPOCHS=${EPOCHS:-50}
[[ $EPOCHS =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS: a positive whole number (default 50)"; exit 1; }
if [ -n "${LR:-}" ] || [ -n "${BS:-}" ] || [ -n "${WD:-}" ]; then echo "LR / BS / WD: fixed by the registration (unset them)"; exit 1; fi
case $COND in   # MODI 2026-12-24 (qa31, Codex BN P3-5): Q0 / Q1 / Q2 need their own SUITE and no RES / LOG in the stored qa30 folders
  Q0|Q1|Q2) case ${SUITE:-} in ''|flif-v1-shd-qa30|flif-v1-shd-qa30-smoke) echo "SUITE: Q0 / Q1 / Q2 need their own suite (not flif-v1-shd-qa30*)"; exit 1 ;; esac
            for v in "${RES:-}" "${LOG:-}"; do case ${v%/} in */flif-v1-shd-qa30|*/flif-v1-shd-qa30-smoke) echo "RES / LOG: not the stored qa30 folders for Q0 / Q1 / Q2"; exit 1 ;; esac; done ;;
esac
case $COND in   # MODI 2026-12-24 (qa32; Codex BQ P2-7): Km / Kms need their own SUITE (no flif-v1-shd-qa30* / qa31* name) and no RES / LOG
  #               inside a flif-v1-shd-qa30* / qa31* folder, checked on the normalized path (realpath -m: '.', '..', links resolved)
  Km|Kms) case ${SUITE:-} in ''|flif-v1-shd-qa30*|flif-v1-shd-qa31*) echo "SUITE: Km / Kms need their own suite (not flif-v1-shd-qa30* / qa31*)"; exit 1 ;; esac
          for v in "${RES:-}" "${LOG:-}"; do
            [ -z "$v" ] && continue
            rv=$(realpath -m -- "$v") || { echo "RES / LOG: realpath failed"; exit 1; }
            case "$rv/" in */flif-v1-shd-qa30*/*|*/flif-v1-shd-qa31*/*) echo "RES / LOG: not in the stored qa30 / qa31 folders for Km / Kms"; exit 1 ;; esac
          done ;;
esac
case $COND in   # MODI 2026-12-24 (qa35): S2 / S2q need their own SUITE (no flif-v1-shd-qa30* / qa31* / qa32* / qa33* name) and no RES / LOG inside
  #               such a folder, checked on the normalized path (realpath -m)
  S2|S2q) case ${SUITE:-} in ''|flif-v1-shd-qa30*|flif-v1-shd-qa31*|flif-v1-shd-qa32*|flif-v1-shd-qa33*) echo "SUITE: S2 / S2q need their own suite (not flif-v1-shd-qa30* / qa31* / qa32* / qa33*)"; exit 1 ;; esac
          for v in "${RES:-}" "${LOG:-}"; do
            [ -z "$v" ] && continue
            rv=$(realpath -m -- "$v") || { echo "RES / LOG: realpath failed"; exit 1; }
            case "$rv/" in */flif-v1-shd-qa30*/*|*/flif-v1-shd-qa31*/*|*/flif-v1-shd-qa32*/*|*/flif-v1-shd-qa33*/*) echo "RES / LOG: not in the stored qa30 / qa31 / qa32 / qa33 folders for S2 / S2q"; exit 1 ;; esac
          done ;;
esac
SUITE=${SUITE:-flif-v1-shd-qa30}
[[ $SUITE =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "SUITE: a letter or digit first, then letters, digits, . _ - only"; exit 1; }
TG=${COND}_pe${PE}${HT:+_ht$HT}${CAUSAL:+_cz}
RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}
[[ $RES == /* && $LOG == /* ]] || { echo "RES / LOG: absolute paths"; exit 1; }
mkdir -p "$RES" "$LOG"; RES="$(cd "$RES" && pwd)"; LOG="$(cd "$LOG" && pwd)"
SHA=$(cd "$R" && git rev-parse --short HEAD); TS=$(date +%Y%m%d)
OUT=$LOG/SHD_${TG}_seed${S}_e${EPOCHS}_${TS}_${SHA}.stdout; t0=$(date +%s)
(cd "$W" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./train_shd_qa30.py \
  --data SHD --seed $S --log_dir "$LOG/SHD" --gating attn -s -nd 0 --warm_up_epoch 0 \
  -emb 128 -nh 8 --mlp_ratios 1 --layers 1 --time_layers 2 --keep_ratio 0 --alpha 0 --tau 2.0 --no-bias \
  --patch_size 1 --token_step 1 --scheduler cosine -bs 32 --eval_bs 32 -lr 0.001 --weight_decay 1e-4 --max_lr 0.005 --wd_exclude_1d 1 \
  -e $EPOCHS $CF $PEF --tag $TG seed$S > "$OUT" 2>&1)
RC=$?
D=$(ls -td "$LOG/SHD"/*/*"+${TG}+seed${S}+model+"*/seed${S}_* 2>/dev/null | head -1)
CSV="$D/log/final+result.csv"; SCSV="$D/log/speaker_result.csv"
if [ $RC -ne 0 ] || [ ! -s "$CSV" ] || [ ! -s "$SCSV" ]; then echo "SKIP(rc=$RC, no result) cond=$COND pe=$PE${HT:+ hippo_T=$HT}${CAUSAL:+ causal=1} seed=$S epochs=$EPOCHS out=$OUT" | tee -a "$RES/raw.txt"; exit 1; fi
VALS=$($PY -I - "$CSV" "$SCSV" "$D/log/best_epoch.txt" <<'EOF'
import csv, sys
b = next(csv.DictReader(open(sys.argv[1]))); s = next(csv.DictReader(open(sys.argv[2])))
be, bv = open(sys.argv[3]).read().split()
keys = ['acc', 'macro_f1', 'n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ', 'neuron_lif_uJ',
        'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers']
skeys = ['acc_unseen45', 'macro_f1_unseen45', 'n_unseen45', 'acc_seen_train', 'n_seen_train', 'acc_val_spk', 'n_val_spk']
assert b['weights'] == 'best'
print(' '.join(f'{k}={b[k]}' for k in keys) + ' ' + ' '.join(f'{k}={s[k]}' for k in skeys) + f' best_epoch={be} val_acc_best={bv}')
EOF
)
[ -z "$VALS" ] && { echo "SKIP(result parse failed) cond=$COND pe=$PE${HT:+ hippo_T=$HT}${CAUSAL:+ causal=1} seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
PAR=$(grep -a 'number of parameters' "$OUT" | grep -oE 'parameters : [0-9]+' | grep -oE '[0-9]+'); PU=$(grep -a 'number of parameters' "$OUT" | grep -oE 'used \(no weak_decoder\) [0-9]+' | grep -oE '[0-9]+$')
EP=$(grep -ac '^epoch [0-9]* val acc' "$OUT"); t1=$(date +%s)
echo "RESULT exp=nsmt_flif_v1_shd_qa30 dataset=SHD cond=$COND pe=$PE${HT:+ hippo_T=$HT}${CAUSAL:+ causal=1} seed=$S epochs=$EPOCHS epochs_run=$EP $VALS params=$PAR params_used=$PU time_s=$((t1-t0)) sha=$SHA dir=$D" | tee -a "$RES/raw.txt"
