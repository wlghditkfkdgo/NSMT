#!/usr/bin/env bash
# MODI 2026-12-17 (qa20 / E22; user decision 12-17: the original NSMT checkpoint protocol, option (b)): env PATIENCE given (a
#   positive integer) is checked before python; the stdout name, --tag and the run folder lookup gain _pat<P> (after every other
#   component); RESULT gains patience=<P> and the last-epoch weights' last_syn_energy_uJ= last_total_fft_uJ= last_total_direct_uJ=
#   last_syops_firing_rate= (from log/last/final+result.csv). Unset: unchanged (patience 10, no suffix, no new fields).
# MODI 2026-12-16 (qa18; user request 12-16 items 1 / 1': SpikF's temporal synchronization alone, for forecasting performance): env
#   SYNC=1 = --step_loss 1 (training loss = the mean of the T_h per-step L1 losses; evaluation unchanged). Checked before python:
#   SYNC is 1, flat head (HEAD unset), no PREFIX, Spikformer-style conditions only. Set: stdout name, --tag and the run folder lookup
#   gain _sync (after every other component), RESULT gains sync=1. Unset: unchanged.
# MODI 2026-12-15 (qa17 / E18, bounded attention + prefix; user request 12-15 item 3; pre-registered in docs/MODI_PROJECT_LOG.md):
#   env PREFIX = --prefix_len (a whole number, needs SEQ set and > PREFIX) with PUSE = --prefix_use (all: the attention reads the prefix
#   tokens and the recent tokens, the head the recent ones; none: the prefix is not read), Spikformer-style (spk_ssa*, spkall_*) only.
#   Set: stdout name, --tag and the run folder lookup gain _pf<PREFIX><PUSE> (after every other component), RESULT gains prefix= puse=
#   pmode=real. Unset: unchanged.
# MODI 2026-12-05 (head weight decay, user decision 12-05 "body와 head의 weight decay를 따로 설정하고 전체 end-to-end 학습", head wd
#   candidates 0.3 / 1 / 3): env HWD = --head_wd <v> (weight decay of the flat head's weights only; body keeps WD). Checked before
#   python: a plain decimal >= 0 (no exponent, so always finite; 12-06), WDX=1, flat head (HEAD unset). Set: stdout name, --tag and the run folder lookup gain _hwd<HWD> (after every
#   other env component), RESULT gains hwd=. Unset: unchanged.
# MODI 2026-12-02 (S3 low-rank head, user request 12-02 "S3 low-rank head로 patch 8 실험해줘"): HEAD=lowrank with HRANK=<r> = --fc_head
#   lowrank --fc_head_dim r (forecast_wrap: Linear(N*D -> r) then Linear(r -> H), no nonlinearity, no bias). Checked before python:
#   HEAD mean | lowrank, HEAD=lowrank needs HRANK (a positive integer), HRANK only with HEAD=lowrank, no DROP. Set: stdout name, --tag
#   and the run folder lookup gain _hlowrank<r>, RESULT gains head=lowrank hrank=<r>. HEAD unset / HEAD=mean: unchanged.
# MODI 2026-12-01 (order-blind head, user request 12-01 "head가 순서를 못 보게 하는 시험도 진행(m1 vs. m2)"): env HEAD=mean = --fc_head
#   mean (Linear(D -> H) on the token mean; the head cannot see the token order), as run_ett_dual.sh. Checked before python: HEAD unset or
#   mean, not with DROP. The stdout name, --tag and the run folder lookup gain _hmean (after _p / _s), RESULT gains head=mean. Unset: unchanged.
# MODI 2026-11-29 (patch x stride grid, user request 11-29 "입력 96에서 적절한 patch 길이와 slide를 탐색해보자"): env STRIDE = the token
#   step S (appends '--token_step S --token_pad 1': step S with the end padding of one step, as the default patch // 2 path). Checked
#   before python: a positive integer <= the patch (PATCH, else the dataset value) and not patch / 2 (that is the default: leave STRIDE
#   unset). Set: stdout name, --tag and the run folder lookup gain _s<S> (after _p<P>), RESULT gains stride=. Unset: unchanged.
# MODI 2026-11-29 (same-patch fairness check, user request 11-29 "1번을 진행"): env PATCH (--patch_size, token step = patch / 2)
#   overrides the dataset value above (appended after the dataset / lr flags; argparse keeps the last), as run_ett_dual.sh.
#   Checked before python: PATCH even 2-48. When set it goes into the stdout name, --tag and the run folder lookup (_p<PATCH> after
#   _b / _w) and RESULT gains patch=. Unset: command line, folder lookup and RESULT unchanged.
# MODI 2026-11-24 (fix): the run folder lookup after training always carries the lr: +lr+<LR>+, or +lr+<the dataset's -lr
#   above>+ when LR is unset. Before, with LR unset the pattern had no lr, matched the folders of every lr with the same tag
#   (range-2 search: LR=0.00025 / 0.001 runs next to the default-lr run) and took the newest; 5 finished default-lr runs got a
#   SKIP line (docs/MODI_PROJECT_LOG.md 2026-11-24). Command line, folders and RESULT line unchanged.
# MODI 2026-11-23 (hyperparameter range 2, user decision 11-23): env BS = batch size (appends '-bs $BS' after the dataset flags,
#   argparse keeps the last; unset = 64) and WU = lr warmup in epochs, 0 < WU <= 1 (appends '--lr_warmup $WU': linear from lr / W to
#   lr over the first W = round(WU x steps per epoch) optimizer steps; unset = none). When set, the folder tag becomes
#   <COND>_b<BS>_w<WU> (so runs that differ only in BS / WU never share a folder), the run folder gains _wu<WU> and RESULT gains
#   bs= / wu=. Unset: command line, folder and RESULT unchanged.
# MODI 2026-11-23 (fix, same day): the stdout file name now carries BS / WU / LR (ett_..._<COND>_b<BS>_w<WU>_lr<LR>_seed...). Before,
#   two concurrent runs of one model / cell / seed that differed only in these wrote the same stdout file (the first range-2 launch,
#   stopped after 3 minutes). Unset: the name is unchanged.
# MODI 2026-11-21 (hyperparameter range 1 adopted by its pre-registered rule; docs/MODI_PROJECT_LOG.md 2026-11-21 01:21 KST): the
#   defaults are now WDX=1 (--wd_exclude_1d 1) and VPE=4 (--val_per_epoch 4). WDX=0 VPE=1 restores the command line of the runs
#   before 11-21 exactly (add PE=1 for the one before 11-20). RESULT always carries wdx= / vpe=. Any other value stops before python.
# MODI 2026-11-20 (hyperparameter range 1): env WDX=1 appends --wd_exclude_1d 1 (no weight decay on the BatchNorm
#   weights / biases), VPE=K (2-9) appends --val_per_epoch K (K validations per epoch for the best checkpoint / early stopping);
#   the run folder gains _wdx / _vpe<K>, RESULT gains wdx= / vpe=. Unset: unchanged.
# MODI 2026-11-20 (user decision 11-20 "Positional encoding을 OFF하는 것을 default로 하자"): the default is now PE=0 -- no
#   relative position bias ('--ssa_pe 0', run folder suffix _nope). PE=1 restores the bias: the command line of the runs before
#   11-20 exactly. RESULT always carries pe=0 / pe=1. Any other value stops before python.
# MODI 2026-11-19 (positional encoding off, user request 11-19): env PE=0 appends '--ssa_pe 0' (no relative position bias in the
#   attention; the run folder gets the suffix _nope) and RESULT gains pe=0. Unset: command line and RESULT unchanged. Only 0 is accepted.
# MODI 2026-11-19 (overfitting test): env WD = weight decay (--weight_decay, unset = 0.06 as before) and DROP = head dropout
#   (--head_dropout, appended only when set); RESULT gains wd= / drop= only when set. Unset: command line and RESULT unchanged.
# MODI 2026-11-18 (long-input lr test): env LR = learning rate (unset = the dataset default above, every earlier run; the command
#   line, folder glob and RESULT line are then unchanged). Set: '-lr $LR' is appended after the dataset flags (argparse keeps the
#   last), the run folder is found with '+epoch+E+lr+$LR+' (LR must be written as Python prints the float, e.g. 0.0001, 0.00025,
#   5e-05; otherwise no folder matches and the run is a SKIP), and RESULT gains lr=.
# MODI 2026-11-18 (coupling attention test): + spk_ssa_xl = spk_ssa with --attn_score xnor_log (XNOR + Log-PE, Lv et al. NeurIPS 2025).
# MODI 2026-11-16 (input-length test): env SEQ = input length (--seq_len, default 96 = every earlier run; RESULT gains seq_len=).
# MODI 2026-10-27 (generalization batch): one ETT forecasting run of a CinC model of nsmt_flif_v1/classification
# (Spikformer-style SSA or the Neo-mixer), trained by classification/train_forecast.py (classification/forecast_wrap.py:
# window normalisation, channel-independent rows, the model body, flat Linear(N*D -> H) head). Outputs go to this task folder.
# Hyperparameters per dataset = the paper's Table 13 values used by run_ett.sh (patch, emb, heads, mlp, M = mixer layers, lr,
# batch, epochs); the early-stopping patience is 10 and the best-validation weights are tested (stage-2 protocol); both are
# the same for every condition. Plain L1 loss (no model here has the auxiliary decoder).
# usage: COND=<cond> run_ett_mixer.sh <DS: ETTh1|ETTh2|ETTm1|ETTm2> <PL> <seed> <gpu>
#   COND: spk_ssa | mix_<lif|flif|pop_lif|pop_flif>_bidir (OR fusion) | mixlinmx_<lif|flif|pop_lif|pop_flif> (charge-difference fusion)
#         | mixall_<lif|flif|pop_lif|pop_flif>_bidir (OR fusion, the same neuron in every layer; MODI 2026-10-29)
#         | mixlb_<flif|pop_lif|pop_flif>_bidir (spikeDE LIF outside the mixer) | spkall_<n> (Spikformer-style, n everywhere)
#   env:  SUITE EPOCHS PATIENCE (10) RES LOG PY THREADS
set -u
DS=${1:?}; PL=${2:?}; S=${3:?}; GPU=${4:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # task root (nsmt_flif_v1/forecasting)
C="$(cd "$W/../classification" && pwd)"               # model code + train_forecast.py
R="$(cd "$W/../.." && pwd)"                            # NSMT root
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
COND=${COND:?}
case $COND in
  spk_ssa)           CF="--model myModel --hippo_ssa --hippo_T 4" ;;
  spk_ssa_xl)        CF="--model myModel --hippo_ssa --hippo_T 4 --attn_score xnor_log" ;;   # MODI 2026-11-18 (coupling attention test): XNOR + Log-PE score
  mix_lif_bidir)     CF="--model neoMixer --mixer lif --mixer_bidir" ;;
  mix_flif_bidir)    CF="--model neoMixer --mixer flif --mixer_bidir --neo_alpha 0.5" ;;
  mix_pop_lif_bidir) CF="--model neoMixer --mixer pop_lif --mixer_bidir --pop_soma_init 0.5" ;;
  mix_pop_flif_bidir) CF="--model neoMixer --mixer pop_flif --mixer_bidir --neo_alpha 0.5 --pop_soma_init 1.0" ;;
  mixlinmx_lif)      CF="--model neoMixer --mixer lif --mixer_bidir --mixer_comb linmx" ;;
  mixlinmx_flif)     CF="--model neoMixer --mixer flif --mixer_bidir --neo_alpha 0.5 --mixer_comb linmx" ;;
  mixlinmx_pop_lif)  CF="--model neoMixer --mixer pop_lif --mixer_bidir --pop_soma_init 0.5 --mixer_comb linmx" ;;
  mixlinmx_pop_flif) CF="--model neoMixer --mixer pop_flif --mixer_bidir --neo_alpha 0.5 --pop_soma_init 1.0 --mixer_comb linmx" ;;
  mixall_lif_bidir)  CF="--model neoMixer --mixer lif --mixer_bidir --neuron_scope all" ;;          # MODI 2026-10-29: the mixer's neuron
  mixall_flif_bidir) CF="--model neoMixer --mixer flif --mixer_bidir --neo_alpha 0.5 --neuron_scope all" ;;   # in every layer
  mixall_pop_lif_bidir)  CF="--model neoMixer --mixer pop_lif --mixer_bidir --pop_soma_init 0.5 --neuron_scope all" ;;
  mixall_pop_flif_bidir) CF="--model neoMixer --mixer pop_flif --mixer_bidir --neo_alpha 0.5 --pop_soma_init 1.0 --neuron_scope all" ;;
  mixlb_flif_bidir)  CF="--model neoMixer --mixer flif --mixer_bidir --neo_alpha 0.5 --neuron_scope lifbase" ;;   # control: spikeDE LIF
  mixlb_pop_lif_bidir)  CF="--model neoMixer --mixer pop_lif --mixer_bidir --pop_soma_init 0.5 --neuron_scope lifbase" ;;   # in the other layers
  mixlb_pop_flif_bidir) CF="--model neoMixer --mixer pop_flif --mixer_bidir --neo_alpha 0.5 --pop_soma_init 1.0 --neuron_scope lifbase" ;;
  spkall_lif)        CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif" ;;                       # Spikformer-style, every
  spkall_flif)       CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all flif --neo_alpha 0.5" ;;      # layer the spikeDE neuron
  spkall_pop_lif)    CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all pop_lif --pop_soma_init 0.5" ;;
  spkall_pop_flif)   CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all pop_flif --neo_alpha 0.5 --pop_soma_init 1.0" ;;
  *) echo "bad cond $COND"; exit 1 ;;
esac
case $DS in                       # patch emb heads mlp M lr bs epochs   (run_ett.sh; keep_ratio / alpha unused: no aux decoder)
  ETTh1) HP="--patch_size 8 -emb 32 -nh 2  --mlp_ratios 1   --time_layers 2 -lr 0.0005 -bs 64"; E=50 ;;
  ETTh2) HP="--patch_size 8 -emb 64 -nh 8  --mlp_ratios 0.5 --time_layers 1 -lr 0.0005 -bs 64"; E=100 ;;
  ETTm1) HP="--patch_size 8 -emb 64 -nh 8  --mlp_ratios 1   --time_layers 2 -lr 0.001  -bs 64"; E=50 ;;
  ETTm2) HP="--patch_size 8 -emb 64 -nh 16 --mlp_ratios 1   --time_layers 2 -lr 0.0005 -bs 64"; E=50 ;;
  *) echo "bad dataset $DS"; exit 1 ;;
esac
SEQ_SET=${SEQ:+1}   # MODI 2026-12-15 (qa17): PREFIX needs SEQ given explicitly
E=${EPOCHS:-$E}; P=${PATIENCE:-10}; SEQ=${SEQ:-96}
if [ -n "${PATIENCE:-}" ]; then [[ $PATIENCE =~ ^[1-9][0-9]*$ ]] || { echo "PATIENCE: a positive integer (unset = 10)"; exit 1; }; fi   # MODI 2026-12-17 (qa20)
PE=${PE:-0}                             # MODI 2026-11-20: default = no relative position bias (user decision 11-20)
if [ "$PE" != 0 ] && [ "$PE" != 1 ]; then echo "PE: 0 (default, no relative position bias) or 1 (bias on, as before 11-20)"; exit 1; fi
PEF=""; [ "$PE" = 0 ] && PEF="--ssa_pe 0"
WDX=${WDX:-1}; VPE=${VPE:-4}            # MODI 2026-11-21: default = hyperparameter range 1 (adopted); WDX=0 VPE=1 = before 11-21
if [ "$WDX" != 0 ] && [ "$WDX" != 1 ]; then echo "WDX: 1 (default, BN / bias without weight decay) or 0 (as before 11-21)"; exit 1; fi
[[ $VPE =~ ^[1-9]$ ]] || { echo "VPE: validations per epoch, 4 (default), 1 (as before 11-21) or 2-9"; exit 1; }
R1F=""; [ "$WDX" = 1 ] && R1F="--wd_exclude_1d 1"; [ "$VPE" != 1 ] && R1F="$R1F --val_per_epoch $VPE"
BS=${BS:-}; WU=${WU:-}                  # MODI 2026-11-23 (hyperparameter range 2): unset = unchanged
if [ -n "$BS" ]; then [[ $BS =~ ^[1-9][0-9]*$ ]] || { echo "BS: batch size, a positive integer (unset = 64)"; exit 1; }; fi
if [ -n "$WU" ]; then [[ $WU =~ ^(1|0\.[0-9]*[1-9][0-9]*)$ ]] || { echo "WU: lr warmup in epochs, 0 < WU <= 1 (unset = none)"; exit 1; }; fi
TX="${BS:+_b$BS}${WU:+_w$WU}"; R2F="${BS:+-bs $BS}${WU:+ --lr_warmup $WU}"
PATCH=${PATCH:-}                        # MODI 2026-11-29 (same-patch fairness check): unset = unchanged
if [ -n "$PATCH" ]; then [[ $PATCH =~ ^[1-9][0-9]*$ ]] && [ $((PATCH % 2)) -eq 0 ] && [ "$PATCH" -le 48 ] || { echo "PATCH: an even number 2-48"; exit 1; }; fi
STRIDE=${STRIDE:-}                      # MODI 2026-11-29 (patch x stride grid): unset = unchanged
if [ -n "$STRIDE" ]; then PEFF=${PATCH:-$(sed -nE 's/.*--patch_size ([0-9]+) .*/\1/p' <<<"$HP")}
  [[ $STRIDE =~ ^[1-9][0-9]*$ ]] && [ -n "$PEFF" ] && [ "$STRIDE" -le "$PEFF" ] && [ $((STRIDE * 2)) -ne "$PEFF" ] || { echo "STRIDE: a positive integer <= the patch ${PEFF:-?}, not patch / 2 (the default: leave STRIDE unset)"; exit 1; }; fi
HEAD=${HEAD:-}                          # MODI 2026-12-01 (order-blind head): unset = the flat head, unchanged
HRANK=${HRANK:-}                        # MODI 2026-12-02 (S3 low-rank head): unset = unchanged
if [ -n "$HEAD" ]; then case $HEAD in mean) ;; lowrank) [[ $HRANK =~ ^[1-9][0-9]*$ ]] || { echo "HEAD=lowrank needs HRANK, a positive integer"; exit 1; } ;;
    *) echo "HEAD: mean (token-mean head) or lowrank (low-rank flat head, with HRANK); leave HEAD unset for the flat head"; exit 1 ;; esac
  [ -z "${DROP:-}" ] || { echo "HEAD=$HEAD: no DROP (head dropout is a flat-head option)"; exit 1; }; fi
if [ -n "$HRANK" ] && [ "$HEAD" != lowrank ]; then echo "HRANK: with HEAD=lowrank only"; exit 1; fi
TX="$TX${PATCH:+_p$PATCH}${STRIDE:+_s$STRIDE}${HEAD:+_h$HEAD}${HRANK}"; AF="${PATCH:+--patch_size $PATCH}${STRIDE:+ --token_step $STRIDE --token_pad 1}${HEAD:+ --fc_head $HEAD}${HRANK:+ --fc_head_dim $HRANK}"
HWD=${HWD:-}                            # MODI 2026-12-05 (head weight decay): unset = unchanged
if [ -n "$HWD" ]; then [[ $HWD =~ ^([0-9]+(\.[0-9]+)?|\.[0-9]+)$ ]] || { echo "HWD: a plain decimal number >= 0 (no exponent)"; exit 1; }   # MODI 2026-12-06: no exponent (audit NF-006-HWD-FINITE: 1e999 passed)
  [ "$WDX" = 1 ] || { echo "HWD needs WDX=1"; exit 1; }
  [ -z "$HEAD" ] || { echo "HWD: flat head only (leave HEAD unset)"; exit 1; }; fi
TX="$TX${HWD:+_hwd$HWD}"; AF="$AF${HWD:+ --head_wd $HWD}"
PREFIX=${PREFIX:-}; PUSE=${PUSE:-}   # MODI 2026-12-15 (qa17 / E18): unset = unchanged
if [ -n "$PREFIX" ]; then [[ $PREFIX =~ ^[1-9][0-9]*$ ]] && [[ ${SEQ_SET:-} = 1 ]] && [ "$SEQ" -gt "$PREFIX" ] || { echo "PREFIX: a whole number > 0, with SEQ set and > PREFIX"; exit 1; }
  case $PUSE in all|none) ;; *) echo "PUSE: all or none (with PREFIX)"; exit 1 ;; esac
  [[ $CF == *"--hippo_ssa"* ]] || { echo "PREFIX: Spikformer-style conditions (spk_ssa*, spkall_*) only"; exit 1; }
elif [ -n "$PUSE" ]; then echo "PUSE needs PREFIX"; exit 1; fi
[ -z "${PMODE:-}" ] || { echo "PMODE: not in this runner (run_ett_dual.sh, PUSE=neo)"; exit 1; }
TX="$TX${PREFIX:+_pf$PREFIX$PUSE}"; AF="$AF${PREFIX:+ --prefix_len $PREFIX --prefix_use $PUSE}"
SYNC=${SYNC:-}                          # MODI 2026-12-16 (qa18): unset = unchanged
if [ -n "$SYNC" ]; then [ "$SYNC" = 1 ] || { echo "SYNC: 1 (unset = unchanged)"; exit 1; }
  [ -z "$HEAD" ] && [ -z "$PREFIX" ] || { echo "SYNC: flat head, no PREFIX"; exit 1; }
  [[ $CF == *"--hippo_ssa"* && $CF != *"--aux_alpha"* ]] || { echo "SYNC: Spikformer-style conditions (spk_ssa*, spkall_*) only"; exit 1; }; fi
TX="$TX${SYNC:+_sync}"; AF="$AF${SYNC:+ --step_loss 1}"
TX="$TX${PATIENCE:+_pat$PATIENCE}"     # MODI 2026-12-17 (qa20): after every other component
LRF=${LR:-$(sed -nE 's/.* -lr ([^ ]+) .*/\1/p' <<<"$HP")}   # MODI 2026-11-24: the lr of the folder lookup (LR, else the dataset's -lr in HP)
[ -n "$LRF" ] || { echo "no lr for the run folder lookup"; exit 1; }
SUITE=${SUITE:-flif-v1-gen-ett-$(date +%Y%m%d)}
RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}
mkdir -p "$RES" "$LOG"; RES="$(cd "$RES" && pwd)"; LOG="$(cd "$LOG" && pwd)"
SHA=$(cd "$R" && git rev-parse --short HEAD); TS=$(date +%Y%m%d)
OUT=$LOG/ett_${DS}_p${PL}_${COND}${TX}${LR:+_lr$LR}_seed${S}_${TS}_${SHA}.stdout; t0=$(date +%s)   # MODI 2026-11-23: + BS / WU / LR (runs that differ only in them wrote the same stdout file)
(cd "$C" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./train_forecast.py \
  --log_dir "$LOG/$DS/p$PL" --seed $S -s -nd 0 --gating attn --no-bias --scheduler reduce -e $E --warm_up_epoch 0 \
  --layers 1 --tau 2.0 --weight_decay ${WD:-0.06} --patience $P \
  --data $DS --data_path $DS.csv --root_path "$W/dataset/ETT-small" --seq_len $SEQ --pred_len $PL --features M --target OT \
  $HP $CF ${LR:+-lr $LR} $AF ${DROP:+--head_dropout $DROP} $PEF $R1F $R2F --tag $COND$TX seed$S > "$OUT" 2>&1)
RC=$?
D=$(ls -td "$LOG/$DS/p$PL"/*/*"+${COND}${TX}+seed${S}+"*"+epoch+${E}+lr+${LRF}+"*/seed${S}_* 2>/dev/null | head -1)
CSV="$D/log/final+result.csv"; LCSV="$D/log/last/final+result.csv"
if [ $RC -ne 0 ] || [ ! -s "$CSV" ]; then echo "SKIP(rc=$RC, no result) ds=$DS pl=$PL cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; fi
VALS=$($PY - "$CSV" "$LCSV" ${PATIENCE:+energy} <<'EOF'
import csv, sys
b = next(csv.DictReader(open(sys.argv[1]))); l = next(csv.DictReader(open(sys.argv[2])))
keys = [k for k in b if k not in ('weights',)]
print(' '.join(f'{k}={b[k]}' for k in keys) + ' ' + ' '.join(f'last_{k}={l[k]}' for k in ('mse', 'mae'))
      + (''.join(f' last_{k}={l[k]}' for k in ('syn_energy_uJ', 'total_fft_uJ', 'total_direct_uJ', 'syops_firing_rate'))
         if sys.argv[3:] == ['energy'] else ''))   # MODI 2026-12-17 (qa20): PATIENCE given
EOF
)
[ -z "$VALS" ] && { echo "SKIP(result parse failed) ds=$DS pl=$PL cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
BE=$(cat "$D/log/best_epoch.txt" 2>/dev/null | tr ' ' ':')
PAR=$(grep -a 'number of parameters' "$OUT" | grep -oE 'parameters : [0-9]+' | grep -oE '[0-9]+'); t1=$(date +%s)
echo "RESULT exp=nsmt_flif_v1_gen_ett ds=$DS pl=$PL cond=$COND seed=$S $VALS best_epoch_val_epochs=$BE params=$PAR time_s=$((t1-t0)) seq_len=$SEQ${LR:+ lr=$LR}${WD:+ wd=$WD}${DROP:+ drop=$DROP} wdx=$WDX vpe=$VPE${BS:+ bs=$BS}${WU:+ wu=$WU}${PATCH:+ patch=$PATCH}${STRIDE:+ stride=$STRIDE}${HEAD:+ head=$HEAD}${HRANK:+ hrank=$HRANK}${HWD:+ hwd=$HWD}${PREFIX:+ prefix=$PREFIX puse=$PUSE pmode=real}${SYNC:+ sync=$SYNC}${PATIENCE:+ patience=$PATIENCE} pe=$PE sha=$SHA dir=$D" | tee -a "$RES/raw.txt"
