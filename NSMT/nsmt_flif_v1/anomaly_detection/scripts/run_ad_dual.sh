#!/usr/bin/env bash
# MODI 2026-12-02 (AD batch; user request 12-02 "AD 데이터셋(SwaT 제외)에 대해서 Pop LIF (나)와 pop LIF (나) + aux 모델을 실험해줘"; pre-registered
# in docs/MODI_PROJECT_LOG.md): one reconstruction anomaly-detection run of the dual-path model (classification/train_ad.py).
# usage: COND=<cond> run_ad_dual.sh <DS: SMD|MSL|SMAP|PSM> <seed> <gpu>
#   COND: rd_pop_lif_memd      pop LIF (나): the forecasting runner's rd_pop_lif_memd model (run_ett_dual.sh), unchanged
#         rd_pop_lif_memd_acc  pop LIF (나) + aux: + the accumulation aux (--aux_past rand --past_aux_w 0.1, as run_ett_dual.sh _acc)
#         spkall_lif           Spikformer(DE) without relative position bias (MODI 2026-12-03, user request 12-03 "SF-DE 모델(PE없음)과
#                              비교하면 ..."): the forecasting runner's spkall_lif model (run_ett_mixer.sh: myModel --hippo_ssa --hippo_T 4
#                              --neuron_all lif), the same base / dataset flags and --ssa_pe 0; no Neocortex, so RELIANCE defaults to 0
#                              and RELIANCE=1 is refused. The two dual-path conditions: command line, folders and RESULT unchanged.
#   Base training flags as run_ett_dual.sh: -nd 0 --gating attn --no-bias --scheduler reduce --warm_up_epoch 0 --layers 1 --tau 2.0
#   --weight_decay 0.06, no relative position bias (--ssa_pe 0, default since 11-20), --wd_exclude_1d 1 (range 1); one validation per
#   epoch (as NSMT / TSLib AD; MIT-BIH also runs without VPE).
#   Per dataset (NSMT's own AD scripts, nsmt_base/anomaly_detection/scripts/<DS>.sh): patch, emb, heads 8, mlp, Neocortex layers, lr,
#   batch, anomaly ratio; window 100. Epochs: at most EPOCHS (10, the TSLib AD default) with early stopping (PATIENCE 3, NSMT's
#   EarlyStopping default) -- NSMT's scripts set 100 / 50 epochs; see the pre-registration for why 10.
#   env: SUITE RES LOG PY THREADS DATA_ROOT EPOCHS (10) PATIENCE (3) RELIANCE (1: test-time memoff / neoshuf, report only; 0 = off)
#   MODI 2026-12-08 (AD recipe test, user 12-08 "2. ETT에서 정한 recipe을 적용하고 성능 변화를 지켜보자"; ETT main recipe = head wd 10 +
#   head dropout 0.1): HWD (head weight decay v >= 0, plain decimal: --head_wd v) and DROP (head dropout 0 < p < 1: --head_dropout p),
#   each optional and independent. Given: the option is added, the tag / stdout name / run folder get _hwd<v> / _hdrop<p>, the RESULT
#   line gets hwd=<v> / hdrop=<p>. Unset: command line, stdout name, folders and RESULT line unchanged.
# MODI 2026-12-09 (user request 12-09 "AD aux를 기존 NSMT 것으로 하는 것에 대해서 ... 발화가 어떻게 달라지는 지 실험을 통해 분석해줘"):
#   COND rd_pop_lif_memd_nsaux = pop LIF (나) + NSMT's own AD aux loss (train_ad.py --nsmt_aux_w a --keep_ratio k) with NSMT's own
#   per-dataset values (nsmt_base/anomaly_detection/scripts/<DS>.sh: --alpha a, --keep_ratio k; MSL sets no keep_ratio = NSMT config
#   default 0.25): SMD 0.2 / 0, MSL 0.5 / 0.25, SMAP 0.1 / 0.1, PSM 0.9 / 0.25. Its RESULT line gains nsa=<a> kr=<k>. Every other
#   condition: command line, folders and RESULT unchanged.
# MODI 2026-12-21 (qa21 / E23; user request 12-21 "ETT 남은 12칸과 AD를 (b)로 재학습해줘"): env LASTW=1 adds '--test_last 1' (train_ad.py
#   also tests the weights where training stopped = rule (b), into log/last/final+result.csv). Given: the tag / stdout name / run folder
#   get _lw, the RESULT line gets lastw=1 after the best-weight fields and, at its end before sha, every column of the last csv but
#   'weights' as last_<column>=<value>; a missing last csv is a SKIP. Any other value stops before python. Unset: unchanged.
# MODI 2026-12-21 (qa22 / E24, multi-timescale query; user request 12-21 "multi-timescale query를 시도해보자"; pre-registered in
#   docs/MODI_PROJECT_LOG.md): COND rd_pop_lif_memd_mtqm (--neo_mtq member, MQ-m) and rd_pop_lif_memd_mtqs (--neo_mtq soma, MQ-s) =
#   pop LIF (나) with the multi-timescale query (see classification/model.py neo_mtq); tag / stdout / folders carry COND. Every other
#   condition: command line, folders and RESULT unchanged.
set -u
DS=${1:?}; S=${2:?}; GPU=${3:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # task root (nsmt_flif_v1/anomaly_detection)
C="$(cd "$W/../classification" && pwd)"               # model code + train_ad.py
R="$(cd "$W/../.." && pwd)"                            # NSMT root
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
DATA_ROOT=${DATA_ROOT:-$R/anomaly_detection/dataset}
COND=${COND:?}
BASE="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd"
case $COND in
  rd_pop_lif_memd)     CF="$BASE" ;;
  rd_pop_lif_memd_acc) CF="$BASE --aux_past rand --past_aux_w 0.1" ;;
  spkall_lif)          CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif" ;;   # MODI 2026-12-03: Spikformer(DE), as run_ett_mixer.sh
  rd_pop_lif_memd_nsaux) CF="$BASE" ;;                                                 # MODI 2026-12-09: + NSMT aux (per dataset, below)
  rd_pop_lif_memd_mtqm) CF="$BASE --neo_mtq member" ;;                                 # MODI 2026-12-21 (qa22): MQ-m
  rd_pop_lif_memd_mtqs) CF="$BASE --neo_mtq soma" ;;                                   # MODI 2026-12-21 (qa22): MQ-s
  *) echo "bad cond $COND (rd_pop_lif_memd | rd_pop_lif_memd_acc | spkall_lif | rd_pop_lif_memd_nsaux | rd_pop_lif_memd_mtqm | rd_pop_lif_memd_mtqs)"; exit 1 ;;
esac
case $DS in                       # patch emb heads mlp neocortex-layers lr batch | anomaly ratio   (NSMT AD scripts)
  SMD)  HP="--patch_size 8  -emb 32  -nh 8 --mlp_ratios 4 --time_layers 2 -lr 0.0005 -bs 128"; AR=0.5 ;;
  MSL)  HP="--patch_size 12 -emb 64  -nh 8 --mlp_ratios 4 --time_layers 4 -lr 0.0005 -bs 128"; AR=1 ;;
  SMAP) HP="--patch_size 8  -emb 128 -nh 8 --mlp_ratios 2 --time_layers 2 -lr 0.0005 -bs 64";  AR=1 ;;
  PSM)  HP="--patch_size 16 -emb 64  -nh 8 --mlp_ratios 4 --time_layers 4 -lr 0.0001 -bs 256"; AR=1 ;;
  *) echo "bad dataset $DS (SMD | MSL | SMAP | PSM)"; exit 1 ;;
esac
NSF=""
if [ "$COND" = rd_pop_lif_memd_nsaux ]; then                    # MODI 2026-12-09: NSMT's AD script values (--alpha / --keep_ratio)
  case $DS in SMD) NA=0.2; KR=0 ;; MSL) NA=0.5; KR=0.25 ;; SMAP) NA=0.1; KR=0.1 ;; PSM) NA=0.9; KR=0.25 ;; esac
  CF="$CF --nsmt_aux_w $NA --keep_ratio $KR"; NSF=" nsa=$NA kr=$KR"
fi
[[ $S =~ ^[0-9]+$ ]] || { echo "bad seed $S"; exit 1; }
RLD=1; [ "$COND" = spkall_lif ] && RLD=0   # MODI 2026-12-03: no Neocortex in Spikformer(DE), so no test-time Neocortex variants
E=${EPOCHS:-10}; P=${PATIENCE:-3}; RL=${RELIANCE:-$RLD}
HWD=${HWD:-}; DROP=${DROP:-}; RX=""; HX=""; RF=""                 # MODI 2026-12-08 head recipe options (unset = unchanged)
if [ -n "$HWD" ]; then
  [[ $HWD =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "HWD: a plain decimal >= 0"; exit 1; }
  RX="${RX}_hwd${HWD}"; HX="$HX --head_wd $HWD"; RF="$RF hwd=$HWD"
fi
if [ -n "$DROP" ]; then
  [[ $DROP =~ ^0\.[0-9]*[1-9][0-9]*$ ]] || { echo "DROP: a plain decimal with 0 < p < 1"; exit 1; }
  RX="${RX}_hdrop${DROP}"; HX="$HX --head_dropout $DROP"; RF="$RF hdrop=$DROP"
fi
LASTW=${LASTW:-}; LX=""; LF=""                                   # MODI 2026-12-21 (qa21): rule (b) last-weight test (unset = unchanged)
if [ -n "$LASTW" ]; then
  [ "$LASTW" = 1 ] || { echo "LASTW: 1 or unset"; exit 1; }
  RX="${RX}_lw"; LX=" --test_last 1"; LF=" lastw=1"
fi
TAG=${COND}_ep${E}_pt${P}${RX}
[[ $E =~ ^[1-9][0-9]*$ ]] || { echo "EPOCHS: a positive integer"; exit 1; }
[[ $P =~ ^[1-9][0-9]*$ ]] || { echo "PATIENCE: a positive integer"; exit 1; }
[ "$RL" = 0 ] || [ "$RL" = 1 ] || { echo "RELIANCE: 0 or 1"; exit 1; }
if [ "$COND" = spkall_lif ] && [ "$RL" = 1 ]; then echo "RELIANCE=1 needs the Neocortex (dual-path conditions only)"; exit 1; fi
[ -d "$DATA_ROOT/$DS" ] || { echo "no data folder $DATA_ROOT/$DS"; exit 1; }
LRF=$(sed -nE 's/.* -lr ([^ ]+) .*/\1/p' <<<"$HP")
SUITE=${SUITE:-flif-v1-ad-$(date +%Y%m%d)}
RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}
mkdir -p "$RES" "$LOG"; RES="$(cd "$RES" && pwd)"; LOG="$(cd "$LOG" && pwd)"
SHA=$(cd "$R" && git rev-parse --short HEAD); TS=$(date +%Y%m%d)
OUT=$LOG/ad_${DS}_${TAG}_seed${S}_${TS}_${SHA}.stdout; t0=$(date +%s)
(cd "$C" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./train_ad.py \
  --log_dir "$LOG/$DS" --seed $S -s -nd 0 --gating attn --no-bias --scheduler reduce -e $E --warm_up_epoch 0 \
  --layers 1 --tau 2.0 --weight_decay 0.06 --patience $P --anomaly_ratio $AR --reliance $RL \
  --data $DS --root_path "$DATA_ROOT/$DS" --seq_len 100 \
  $HP $CF --ssa_pe 0 --wd_exclude_1d 1$HX$LX --tag $TAG seed$S > "$OUT" 2>&1)
RC=$?
D=$(ls -td "$LOG/$DS"/*/*"+${TAG}+seed${S}+"*"+epoch+${E}+lr+${LRF}+"*/seed${S}_* 2>/dev/null | head -1)
CSV="$D/log/final+result.csv"
if [ $RC -ne 0 ] || [ ! -s "$CSV" ]; then echo "SKIP(rc=$RC, no result) ds=$DS cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; fi
VALS=$($PY - "$CSV" <<'PYEOF'
import csv, sys
b = next(csv.DictReader(open(sys.argv[1])))
print(' '.join(f'{k}={v}' for k, v in b.items() if k != 'weights'))
PYEOF
)
[ -z "$VALS" ] && { echo "SKIP(result parse failed) ds=$DS cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
LV=""
if [ -n "$LASTW" ]; then                                          # MODI 2026-12-21 (qa21): the last-weight row
  LCSV="$D/log/last/final+result.csv"
  [ -s "$LCSV" ] || { echo "SKIP(rc=$RC, no last result) ds=$DS cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
  LV=$($PY - "$LCSV" <<'PYEOF'
import csv, sys
b = next(csv.DictReader(open(sys.argv[1])))
if b.get('weights') != 'last':
    sys.exit(0)
print(' '.join(f'last_{k}={v}' for k, v in b.items() if k != 'weights'))
PYEOF
)
  [ -z "$LV" ] && { echo "SKIP(last result parse failed) ds=$DS cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
  LV=" $LV"
fi
PAR=$(grep -a 'number of parameters' "$OUT" | grep -oE 'parameters : [0-9]+' | grep -oE '[0-9]+')
TOK=$(grep -a 'number of parameters' "$OUT" | grep -oE 'tokens [0-9]+' | grep -oE '[0-9]+'); t1=$(date +%s)
echo "RESULT exp=nsmt_flif_v1_ad ds=$DS cond=$COND seed=$S ar=$AR epochs=$E patience=$P reliance=$RL tokens=$TOK $VALS params=$PAR time_s=$((t1-t0)) pe=0 wdx=1$RF$NSF$LF$LV sha=$SHA dir=$D" | tee -a "$RES/raw.txt"
