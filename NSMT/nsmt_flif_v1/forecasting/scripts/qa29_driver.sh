#!/usr/bin/env bash
# MODI 2026-12-23 (qa29 X1; to be pre-registered in docs/MODI_PROJECT_LOG.md; Codex plan audit BB). MIT-BIH, stored protocol (VAL=0,
# 11 tokens, last-epoch test, no relative position bias), SpikeWeave-inspired Q/K routing from the Neocortex (not a SpikeWeave
# reproduction):
#   F    = pop LIF (나) rd_pop_lif_memd, stored (q = q_bn(reset-before soma membrane), Hippocampus K / V)
#   Qs   = rd_pop_lif_spk (new): q = q_lif(q_bn(q_linear(soma spikes))), Hippocampus K / V (= the options of nsmt4q_pop_lif_msn_sde)
#   QKs  = rd_pop_lif_spk_nqk (new): Qs + k = k_lif(k_bn(k_linear(soma spikes))) (K replaced), Hippocampus V
# Nothing else is trained.
#   precheck  summarize_qa29.py --precheck: the stored rows the judge reuses load (F 5 seeds, Qs-stored and spkd 3 seeds; sha, content
#             hash); the code at HEAD = BASE_SHA + the registered training files with the reviewed contents (TRAIN_BLOBS) + the
#             registered non-training files; MIT-BIH data sha256 = the pins below (= the qa22 registered values)
#   stage 1   reproduction gate, seed 42 (1 run): suite flif-v1-mitbih-qa29-repro rd_pop_lif_memd; the row must equal the stored row
#             (flif-v1-mitbih-rd) in every field but time_s / sha / dir and its run files must agree (summarize_qa29.py --gate-only),
#             else nothing else runs
#   stage 2   10 runs, one pool, seeds 42 / 7 / 2026 / 123 / 1024: suite flif-v1-mitbih-qa29t, rd_pop_lif_spk_nqk (QKs) and
#             rd_pop_lif_spk (Qs)
#   judge     summarize_qa29.py --sha <short HEAD sha> -> forecasting/results/flif-v1-qa29/
# Run from NSMT/ of a clean detached worktree at the pre-registration tag:
#   tmux new-session -d -s flif_qa29 "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/qa29_driver.sh <gpu slots>"
# <gpu slots> (default 2,2,2: three jobs on one GPU, about 9.4 GB by the smoke; Codex BB P2-5) is the pool's slot list; the actual
# assignment is fixed in the registration entry. QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit
# (check_qa29_cmd.sh). Failure handling (Codex BB P2-3, as qa22): one driver at a time (flock on scripts/queues/qa29-driver.lock);
# pipefail and PIPESTATUS on every pipe; a failing git command stops; HEAD = the tag before / after each stage and before the judge;
# each stage writes its pool output to its own new log (flif-v1-qa29-stage<1|2>.log) where every registered job must show START once
# and DONE(rc=0) once and no other DONE line (gpu_pool2.sh does not pass job exit codes on); the registered queues are kept beside the
# popped ones (<queue>.registered). Every line also goes to forecasting/results/flif-v1-qa29-pool.log (local). No commits and no code
# edits in this checkout while it runs.
set -u
set -o pipefail
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
GPUS=${1:-2,2,2}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
PL=$F/results/flif-v1-qa29-pool.log; S1L=$F/results/flif-v1-qa29-stage1.log; S2L=$F/results/flif-v1-qa29-stage2.log
GM=flif-v1-mitbih-qa29-repro; ST=flif-v1-mitbih-qa29t
TAG=exp/nsmt-flif-neo-20261223-qa29-prereg
B=rd_pop_lif_memd; QS=rd_pop_lif_spk; QK=rd_pop_lif_spk_nqk
queue() {   # queue <stage> <file>
  : > "$2"
  local s c
  if [ "$1" = 1 ]; then
    echo "COND=$B SUITE=$GM bash $RM 42" >> "$2"
    return
  fi
  for s in 42 7 2026 123 1024; do
    for c in $QK $QS; do echo "COND=$c SUITE=$ST bash $RM $s"; done
  done >> "$2"
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
[[ $GPUS =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "STOP: gpu slots '$GPUS' are not a comma list of GPU indices"; exit 1; }
mkdir -p "$QD" "$F/results" || { echo "STOP: cannot make $QD"; exit 1; }
exec 8> "$QD/qa29-driver.lock" || { echo "STOP: cannot open the driver lock"; exit 1; }
flock -n 8 || { echo "STOP: another qa29 driver holds $QD/qa29-driver.lock"; exit 1; }
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
say() { echo "[qa29 $(date '+%F %T')] $*" | tee -a "$PL"; }
declare -A DSHA=([5class_mitbih_train_7_187.csv]=211f0902ea83543081575b26f22df9e1815257e3b464760311062ec867358906
                 [5class_mitbih_test_3_187.csv]=39a4b250246133bf8d8c19d020912c52cb3daf44babbaed34dbd69c0654a81e2)
for f in "${!DSHA[@]}"; do
  [ -s "$DATA/$f" ] || { echo "STOP: $DATA/$f missing (set DATA)"; exit 1; }
  h=$(sha256sum "$DATA/$f" | cut -d' ' -f1) || { echo "STOP: sha256sum $f failed"; exit 1; }
  [ "$h" = "${DSHA[$f]}" ] || { echo "STOP: $f sha256 $h is not the registered ${DSHA[$f]}"; exit 1; }
done
cnt() { local n; n=$(grep -c "^$2" "$C/results/$1/raw.txt" 2>/dev/null); echo "${n:-0}"; }
for s in $GM $ST; do
  [ -e "$C/results/$s/raw.txt" ] && { say "STOP: classification/results/$s/raw.txt exists"; exit 1; }
  [ -e "$C/log/$s" ] && { say "STOP: classification/log/$s exists (earlier run artifacts)"; exit 1; }
done
[ -e "$F/results/flif-v1-qa29" ] && { say "STOP: forecasting/results/flif-v1-qa29 exists"; exit 1; }
for x in "$S1L" "$S2L"; do [ -e "$x" ] && { say "STOP: $x exists"; exit 1; }; done
clean() { local t u   # a failing git command stops (it is not read as 'no changes')
  t=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || { say "STOP: git status failed"; exit 1; }
  [ -z "$t" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*') || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
H0=$(git rev-parse HEAD) || { say "STOP: git rev-parse failed"; exit 1; }
T0=$(git rev-parse -q --verify "$TAG^{commit}") || { say "STOP: the pre-registration tag $TAG is not a commit"; exit 1; }
[ "$T0" = "$H0" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) is not the pre-registration tag $TAG"; exit 1; }
head_ok() { local h t
  h=$(git rev-parse HEAD) && t=$(git rev-parse -q --verify "$TAG^{commit}") || { say "STOP: git rev-parse failed"; exit 1; }
  [ "$h" = "$H0" ] && [ "$t" = "$H0" ] || { say "STOP: HEAD / tag $TAG moved from $H0"; exit 1; }; }
SHA=$(git rev-parse --short HEAD) || { say "STOP: git rev-parse failed"; exit 1; }
say "data sha256 = the registered pins: $(echo "${!DSHA[@]}")"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$F" && "$PY" -I -B summarize_qa29.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
st=("${PIPESTATUS[@]}"); [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] || { say "STOP: precheck failed"; exit 1; }
Q1=$QD/qa29-s1-$TS.txt; Q2=$QD/qa29-s2-$TS.txt
for q in "$Q1" "$Q2"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; [ -e "$q.registered" ] && { say "STOP: $q.registered exists"; exit 1; }; done
queue 1 "$Q1"; queue 2 "$Q2"
for x in "$Q1:1" "$Q2:10"; do q=${x%%:*}; w=${x##*:}; n=$(grep -c . "$q"); [ "$n" -eq "$w" ] || { say "STOP: queue $q has $n lines (want $w)"; exit 1; }; done
cp "$Q1" "$Q1.registered" && cp "$Q2" "$Q2.registered" || { say "STOP: cannot keep the registered queues"; exit 1; }   # the pool pops the queue file
jobs_ok() {   # jobs_ok <stage log> <registered queue> <n>: every job START once and DONE(rc=0) once, no other DONE line
  local log=$1 reg=$2 w=$3 bad=0 j c t
  [ "$(grep -c . "$reg")" -eq "$w" ] || { say "registered queue $reg is not $w lines"; return 1; }
  while IFS= read -r j; do
    t=$(awk -v j="$j" '{i = index($0, "] START  "); if (i && substr($0, i + 9) == j) c++} END {print c + 0}' "$log")
    c=$(awk -v j="$j" '{i = index($0, "] DONE(rc=0)  "); if (i && substr($0, i + 14) == j) c++} END {print c + 0}' "$log")
    [ "$t" -eq 1 ] && [ "$c" -eq 1 ] || { say "job START $t / DONE(rc=0) $c (want 1 / 1): $j"; bad=1; }
  done < "$reg"
  c=$(grep -c '\] DONE(rc=' "$log"); [ "$c" -eq "$w" ] || { say "$log: $c DONE lines (want $w)"; bad=1; }
  [ "$bad" = 0 ]
}
G1=$(echo "$GPUS" | cut -d, -f1)
clean; head_ok
say "stage 1 start: 1 job, gpu $G1, sha $SHA, DATA $DATA"
bash scripts/gpu_pool2.sh "$Q1" "$G1" 2>&1 | tee "$S1L" | tee -a "$PL"
st=("${PIPESTATUS[@]}"); prc=${st[0]}; [ "${st[1]}" -eq 0 ] && [ "${st[2]}" -eq 0 ] || { say "STOP: stage 1 log write failed"; exit 1; }; clean; head_ok
jobs_ok "$S1L" "$Q1.registered" 1 || { say "STOP: the stage 1 job did not finish with rc 0"; exit 1; }
r=$(cnt "$GM" RESULT); k=$(cnt "$GM" SKIP); say "stage 1: pool rc $prc, $GM RESULT $r / 1, SKIP $k"
[ "$prc" -eq 0 ] && [ "$r" -eq 1 ] && [ "$k" -eq 0 ] || { say "STOP: stage 1 incomplete"; exit 1; }
(cd "$F" && "$PY" -I -B summarize_qa29.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
st=("${PIPESTATUS[@]}"); [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
clean; head_ok
say "stage 2 start: 10 jobs on slots $GPUS, sha $SHA"
bash scripts/gpu_pool2.sh "$Q2" "$GPUS" 2>&1 | tee "$S2L" | tee -a "$PL"
st=("${PIPESTATUS[@]}"); prc=${st[0]}; [ "${st[1]}" -eq 0 ] && [ "${st[2]}" -eq 0 ] || { say "STOP: stage 2 log write failed"; exit 1; }; clean; head_ok
ok=1
jobs_ok "$S2L" "$Q2.registered" 10 || ok=0
r=$(cnt "$ST" RESULT); k=$(cnt "$ST" SKIP); say "stage 2: pool rc $prc, $ST RESULT $r / 10, SKIP $k"
[ "$prc" -eq 0 ] && [ "$r" -eq 10 ] && [ "$k" -eq 0 ] || ok=0
[ $ok = 1 ] || { say "STOP: stage 2 incomplete"; exit 1; }
head_ok
(cd "$F" && "$PY" -I -B summarize_qa29.py --sha "$SHA") 2>&1 | tee -a "$PL"
st=("${PIPESTATUS[@]}"); [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] || { say "STOP: summary / audit failed"; exit 1; }
say "ALL DONE"
