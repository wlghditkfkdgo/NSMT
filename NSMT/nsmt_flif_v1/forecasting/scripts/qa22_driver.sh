#!/usr/bin/env bash
# MODI 2026-12-21 (qa22 / E24; user request 12-21 "세 task 성능을 올릴 값싼 방법 - multi-timescale query를 시도해보자"; pre-registered in
#   docs/MODI_PROJECT_LOG.md). Validation-stage screen of the multi-timescale query (classification/model.py --neo_mtq): MQ-m (block k
#   of the query channels = branch k state of the last Neocortex layer) and MQ-s (each unit's soma reads its block branch only; query =
#   the reset-before soma membrane), against pop LIF (na) F. Nothing is adopted by this batch; test columns are not read by the judge.
#   precheck  summarize_qa22.py --precheck (stored MIT-BIH file by sha256, the 12 qa21 F rows by line sha256); code at HEAD = BASE +
#             the registered files only; data sha256
#   stage 1   reproduction gates, 2 runs: G1 F MIT-BIH VAL=1 seed 42 (= stored flif-v1-mitbih-qa15-repro row), G2 F ETTh1 H96 seed 42
#             rule (b) training (= stored flif-v1-ett-qa21orig row); else nothing else runs
#   stage 2   one pool, 41 runs: MIT-BIH VAL=1 F / MQ-m / MQ-s x relative position bias off / on x 42 / 7 / 2026 (17; F off 42 = G1),
#             suites flif-v1-mitbih-qa22v (off) / flif-v1-mitbih-qa22vb (on); ETT MQ-m / MQ-s x ETTh1 / ETTm1 x H96 / H720 x 42 / 7 /
#             2026 (24), rule (b) training (PATIENCE 3, VPE 1, HWD 10, DROP 0.1), suite flif-v1-ett-qa22 (F = the stored qa21 rows)
#   judge     summarize_qa22.py --sha HEAD -> forecasting/results/flif-v1-qa22/
# Run from NSMT/ of a clean detached worktree at the pre-registration tag:
#   tmux new-session -d -s flif_qa22 "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/qa22_driver.sh"
# env GPUS (default 8 slots, 2 per GPU: the GPUs are shared with the qa21 AD pool) overrides the slot list. QONLY=<file> STAGE=1|2:
# write that queue and exit. Every line goes to forecasting/results/flif-v1-qa22-pool.log; each stage's pool output also to its own new
# file flif-v1-qa22-stage<1|2>.log (local), where every registered job must show START once and DONE(rc=0) once (gpu_pool2.sh does
# not pass job exit codes on). HEAD = the tag is checked before each stage and before the judge. No commits / code edits while it runs.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LASTW LAYERS LOG LPAD LR LRF M MEM ML N \
      NEO_TAU PATCH PATIENCE PE PEFF PL PMODE POP_TAUS PREFIX PT PUSE RB RELIANCE RES RX S SEQ SHA STRIDE SUITE SYNC T TAULR TG \
      THREADS TL TS TX VAL VPE WD WDX WU DATA_ROOT
GPUS=${GPUS:-0,1,2,3,0,1,2,3}
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; CD=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RD=nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
PL=$F/results/flif-v1-qa22-pool.log; S1L=$F/results/flif-v1-qa22-stage1.log; S2L=$F/results/flif-v1-qa22-stage2.log
GM=flif-v1-mitbih-qa22-repro; GE=flif-v1-ett-qa22-repro; SV=flif-v1-mitbih-qa22v; SVB=flif-v1-mitbih-qa22vb; SE=flif-v1-ett-qa22
TAG=exp/nsmt-flif-neo-20261222-qa22-prereg
BASE=4f5a644cb                                  # fixed (Codex AK P2-8: no env override)
B=rd_pop_lif_memd
FR="HWD=10 DROP=0.1"
queue() {   # queue <1|2> <file>
  : > "$2"
  local s c pe x ds pl
  case $1 in
    1) { echo "COND=$B VAL=1 SUITE=$GM bash $RM 42"
         echo "COND=$B $FR PATIENCE=3 VPE=1 SUITE=$GE bash $RD ETTh1 96 42"; } >> "$2" ;;
    2) { for x in ETTm1:720 ETTh1:720; do ds=${x%%:*}; pl=${x##*:}
           for c in ${B}_mtqm ${B}_mtqs; do for s in 42 7 2026; do echo "COND=$c $FR PATIENCE=3 VPE=1 SUITE=$SE bash $RD $ds $pl $s"; done; done
         done
         for pe in 0 1; do
           for c in $B ${B}_mtqm ${B}_mtqs; do
             for s in 42 7 2026; do
               [ "$pe" = 0 ] && [ "$c" = "$B" ] && [ "$s" = 42 ] && continue          # = gate G1 (the same command)
               if [ "$pe" = 0 ]; then echo "COND=$c VAL=1 SUITE=$SV bash $RM $s"; else echo "COND=$c PE=1 VAL=1 SUITE=$SVB bash $RM $s"; fi
             done
           done
         done
         for x in ETTm1:96 ETTh1:96; do ds=${x%%:*}; pl=${x##*:}
           for c in ${B}_mtqm ${B}_mtqs; do for s in 42 7 2026; do echo "COND=$c $FR PATIENCE=3 VPE=1 SUITE=$SE bash $RD $ds $pl $s"; done; done
         done; } >> "$2" ;;
  esac
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
G1=$(echo "$GPUS" | tr ',' '\n' | awk 'NF && !s[$0]++' | head -2 | paste -sd,)
for x in ETTh1 ETTm1; do [ -s "$F/dataset/ETT-small/$x.csv" ] || { echo "STOP: forecasting/dataset/ETT-small/$x.csv missing"; exit 1; }; done
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for x in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do [ -s "$DATA/$x" ] || { echo "STOP: $DATA/$x missing (set DATA)"; exit 1; }; done
say() { echo "[qa22 $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$3" "$1/results/$2/raw.txt" 2>/dev/null); echo "${n:-0}"; }   # cnt <task dir> <suite> <prefix>
mkdir -p "$QD" "$F/results" "$CD/results"
for x in "$CD:$GM" "$F:$GE" "$CD:$SV" "$CD:$SVB" "$F:$SE"; do r=${x%%:*}; s=${x##*:}
  [ -e "$r/results/$s/raw.txt" ] && { say "STOP: $r/results/$s/raw.txt exists"; exit 1; }
  [ -e "$r/log/$s" ] && { say "STOP: $r/log/$s exists (earlier run artifacts)"; exit 1; }
done
[ -e "$F/results/flif-v1-qa22" ] && { say "STOP: forecasting/results/flif-v1-qa22 exists"; exit 1; }
for x in "$S1L" "$S2L"; do [ -e "$x" ] && { say "STOP: $x exists"; exit 1; }; done
clean() { local t u   # a failing git command stops (it is not read as 'no changes')
  t=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || { say "STOP: git status failed"; exit 1; }
  [ -z "$t" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*') || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
H0=$(git rev-parse HEAD) || { say "STOP: git rev-parse failed"; exit 1; }
head_ok() { [ "$(git rev-parse HEAD)" = "$H0" ] && [ "$(git rev-parse -q --verify "$TAG^{commit}")" = "$H0" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) / tag $TAG moved from $H0"; exit 1; }; }
[ "$(git rev-parse -q --verify "$TAG^{commit}")" = "$H0" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) is not the pre-registration tag $TAG"; exit 1; }
git rev-parse -q --verify "$BASE^{commit}" >/dev/null || { say "STOP: base $BASE is not a commit"; exit 1; }
SHA=$(git rev-parse --short HEAD)
CH=$(git diff --name-only "$BASE" HEAD -- '*.py' '*.sh') || { say "STOP: git diff failed"; exit 1; }
P=NSMT/nsmt_flif_v1
ALLOW="$P/classification/neurons.py $P/classification/layers.py $P/classification/model.py $P/classification/config.py $P/classification/load_model.py $P/classification/check_qa22_build.py $P/classification/check_qa22_unit.py $P/classification/check_qa22_reload.py $P/classification/scripts/run_mitbih4.sh $P/forecasting/scripts/run_ett_dual.sh $P/anomaly_detection/scripts/run_ad_dual.sh $P/forecasting/scripts/qa22_driver.sh $P/forecasting/scripts/check_qa22_cmd.sh $P/forecasting/summarize_qa22.py $P/forecasting/test_summarize_qa22.py"
for f in $CH; do case " $ALLOW " in *" $f "*) ;; *) say "STOP: $f changed since $BASE (not a registered file)"; exit 1 ;; esac; done
say "code: $BASE + $(echo $CH | wc -w) registered files ($(echo $CH))"
say "data sha256: $(cd "$F/dataset/ETT-small" && sha256sum ETTh1.csv ETTm1.csv | tr '\n' ' ')"
say "data sha256: $(cd "$DATA" && sha256sum 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv | tr '\n' ' ')"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$F" && "$PY" -I -B summarize_qa22.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
st=("${PIPESTATUS[@]}"); [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] || { say "STOP: precheck failed"; exit 1; }
Q1=$QD/qa22-s1-$TS.txt; Q2=$QD/qa22-s2-$TS.txt
for q in "$Q1" "$Q2"; do [ -s "$q" ] && { say "STOP: queue $q not empty"; exit 1; }; done
queue 1 "$Q1"; queue 2 "$Q2"
for x in "$Q1:2" "$Q2:41"; do q=${x%%:*}; w=${x##*:}; n=$(grep -c . "$q"); [ "$n" -eq "$w" ] || { say "STOP: queue $q has $n lines (want $w)"; exit 1; }; done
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
clean; head_ok
say "stage 1 start: 2 jobs, gpus $G1, sha $SHA"
bash scripts/gpu_pool2.sh "$Q1" "$G1" 2>&1 | tee "$S1L" | tee -a "$PL"
st=("${PIPESTATUS[@]}"); prc=${st[0]}; [ "${st[1]}" -eq 0 ] && [ "${st[2]}" -eq 0 ] || { say "STOP: stage 1 log write failed"; exit 1; }; clean; head_ok
jobs_ok "$S1L" "$Q1.registered" 2 || { say "STOP: stage 1 jobs did not all finish with rc 0"; exit 1; }
n1=$(cnt "$CD" $GM RESULT); k1=$(cnt "$CD" $GM SKIP); n2=$(cnt "$F" $GE RESULT); k2=$(cnt "$F" $GE SKIP)
say "stage 1: pool rc $prc, $GM RESULT $n1 / 1, SKIP $k1; $GE RESULT $n2 / 1, SKIP $k2"
[ "$prc" -eq 0 ] && [ "$n1" -eq 1 ] && [ "$k1" -eq 0 ] && [ "$n2" -eq 1 ] && [ "$k2" -eq 0 ] || { say "STOP: stage 1 incomplete"; exit 1; }
(cd "$F" && "$PY" -I -B summarize_qa22.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
st=("${PIPESTATUS[@]}"); [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] || { say "STOP: reproduction gate failed, nothing else runs"; exit 1; }
clean; head_ok
say "stage 2 start: 41 jobs on slots $GPUS, sha $SHA"
bash scripts/gpu_pool2.sh "$Q2" "$GPUS" 2>&1 | tee "$S2L" | tee -a "$PL"
st=("${PIPESTATUS[@]}"); prc=${st[0]}; [ "${st[1]}" -eq 0 ] && [ "${st[2]}" -eq 0 ] || { say "STOP: stage 2 log write failed"; exit 1; }; clean; head_ok
ok=1
jobs_ok "$S2L" "$Q2.registered" 41 || ok=0
say "pool: rc $prc"
[ "$prc" -eq 0 ] || ok=0
for x in "$CD:$SV:8" "$CD:$SVB:9" "$F:$SE:24"; do r=${x%%:*}; y=${x#*:}; s=${y%%:*}; w=${y##*:}
  n=$(cnt "$r" "$s" RESULT); k=$(cnt "$r" "$s" SKIP); say "$s: RESULT $n / $w, SKIP $k"; [ "$n" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
[ $ok = 1 ] || { say "STOP: stage 2 incomplete"; exit 1; }
head_ok
(cd "$F" && "$PY" -I -B summarize_qa22.py --sha "$SHA") 2>&1 | tee -a "$PL"
st=("${PIPESTATUS[@]}"); [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] || { say "STOP: summary / checks failed"; exit 1; }
say "ALL DONE"
