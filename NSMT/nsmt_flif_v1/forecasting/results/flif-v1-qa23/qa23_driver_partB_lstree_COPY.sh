#!/usr/bin/env bash
# MODI 2026-12-22 (qa23 / E25; user request 12-21 item 2 "[SWA (Stochastic Weight Averaging, Izmailov et al., UAI 2018)]를 일부
#   task에 대해서 진행해보자"; pre-registered in docs/MODI_PROJECT_LOG.md). Validation-stage screen "stored recipe + SWA"
#   (classification/swa_posthoc.py) for F (rd_pop_lif_memd) and Spikformer(DE) (spkall_lif). Nothing is adopted by this batch; the
#   judge reads validation and energy columns only (test passes go to <run>/sealed/).
#   PART=A (at the pre-registration tag TAG):
#     S0  summarize_qa23.py --precheck s2 (the 24 qa21 ETT source rows by line sha256; F pins = the qa22 judge pins)
#     S1  Spikformer(DE) MIT-BIH VAL=1, 30 epochs, seeds 42 / 7 / 2026: run_mitbih4.sh as stored (COND=spkall_lif VAL=1), suite SS
#     S2  ETT SWA, 24 runs: {F, Spikformer(DE)} x ETTh1 / ETTm1 x H96 / H720 x 42 / 7 / 2026, w_hat = the qa21 rule (b) runs
#     one pool (S1 first, the long jobs), then summarize_qa23.py --check-only ett (rows + swa_result.json; no verdict)
#   PART=B (after S1 and the qa22 F runs; the six S3 source rows pinned in forecasting/qa23_pins_s3.json by a dated, committed and
#     tagged entry TAG3; run in the same worktree after `git checkout --detach TAG3`, so the S1 outputs are at hand):
#     S3  MIT-BIH SWA, 6 runs: F (w_hat = qa22 gate G1 seed 42, qa22v seeds 7 / 2026) and Spikformer(DE) (w_hat = S1)
#     judge summarize_qa23.py --sha <TAG commit> --sha3 <TAG3 commit> -> forecasting/results/flif-v1-qa23/
# Run from NSMT/ of a clean detached worktree:
#   tmux new-session -d -s flif_qa23 "PART=A DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/qa23_driver.sh"
# env GPUS (default 0,1,2,3: one slot per GPU, the GPUs are shared with the qa21 AD and qa22 pools) overrides the slot list.
#   QONLY=<file> PART=A|B: write that part's queue and exit. Every line goes to forecasting/results/flif-v1-qa23-pool.log; each part's
#   pool output also to its own new file flif-v1-qa23-part<A|B>.log (local), where every registered job must show START once and
#   DONE(rc=0) once. HEAD = the tag is checked before and after each pool. No commits / code edits while it runs.
# Job mode (one queue line; the pool appends the GPU): bash qa23_driver.sh job ett <cond> <seed> <ds> <pl> <gpu>
#   | bash qa23_driver.sh job mit <cond> <seed> <gpu>: the source line sha256 comes from the judge's registered pins (--pin), never
#   from the source file, and the source must be its entry of the committed manifest (--sources: forecasting/qa23_sources.json, the
#   S1 Spikformer(DE) runs forecasting/qa23_pins_s3.json); one RESULT line is appended to the suite's raw.txt under a lock (the append
#   needs the lock), else a 'SWA STOP' line (raw.txt and stderr). Seed 42 of MIT-BIH and of ETTh1 H96 adds --interp 5 (6 points
#   w_hat -> w_SWA, BN recomputed, validation only; report, not judged).
#   | bash qa23_driver.sh job s1 <seed> <gpu>: one S1 training run with its whole output (stdout / stderr, the runner's RESULT line
#   with test columns) in classification/results/<SS>/sealed_stdout/seed<s>.txt; the pool log gets one status line without values
#   (Codex audit AQ P1-4). PART A ends by building the S1 source manifest candidate (summarize_qa23.py --build-sources s3sf; counts
#   and its sha256 only) for the dated pin entry.
# Git (Codex AQ P2-6): the pre-registration commit (TAG, a tag ref) changes exactly the registered files (6 added, documentation
#   modified); BASE .. its parent changes no code outside */results/*; PART B: TAG3 is a tag ref descending from TAG, HEAD detached,
#   TAG .. TAG3 adds forecasting/qa23_pins_s3.json (regular file, mode 100644) and otherwise only documentation / results files.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LASTW LAYERS LOG LPAD LR LRF M MEM ML N \
      NEO_TAU PATCH PATIENCE PE PEFF PL PMODE POP_TAUS PREFIX PT PUSE RB RELIANCE RES RX S SEQ SHA STRIDE SUITE SYNC T TAULR TG \
      THREADS TL TS TX VAL VPE WD WDX WU DATA_ROOT
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; CD=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; ME=nsmt_flif_v1/forecasting/scripts/qa23_driver.sh
SE=flif-v1-ett-qa23swa; SM=flif-v1-mitbih-qa23swa; SS=flif-v1-mitbih-qa23sf
W=/dev/shm/claude_scratch_29521dc8
Q21E=$W/wt-qa21/NSMT/nsmt_flif_v1/forecasting/results/flif-v1-ett-qa21orig/raw.txt
Q22G=$W/wt-qa22/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-qa22-repro/raw.txt
Q22V=$W/wt-qa22/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-qa22v/raw.txt
B=rd_pop_lif_memd; X=spkall_lif
TAG=exp/nsmt-flif-neo-20261222-qa23-prereg
BASE=4c72bdf0a                                  # the qa22 pre-registration commit (fixed, no env override)

# ---- job mode ------------------------------------------------------------------------------------------------------------------
if [ "${1:-}" = job ]; then
  t=${2:-}
  R=""
  stop() {   # a STOP line in raw.txt (only under the lock) and on stderr; exit 1
    echo "SWA STOP task=$t ${c:-} ${s:-} ${ds:-} ${pl:-} $*" >&2
    if [ -n "$R" ] && [ -d "$R" ]; then
      ( flock 9 || exit 1; echo "SWA STOP task=$t cond=${c:-} seed=${s:-} ${ds:-} ${pl:-} $*" >> "$R/raw.txt" ) 9>>"$R/raw.lock" \
        || echo "SWA STOP: the STOP line could not be written under the lock" >&2
    fi
    exit 1
  }
  if [ "$t" = s1 ]; then   # S1: one Spikformer(DE) MIT-BIH VAL=1 training run, output sealed (no value reaches the pool log)
    [ $# -eq 4 ] || stop "job s1: $# arguments (want job s1 <seed> <gpu>)"
    s=$3; g=$4
    case "$s" in 42|7|2026) ;; *) stop "job s1: seed $s" ;; esac
    [[ "$g" =~ ^[0-9]+$ ]] || stop "job s1: gpu $g"
    R=$CD/results/$SS; mkdir -p "$R/sealed_stdout" || stop "mkdir"
    so=$R/sealed_stdout/seed$s.txt; [ -e "$so" ] && stop "$so exists"
    COND=$X VAL=1 SUITE=$SS bash "$RM" "$s" "$g" > "$so" 2>&1; rc=$?
    n=$(awk -v s="$s" -v c="$X" '/^RESULT / {k = 0; for (i = 2; i <= NF; i++) {if ($i == "cond=" c) k++; if ($i == "seed=" s) k++} if (k == 2) n++} END {print n + 0}' "$R/raw.txt" 2>/dev/null)
    echo "S1 seed $s: rc $rc, RESULT lines of this seed in raw.txt: ${n:-0} (values sealed in $so)"
    [ "$rc" -eq 0 ] && [ "${n:-0}" -eq 1 ] || exit 1
    exit 0
  fi
  c=${3:-}; s=${4:-}
  case "$c" in "$B"|"$X") ;; *) stop "job: cond $c" ;; esac
  case "$s" in 42|7|2026) ;; *) stop "job: seed $s" ;; esac
  if [ "$t" = ett ]; then
    [ $# -eq 7 ] || stop "job ett: $# arguments"
    ds=$5; pl=$6; g=$7
    case "$ds:$pl" in ETTh1:96|ETTh1:720|ETTm1:96|ETTm1:720) ;; *) stop "job: cell $ds $pl" ;; esac
    raw=$Q21E; R=$F/results/$SE; out=$F/log/$SE/$ds/p$pl/${c}_seed$s; nm=${ds}_${pl}_${c}_seed$s; ext=(--ds "$ds" --pl "$pl"); pk=(ett "$c" "$s" "$ds" "$pl")
    srcm=$F/qa23_sources.json
  elif [ "$t" = mit ]; then
    [ $# -eq 5 ] || stop "job mit: $# arguments"
    g=$5
    if [ "$c" = "$X" ]; then raw=$CD/results/$SS/raw.txt; srcm=$F/qa23_pins_s3.json
    else srcm=$F/qa23_sources.json; if [ "$s" = 42 ]; then raw=$Q22G; else raw=$Q22V; fi; fi
    R=$CD/results/$SM; out=$CD/log/$SM/${c}_seed$s; nm=${c}_seed$s; ext=(); pk=(mit "$c" "$s")
  else
    stop "job: task $t"
  fi
  [[ "$g" =~ ^[0-9]+$ ]] || stop "job: gpu $g"
  itp=()   # the registered interpolation diagnostic (report only): seed 42 of MIT-BIH and ETTh1 H96, t = 0, 0.2, .., 1
  if [ "$s" = 42 ] && { [ "$t" = mit ] || [ "${ds:-}:${pl:-}" = ETTh1:96 ]; }; then itp=(--interp 5); fi
  mkdir -p "$R/stdout" || { R=""; stop "mkdir $R/stdout"; }
  pin=$(cd "$F" && "$PY" -I -B summarize_qa23.py --pin "${pk[@]}") || stop "pin: $pin"
  [[ "$pin" =~ ^[0-9a-f]{64}$ ]] || stop "pin not a sha256"
  so=$R/stdout/$nm.txt
  [ -e "$so" ] && stop "stdout exists"
  [ -e "$out" ] && stop "run folder exists"
  (cd "$CD" && CUDA_VISIBLE_DEVICES=$g "$PY" -B swa_posthoc.py --task "$t" --raw "$raw" --cond "$c" --seed "$s" "${ext[@]}" \
      --line_sha "$pin" --sources "$srcm" --out "$out" "${itp[@]}") > "$so" 2>&1
  rc=$?
  n=$(grep -c '^RESULT ' "$so")
  [ "$rc" -eq 0 ] && [ "$n" -eq 1 ] || stop "rc=$rc results=$n"
  ( flock 9 || exit 3; grep '^RESULT ' "$so" >> "$R/raw.txt" ) 9>>"$R/raw.lock"; arc=$?
  [ "$arc" -eq 0 ] || stop "RESULT append failed (rc $arc)"
  exit 0
fi

# ---- driver --------------------------------------------------------------------------------------------------------------------
PART=${PART:?PART=A|B}
case "$PART" in A|B) ;; *) echo "PART=A|B"; exit 1 ;; esac
GPUS=${GPUS:-0,1,2,3}
queue() {   # queue <A|B> <file>
  : > "$2"
  local c s x ds pl
  case $1 in
    A) { for s in 42 7 2026; do echo "bash $ME job s1 $s"; done
         for x in ETTm1:720 ETTh1:720 ETTm1:96 ETTh1:96; do ds=${x%%:*}; pl=${x##*:}
           for c in $B $X; do for s in 42 7 2026; do echo "bash $ME job ett $c $s $ds $pl"; done; done
         done; } >> "$2" ;;
    B) { for c in $B $X; do for s in 42 7 2026; do echo "bash $ME job mit $c $s"; done; done; } >> "$2" ;;
  esac
}
if [ -n "${QONLY:-}" ]; then queue "$PART" "$QONLY"; exit 0; fi
PL=$F/results/flif-v1-qa23-pool.log; PLOG=$F/results/flif-v1-qa23-part$PART.log
say() { echo "[qa23 $(date '+%F %T')] $*" | tee -a "$PL"; }
cnt() { local n; n=$(grep -c "^$3" "$1/results/$2/raw.txt" 2>/dev/null); echo "${n:-0}"; }   # cnt <task dir> <suite> <prefix>
mkdir -p "$QD" "$F/results" "$CD/results"
if [ "$PART" = A ]; then
  for x in ETTh1 ETTm1; do [ -s "$F/dataset/ETT-small/$x.csv" ] || { echo "STOP: forecasting/dataset/ETT-small/$x.csv missing"; exit 1; }; done
  export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
  for x in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do [ -s "$DATA/$x" ] || { echo "STOP: $DATA/$x missing (set DATA)"; exit 1; }; done
  for x in "$CD:$SS" "$F:$SE" "$CD:$SM"; do r=${x%%:*}; s=${x##*:}
    [ -e "$r/results/$s" ] && { say "STOP: $r/results/$s exists"; exit 1; }
    [ -e "$r/log/$s" ] && { say "STOP: $r/log/$s exists (earlier run artifacts)"; exit 1; }
  done
  [ -s "$Q21E" ] || { say "STOP: $Q21E missing"; exit 1; }
else
  for x in "$CD:$SM"; do r=${x%%:*}; s=${x##*:}
    [ -e "$r/results/$s" ] && { say "STOP: $r/results/$s exists"; exit 1; }
    [ -e "$r/log/$s" ] && { say "STOP: $r/log/$s exists (earlier run artifacts)"; exit 1; }
  done
  for x in "$Q22G" "$Q22V" "$CD/results/$SS/raw.txt"; do [ -s "$x" ] || { say "STOP: $x missing"; exit 1; }; done
  [ "$(cnt "$CD" $SS RESULT)" -eq 3 ] && [ "$(cnt "$CD" $SS SKIP)" -eq 0 ] || { say "STOP: S1 suite $SS is not RESULT 3 / SKIP 0"; exit 1; }
  [ "$(cnt "$F" $SE RESULT)" -eq 24 ] && ! grep -q 'SWA STOP' "$F/results/$SE/raw.txt" || { say "STOP: S2 suite $SE is not 24 RESULT without STOP"; exit 1; }
fi
[ -e "$F/results/flif-v1-qa23" ] && { say "STOP: forecasting/results/flif-v1-qa23 exists"; exit 1; }
[ -e "$PLOG" ] && { say "STOP: $PLOG exists"; exit 1; }
clean() { local t u   # a failing git command stops (it is not read as 'no changes')
  t=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || { say "STOP: git status failed"; exit 1; }
  [ -z "$t" ] || { say "STOP: tracked code differs from HEAD $(git rev-parse --short HEAD) (runs would record a sha that is not their code)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*') || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u)"; exit 1; }; }
clean
H0=$(git rev-parse HEAD) || { say "STOP: git rev-parse failed"; exit 1; }
git symbolic-ref -q HEAD >/dev/null && { say "STOP: HEAD is a branch (run in a detached worktree at the tag)"; exit 1; }
HA=$(git rev-parse -q --verify "refs/tags/$TAG^{commit}") || { say "STOP: tag $TAG missing"; exit 1; }
if [ "$PART" = A ]; then
  WANT=$TAG
else
  WANT=${TAG3:?TAG3 = the S3 pin tag}
  [[ "$WANT" =~ ^exp/nsmt-flif-neo-2026[0-9]{4}-qa23-pins$ ]] || { say "STOP: TAG3 $WANT is not exp/nsmt-flif-neo-<date>-qa23-pins"; exit 1; }
fi
tagc() { git rev-parse -q --verify "refs/tags/$WANT^{commit}"; }
head_ok() { [ "$(git rev-parse HEAD)" = "$H0" ] && [ "$(tagc)" = "$H0" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) / tag $WANT moved from $H0"; exit 1; }; }
[ "$(tagc)" = "$H0" ] || { say "STOP: HEAD $(git rev-parse --short HEAD) is not the tag ref refs/tags/$WANT"; exit 1; }
git rev-parse -q --verify "$BASE^{commit}" >/dev/null || { say "STOP: base $BASE is not a commit"; exit 1; }
SHA=$(git rev-parse --short HEAD); SHAA=$(git rev-parse --short "$HA")
P=NSMT/nsmt_flif_v1
PA=$(git rev-parse -q --verify "$HA^") || { say "STOP: the pre-registration commit has no parent"; exit 1; }
git merge-base --is-ancestor "$BASE" "$PA" || { say "STOP: $BASE is not an ancestor of the pre-registration commit"; exit 1; }
CB=$(git diff --name-only --no-renames "$BASE" "$PA" -- '*.py' '*.sh' ':!*/results/*') || { say "STOP: git diff failed"; exit 1; }
[ -z "$CB" ] || { say "STOP: code changed between $BASE and the pre-registration parent: $(echo $CB)"; exit 1; }
REQ="$P/classification/swa_posthoc.py $P/classification/check_qa23_unit.py $P/forecasting/summarize_qa23.py $P/forecasting/test_summarize_qa23.py $P/forecasting/scripts/qa23_driver.sh $P/forecasting/qa23_sources.json"
DOCS="docs/MODI_PROJECT_LOG.md NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md NSMT/overleaf/HISTORY.md"
NS=$(git diff --name-status --no-renames "$PA" "$HA") || { say "STOP: git diff failed"; exit 1; }
na=0
while IFS=$'\t' read -r st f; do
  [ -z "$st" ] && continue
  case "$st" in
    A) case " $REQ " in *" $f "*) na=$((na + 1)) ;; *) say "STOP: $f added by the pre-registration commit (not registered)"; exit 1 ;; esac ;;
    M) case " $DOCS " in *" $f "*) ;; *) say "STOP: $f modified by the pre-registration commit (not registered)"; exit 1 ;; esac ;;
    *) say "STOP: $st $f in the pre-registration commit"; exit 1 ;;
  esac
done <<< "$NS"
[ "$na" -eq 6 ] || { say "STOP: the pre-registration commit adds $na of the 6 registered files"; exit 1; }
say "code: $BASE (no code change up to the pre-registration parent) + the 6 registered added files"
if [ "$PART" = B ]; then   # TAG -> TAG3: the pin file added (regular, 100644); otherwise documentation / results files only
  git merge-base --is-ancestor "$HA" "$H0" || { say "STOP: $WANT does not descend from $TAG"; exit 1; }
  PF=$P/forecasting/qa23_pins_s3.json; np=0
  NS3=$(git diff --name-status --no-renames "$HA" "$H0") || { say "STOP: git diff failed"; exit 1; }
  while IFS=$'\t' read -r st f; do
    [ -z "$st" ] && continue
    if [ "$f" = "$PF" ] && [ "$st" = A ]; then np=$((np + 1)); continue; fi
    case "$st" in A|M) ;; *) say "STOP: $st $f between $TAG and $WANT"; exit 1 ;; esac
    case " $DOCS " in *" $f "*) continue ;; esac
    case "$f" in $P/*/results/*) continue ;; esac
    say "STOP: $f changed between $TAG and $WANT (only the pin file, documentation and results files may change)"; exit 1
  done <<< "$NS3"
  [ "$np" -eq 1 ] || { say "STOP: $PF not added in $WANT"; exit 1; }
  [[ "$(git ls-tree --full-tree "$H0" -- "$PF")" == "100644 blob "* ]] || { say "STOP: $PF is not a regular file (mode 100644) in $WANT"; exit 1; }
  [ -L "$PWD/nsmt_flif_v1/forecasting/qa23_pins_s3.json" ] && { say "STOP: the pin file is a link"; exit 1; }
  say "TAG -> TAG3: the pin file added; other changes documentation / results only"
fi
say "data sha256: $(cd "$F/dataset/ETT-small" 2>/dev/null && sha256sum ETTh1.csv ETTm1.csv | tr '\n' ' ')"
[ "$PART" = A ] && say "data sha256: $(cd "$DATA" && sha256sum 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv | tr '\n' ' ')"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
PC=s2; [ "$PART" = B ] && PC=s3
(cd "$F" && "$PY" -I -B summarize_qa23.py --precheck $PC) 2>&1 | tee -a "$PL"
st=("${PIPESTATUS[@]}"); [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] || { say "STOP: precheck $PC failed"; exit 1; }
QF=$QD/qa23-part$PART-$TS.txt; NJ=27; [ "$PART" = B ] && NJ=6
[ -s "$QF" ] && { say "STOP: queue $QF not empty"; exit 1; }
queue "$PART" "$QF"
n=$(grep -c . "$QF"); [ "$n" -eq "$NJ" ] || { say "STOP: queue $QF has $n lines (want $NJ)"; exit 1; }
cp "$QF" "$QF.registered" || { say "STOP: cannot keep the registered queue"; exit 1; }   # the pool pops the queue file
jobs_ok() {   # jobs_ok <part log> <registered queue> <n>: every job START once and DONE(rc=0) once, no other DONE line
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
say "part $PART start: $NJ jobs on slots $GPUS, sha $SHA"
bash scripts/gpu_pool2.sh "$QF" "$GPUS" 2>&1 | tee "$PLOG" | tee -a "$PL"
st=("${PIPESTATUS[@]}"); prc=${st[0]}; [ "${st[1]}" -eq 0 ] && [ "${st[2]}" -eq 0 ] || { say "STOP: part $PART log write failed"; exit 1; }; clean; head_ok
ok=1
jobs_ok "$PLOG" "$QF.registered" "$NJ" || ok=0
say "pool: rc $prc"; [ "$prc" -eq 0 ] || ok=0
if [ "$PART" = A ]; then
  for x in "$CD:$SS:3:RESULT" "$F:$SE:24:RESULT"; do IFS=: read -r r s w p <<< "$x"
    n=$(cnt "$r" "$s" "$p"); k=$(cnt "$r" "$s" SKIP); say "$s: RESULT $n / $w, SKIP $k"; [ "$n" -eq "$w" ] && [ "$k" -eq 0 ] || ok=0; done
  grep -q 'SWA STOP' "$F/results/$SE/raw.txt" && { say "$SE: a SWA STOP line"; ok=0; }
  [ $ok = 1 ] || { say "STOP: part A incomplete"; exit 1; }
  (cd "$F" && "$PY" -I -B summarize_qa23.py --check-only ett --sha "$SHA") 2>&1 | tee -a "$PL"
  st=("${PIPESTATUS[@]}"); [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] || { say "STOP: ETT rows / artifacts check failed"; exit 1; }
  CAND=$F/results/flif-v1-qa23-s3sf-sources.candidate.json
  (cd "$F" && "$PY" -I -B summarize_qa23.py --build-sources s3sf --s1raw "$CD/results/$SS/raw.txt" --out "$CAND") 2>&1 | tee -a "$PL"
  st=("${PIPESTATUS[@]}"); [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] || { say "STOP: the S1 source manifest could not be built"; exit 1; }
  say "PART A DONE (next: commit $CAND as forecasting/qa23_pins_s3.json in a dated entry, tag *-qa23-pins, checkout it here, PART=B)"
  exit 0
fi
n=$(cnt "$CD" $SM RESULT); say "$SM: RESULT $n / 6"; [ "$n" -eq 6 ] || ok=0
grep -q 'SWA STOP' "$CD/results/$SM/raw.txt" && { say "$SM: a SWA STOP line"; ok=0; }
[ $ok = 1 ] || { say "STOP: part B incomplete"; exit 1; }
head_ok
(cd "$F" && "$PY" -I -B summarize_qa23.py --sha "$SHAA" --sha3 "$SHA" --out "$F/results/flif-v1-qa23") 2>&1 | tee -a "$PL"
st=("${PIPESTATUS[@]}"); [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] || { say "STOP: summary / checks failed"; exit 1; }
say "ALL DONE"
