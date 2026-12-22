#!/usr/bin/env bash
# MODI 2026-12-23 (qa30, part 2; pre-registration draft, revised after Codex plan audit BD): SHD external mechanism test of the pop LIF
# memd query model F and its controls M / S / P / L / D (run_shd_qa30.sh, train_shd_qa30.py) and the order-free feature baseline
# (shd_feature_baseline_qa30.py, report only). Speaker-9 validation, the official test once. No bias arm, no SHD M_cal (follow-ups).
#   stage 1 (gate, 2 runs): F and D, seed 42, EPOCHS=1, suite flif-v1-shd-qa30-gate; judge --gate: exactly these two rows, the
#           registered sha, equal to the committed smoke rows (results/flif-v1-shd-qa30-smoke/raw.txt, hash fixed in the judge) in the
#           35 fields other than time_s / sha / dir
#   stage 2 (main, 30 runs): F M S P L D x seeds 42 7 2026 123 1024, no relative position bias (PE=0), suite flif-v1-shd-qa30
#   stage 3 (feature baseline, CPU, 1 fit): suite flif-v1-shd-qa30-feat
#   then the judge with every run's artifacts (summarize_qa30_shd.py); its exit code is this script's exit code.
# usage (from NSMT/): bash nsmt_flif_v1/classification/scripts/qa30_shd_driver.sh <gpu slots csv>   (chosen by the coordinator)
#   the registration tag is fixed: exp/nsmt-flif-neo-20261223-qa30-prereg (HEAD must be its commit before and after every stage)
#   QONLY=<new file> STAGE=1|2 : only write that stage's queue to <file> (check_qa30_shd_cmd.sh) and exit
# Fail-closed (exit 1 = stopped before the judge; otherwise the judge's exit code): a second driver (suite lock), an existing result /
# log folder or queue file, a git command that fails, HEAD other than the tag commit, tracked or untracked code that differs from it,
# a job with a non-zero exit (or a job not run exactly once), a RESULT count other than the queue, any other line in raw.txt, the
# gate, the feature baseline, a failed tee.
# The jobs run in this script's own pool (pool() below), not scripts/gpu_pool2.sh: that pool prints DONE(rc=$?) after a $(date)
# substitution in the same string, so its rc is always 0 (found in the BD round; reported, not changed here). Same queue format
# (a line + the gpu slot appended), same pop under flock, plus one exit-code record per job.
set -u -o pipefail
unset COND PE SUITE EPOCHS RES LOG LR BS WD THREADS
TAG=exp/nsmt-flif-neo-20261223-qa30-prereg
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
if [ -n "${ARM_PE1+x}" ] && [ "${ARM_PE1}" != 0 ]; then echo "ARM_PE1=${ARM_PE1}: the bias arm is not part of this registration (follow-up)"; exit 1; fi
C=$PWD/nsmt_flif_v1/classification; QD=$C/scripts/queues; TS=$(date +%Y%m%d)
RS=nsmt_flif_v1/classification/scripts/run_shd_qa30.sh
SG=flif-v1-shd-qa30-gate; SM=flif-v1-shd-qa30; SF=flif-v1-shd-qa30-feat; SMOKE=$C/results/flif-v1-shd-qa30-smoke/raw.txt
SEEDS="42 7 2026 123 1024"
queue() {   # queue <stage> <new file>
  case $1 in 1|2) ;; *) echo "STAGE: 1 or 2 (stage 3 = the CPU feature baseline has no queue)"; return 1 ;; esac
  ( set -o noclobber; : > "$2" ) 2>/dev/null || { echo "queue file $2 exists or cannot be created"; return 1; }
  local s c
  case $1 in
    1) for c in F D; do echo "COND=$c EPOCHS=1 SUITE=$SG bash $RS 42"; done >> "$2" ;;
    2) for s in $SEEDS; do for c in F S L M P D; do echo "COND=$c SUITE=$SM bash $RS $s"; done; done >> "$2" ;;   # the slow ones first
  esac
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit $?; fi
GPUS=${1:?gpu slots csv (chosen by the coordinator), e.g. 0,1,2,3}
[[ $GPUS =~ ^[0-9](,[0-9])*$ ]] || { echo "gpu slots: a csv of single digits"; exit 1; }
mkdir -p "$QD" "$C/results" || exit 1
exec 8>"$QD/qa30-shd.lock" || { echo "STOP: lock file"; exit 1; }
flock -n 8 || { echo "STOP: another qa30 SHD driver holds $QD/qa30-shd.lock"; exit 1; }
PL=$C/results/flif-v1-shd-qa30-pool.log
say() { echo "[qa30 $(date '+%F %T')] $*" | tee -a "$PL"; }
pool() {   # pool <queue> <status file> <gpu csv>: one worker per slot; each job's exit code -> <status file> ("<rc> <job>")
  local q=$1 st=$2 g pids=() GA
  ( set -o noclobber; : > "$st" ) && : > "$q.lock" || return 1
  IFS=',' read -ra GA <<< "$3"
  for g in "${GA[@]}"; do
    ( while :; do
        job=$( { flock 9; n=$(grep -nvE '^[[:space:]]*(#|$)' "$q" | head -1 | cut -d: -f1)
                 [ -n "$n" ] && { sed -n "${n}p" "$q"; sed -i "${n}d" "$q"; }; } 9<"$q.lock" )
        [ -n "$job" ] || break
        echo "[pool gpu$g $(date +%H:%M:%S)] START  $job"
        ( eval "$job $g" ) </dev/null; rc=$?
        echo "[pool gpu$g $(date +%H:%M:%S)] DONE(rc=$rc)  $job"
        ( flock 9; echo "$rc $job" >> "$st" ) 9<"$q.lock"
      done ) & pids+=($!)
  done
  wait "${pids[@]}"
}
head_ok() {
  local h t
  h=$(git rev-parse --verify HEAD 2>/dev/null) || { say "STOP: git rev-parse HEAD failed"; exit 1; }
  t=$(git rev-parse -q --verify "refs/tags/$TAG^{commit}" 2>/dev/null) || { say "STOP: tag $TAG missing"; exit 1; }
  [ "$h" = "$t" ] || { say "STOP: HEAD $h is not $TAG ($t)"; exit 1; }
}
clean() {
  local s u
  s=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || { say "STOP: git status failed"; exit 1; }
  [ -z "$s" ] || { say "STOP: tracked code differs from HEAD: $(echo $s | head -c 300)"; exit 1; }
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*') \
    || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u | head -c 300)"; exit 1; }
}
NPZ=$C/dataset/shd/shd_bin10ms_1s.npz
WANT_NPZ=91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9
[ -s "$NPZ" ] || { say "STOP: $NPZ missing"; exit 1; }
[ "$(sha256sum "$NPZ" | cut -d' ' -f1)" = "$WANT_NPZ" ] || { say "STOP: $NPZ sha256 differs from the checked file"; exit 1; }
[ -s "$SMOKE" ] || { say "STOP: committed smoke rows $SMOKE missing (gate reference)"; exit 1; }
for s in $SG $SM $SF; do
  [ -e "$C/results/$s" ] && { say "STOP: classification/results/$s exists"; exit 1; }
  [ -e "$C/log/$s" ] && { say "STOP: classification/log/$s exists (earlier run artifacts)"; exit 1; }
done
clean; head_ok
SHA=$(git rev-parse --short HEAD) || { say "STOP: git rev-parse failed"; exit 1; }
say "tag $TAG = $SHA; data sha256 $WANT_NPZ; env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1)"
for st in 1 2; do
  Q=$QD/qa30-shd-s$st-$TS.txt; W=$( [ $st = 1 ] && echo 2 || echo 30 ); S=$( [ $st = 1 ] && echo $SG || echo $SM )
  RAW=$C/results/$S/raw.txt; POUT=$C/results/$S/pool-s$st.log; JST=$C/results/$S/jobs-s$st.txt
  queue $st "$Q" || { say "STOP: stage $st queue"; exit 1; }
  N=$(grep -c . "$Q"); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  ( set -o noclobber; cp "$Q" "$Q.registered" ) || { say "STOP: $Q.registered exists"; exit 1; }
  mkdir "$C/results/$S" && ( set -o noclobber; : > "$RAW" ) || { say "STOP: $RAW could not be created exclusively"; exit 1; }
  clean; head_ok
  say "stage $st start: $N jobs, gpu slots $GPUS, sha $SHA"
  pool "$Q" "$JST" "$GPUS" 2>&1 | tee "$POUT" | tee -a "$PL" > /dev/null
  PS=("${PIPESTATUS[@]}")
  clean; head_ok
  nd=$(awk '$1 == "0"' "$JST" | wc -l); nf=$(awk '$1 != "0"' "$JST" | wc -l)
  once=$(cmp -s <(cut -d' ' -f2- "$JST" | sort) <(sort "$Q.registered") && echo yes || echo no)
  nr=$(grep -c '^RESULT' "$RAW"); nk=$(grep -vc '^RESULT' "$RAW")
  if [ "${PS[0]}" -ne 0 ] || [ "${PS[1]}" -ne 0 ] || [ "${PS[2]}" -ne 0 ] || [ "$nd" -ne "$W" ] || [ "$nf" -ne 0 ] || [ "$once" != yes ] \
     || [ "$nr" -ne "$W" ] || [ "$nk" -ne 0 ]; then
    say "STOP: stage $st pool / tee rc ${PS[*]}, jobs ok $nd / $W, failed $nf, each job once: $once, RESULT $nr / $W, other lines $nk"; exit 1
  fi
  if [ $st = 1 ]; then
    (cd "$C" && "$PY" -I -B summarize_qa30_shd.py --gate --raw "$RAW" --ref "$SMOKE" --sha "$SHA") 2>&1 | tee -a "$PL"
    PS=("${PIPESTATUS[@]}")
    [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: reproduction gate failed (rc ${PS[*]})"; exit 1; }
  fi
  say "stage $st done: RESULT $nr / $W"
done
say "stage 3 start: feature baseline (CPU)"
mkdir "$C/results/$SF" || { say "STOP: results/$SF could not be created"; exit 1; }
(cd "$C" && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${FEAT_THREADS:-8} "$PY" -I -B shd_feature_baseline_qa30.py --out "results/$SF" --sha "$SHA") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}")
[ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] && [ "$(grep -c '^RESULT exp=nsmt_flif_v1_shd_qa30_feat ' "$C/results/$SF/raw.txt")" -eq 1 ] \
  || { say "STOP: feature baseline failed (rc ${PS[*]})"; exit 1; }
clean; head_ok
say "stage 3 done"
(cd "$C" && "$PY" -I -B summarize_qa30_shd.py --raw "results/$SM/raw.txt" --sha "$SHA" --out "results/$SM" \
   --npz "dataset/shd/shd_bin10ms_1s.npz" --log_root "log/$SM" --feat "results/$SF/raw.txt") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}")
[ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
clean; head_ok
say "judge rc ${PS[0]}; summary results/$SM/summary.md, manifest results/$SM/manifest.json"
exit "${PS[0]}"
