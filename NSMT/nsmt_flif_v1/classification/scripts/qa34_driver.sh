#!/usr/bin/env bash
# MODI 2026-12-24 (qa34 / C-i, Codex BP priority 1; user decision 12-24 ~10:4x "Codex BP 제안 C-i(0 run)"; pre-registered in
# docs/MODI_PROJECT_LOG.md): test-time causal-mask / matched-random-mask / suffix-replacement / predecessor-permutation interventions on
# 20 stored checkpoints (MIT-BIH and SHD, F and D, seeds 42 7 2026 123 1024; relative position bias off). Nothing is trained.
#   precheck  the tag commit (full SHA) fixed at the start; HEAD and the tag = it before / after every step; clean tracked and untracked
#             code; the registered Python (path, version, torch); the SHD npz and the MIT-BIH test csv sha256; no rows / summary / log
#             folder yet; the queue = causal_diag_qa34.py --list
#   jobs      20 jobs (one per checkpoint key) in one pool: causal_diag_qa34.py --key <task:model:seed> (the script checks the weight /
#             config sha256 against the pinned precheck file, the stored metric, every gate; a failed gate writes no row; an exclusive
#             per-key claim file and a no-overwrite publish). Each finished job's row sha256 is recorded at once (hash log).
#   rows      exactly the 20 row files (regular files), = the hash log -> results/flif-v1-qa34/rows.sha256 (its own sha256 kept)
#   judge     summarize_qa34.py (registered mode) -> results/flif-v1-qa34/{summary.md, decision.json}; afterwards the row set, the row
#             hashes, the manifest hash, HEAD / tag / clean again, both outputs present and decision.json = this commit and tag
# usage (from NSMT/ of a clean detached worktree at the pre-registration tag; the worktree needs the classification/dataset symlink):
#   tmux new-session -d -s flif_qa34 "bash nsmt_flif_v1/classification/scripts/qa34_driver.sh <gpu slots csv>"
#   <gpu slots csv>: one pool worker per entry; registered lists: G4 = 0,1,2,3 if the resource check passes for it, else G1 = one GPU id
#   (0, 1, 2 or 3) that passes it; nothing else is accepted. Resource check: free memory of every used GPU >= 3,000 MiB per slot on it
#   (smoke: one MIT-BIH key peaked at 1.4 GiB allocated, SHD 0.4 GiB), host MemAvailable >= 32 GiB, CPUs >= 4 per slot; a failed
#   measurement (nvidia-smi, /proc/meminfo) stops (Codex BW P2-16c). Each job runs with OMP_NUM_THREADS = MKL_NUM_THREADS = 4.
#   QONLY=<new file>: only write the queue to <file> and exit. DRY=1 (dry checks only): PY may point to another interpreter and its
#   version is not checked; a registered run has no DRY and no PY.
# Locks: scripts/queues/qa34-driver.lock of this worktree and /dev/shm/qa34-driver-<uid>.lock for every worktree on this host (Codex BW
# P2-16a). Failure rule (fixed before any result; Codex BW P2-16b): a failed job writes a STOP marker; no worker starts a job after it
# (running jobs finish and are recorded); the judge does not run; nothing is re-run automatically; a re-run needs a new dated log entry
# stating why, and the row / claim files of the failed run are moved aside by hand, never overwritten (an existing row or claim file
# stops the job and the driver).
# Fail-closed (exit 1 = stopped before / after the judge; otherwise the judge's exit code): a second driver (either lock), an existing
# rows / log folder, summary.md, decision.json, rows.sha256, hash log, jobs or pool files, a git command that fails, HEAD or the tag
# other than the commit fixed at the start, tracked or untracked code that differs from it, another Python, a data file with another
# sha256, a queue other than the 20 registered keys, a job with a non-zero exit or not run exactly once, a STOP marker, a row set other
# than the 20 registered regular files, a row hash other than the one recorded right after its job, a failed tee or log write, a failed
# dequeue (the job is not run), any worker's non-zero exit, a row / manifest file that changes during or after the judge, a judge
# output missing or for another commit.
set -u -o pipefail
unset CUDA_VISIBLE_DEVICES CUBLAS_WORKSPACE_CONFIG PYTHONHASHSEED OMP_NUM_THREADS MKL_NUM_THREADS
TAG=exp/nsmt-flif-neo-20261224-qa34-prereg
PYREG=/home/yschoi/.conda/envs/snn_recall/bin/python
if [ "${DRY:-}" = 1 ]; then PY=${PY:-$PYREG}; else
  [ -z "${PY:-}" ] || [ "$PY" = "$PYREG" ] || { echo "STOP: PY override is for DRY=1 only"; exit 1; }
  [ -z "${DRY:-}" ] || { echo "STOP: DRY must be 1 or unset"; exit 1; }
  PY=$PYREG
fi
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
[ -f nsmt_flif_v1/classification/causal_diag_qa34.py ] && [ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
C=$PWD/nsmt_flif_v1/classification; QD=$C/scripts/queues; TS=$(date +%Y%m%d-%H%M%S)
OUT=$C/results/flif-v1-qa34; ROWS=$OUT/rows; LD=$C/log/flif-v1-qa34; RL=$OUT/rows.sha256
HL=$C/results/flif-v1-qa34-row-hashes.txt; STOPF=$C/results/flif-v1-qa34-STOP
JST=$C/results/flif-v1-qa34-jobs.txt; POUT=$C/results/flif-v1-qa34-pool-jobs.log
KEYS=$(for s in 42 7 2026 123 1024; do for t in shd mb; do for m in F D; do echo "$t:$m:$s"; done; done; done)   # SHD F (longest) first
rowname() { echo "$1" | sed -E 's/^([a-z]+):([FD]):([0-9]+)$/\1_\2_seed\3.json/'; }
queue() {   # queue <new file>
  ( set -o noclobber; : > "$1" ) 2>/dev/null || { echo "queue file $1 exists or cannot be created"; return 1; }
  local k; for k in $KEYS; do echo "job_run $k"; done >> "$1"
}
if [ -n "${QONLY:-}" ]; then queue "$QONLY"; exit $?; fi
GPUS=${1:?gpu slots csv: the registered G4 (0,1,2,3) or G1 (one GPU id)}
G4=0,1,2,3
[ "$GPUS" = "$G4" ] || [[ $GPUS =~ ^[0-3]$ ]] || { echo "gpu slots: the registered G4 ($G4) or G1 (one of 0 1 2 3) only"; exit 1; }
mkdir -p "$QD" "$OUT" || exit 1
exec 8>"$QD/qa34-driver.lock" || { echo "STOP: lock file"; exit 1; }
flock -n 8 || { echo "STOP: another qa34 driver holds $QD/qa34-driver.lock"; exit 1; }
exec 7>"/dev/shm/qa34-driver-$(id -u).lock" || { echo "STOP: host lock file"; exit 1; }
flock -n 7 || { echo "STOP: another qa34 driver on this host holds /dev/shm/qa34-driver-$(id -u).lock"; exit 1; }
for p in "$ROWS" "$LD" "$OUT/summary.md" "$OUT/decision.json" "$RL" "$HL" "$STOPF" "$JST" "$POUT"; do
  [ -e "$p" ] && { echo "STOP: $p exists (earlier run)"; exit 1; }
done
PL=$C/results/flif-v1-qa34-pool.log        # appended (a stop before the pool leaves only lines here; the folders above are made at the pool)
say() { echo "[qa34 $(date '+%F %T')] $*" | tee -a "$PL" || { echo "STOP: cannot write $PL" >&2; exit 1; }; }
REG=$(git rev-parse -q --verify "refs/tags/$TAG^{commit}" 2>/dev/null) && [[ $REG =~ ^[0-9a-f]{40}$ ]] || { say "STOP: tag $TAG missing"; exit 1; }
head_ok() {   # HEAD and the tag both = the commit fixed at the start (Codex BW P2-15)
  local h t
  h=$(git rev-parse --verify HEAD 2>/dev/null) || { say "STOP: git rev-parse HEAD failed"; exit 1; }
  t=$(git rev-parse -q --verify "refs/tags/$TAG^{commit}" 2>/dev/null) || { say "STOP: tag $TAG missing"; exit 1; }
  [ "$h" = "$REG" ] && [ "$t" = "$REG" ] || { say "STOP: HEAD $h / tag $t is not the commit fixed at the start ($REG)"; exit 1; }
}
clean() {
  local s u
  s=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || { say "STOP: git status failed"; exit 1; }
  [ -z "$s" ] || { say "STOP: tracked code differs from HEAD: $(echo $s | head -c 300)"; exit 1; }
  u=$(git ls-files --others -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'nsmt_flif_v1/*.bash' 'nsmt_flif_v1/*.so' 'nsmt_flif_v1/*.pyc' \
      'nsmt_flif_v1/*.ipynb' 'scripts/*.py' 'scripts/*.sh' 'scripts/*.bash' 'scripts/*.so' 'scripts/*.pyc' 'scripts/*.ipynb') \
    || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u | head -c 300)"; exit 1; }
}
clean; head_ok
ENV=$("$PY" -I -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>/dev/null | tail -1) \
  || { say "STOP: the Python environment check failed"; exit 1; }
if [ "${DRY:-}" != 1 ]; then
  [[ $ENV == "python 3.10.18 torch 1.12.0+cu113 cuda 11.3 cudnn 8302 numpy 1.26.4" ]] || { say "STOP: environment '$ENV' is not the registered one"; exit 1; }
fi
NPZ=$C/dataset/shd/shd_bin10ms_1s.npz
WANT_NPZ=91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9
CSV=/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_base/classification/ECG/data/5class_mitbih_test_3_187.csv
WANT_CSV=39a4b250246133bf8d8c19d020912c52cb3daf44babbaed34dbd69c0654a81e2
hn=$(sha256sum "$NPZ" 2>/dev/null | cut -d' ' -f1); [ -s "$NPZ" ] && [ "$hn" = "$WANT_NPZ" ] || { say "STOP: $NPZ missing or sha256 differs"; exit 1; }
hc=$(sha256sum "$CSV" 2>/dev/null | cut -d' ' -f1); [ -s "$CSV" ] && [ "$hc" = "$WANT_CSV" ] || { say "STOP: $CSV missing or sha256 differs"; exit 1; }
RES_MSG=""
res_ok() {   # res_ok <slots csv>: 0 = enough, 1 = measured shortage, 2 = measurement failed; the message (measured once) -> RES_MSG
  local g fm ma nc out=""; declare -A NS=(); local GL; IFS=',' read -ra GL <<< "$1"; for g in "${GL[@]}"; do NS[$g]=$(( ${NS[$g]:-0} + 1 )); done
  for g in $(printf '%s\n' "${!NS[@]}" | sort); do
    fm=$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ') || { RES_MSG="nvidia-smi gpu $g failed"; return 2; }
    [[ $fm =~ ^[0-9]+$ ]] || { RES_MSG="nvidia-smi gpu $g gave '$fm'"; return 2; }
    out+="$g:$fm "
    [ "$fm" -ge $(( ${NS[$g]} * 3000 )) ] || { RES_MSG="GPU $g free $fm MiB < ${NS[$g]} slots x 3,000 MiB"; return 1; }
  done
  ma=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null); [[ $ma =~ ^[0-9]+$ ]] || { RES_MSG="MemAvailable unreadable"; return 2; }
  [ "$ma" -ge 32 ] || { RES_MSG="host MemAvailable ${ma} GiB < 32"; return 1; }
  nc=$(nproc 2>/dev/null); [[ $nc =~ ^[0-9]+$ ]] || { RES_MSG="nproc failed"; return 2; }
  [ "$nc" -ge $(( ${#GL[@]} * 4 )) ] || { RES_MSG="$nc CPUs < 4 x ${#GL[@]} slots"; return 1; }
  RES_MSG="GPU free MiB ${out}(slots ${#GL[@]}), MemAvailable ${ma} GiB, CPUs $nc"; return 0
}
res_ok "$G4"; r4=$?; m4=$RES_MSG
[ $r4 -eq 2 ] && { say "STOP: resource measurement failed: $m4"; exit 1; }
if [ "$GPUS" = "$G4" ]; then
  [ $r4 -eq 0 ] || { say "STOP: resources for G4: $m4 (G1 is allowed only in this case; or wait)"; exit 1; }
  say "resources (G4): $m4"
else
  [ $r4 -ne 0 ] || { say "STOP: G4 passes the resource check ($m4): G4 is the registered first choice"; exit 1; }
  res_ok "$GPUS"; r1=$?; [ $r1 -eq 0 ] || { say "STOP: resources for G1 ($GPUS): $RES_MSG"; exit 1; }
  say "resources: G4 fails ($m4); G1 ($GPUS): $RES_MSG"
fi
UUIDS=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader 2>/dev/null | tr '\n' ' ') || { say "STOP: nvidia-smi uuid query failed"; exit 1; }
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1) || { say "STOP: nvidia-smi driver query failed"; exit 1; }
say "tag $TAG = $REG; SHD npz $WANT_NPZ; MIT-BIH test csv $WANT_CSV; env: $ENV; driver $DRV; GPUs $UUIDS${DRY:+; DRY=1 (not a registered run)}"
job_run() {   # job_run <task:model:seed> <gpu>: one checkpoint key; stdout / stderr -> log/flif-v1-qa34/<key>.stdout (local);
  local k=$1 g=$2 o rc f h                          # rc 0 -> the row sha256 is recorded at once in the hash log (Codex BW P2-16d)
  o=$LD/$(echo "$k" | tr ':' '_').stdout
  ( set -o noclobber; : > "$o" ) || return 5
  (cd "$C" && CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$PY" -I -B causal_diag_qa34.py --key "$k") >> "$o" 2>&1; rc=$?
  [ $rc -eq 0 ] || return $rc
  f=results/flif-v1-qa34/rows/$(rowname "$k")
  [ -f "$C/$f" ] && [ ! -L "$C/$f" ] || return 6
  h=$(cd "$C" && sha256sum "$f") || return 7
  ( flock 9 && echo "$h" >> "$HL" ) 9<"$Q.lock" || return 8
}
pool() {   # pool <queue> <status file> <gpu csv>: one worker per slot; each job's exit code -> <status file> ("<rc> <job>") (= qa32)
  local q=$1 st=$2 g pids=() GA
  ( set -o noclobber; : > "$st" ) && : > "$q.lock" || return 1
  IFS=',' read -ra GA <<< "$3"
  for g in "${GA[@]}"; do
    ( while :; do
        # dequeue under the lock; a failed lock / read / delete returns non-zero and the job is not run; a STOP marker ends the worker
        job=$( { flock 9 || exit 3; [ -e "$STOPF" ] && exit 4; [ -r "$q" ] || exit 3; ls_=$(grep -nvE '^[[:space:]]*(#|$)' "$q"); grc=$?
                 [ $grc -eq 1 ] && exit 0
                 [ $grc -eq 0 ] || exit 3
                 n=${ls_%%:*}; [[ $n =~ ^[1-9][0-9]*$ ]] || exit 3
                 line=$(sed -n "${n}p" "$q") && [ -n "$line" ] || exit 3
                 sed -i "${n}d" "$q" || exit 3
                 printf '%s\n' "$line"; } 9<"$q.lock" ); drc=$?
        if [ $drc -eq 4 ]; then echo "[pool gpu$g $(date +%H:%M:%S)] STOP marker present; worker stops"; exit 4; fi
        if [ $drc -ne 0 ]; then echo "[pool gpu$g $(date +%H:%M:%S)] DEQUEUE FAILED (rc=$drc); worker stops"; exit 3; fi
        [ -n "$job" ] || break
        [[ $job =~ ^job_run\ (mb|shd):(F|D):(42|7|2026|123|1024)$ ]] || { echo "[pool gpu$g] BAD JOB LINE: $job"; exit 3; }
        echo "[pool gpu$g $(date +%H:%M:%S)] START  $job"
        ( eval "$job $g" ) </dev/null; rc=$?
        echo "[pool gpu$g $(date +%H:%M:%S)] DONE(rc=$rc)  $job"
        ( flock 9 && echo "$rc $job" >> "$st" && { [ $rc -eq 0 ] || echo "rc $rc $job" >> "$STOPF"; } ) 9<"$q.lock" \
          || { echo "[pool gpu$g] STATUS WRITE FAILED: $job"; exit 4; }
      done ) & pids+=($!)
  done
  local p bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=1; done                 # every worker's exit status
  return $bad
}
Q=$QD/qa34-$TS.txt
for p in "$Q" "$Q.registered"; do [ -e "$p" ] && { say "STOP: $p exists"; exit 1; }; done
queue "$Q" || { say "STOP: queue"; exit 1; }
L=$(cd "$C" && "$PY" -I -B causal_diag_qa34.py --list) || { say "STOP: causal_diag_qa34.py --list failed"; exit 1; }
nq=$(grep -c . "$Q") || { say "STOP: queue count failed"; exit 1; }
cmp -s <(sed 's/^job_run //' "$Q" | sort) <(printf '%s\n' "$L" | sort) && [ "$nq" -eq 20 ] \
  || { say "STOP: the queue is not the 20 registered keys of causal_diag_qa34.py --list"; exit 1; }
( set -o noclobber; cat "$Q" > "$Q.registered" ) || { say "STOP: $Q.registered exists or cannot be written"; exit 1; }
mkdir -p "$C/log" && mkdir "$LD" || { say "STOP: $LD could not be created"; exit 1; }
( set -o noclobber; : > "$HL" ) || { say "STOP: $HL could not be created"; exit 1; }
clean; head_ok
say "pool start: 20 jobs, gpu slots $GPUS, commit $REG"
pool "$Q" "$JST" "$GPUS" 2>&1 | tee "$POUT" | tee -a "$PL" > /dev/null
PS=("${PIPESTATUS[@]}")
clean; head_ok
[ -e "$STOPF" ] && { say "STOP: a job failed ($(tr '\n' ';' < "$STOPF")); the judge does not run"; exit 1; }
nd=$(awk '$1 == "0"' "$JST" | wc -l) && nf=$(awk '$1 != "0"' "$JST" | wc -l) || { say "STOP: status count failed"; exit 1; }
once=$(cmp -s <(cut -d' ' -f2- "$JST" | sort) <(sort "$Q.registered") && echo yes || echo no)
want=$(for k in $KEYS; do rowname "$k"; done | sort)
have=$(cd "$ROWS" 2>/dev/null && ls -A | sort) || { say "STOP: cannot list $ROWS"; exit 1; }
rows_ok() {   # the 20 registered names, all regular files (no link, no claim / tmp file)
  local f
  [ "$want" = "$(cd "$ROWS" 2>/dev/null && ls -A | sort)" ] || return 1
  for f in $want; do [ -f "$ROWS/$f" ] && [ ! -L "$ROWS/$f" ] || return 1; done
}
rows_ok && rok=yes || rok=no
if [ "${PS[0]}" -ne 0 ] || [ "${PS[1]}" -ne 0 ] || [ "${PS[2]}" -ne 0 ] || [ "$nd" -ne 20 ] || [ "$nf" -ne 0 ] || [ "$once" != yes ] \
   || [ "$rok" != yes ]; then
  say "STOP: pool / tee rc ${PS[*]}, jobs ok $nd / 20, failed $nf, each job once: $once, rows = the 20 registered files: $rok"; exit 1
fi
# the row list = the hashes recorded right after each job; the files must still have them
nh=$(grep -c . "$HL") || { say "STOP: hash log unreadable"; exit 1; }
[ "$nh" -eq 20 ] && [ "$(cut -d' ' -f3 "$HL" | sort)" = "$(for f in $want; do echo "results/flif-v1-qa34/rows/$f"; done | sort)" ] \
  || { say "STOP: hash log has $nh lines / not the 20 rows"; exit 1; }
(cd "$C" && sha256sum -c --quiet "$HL") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: a row changed after its job (rc ${PS[*]})"; exit 1; }
( set -o noclobber; sort -k2 "$HL" > "$RL" ) || { say "STOP: row list $RL could not be written"; exit 1; }
RLH=$(sha256sum "$RL" | cut -d' ' -f1) && [[ $RLH =~ ^[0-9a-f]{64}$ ]] || { say "STOP: row list hash failed"; exit 1; }
say "pool done: 20 / 20 jobs rc 0, 20 rows = the hash log -> $RL (sha256 $RLH)"
(cd "$C" && "$PY" -I -B summarize_qa34.py) 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); JRC=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
clean; head_ok
rows_ok || { say "STOP: the row set changed during the judge"; exit 1; }
[ "$(sha256sum "$RL" | cut -d' ' -f1)" = "$RLH" ] || { say "STOP: $RL changed during the judge"; exit 1; }
(cd "$C" && sha256sum -c --quiet "$RL") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: a row file changed during the judge (rc ${PS[*]})"; exit 1; }
say "judge rc $JRC; row set, row list and its hash re-checked"
if [ "$JRC" -eq 0 ]; then
  [ -s "$OUT/summary.md" ] && [ -s "$OUT/decision.json" ] || { say "STOP: judge rc 0 but summary.md / decision.json missing or empty"; exit 1; }
  "$PY" -I -c 'import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if d.get("eval_sha") == sys.argv[2] and d.get("tag") == sys.argv[3]
and set(d) == {"eval_sha", "tag", "readings", "predictions"} and {"J1", "J2", "cell", "J4", "report"} <= set(d["readings"]) else 1)' \
    "$OUT/decision.json" "$REG" "$TAG" || { say "STOP: decision.json is not this commit / tag or lacks the readings"; exit 1; }
  # the official reading = this run's judge output with judge rc 0, the rows / list re-checked after it and the outputs checked ("ALL DONE")
  say "ALL DONE (official reading: results/flif-v1-qa34/{decision.json, summary.md})"
fi
exit "$JRC"
