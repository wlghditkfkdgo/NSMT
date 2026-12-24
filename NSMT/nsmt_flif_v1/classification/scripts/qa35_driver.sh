#!/usr/bin/env bash
# MODI 2026-12-24 (qa35 / E37; to be pre-registered in docs/MODI_PROJECT_LOG.md): the dendrite proposal stage 2 (user request 12-24
# "(가) + query에 spike 넣지 않음 마지막 LIF layer의 4개의 dendrite membrane potential을 Linear+BN 통과시킨 것으로 함. (왜? : 시간 + 메모리
# 측면에서)"): the soma-free Neocortex of the pop LIF memd query model F, every other part unchanged:
#   S2  every Neocortex site (embedding and the 2 layers) = 4 self-firing branches tau 4 / 8 / 16 / 32 (threshold 1, subtractive reset),
#       no soma; q = BN(Linear(4D, D)(the last site's 4 branch pre-reset membranes, branch-major)), graded
#                                                                     MIT-BIH rd_pop_lif_memd_dend  / SHD COND=S2  (--neo_dend graded)
#   S2q S2 + a query LIF over the T_h steps (spikes)                  MIT-BIH rd_pop_lif_memd_dendq / SHD COND=S2q (--neo_dend lif)
# F, Q0, Q1, Q2 (and SHD L, D, S) are stored rows (not retrained). Nothing else is trained.
#   precheck  MIT-BIH data sha256 = the registered pins; SHD npz sha256; summarize_qa35_mitbih.py --precheck --data (stored rows: seeds,
#             sha, content hash; config manifest; code at HEAD = BASE_SHA + the registered training files with the reviewed contents +
#             the registered non-training files); summarize_qa35_shd.py --precheck (stored qa30 / qa31 rows and decision file)
#   stage 1   two gates in one pool (2 runs): MIT-BIH rd_pop_lif_memd seed 42, 30 epochs (suite flif-v1-mitbih-qa35-repro; = the
#             stored row in every field but time_s / sha / dir, run files too: summarize_qa35_mitbih.py --gate-only) and SHD F seed 42,
#             EPOCHS=1 (suite flif-v1-shd-qa35-gate; = the committed qa30 smoke row in the 35 fields other than time_s / sha / dir, its
#             run folder too: summarize_qa35_shd.py --gate); either failing stops before stage 2
#   stage 2   20 runs in one pool: SHD S2 / S2q x seeds 42 7 2026 123 1024 (suite flif-v1-shd-qa35) first (the longer runs), then
#             MIT-BIH rd_pop_lif_memd_dend / _dendq x the same seeds (suite flif-v1-mitbih-qa35t)
#   run end   Codex BX2-04: right after each MIT-BIH job exits 0 (gate and stage 2), the pool hashes the 5 files the MIT-BIH judge
#             reads of that run (config.pt, best+model.pt, best_log_0.csv, final+result.csv, neuron_energy.csv; the run folder from its
#             RESULT line) -> results/flif-v1-qa35-mitbih-runend.sha256 (55 lines at the end); a failed hash makes the job count as failed
#   weights   right after stage 2: SHD: sha256 of every .pt / .pth and run_hashes.sha256 of the two SHD suites ->
#             results/flif-v1-qa35-shd-weights.sha256 (44 files = 11 runs x 4); MIT-BIH: every .pt / .pth and the 3 log CSV files the
#             MIT-BIH judge reads (best_log_0.csv, final+result.csv, neuron_energy.csv) of the two MIT-BIH suites ->
#             results/flif-v1-qa35-mitbih-weights.sha256 (55 files = 11 runs x 5; Codex BX-05 / BX-06); each list checked for its exact
#             file set per run folder; the MIT-BIH list = the run-end list (the same 55 lines; BX2-04); the sha256 of the three lists ->
#             results/flif-v1-qa35-weight-lists.sha256 (exactly these 3 lines, its content kept in the driver's memory; BX2-06); every
#             list re-checked (sha256sum --strict -c, the list file itself = the remembered content) before the judges, between them and
#             after them
#   judges    summarize_qa35_mitbih.py -> results/flif-v1-qa35-mitbih/; summarize_qa35_shd.py (gate re-checked, artifacts, weight list) ->
#             results/flif-v1-shd-qa35/; summarize_qa35.py (re-runs both judges with every check on, requires the decision files = the
#             recomputation and the MIT-BIH weight list; the joint stage-2 label) -> results/flif-v1-qa35/; then sha256sum -c of the three lists
#   eff       a separate call (EFF mode below): qa35_efficiency.py, the time + memory measurement (its own reading path; not part of
#             the joint label). The joint report with the efficiency labels beside the label = a separate summarize_qa35.py call with
#             --efficiency results and a new --out after both (registration entry section 11; BX2-10)
# usage (from NSMT/ of the registered worktree RUNWT below, clean and detached at the pre-registration tag; Codex BX2-05):
#   tmux new-session -d -s flif_qa35 "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/classification/scripts/qa35_driver.sh <gpu slots csv>"
#   <gpu slots csv>: one pool worker per entry; registered lists: R20 = 0,1,2,3 x 5 (every stage-2 job at once) if the resource check
#   passes for it, else R16 = 0,1,2,3 x 4, else R8 = 0,1,2,3 x 2 (each smaller list only when every larger one fails the check at the
#   start); nothing else is accepted. Resource check: free memory of every used GPU >= 4,000 MiB per slot on it, host MemAvailable >=
#   64 GiB, free space of the worktree's file system >= 20 GiB, CPUs >= 4 per slot (checked again before stage 2 for the slots in use).
#   QONLY=<new file> STAGE=1|2: only write that stage's queue to <file> (check_qa35_cmd.sh) and exit.
# EFF mode (the time + memory measurement; Codex BX2-05: only in RUNWT, only under the host lock, and only while no training process of
# this user is alive on the host (qa33's and qa35's drivers and trainers included; qa35_efficiency.py --host-training) before and after
# the attempt and at every measurement; so: after the qa33 and qa35 training has ended):
#   DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/classification/scripts/qa35_driver.sh eff <gpu 0..3>
#   -> results/flif-v1-qa35-eff-a<N>/ (N = 1, 2, ...: the next attempt number, reserved by mkdir under the locks before anything runs;
#   Codex BX-02; BX2-03: the existing attempts must be exactly a1 .. a<N-1>, real folders, none official, else STOP). Refused when an
#   earlier attempt holds the OFFICIAL marker. qa35_efficiency.py waits up to 3,600 s per
#   measurement for that GPU (fixed by its UUID) to be idle (no compute process, utilization <= 5 %); a measurement whose GPU never
#   becomes idle is not run. Every worker result is kept as it finishes. The attempt becomes official only if the measurement exits 0
#   (registered), no training process is alive after it, qa35_efficiency.py --verify re-checks it with exit 0, the tee and every log
#   write succeed (the last one announces the marker) and the code is clean at the tag: then, as the very last step (Codex BX2-03), the
#   complete marker <attempt>/OFFICIAL ("sha <sha>", "attempt <N>", "verified <time>", "end") is written to a temporary file and linked into
#   place (link(2): atomic, never over an existing file) and the call exits 0; otherwise it exits non-zero and the attempt stays (numbers
#   kept, never a label). Registered reading (fixed before any result): the official attempt (the first
#   attempt that passes all of this); a failed or interrupted attempt is kept and reported with its numbers; an attempt is never
#   repeated because of its numbers, only because it did not become official.
# Codex BX3 (fixed before any result): the training mode STOPs at its start while any training process of this user is alive (qa33's
# driver and trainers included; qa35_efficiency.py --host-training; BX3-01); the EFF mode STOPs before reserving an attempt unless the
# qa35 pool log results/flif-v1-qa35-pool.log holds exactly one line "ALL DONE sha <this sha> (official reading: ...)" (the order: qa33
# ends -> qa35 training -> EFF; BX3-01); a training process seen at an idle check stops the measurement (qa35_efficiency.py, events.jsonl);
# only ENOENT counts as absent when the attempts and markers are looked up, every attempt folder must be listable and searchable
# (BX3-02); the marker's time is taken and checked first, its temporary file made by mktemp, linked with ln -T, the numbering checked
# (BX3-04); every path is physical (cd -P), results / log / queues are real folders of RUNWT, HEAD must be detached (BX3-05); an attempt
# that ends with a non-zero exit after its reservation leaves <attempt>/DRIVER_STATUS (stage, rc, time; BX3-07; a killed driver leaves
# none: the joint judge reports 미확인).
# Lock scope: scripts/queues/qa35-driver.lock of this worktree and the host lock HL below (Codex BX2-05: every qa35 driver call, training
# or EFF, in any worktree); the registered run and the EFF attempts use the one worktree RUNWT (the attempt root = its results folder). Failure rule (fixed before any result): any STOP ends the driver; nothing is re-run automatically;
# a re-run needs a new dated log entry stating why, and new suite folders (an existing results / log folder stops).
# Fail-closed (exit 1 = stopped before the judges; otherwise the largest judge exit code): a second driver (lock), an existing result /
# log folder or queue file, a git command that fails, HEAD other than the tag commit before / after every stage, tracked or untracked
# code that differs from it, a job with a non-zero exit or not run exactly once, a RESULT count other than the queue or any other line
# in a raw.txt, a failed gate, a failed tee or log write, a failed dequeue (the job is not run), any worker's non-zero exit, a weight
# list other than 44 / 55 files or another file set, a weight file or list that changes after stage 2, a resource query that fails
# (never treated as a shortage; Codex BX-17), a dequeued line that is not in the registered queue (the job is not run). The pool is
# qa32's (per-job exit codes) with that check added.
set -u -o pipefail
unset ALPHA ASM AUXS BS CAUSAL COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HT HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
TAG=exp/nsmt-flif-neo-20261224-qa35-prereg
RUNWT=/dev/shm/claude_scratch_29521dc8/wt-qa35run/NSMT            # Codex BX2-05: the registered worktree (training and EFF)
HL=/dev/shm/claude_scratch_29521dc8/locks/qa35-host.lock           # Codex BX2-05: the host-wide qa35 lock (training and EFF, any worktree)
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
cd -P . || exit 1                                                    # Codex BX3-05: every path below is physical
C=$PWD/nsmt_flif_v1/classification; QD=$C/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; RS=nsmt_flif_v1/classification/scripts/run_shd_qa30.sh
GM=flif-v1-mitbih-qa35-repro; MT=flif-v1-mitbih-qa35t; SG=flif-v1-shd-qa35-gate; SM=flif-v1-shd-qa35
OM=flif-v1-qa35-mitbih; OJ=flif-v1-qa35
SMOKE=$C/results/flif-v1-shd-qa30-smoke/raw.txt
WS=$C/results/flif-v1-qa35-shd-weights.sha256; WM=$C/results/flif-v1-qa35-mitbih-weights.sha256; WL=$C/results/flif-v1-qa35-weight-lists.sha256
RE=$C/results/flif-v1-qa35-mitbih-runend.sha256                     # Codex BX2-04: the MIT-BIH run-end hashes (post_job)
SEEDS="42 7 2026 123 1024"
queue() {   # queue <stage> <new file>
  case $1 in 1|2) ;; *) echo "STAGE: 1 or 2"; return 1 ;; esac
  ( set -o noclobber; : > "$2" ) 2>/dev/null || { echo "queue file $2 exists or cannot be created"; return 1; }
  local s c
  case $1 in
    1) { echo "COND=rd_pop_lif_memd SUITE=$GM bash $RM 42"; echo "COND=F EPOCHS=1 SUITE=$SG bash $RS 42"; } >> "$2" ;;
    2) { for s in $SEEDS; do for c in S2 S2q; do echo "COND=$c SUITE=$SM bash $RS $s"; done; done
         for s in $SEEDS; do for c in dend dendq; do echo "COND=rd_pop_lif_memd_$c SUITE=$MT bash $RM $s"; done; done; } >> "$2" ;;
  esac
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit $?; fi
MODE=train
if [ "${1:-}" = eff ]; then
  MODE=eff; EG=${2:?eff: the GPU index 0..3}
  [[ $EG =~ ^[0-3]$ ]] || { echo "eff: GPU index 0..3 only"; exit 1; }
else
  GPUS=${1:?gpu slots csv: the registered R20, R16 or R8 (or: eff <gpu>)}
  R20=0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3; R16=0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3; R8=0,1,2,3,0,1,2,3
  [ "$GPUS" = "$R20" ] || [ "$GPUS" = "$R16" ] || [ "$GPUS" = "$R8" ] || { echo "gpu slots: the registered R20 ($R20), R16 or R8 only"; exit 1; }
fi
[ "$(pwd -P)" = "$RUNWT" ] || { echo "STOP: run from the registered worktree $RUNWT (here $(pwd -P); Codex BX2-05)"; exit 1; }
mkdir -p "$QD" "$C/results" "$(dirname "$HL")" || exit 1
for d_ in "$QD" "$C/results" "$C/log"; do                           # Codex BX3-05: the output folders are real folders of RUNWT
  [ -e "$d_" ] || [ -L "$d_" ] || continue
  [ -d "$d_" ] && [ ! -L "$d_" ] && [ "$(cd "$d_" && pwd -P)" = "$d_" ] || { echo "STOP: $d_ is not a real folder of $RUNWT (Codex BX3-05)"; exit 1; }
done
exec 8>"$QD/qa35-driver.lock" || { echo "STOP: lock file"; exit 1; }
flock -n 8 || { echo "STOP: another qa35 driver (or EFF call) holds $QD/qa35-driver.lock"; exit 1; }
exec 7>>"$HL" || { echo "STOP: host lock file $HL"; exit 1; }
flock -n 7 || { echo "STOP: another qa35 driver or EFF call (any worktree) holds the host lock $HL"; exit 1; }
PL=$C/results/flif-v1-qa35-pool.log; [ "$MODE" = eff ] && PL=$C/results/flif-v1-qa35-eff.log
say() { echo "[qa35 $(date '+%F %T')] $*" | tee -a "$PL" || { echo "STOP: cannot write $PL" >&2; exit 1; }; }
pool() {   # pool <queue> <status file> <gpu csv>: one worker per slot; each job's exit code -> <status file> ("<rc> <job>") (= qa32)
  local q=$1 st=$2 g pids=() GA
  ( set -o noclobber; : > "$st" ) && : > "$q.lock" || return 1
  IFS=',' read -ra GA <<< "$3"
  for g in "${GA[@]}"; do
    ( while :; do
        # dequeue under the lock; a failed lock / read / delete returns non-zero and the job is not run
        # grep exit 1 (no job line left) = the normal empty queue; exit 2 (read error) or a bad line number = failure
        job=$( { flock 9 || exit 3; [ -r "$q" ] || exit 3; ls_=$(grep -nvE '^[[:space:]]*(#|$)' "$q"); grc=$?
                 [ $grc -eq 1 ] && exit 0
                 [ $grc -eq 0 ] || exit 3
                 n=${ls_%%:*}; [[ $n =~ ^[1-9][0-9]*$ ]] || exit 3
                 line=$(sed -n "${n}p" "$q") && [ -n "$line" ] || exit 3
                 sed -i "${n}d" "$q" || exit 3
                 printf '%s\n' "$line"; } 9<"$q.lock" ); drc=$?
        if [ $drc -ne 0 ]; then echo "[pool gpu$g $(date +%H:%M:%S)] DEQUEUE FAILED (rc=$drc); worker stops"; exit 3; fi
        [ -n "$job" ] || break
        # Codex BX-17: only a line of the registered queue is run
        grep -qxF -- "$job" "$q.registered" || { echo "[pool gpu$g $(date +%H:%M:%S)] NOT A REGISTERED LINE (not run): $job"; exit 5; }
        echo "[pool gpu$g $(date +%H:%M:%S)] START  $job"
        ( eval "$job $g" ) </dev/null; rc=$?
        # Codex BX2-04: the run-end hashes right after a job exits 0 (MIT-BIH; post_job); a failure counts the job as failed (rc 86)
        if [ $rc -eq 0 ]; then post_job "$job" || { echo "[pool gpu$g $(date +%H:%M:%S)] RUN-END HASHES FAILED: $job"; rc=86; }; fi
        echo "[pool gpu$g $(date +%H:%M:%S)] DONE(rc=$rc)  $job"
        ( flock 9 && echo "$rc $job" >> "$st" ) 9<"$q.lock" || { echo "[pool gpu$g] STATUS WRITE FAILED: $job"; exit 4; }
      done ) & pids+=($!)
  done
  local p bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=1; done                 # every worker's exit status
  return $bad
}
head_ok() {
  local h t
  h=$(git rev-parse --verify HEAD 2>/dev/null) || { say "STOP: git rev-parse HEAD failed"; exit 1; }
  t=$(git rev-parse -q --verify "refs/tags/$TAG^{commit}" 2>/dev/null) || { say "STOP: tag $TAG missing"; exit 1; }
  [ "$h" = "$t" ] || { say "STOP: HEAD $h is not $TAG ($t)"; exit 1; }
  git symbolic-ref -q HEAD >/dev/null 2>&1; local sr=$?                # Codex BX3-05: detached (1 = not a branch; 0 = a branch; else an error)
  [ $sr -eq 1 ] || { say "STOP: HEAD is not detached at $TAG (git symbolic-ref rc $sr)"; exit 1; }
}
clean() {
  local s u
  s=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || { say "STOP: git status failed"; exit 1; }
  [ -z "$s" ] || { say "STOP: tracked code differs from HEAD: $(echo $s | head -c 300)"; exit 1; }
  # untracked executable / code files anywhere below nsmt_flif_v1 and scripts (results, log, queues and ignored folders included)
  u=$(git ls-files --others -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'nsmt_flif_v1/*.bash' 'nsmt_flif_v1/*.so' 'nsmt_flif_v1/*.pyc' \
      'nsmt_flif_v1/*.ipynb' 'scripts/*.py' 'scripts/*.sh' 'scripts/*.bash' 'scripts/*.so' 'scripts/*.pyc' 'scripts/*.ipynb') \
    || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u | head -c 300)"; exit 1; }
}
post_job() {   # post_job <job line>: Codex BX2-04: right after a MIT-BIH job exits 0, the sha256 of the 5 files the MIT-BIH judge reads of
  # that run (the run folder from its RESULT line in results/<suite>/raw.txt) -> $RE, appended under scripts/queues/qa35-runend.lock; SHD lines: nothing (their
  # runs write run_hashes.sha256 themselves, read by the SHD judge)
  local j=$1 cond su s raw n d rel
  case $j in *" bash $RM "*) ;; *) return 0 ;; esac
  [[ $j =~ ^COND=([A-Za-z0-9_]+)\ SUITE=([A-Za-z0-9._-]+)\ bash\ [^\ ]+\ ([0-9]+)$ ]] || { echo "post_job: not a registered MIT-BIH line: $j"; return 1; }
  cond=${BASH_REMATCH[1]}; su=${BASH_REMATCH[2]}; s=${BASH_REMATCH[3]}; raw=$C/results/$su/raw.txt
  n=$(grep -c "^RESULT .* cond=$cond dataset=MITBIH seed=$s " "$raw" 2>/dev/null)
  [ "$n" = 1 ] || { echo "post_job: ${n:-no} RESULT lines for $cond seed $s in $raw (want 1)"; return 1; }
  d=$(grep "^RESULT .* cond=$cond dataset=MITBIH seed=$s " "$raw" | sed -nE 's/.* dir=([^ ]+)$/\1/p'); rel=${d#"$C"/}
  [ -n "$d" ] && [ "$rel" != "$d" ] && [[ $rel == log/$su/MITBIH/* ]] && [ -d "$d" ] && [ ! -L "$d" ] \
    || { echo "post_job: run folder '$d' is not a folder below $C/log/$su/MITBIH"; return 1; }
  ( flock 6 || exit 1
    cd "$C" && sha256sum "$rel/log/best_log_0.csv" "$rel/log/final+result.csv" "$rel/log/neuron_energy.csv" "$rel/model_state/best+model.pt" \
      "$rel/model_state/config.pt" >> "$RE" ) 6>>"$QD/qa35-runend.lock" || { echo "post_job: hashing $rel failed"; return 1; }
}
present() {   # present <path>: prints 1 (it exists, a link included) or 0 (no such file); any other error (permission, I/O) -> the
  # message and return 1 (Codex BX3-02: only ENOENT counts as absent)
  local e
  if e=$(LC_ALL=C stat -c %F -- "$1" 2>&1); then echo 1; return 0; fi
  case $e in *"No such file or directory"*) echo 0; return 0 ;; esac
  echo "$e"; return 1
}
eff_next() {   # eff_next <results folder>: Codex BX2-03: the existing attempts must be exactly flif-v1-qa35-eff-a1 .. a<N> (real folders,
  # standard numbers without a gap, none with an OFFICIAL marker) -> prints N + 1; else prints why and returns 1. Codex BX3-02: the
  # results folder and every attempt folder must be listable and searchable, the marker lookup must succeed (only ENOENT = absent);
  # BX3-04: the numbering pipeline's exit status and the number's form are checked
  local x b b0 nums=() n out m
  out=$(LC_ALL=C ls -A -- "$1") || { echo "cannot list $1 (Codex BX3-02)"; return 1; }
  while IFS= read -r b0; do
    case $b0 in flif-v1-qa35-eff-a*) ;; *) continue ;; esac
    x=$1/$b0; b=${b0#flif-v1-qa35-eff-a}
    [[ $b =~ ^[1-9][0-9]*$ ]] || { echo "not an attempt name: $x"; return 1; }
    [ -d "$x" ] && [ ! -L "$x" ] || { echo "not a real folder: $x"; return 1; }
    [ -r "$x" ] && [ -x "$x" ] && ls -A -- "$x" >/dev/null 2>&1 || { echo "attempt folder $x cannot be read or searched (Codex BX3-02)"; return 1; }
    m=$(present "$x/OFFICIAL") || { echo "cannot check $x/OFFICIAL: $m (Codex BX3-02)"; return 1; }
    [ "$m" = 0 ] || { echo "$x is the official attempt (no new attempt after it)"; return 1; }
    nums+=("$b")
  done <<< "$out"
  n=$(set -o pipefail; printf '%s\n' "${nums[@]}" | sort -n | awk 'NF { k++; if ($1 != k) bad = 1 } END { print (bad ? "gap" : k + 1) }') \
    || { echo "the attempt numbering failed (Codex BX3-04)"; return 1; }
  [ "$n" != gap ] || { echo "attempt numbers ${nums[*]} are not 1 .. N without a gap"; return 1; }
  [[ $n =~ ^[1-9][0-9]*$ ]] || { echo "the attempt numbering gave '$n' (Codex BX3-04)"; return 1; }
  echo "$n"
}
eff_mark() {   # eff_mark <attempt folder> <N> <sha>: Codex BX2-03: the complete marker written to a temporary file, then linked into place
  # (link(2) is atomic and fails when OFFICIAL exists: the marker appears complete or not at all, never over another one). Codex BX3-04:
  # the time is taken and checked first, the temporary file is created exclusively (mktemp), ln -T never links into an existing folder
  local ts tmp
  ts=$(date '+%F %T %z') && [[ $ts =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}\ [0-9]{2}:[0-9]{2}:[0-9]{2}\ [+-][0-9]{4}$ ]] || return 1
  [[ $2 =~ ^[1-9][0-9]*$ ]] && [[ $3 =~ ^[0-9a-f]{7,40}$ ]] || return 1
  tmp=$(mktemp "$QD/.qa35-official.XXXXXX") || return 1
  printf 'sha %s\nattempt %s\nverified %s\nend\n' "$3" "$2" "$ts" > "$tmp" || { rm -f "$tmp"; return 1; }
  ln -T -- "$tmp" "$1/OFFICIAL" || { rm -f "$tmp"; return 1; }
  rm -f "$tmp" 2>/dev/null || :                                     # not a required step (the marker is complete already)
  return 0
}
eff_status() {   # the EXIT trap of an attempt (Codex BX3-07): a non-zero exit leaves <attempt>/DRIVER_STATUS (stage, rc, time; best
  # effort, never over an existing one); nothing on exit 0 (the marker is the last step)
  local rc=$1
  [ "$rc" -ne 0 ] || return 0
  [ -n "${EO:-}" ] && [ -d "$EO" ] && [ ! -L "$EO" ] || return 0
  ( set -o noclobber; printf 'stage %s\nrc %s\nwhen %s\n' "${EFF_STAGE:-미확인}" "$rc" "$(date '+%F %T %z' 2>/dev/null || echo 미확인)" > "$EO/DRIVER_STATUS" ) 2>/dev/null || :
}
eff_attempt() {   # one EFF attempt under both locks: host check, qa35 training done, reserve, measure, host check, verify, the final log
  # line, the marker (last); from the reservation on, a non-zero exit leaves DRIVER_STATUS (eff_status; Codex BX3-07)
  local n PS tr trc k mrc TPL=$C/results/flif-v1-qa35-pool.log
  EFF_STAGE=host-before; EO=
  tr=$(cd "$C" && "$PY" -I -B qa35_efficiency.py --host-training 2>&1); trc=$?
  [ $trc -eq 0 ] || { say "STOP: training processes alive on the host (rc $trc; nothing reserved): $(echo $tr | head -c 400)"; exit 1; }
  # Codex BX3-01: the qa35 training of this sha has finished (its pool log holds exactly one ALL DONE line with this sha)
  k=$(grep -cE "^\[qa35 [0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\] ALL DONE sha $SHA \(official reading: results/$OM, results/$SM, results/$OJ\)$" "$TPL" 2>/dev/null)
  [ -f "$TPL" ] && [ ! -L "$TPL" ] && [ "$k" = 1 ] \
    || { say "STOP: the qa35 training of $SHA has not finished (want exactly one 'ALL DONE sha $SHA' line in $TPL, found ${k:-none}; Codex BX3-01; nothing reserved)"; exit 1; }
  EFF_STAGE=reserve
  n=$(eff_next "$C/results") || { say "STOP: attempts: $n"; exit 1; }
  EO=$C/results/flif-v1-qa35-eff-a$n
  mkdir "$EO" || { EO=; say "STOP: attempt folder $C/results/flif-v1-qa35-eff-a$n could not be reserved"; exit 1; }
  trap 'eff_status $?' EXIT
  EFF_STAGE=log-start
  say "eff attempt $n (reserved $EO): tag $TAG = $SHA, GPU $EG ($(nvidia-smi --id="$EG" --query-gpu=name,uuid --format=csv,noheader)), env: $ENV, DATA $DATA, load $(cut -d' ' -f1-3 /proc/loadavg)"
  EFF_STAGE=measure
  (cd "$C" && "$PY" -I -B qa35_efficiency.py --sha "$SHA" --out "$EO" --gpu "$EG" --wait 3600) 2>&1 | tee -a "$PL"
  PS=("${PIPESTATUS[@]}"); mrc=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed (attempt $n not official)"; exit 1; }
  EFF_STAGE=clean-after-measure; clean; head_ok
  EFF_STAGE=measure
  [ "$mrc" -eq 0 ] || { say "eff attempt $n: measurement rc $mrc (not registered; attempt kept, not official), load $(cut -d' ' -f1-3 /proc/loadavg)"; exit "$mrc"; }
  EFF_STAGE=host-after
  tr=$(cd "$C" && "$PY" -I -B qa35_efficiency.py --host-training 2>&1); trc=$?
  [ $trc -eq 0 ] || { say "eff attempt $n: training processes alive after the measurement (rc $trc; attempt kept, not official): $(echo $tr | head -c 400)"; exit 3; }
  EFF_STAGE=verify
  (cd "$C" && "$PY" -I -B qa35_efficiency.py --verify "$EO" --sha "$SHA") 2>&1 | tee -a "$PL"
  PS=("${PIPESTATUS[@]}"); [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed (attempt $n not official)"; exit 1; }
  [ "${PS[0]}" -eq 0 ] || { say "eff attempt $n: --verify rc ${PS[0]} (attempt kept, not official)"; exit 3; }
  EFF_STAGE=clean-after-verify; clean; head_ok
  EFF_STAGE=final-log
  say "eff attempt $n: registered and verified, load $(cut -d' ' -f1-3 /proc/loadavg); $EO/qa35-efficiency.{json,md}; the OFFICIAL marker is the last step"
  EFF_STAGE=marker
  eff_mark "$EO" "$n" "$SHA" || { say "STOP: $EO/OFFICIAL could not be written (attempt $n kept, not official)"; exit 1; }
  exit 0                                                            # nothing after the marker (eff_status does nothing on exit 0)
}
if [ "$MODE" = train ]; then   # Codex BX3-01: the qa35 training starts only when no other training process of this user is alive (qa33 included)
  tr=$(cd "$C" && "$PY" -I -B qa35_efficiency.py --host-training 2>&1); trc=$?
  [ $trc -eq 0 ] || { say "STOP: training processes alive on the host (rc $trc; the qa35 training starts after them; Codex BX3-01): $(echo $tr | head -c 400)"; exit 1; }
fi
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
declare -A DSHA=([5class_mitbih_train_7_187.csv]=211f0902ea83543081575b26f22df9e1815257e3b464760311062ec867358906
                 [5class_mitbih_test_3_187.csv]=39a4b250246133bf8d8c19d020912c52cb3daf44babbaed34dbd69c0654a81e2)
for f in "${!DSHA[@]}"; do
  [ -s "$DATA/$f" ] || { say "STOP: $DATA/$f missing (set DATA)"; exit 1; }
  h=$(sha256sum "$DATA/$f" | cut -d' ' -f1) || { say "STOP: sha256sum $f failed"; exit 1; }
  [ "$h" = "${DSHA[$f]}" ] || { say "STOP: $f sha256 $h is not the registered ${DSHA[$f]}"; exit 1; }
done
NPZ=$C/dataset/shd/shd_bin10ms_1s.npz
WANT_NPZ=91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9
[ -s "$NPZ" ] || { say "STOP: $NPZ missing"; exit 1; }
[ "$(sha256sum "$NPZ" | cut -d' ' -f1)" = "$WANT_NPZ" ] || { say "STOP: $NPZ sha256 differs from the checked file"; exit 1; }
clean; head_ok
SHA=$(git rev-parse --short HEAD) || { say "STOP: git rev-parse failed"; exit 1; }
ENV="$("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
if [ "$MODE" = eff ]; then eff_attempt; fi                     # exits (0 = official, 1 = stopped, 2 / 3 = not official)
[ -s "$SMOKE" ] || { say "STOP: committed smoke rows $SMOKE missing (SHD gate reference)"; exit 1; }
for s in $GM $MT $SG $SM $OM $OJ; do
  [ -e "$C/results/$s" ] && { say "STOP: classification/results/$s exists"; exit 1; }
  [ -e "$C/log/$s" ] && { say "STOP: classification/log/$s exists (earlier run artifacts)"; exit 1; }
done
for w in "$WS" "$WM" "$WL" "$RE"; do [ -e "$w" ] && { say "STOP: $w exists"; exit 1; }; done
res_ok() {   # res_ok <slots csv>: 0 = enough, 1 = a shortage, 2 = a query failed (Codex BX-17: never read as a shortage); prints why
  local g fm ma fa nc; declare -A NS=(); local GL; IFS=',' read -ra GL <<< "$1"; for g in "${GL[@]}"; do NS[$g]=$(( ${NS[$g]:-0} + 1 )); done
  for g in "${!NS[@]}"; do
    fm=$(set -o pipefail; nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ') \
      && [[ $fm =~ ^[0-9]+$ ]] || { echo "nvidia-smi gpu $g failed ($fm)"; return 2; }
    [ "$fm" -ge $(( ${NS[$g]} * 4000 )) ] || { echo "GPU $g free $fm MiB < ${NS[$g]} slots x 4,000 MiB"; return 1; }
  done
  ma=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo) && [[ $ma =~ ^[0-9]+$ ]] || { echo "MemAvailable query failed"; return 2; }
  [ "$ma" -ge 64 ] || { echo "host MemAvailable ${ma} GiB < 64"; return 1; }
  fa=$(set -o pipefail; df -P -k "$C" | awk 'NR == 2 {print int($4 / 1048576)}') && [[ $fa =~ ^[0-9]+$ ]] || { echo "df query failed"; return 2; }
  [ "$fa" -ge 20 ] || { echo "free space ${fa} GiB < 20 at $C"; return 1; }
  nc=$(nproc) && [[ $nc =~ ^[0-9]+$ ]] || { echo "nproc failed"; return 2; }
  [ "$nc" -ge $(( ${#GL[@]} * 4 )) ] || { echo "$nc CPUs < 4 x ${#GL[@]} slots"; return 1; }
  echo "GPU free MiB $(for g in $(echo "${!NS[@]}" | tr ' ' '\n' | sort); do printf '%s:%s ' "$g" "$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"; done)(slots ${#GL[@]}), MemAvailable ${ma} GiB, free ${fa} GiB, CPUs $nc"
}
m20=$(res_ok "$R20"); r20=$?
m16=$(res_ok "$R16"); r16=$?
[ $r20 -eq 2 ] || [ $r16 -eq 2 ] && { say "STOP: resource query failed (R20: $m20; R16: $m16)"; exit 1; }
case $GPUS in
  "$R20") [ $r20 -eq 0 ] || { say "STOP: resources for R20: $m20 (R16 is allowed only in this case; or wait)"; exit 1; }
          say "resources (R20): $m20" ;;
  "$R16") [ $r20 -ne 0 ] || { say "STOP: R20 passes the resource check ($m20): R20 is the registered first choice"; exit 1; }
          [ $r16 -eq 0 ] || { say "STOP: resources for R16: $m16 (R8 is allowed only in this case; or wait)"; exit 1; }
          say "resources: R20 fails ($m20); R16: $m16" ;;
  *)      [ $r20 -ne 0 ] && [ $r16 -ne 0 ] || { say "STOP: R20 / R16 pass the resource check: the larger list is the registered choice"; exit 1; }
          m8=$(res_ok "$R8") || { say "STOP: resources for R8 (or the query failed): $m8"; exit 1; }
          say "resources: R20 fails ($m20), R16 fails ($m16); R8: $m8" ;;
esac
say "tag $TAG = $SHA; MIT-BIH data = the registered pins, SHD npz $WANT_NPZ; env: $ENV"
# the syops / energy code the runs use (version and sha256 of its source files; recorded, not compared)
say "energy code: $(cd "$C" && "$PY" -I -B -c 'import hashlib, os, sys; sys.path.insert(0, "."); import syops, energy, rhythm_eval
fs = [energy.__file__, rhythm_eval.__file__] + sorted(os.path.join(dp, f) for dp, _, ff in os.walk(os.path.dirname(syops.__file__)) for f in ff if f.endswith(".py"))
import importlib.metadata as im; print("syops", im.version("syops"), os.path.dirname(syops.__file__), "files", len(fs), "sha256 of the sorted file hashes",
      hashlib.sha256("".join(hashlib.sha256(open(f, "rb").read()).hexdigest() + " " + os.path.basename(f) + "\n" for f in fs).encode()).hexdigest())' 2>&1 | tail -1)"
(cd "$C" && "$PY" -I -B summarize_qa35_mitbih.py --precheck --sha "$SHA" --data "$DATA") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: MIT-BIH precheck failed"; exit 1; }
(cd "$C" && "$PY" -I -B summarize_qa35_shd.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: SHD precheck failed"; exit 1; }
for st in 1 2; do
  Q=$QD/qa35-s$st-$TS.txt; W=$( [ $st = 1 ] && echo 2 || echo 20 ); JST=$C/results/flif-v1-qa35-jobs-s$st.txt
  POUT=$C/results/flif-v1-qa35-stage$st.log
  [ -e "$JST" ] || [ -e "$POUT" ] && { say "STOP: $JST / $POUT exists"; exit 1; }
  queue $st "$Q" || { say "STOP: stage $st queue"; exit 1; }
  N=$(grep -c . "$Q"); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  ( set -o noclobber; cat "$Q" > "$Q.registered" ) || { say "STOP: $Q.registered exists or cannot be written"; exit 1; }
  SU=$( [ $st = 1 ] && echo "$GM:1 $SG:1" || echo "$SM:10 $MT:10" )
  for x in $SU; do s=${x%%:*}
    mkdir "$C/results/$s" && ( set -o noclobber; : > "$C/results/$s/raw.txt" ) || { say "STOP: results/$s/raw.txt could not be created exclusively"; exit 1; }
  done
  clean; head_ok
  say "stage $st start: $N jobs, gpu slots $GPUS, sha $SHA, DATA $DATA"
  pool "$Q" "$JST" "$GPUS" 2>&1 | tee "$POUT" | tee -a "$PL" > /dev/null
  PS=("${PIPESTATUS[@]}")
  clean; head_ok
  nd=$(awk '$1 == "0"' "$JST" | wc -l); nf=$(awk '$1 != "0"' "$JST" | wc -l)
  once=$(cmp -s <(cut -d' ' -f2- "$JST" | sort) <(sort "$Q.registered") && echo yes || echo no)
  bad=0; msg=""
  for x in $SU; do s=${x%%:*}; w=${x##*:}; RAW=$C/results/$s/raw.txt
    nr=$(grep -c '^RESULT' "$RAW"); nk=$(grep -vc '^RESULT' "$RAW"); msg="$msg $s RESULT $nr / $w, other lines $nk;"
    [ "$nr" -eq "$w" ] && [ "$nk" -eq 0 ] || bad=1
  done
  if [ "${PS[0]}" -ne 0 ] || [ "${PS[1]}" -ne 0 ] || [ "${PS[2]}" -ne 0 ] || [ "$nd" -ne "$W" ] || [ "$nf" -ne 0 ] || [ "$once" != yes ] \
     || [ "$bad" -ne 0 ]; then
    say "STOP: stage $st pool / tee rc ${PS[*]}, jobs ok $nd / $W, failed $nf, each job once: $once,$msg"; exit 1
  fi
  say "stage $st done:$msg"
  if [ $st = 1 ]; then
    (cd "$C" && "$PY" -I -B summarize_qa35_mitbih.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
    PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: MIT-BIH reproduction gate failed (rc ${PS[*]}), nothing else runs"; exit 1; }
    (cd "$C" && "$PY" -I -B summarize_qa35_shd.py --gate --raw "results/$SG/raw.txt" --ref "$SMOKE" --sha "$SHA" --gate_log_root "log/$SG" --npz "dataset/shd/shd_bin10ms_1s.npz") 2>&1 | tee -a "$PL"
    PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: SHD reproduction gate failed (rc ${PS[*]}), nothing else runs"; exit 1; }
    clean; head_ok
    m2=$(res_ok "$GPUS") || { say "STOP: resources before stage 2: $m2"; exit 1; }
    say "resources before stage 2: $m2"
  else                                                     # the weight files and the SHD runs' own hash records right after training
    ( set -o noclobber; cd "$C" && find "log/$SG" "log/$SM" -type f \( -name '*.pt' -o -name '*.pth' -o -name run_hashes.sha256 \) -print0 \
        | sort -z | xargs -0 sha256sum > "$WS" ) || { say "STOP: weight list $WS could not be written"; exit 1; }
    ( set -o noclobber; cd "$C" && find "log/$GM" "log/$MT" -type f \( -name '*.pt' -o -name '*.pth' -o -path '*/log/best_log_0.csv' \
        -o -path '*/log/final+result.csv' -o -path '*/log/neuron_energy.csv' \) -print0 \
        | sort -z | xargs -0 sha256sum > "$WM" ) || { say "STOP: weight list $WM could not be written"; exit 1; }
    nws=$(grep -c . "$WS"); nwm=$(grep -c . "$WM"); say "weight lists: SHD $nws files -> $WS; MIT-BIH $nwm files -> $WM"
    [ "$nws" -eq 44 ] || { say "STOP: SHD weight list has $nws files (want 44: 11 SHD runs x (3 weight files + run_hashes.sha256))"; exit 1; }
    [ "$nwm" -eq 55 ] || { say "STOP: MIT-BIH weight list has $nwm files (want 55: 11 MIT-BIH runs x (config.pt, best+model.pt, 3 log CSV))"; exit 1; }
    # Codex BX-06: the exact file set per run folder (11 folders, each with exactly its registered files)
    for x in "$WS:model_state/best+model.pt model_state/checkpoint.pth model_state/config.pt log/run_hashes.sha256" \
             "$WM:log/best_log_0.csv log/final+result.csv log/neuron_energy.csv model_state/best+model.pt model_state/config.pt"; do
      w=${x%%:*}; want=$(echo ${x#*:} | tr ' ' '\n' | LC_ALL=C sort | tr '\n' ' ')
      bad=$(cut -c67- "$w" | sed -E 's#^(.*)/(model_state|log)/([^/]+)$#\1 \2/\3#' | LC_ALL=C sort | awk -v want="$want" '
              NF != 2 { print "unparsed: " $0; next }
              { f[$1] = f[$1] $2 " "; n[$1]++ }
              END { k = 0; for (d in f) { k++; if (f[d] != want) print d ": " f[d] }; if (k != 11) print k " run folders (want 11)" }')
      [ -z "$bad" ] || { say "STOP: $w: not the registered file set: $(echo "$bad" | head -c 400)"; exit 1; }
    done
    # Codex BX2-04: the MIT-BIH list written now = the hashes taken at each run's end (the same 55 lines)
    nre=$(grep -c . "$RE" 2>/dev/null); [ "$nre" = 55 ] || { say "STOP: run-end list $RE has ${nre:-no} lines (want 55)"; exit 1; }
    cmp -s <(LC_ALL=C sort "$WM") <(LC_ALL=C sort "$RE") || { say "STOP: a MIT-BIH run file changed between its run end ($RE) and the end of stage 2 ($WM)"; exit 1; }
    ( set -o noclobber; cd "$C/results" && sha256sum "$(basename "$WS")" "$(basename "$WM")" "$(basename "$RE")" > "$WL" ) || { say "STOP: $WL could not be written"; exit 1; }
    WLC=$(cat "$WL") && [ "$(cut -c67- "$WL" | tr '\n' ' ')" = "$(basename "$WS") $(basename "$WM") $(basename "$RE") " ] \
      || { say "STOP: $WL is not the 3 list lines"; exit 1; }                # Codex BX2-06: kept in memory, compared at every re-check
    say "weight lists: exact file sets checked; the MIT-BIH list = its run-end hashes; list hashes -> $WL"
  fi
done
lists_ok() {   # lists_ok <when>: the list of lists = its remembered content (Codex BX2-06), the three lists unchanged (their own hashes)
  # and every listed file unchanged (sha256sum --strict -c)
  local w
  [ "$(cat "$WL" 2>/dev/null)" = "$WLC" ] || { say "STOP: $WL differs from the content written after stage 2 ($1)"; exit 1; }
  (cd "$C/results" && sha256sum --strict --quiet -c "$(basename "$WL")") 2>&1 | tee -a "$PL"
  PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: a weight list changed ($1; rc ${PS[*]})"; exit 1; }
  for w in "$WS" "$WM" "$RE"; do
    (cd "$C" && sha256sum --strict --quiet -c "results/$(basename "$w")") 2>&1 | tee -a "$PL"
    PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: a file of $w changed ($1; rc ${PS[*]})"; exit 1; }
  done
}
lists_ok "before the judges"
(cd "$C" && "$PY" -I -B summarize_qa35_mitbih.py --sha "$SHA") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); RM_RC=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
clean; head_ok; lists_ok "after the MIT-BIH judge"
(cd "$C" && "$PY" -I -B summarize_qa35_shd.py --raw "results/$SM/raw.txt" --sha "$SHA" --out "results/$SM" \
   --npz "dataset/shd/shd_bin10ms_1s.npz" --log_root "log/$SM" --gate_raw "results/$SG/raw.txt" --ref "$SMOKE" \
   --weights "results/$(basename "$WS")") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); RS_RC=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
clean; head_ok; lists_ok "after the SHD judge"
JRC=1
if [ "$RM_RC" -eq 0 ] && [ "$RS_RC" -eq 0 ]; then
  (cd "$C" && "$PY" -I -B summarize_qa35.py --mitbih "results/$OM/$OM-decision.json" --shd "results/$SM/decision.json" \
     --shd-raw "results/$SM/raw.txt" --shd-gate-raw "results/$SG/raw.txt" --shd-weights "results/$(basename "$WS")" --shd-ref "$SMOKE" \
     --npz "dataset/shd/shd_bin10ms_1s.npz" --log_root "log/$SM" --mitbih-weights "results/$(basename "$WM")" \
     --mitbih-runend "results/$(basename "$RE")" --weight-lists "results/$(basename "$WL")" --sha "$SHA" --out "results/$OJ") 2>&1 | tee -a "$PL"
  PS=("${PIPESTATUS[@]}"); JRC=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
fi
clean; head_ok; lists_ok "after the joint judge"
say "judges rc: MIT-BIH $RM_RC, SHD $RS_RC, joint $JRC; summaries results/$OM, results/$SM, results/$OJ; the three weight lists (SHD, MIT-BIH, MIT-BIH run end) and their list re-checked"
# the official reading = this run's judge outputs with every judge rc 0 and the weight lists re-checked after them ("ALL DONE")
[ "$RM_RC" -eq 0 ] && [ "$RS_RC" -eq 0 ] && [ "$JRC" -eq 0 ] && say "ALL DONE sha $SHA (official reading: results/$OM, results/$SM, results/$OJ)"
R=$RM_RC; [ "$RS_RC" -gt "$R" ] && R=$RS_RC; [ "$JRC" -gt "$R" ] && R=$JRC
exit "$R"
