#!/usr/bin/env bash
# MODI 2026-12-23 (qa31 / E33; to be pre-registered in docs/MODI_PROJECT_LOG.md): the dendrite proposal stage 1 (user request 12-23
# "dendrite 제안의 1단계(Q0 / Q1 / Q2, MIT-BIH + SHD, 각 5 seed, 30 run)를 사전 등록"): the query readout of the pop LIF memd query model F,
# the soma kept at the three Neocortex sites, every other part unchanged:
#   Q0 q = BN(Linear(D, D)(the last layer's reset-before soma membrane))            MIT-BIH rd_pop_lif_memd_q0 / SHD COND=Q0
#   Q1 q = BN(Linear(4D, D)(the last layer's 4 branch states, branch-major))       MIT-BIH rd_pop_lif_memd_q1 / SHD COND=Q1
#   Q2 q = LIF_q(Q1's query over the T_h steps)  (spikes)                         MIT-BIH rd_pop_lif_memd_q2 / SHD COND=Q2
# F, L, Qs, D are stored rows (not retrained). Nothing else is trained.
#   precheck  MIT-BIH data sha256 = the registered pins; SHD npz sha256; summarize_qa31_mitbih.py --precheck (stored rows: seeds, sha,
#             content hash; config manifest; code at HEAD = BASE_SHA + the registered training files with the reviewed contents +
#             the registered non-training files); summarize_qa31_shd.py --precheck (stored qa30 rows: file hash, row checks)
#   stage 1   two gates in one pool (2 runs): MIT-BIH rd_pop_lif_memd seed 42, 30 epochs (suite flif-v1-mitbih-qa31-repro; = the
#             stored row in every field but time_s / sha / dir, run files too: summarize_qa31_mitbih.py --gate-only) and SHD F seed 42,
#             EPOCHS=1 (suite flif-v1-shd-qa31-gate; = the committed qa30 smoke row in the 35 fields other than time_s / sha / dir:
#             summarize_qa31_shd.py --gate); either failing stops before stage 2
#   stage 2   30 runs in one pool: SHD Q0 / Q1 / Q2 x seeds 42 7 2026 123 1024 (suite flif-v1-shd-qa31) first (the longer runs), then
#             MIT-BIH rd_pop_lif_memd_q0 / _q1 / _q2 x the same seeds (suite flif-v1-mitbih-qa31t)
#   weights   right after stage 2: sha256 of every .pt / .pth of the four suites -> results/flif-v1-qa31-weights.sha256 (Codex BN P2-1)
#   judges    summarize_qa31_mitbih.py -> results/flif-v1-qa31-mitbih/; summarize_qa31_shd.py (gate re-checked) -> results/flif-v1-shd-qa31/;
#             summarize_qa31.py (re-runs both judges with every check on, requires the decision files = the recomputation and the
#             weight list; the joint stage-2 direction label) -> results/flif-v1-qa31/; then sha256sum -c of the weight list
# usage (from NSMT/ of a clean detached worktree at the pre-registration tag):
#   tmux new-session -d -s flif_qa31 "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/classification/scripts/qa31_driver.sh <gpu slots csv>"
#   <gpu slots csv>: one pool worker per entry; registered lists (Codex BN P2-9): R20 = 0,1,2,3 x 5 (5 per GPU) if the resource check
#   passes for it, else R16 = 0,1,2,3 x 4; nothing else is accepted. Resource check before stage 1: free memory of every used GPU >=
#   4,000 MiB per slot on it (smoke: 4 jobs on one GPU peaked at 12,922 MiB), host MemAvailable >= 64 GiB, free space of the worktree's
#   file system >= 20 GiB, CPUs >= 4 per slot. QONLY=<new file> STAGE=1|2: only write that stage's queue to <file>
#   (check_qa31_cmd.sh) and exit.
# Lock scope: scripts/queues/qa31-driver.lock of this worktree (a second driver in the same worktree); the registered run uses one
# clean worktree at the tag. Failure rule (fixed before any result, Codex BN P2-9): any STOP ends the driver; nothing is re-run
# automatically; a re-run needs a new dated log entry stating why, and new suite folders (an existing results / log folder stops).
# Fail-closed (exit 1 = stopped before the judges; otherwise the largest judge exit code): a second driver (lock), an existing result /
# log folder or queue file, a git command that fails, HEAD other than the tag commit before / after every stage, tracked or untracked
# code that differs from it, a job with a non-zero exit or not run exactly once, a RESULT count other than the queue or any other line
# in a raw.txt, a failed gate, a failed tee or log write, a failed dequeue (the job is not run), any worker's non-zero exit, a weight
# file that changes after stage 2. The pool is qa30's own with these checks (per-job exit codes; scripts/gpu_pool2.sh always prints rc 0).
set -u -o pipefail
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
TAG=exp/nsmt-flif-neo-20261224-qa31-prereg
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
C=$PWD/nsmt_flif_v1/classification; QD=$C/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh; RS=nsmt_flif_v1/classification/scripts/run_shd_qa30.sh
GM=flif-v1-mitbih-qa31-repro; MT=flif-v1-mitbih-qa31t; SG=flif-v1-shd-qa31-gate; SM=flif-v1-shd-qa31
OM=flif-v1-qa31-mitbih; OJ=flif-v1-qa31
SMOKE=$C/results/flif-v1-shd-qa30-smoke/raw.txt
SEEDS="42 7 2026 123 1024"
queue() {   # queue <stage> <new file>
  case $1 in 1|2) ;; *) echo "STAGE: 1 or 2"; return 1 ;; esac
  ( set -o noclobber; : > "$2" ) 2>/dev/null || { echo "queue file $2 exists or cannot be created"; return 1; }
  local s c
  case $1 in
    1) { echo "COND=rd_pop_lif_memd SUITE=$GM bash $RM 42"; echo "COND=F EPOCHS=1 SUITE=$SG bash $RS 42"; } >> "$2" ;;
    2) { for s in $SEEDS; do for c in Q1 Q2 Q0; do echo "COND=$c SUITE=$SM bash $RS $s"; done; done
         for s in $SEEDS; do for c in q1 q2 q0; do echo "COND=rd_pop_lif_memd_$c SUITE=$MT bash $RM $s"; done; done; } >> "$2" ;;
  esac
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit $?; fi
GPUS=${1:?gpu slots csv: the registered R20 or R16}
R20=0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3; R16=0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3
[ "$GPUS" = "$R20" ] || [ "$GPUS" = "$R16" ] || { echo "gpu slots: the registered R20 ($R20) or R16 ($R16) only"; exit 1; }
mkdir -p "$QD" "$C/results" || exit 1
exec 8>"$QD/qa31-driver.lock" || { echo "STOP: lock file"; exit 1; }
flock -n 8 || { echo "STOP: another qa31 driver holds $QD/qa31-driver.lock"; exit 1; }
PL=$C/results/flif-v1-qa31-pool.log
say() { echo "[qa31 $(date '+%F %T')] $*" | tee -a "$PL" || { echo "STOP: cannot write $PL" >&2; exit 1; }; }
pool() {   # pool <queue> <status file> <gpu csv>: one worker per slot; each job's exit code -> <status file> ("<rc> <job>") (= qa30)
  local q=$1 st=$2 g pids=() GA
  ( set -o noclobber; : > "$st" ) && : > "$q.lock" || return 1
  IFS=',' read -ra GA <<< "$3"
  for g in "${GA[@]}"; do
    ( while :; do
        # dequeue under the lock; a failed lock / read / delete returns non-zero and the job is not run (Codex BN P2-8)
        job=$( { flock 9 || exit 3; [ -r "$q" ] || exit 3; n=$(grep -nvE '^[[:space:]]*(#|$)' "$q" | head -1 | cut -d: -f1 || :)
                 [ -n "$n" ] || exit 0
                 line=$(sed -n "${n}p" "$q") && [ -n "$line" ] || exit 3
                 sed -i "${n}d" "$q" || exit 3
                 printf '%s\n' "$line"; } 9<"$q.lock" ); drc=$?
        if [ $drc -ne 0 ]; then echo "[pool gpu$g $(date +%H:%M:%S)] DEQUEUE FAILED (rc=$drc); worker stops"; exit 3; fi
        [ -n "$job" ] || break
        echo "[pool gpu$g $(date +%H:%M:%S)] START  $job"
        ( eval "$job $g" ) </dev/null; rc=$?
        echo "[pool gpu$g $(date +%H:%M:%S)] DONE(rc=$rc)  $job"
        ( flock 9 && echo "$rc $job" >> "$st" ) 9<"$q.lock" || { echo "[pool gpu$g] STATUS WRITE FAILED: $job"; exit 4; }
      done ) & pids+=($!)
  done
  local p bad=0
  for p in "${pids[@]}"; do wait "$p" || bad=1; done                 # every worker's exit status (Codex BN P2-8)
  return $bad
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
[ -s "$SMOKE" ] || { say "STOP: committed smoke rows $SMOKE missing (SHD gate reference)"; exit 1; }
for s in $GM $MT $SG $SM $OM $OJ; do
  [ -e "$C/results/$s" ] && { say "STOP: classification/results/$s exists"; exit 1; }
  [ -e "$C/log/$s" ] && { say "STOP: classification/log/$s exists (earlier run artifacts)"; exit 1; }
done
clean; head_ok
# resources (Codex BN P2-9): per GPU free memory >= 4,000 MiB x its slots; host RAM; worktree file system; CPUs
declare -A NS=(); IFS=',' read -ra GL <<< "$GPUS"; for g in "${GL[@]}"; do NS[$g]=$(( ${NS[$g]:-0} + 1 )); done
for g in "${!NS[@]}"; do
  fm=$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ') || { say "STOP: nvidia-smi gpu $g failed"; exit 1; }
  [[ $fm =~ ^[0-9]+$ ]] && [ "$fm" -ge $(( ${NS[$g]} * 4000 )) ] || { say "STOP: GPU $g free $fm MiB < ${NS[$g]} slots x 4,000 MiB (use R16 or wait)"; exit 1; }
done
ma=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo); [ "${ma:-0}" -ge 64 ] || { say "STOP: host MemAvailable ${ma} GiB < 64"; exit 1; }
fa=$(df -P -k "$C" | awk 'NR == 2 {print int($4 / 1048576)}'); [ "${fa:-0}" -ge 20 ] || { say "STOP: free space ${fa} GiB < 20 at $C"; exit 1; }
nc=$(nproc); [ "$nc" -ge $(( ${#GL[@]} * 4 )) ] || { say "STOP: $nc CPUs < 4 x ${#GL[@]} slots"; exit 1; }
say "resources: GPU free MiB $(for g in $(echo "${!NS[@]}" | tr ' ' '\n' | sort); do printf '%s:%s ' "$g" "$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"; done)(slots ${#GL[@]}), MemAvailable ${ma} GiB, free ${fa} GiB, CPUs $nc"
SHA=$(git rev-parse --short HEAD) || { say "STOP: git rev-parse failed"; exit 1; }
say "tag $TAG = $SHA; MIT-BIH data = the registered pins, SHD npz $WANT_NPZ; env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$C" && "$PY" -I -B summarize_qa31_mitbih.py --precheck --sha "$SHA" --data "$DATA") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: MIT-BIH precheck failed"; exit 1; }
(cd "$C" && "$PY" -I -B summarize_qa31_shd.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: SHD precheck failed"; exit 1; }
for st in 1 2; do
  Q=$QD/qa31-s$st-$TS.txt; W=$( [ $st = 1 ] && echo 2 || echo 30 ); JST=$C/results/flif-v1-qa31-jobs-s$st.txt
  POUT=$C/results/flif-v1-qa31-stage$st.log
  [ -e "$JST" ] || [ -e "$POUT" ] && { say "STOP: $JST / $POUT exists"; exit 1; }
  queue $st "$Q" || { say "STOP: stage $st queue"; exit 1; }
  N=$(grep -c . "$Q"); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  ( set -o noclobber; cat "$Q" > "$Q.registered" ) || { say "STOP: $Q.registered exists or cannot be written"; exit 1; }
  SU=$( [ $st = 1 ] && echo "$GM:1 $SG:1" || echo "$SM:15 $MT:15" )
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
  if [ $st = 2 ]; then                                     # Codex BN P2-1: the weight files as they are right after training
    WL=$C/results/flif-v1-qa31-weights.sha256
    ( set -o noclobber; cd "$C" && find "log/$GM" "log/$MT" "log/$SG" "log/$SM" -type f \( -name '*.pt' -o -name '*.pth' \) -print0 \
        | sort -z | xargs -0 sha256sum > "$WL" ) || { say "STOP: weight list $WL could not be written"; exit 1; }
    nw=$(grep -c . "$WL"); say "weight list: $nw files -> $WL"
    [ "$nw" -eq 80 ] || { say "STOP: weight list has $nw files (want 80: 16 MIT-BIH runs x 2 + 16 SHD runs x 3)"; exit 1; }
  fi
  if [ $st = 1 ]; then
    (cd "$C" && "$PY" -I -B summarize_qa31_mitbih.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
    PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: MIT-BIH reproduction gate failed (rc ${PS[*]}), nothing else runs"; exit 1; }
    (cd "$C" && "$PY" -I -B summarize_qa31_shd.py --gate --raw "results/$SG/raw.txt" --ref "$SMOKE" --sha "$SHA") 2>&1 | tee -a "$PL"
    PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: SHD reproduction gate failed (rc ${PS[*]}), nothing else runs"; exit 1; }
    clean; head_ok
  fi
done
(cd "$C" && "$PY" -I -B summarize_qa31_mitbih.py --sha "$SHA") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); RM_RC=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
clean; head_ok
(cd "$C" && "$PY" -I -B summarize_qa31_shd.py --raw "results/$SM/raw.txt" --sha "$SHA" --out "results/$SM" \
   --npz "dataset/shd/shd_bin10ms_1s.npz" --log_root "log/$SM" --gate_raw "results/$SG/raw.txt" --ref "$SMOKE") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); RS_RC=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
clean; head_ok
JRC=1
if [ "$RM_RC" -eq 0 ] && [ "$RS_RC" -eq 0 ]; then
  (cd "$C" && "$PY" -I -B summarize_qa31.py --mitbih "results/$OM/$OM-decision.json" --shd "results/$SM/decision.json" \
     --shd-raw "results/$SM/raw.txt" --shd-gate-raw "results/$SG/raw.txt" --shd-ref "$SMOKE" --npz "dataset/shd/shd_bin10ms_1s.npz" \
     --log_root "log/$SM" --weights "results/flif-v1-qa31-weights.sha256" --sha "$SHA" --out "results/$OJ") 2>&1 | tee -a "$PL"
  PS=("${PIPESTATUS[@]}"); JRC=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
fi
clean; head_ok
(cd "$C" && sha256sum -c --quiet "results/flif-v1-qa31-weights.sha256") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: a weight file changed after stage 2 (rc ${PS[*]})"; exit 1; }
say "judges rc: MIT-BIH $RM_RC, SHD $RS_RC, joint $JRC; summaries results/$OM, results/$SM, results/$OJ; weight list re-checked"
[ "$RM_RC" -eq 0 ] && [ "$RS_RC" -eq 0 ] && [ "$JRC" -eq 0 ] && say "ALL DONE"
R=$RM_RC; [ "$RS_RC" -gt "$R" ] && R=$RS_RC; [ "$JRC" -gt "$R" ] && R=$JRC
exit "$R"
