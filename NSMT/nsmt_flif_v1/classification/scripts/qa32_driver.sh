#!/usr/bin/env bash
# MODI 2026-12-24 (qa32 / E34; pre-registered in docs/MODI_PROJECT_LOG.md): keys from the Neocortex membrane (user request 12-24 item 3
# "지난번에 제안한 key = membrane 실험: SpikeWeave처럼 Q와 K 둘 다 기억에서 만드는 graded 판이라, F가 그보다 싸고 정확도가 같으면 ①의 근거가 됩니다.
# => 진행"): the attention keys of the pop LIF memd query model F come from the soma membrane its direct query reads, SHD only:
#   Km  k = BN(k_linear(m)) once per token, copied to the T_h steps (graded)          SHD COND=Km  (--neo_key_mem graded)
#   Kms k = k_lif(the T_h copies of BN(k_linear(m))) (spikes)                         SHD COND=Kms (--neo_key_mem lif)
# F (stored qa30 rows) is not retrained; nothing else is trained.
#   precheck  SHD npz sha256; summarize_qa32_shd.py --precheck (stored qa30 / qa31 rows and the qa30 decision file: hashes and row checks;
#             config manifest; code at HEAD = BASE_SHA + the registered training files with the reviewed contents + the registered
#             non-training files)
#   stage 1   the gate (1 run): SHD F seed 42, EPOCHS=1 (suite flif-v1-shd-qa32-gate; = the committed qa30 smoke row in the 35 fields other
#             than time_s / sha / dir: summarize_qa32_shd.py --gate); a failure stops before stage 2
#   stage 2   10 runs in one pool: SHD Km / Kms x seeds 42 7 2026 123 1024 (suite flif-v1-shd-qa32)
#   weights   right after stage 2: sha256 of every .pt / .pth and run_hashes.sha256 of the two suites -> results/flif-v1-qa32-weights.sha256
#             (44 files = 11 runs x (config.pt, checkpoint.pth, best+model.pt, log/run_hashes.sha256); Codex BQ P1-4)
#   judge     summarize_qa32_shd.py (code check, gate re-checked, artifacts, weight list) -> results/flif-v1-shd-qa32/; then sha256sum -c of
#             the weight list
# usage (from NSMT/ of a clean detached worktree at the pre-registration tag):
#   tmux new-session -d -s flif_qa32 "bash nsmt_flif_v1/classification/scripts/qa32_driver.sh <gpu slots csv>"
#   <gpu slots csv>: one pool worker per entry; registered lists: R10 = 0,1,2,3,0,1,2,3,0,1 (every stage-2 job at once) if the resource
#   check passes for it, else R8 = 0,1,2,3 x 2; nothing else is accepted. Resource check before stage 1: free memory of every used GPU >=
#   4,000 MiB per slot on it (smoke: one Km / Kms job per GPU peaked at 3,063 MiB), host MemAvailable >= 64 GiB, free space of the
#   worktree's file system >= 20 GiB, CPUs >= 4 per slot. QONLY=<new file> STAGE=1|2: only write that stage's queue to <file>
#   (check_qa32_cmd.sh) and exit.
# Lock scope: scripts/queues/qa32-driver.lock of this worktree (a second driver in the same worktree); the registered run uses one
# clean worktree at the tag. Failure rule (fixed before any result): any STOP ends the driver; nothing is re-run automatically; a
# re-run needs a new dated log entry stating why, and new suite folders (an existing results / log folder stops).
# Fail-closed (exit 1 = stopped before the judge; otherwise the judge's exit code): a second driver (lock), an existing result / log
# folder or queue file, a git command that fails, HEAD other than the tag commit before / after every stage, tracked or untracked code
# that differs from it, a job with a non-zero exit or not run exactly once, a RESULT count other than the queue or any other line in a
# raw.txt, a failed gate, a failed tee or log write, a failed dequeue (the job is not run), any worker's non-zero exit, a weight list
# other than 44 files, a weight file that changes after stage 2. The pool is qa31's (per-job exit codes; scripts/gpu_pool2.sh always
# prints rc 0).
set -u -o pipefail
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
TAG=exp/nsmt-flif-neo-20261224-qa32-prereg
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
C=$PWD/nsmt_flif_v1/classification; QD=$C/scripts/queues; TS=$(date +%Y%m%d)
RS=nsmt_flif_v1/classification/scripts/run_shd_qa30.sh
SG=flif-v1-shd-qa32-gate; SM=flif-v1-shd-qa32
SMOKE=$C/results/flif-v1-shd-qa30-smoke/raw.txt
SEEDS="42 7 2026 123 1024"
queue() {   # queue <stage> <new file>
  case $1 in 1|2) ;; *) echo "STAGE: 1 or 2"; return 1 ;; esac
  ( set -o noclobber; : > "$2" ) 2>/dev/null || { echo "queue file $2 exists or cannot be created"; return 1; }
  local s c
  case $1 in
    1) echo "COND=F EPOCHS=1 SUITE=$SG bash $RS 42" >> "$2" ;;
    2) for s in $SEEDS; do for c in Km Kms; do echo "COND=$c SUITE=$SM bash $RS $s"; done; done >> "$2" ;;
  esac
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit $?; fi
GPUS=${1:?gpu slots csv: the registered R10 or R8}
R10=0,1,2,3,0,1,2,3,0,1; R8=0,1,2,3,0,1,2,3
[ "$GPUS" = "$R10" ] || [ "$GPUS" = "$R8" ] || { echo "gpu slots: the registered R10 ($R10) or R8 ($R8) only"; exit 1; }
mkdir -p "$QD" "$C/results" || exit 1
exec 8>"$QD/qa32-driver.lock" || { echo "STOP: lock file"; exit 1; }
flock -n 8 || { echo "STOP: another qa32 driver holds $QD/qa32-driver.lock"; exit 1; }
PL=$C/results/flif-v1-qa32-pool.log
say() { echo "[qa32 $(date '+%F %T')] $*" | tee -a "$PL" || { echo "STOP: cannot write $PL" >&2; exit 1; }; }
pool() {   # pool <queue> <status file> <gpu csv>: one worker per slot; each job's exit code -> <status file> ("<rc> <job>") (= qa31)
  local q=$1 st=$2 g pids=() GA
  ( set -o noclobber; : > "$st" ) && : > "$q.lock" || return 1
  IFS=',' read -ra GA <<< "$3"
  for g in "${GA[@]}"; do
    ( while :; do
        # dequeue under the lock; a failed lock / read / delete returns non-zero and the job is not run
        # Codex BQ P2-7: grep exit 1 (no job line left) = the normal empty queue; exit 2 (read error) or a bad line number = failure
        job=$( { flock 9 || exit 3; [ -r "$q" ] || exit 3; ls_=$(grep -nvE '^[[:space:]]*(#|$)' "$q"); grc=$?
                 [ $grc -eq 1 ] && exit 0
                 [ $grc -eq 0 ] || exit 3
                 n=${ls_%%:*}; [[ $n =~ ^[1-9][0-9]*$ ]] || exit 3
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
  for p in "${pids[@]}"; do wait "$p" || bad=1; done                 # every worker's exit status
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
  # Codex BQ P2-7: untracked executable / code files anywhere below nsmt_flif_v1 and scripts (results, log, queues and ignored
  # folders included; = the extensions the command check refuses there)
  u=$(git ls-files --others -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'nsmt_flif_v1/*.bash' 'nsmt_flif_v1/*.so' 'nsmt_flif_v1/*.pyc' \
      'nsmt_flif_v1/*.ipynb' 'scripts/*.py' 'scripts/*.sh' 'scripts/*.bash' 'scripts/*.so' 'scripts/*.pyc' 'scripts/*.ipynb') \
    || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u | head -c 300)"; exit 1; }
}
NPZ=$C/dataset/shd/shd_bin10ms_1s.npz
WANT_NPZ=91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9
[ -s "$NPZ" ] || { say "STOP: $NPZ missing"; exit 1; }
[ "$(sha256sum "$NPZ" | cut -d' ' -f1)" = "$WANT_NPZ" ] || { say "STOP: $NPZ sha256 differs from the checked file"; exit 1; }
[ -s "$SMOKE" ] || { say "STOP: committed smoke rows $SMOKE missing (SHD gate reference)"; exit 1; }
for s in $SG $SM; do
  [ -e "$C/results/$s" ] && { say "STOP: classification/results/$s exists"; exit 1; }
  [ -e "$C/log/$s" ] && { say "STOP: classification/log/$s exists (earlier run artifacts)"; exit 1; }
done
WL=$C/results/flif-v1-qa32-weights.sha256
[ -e "$WL" ] && { say "STOP: $WL exists"; exit 1; }
clean; head_ok
# resources (Codex BQ P2-7): per GPU free memory >= 4,000 MiB x its slots; host RAM; worktree file system; CPUs. R10 is the registered
# first choice; R8 is accepted only when R10 fails this check at the start. Checked again right before stage 2 (for the slots in use).
res_ok() {   # res_ok <slots csv>: 0 = enough; prints the first shortage or the measured values
  local g fm ma fa nc; declare -A NS=(); local GL; IFS=',' read -ra GL <<< "$1"; for g in "${GL[@]}"; do NS[$g]=$(( ${NS[$g]:-0} + 1 )); done
  for g in "${!NS[@]}"; do
    fm=$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ') || { echo "nvidia-smi gpu $g failed"; return 1; }
    [[ $fm =~ ^[0-9]+$ ]] && [ "$fm" -ge $(( ${NS[$g]} * 4000 )) ] || { echo "GPU $g free $fm MiB < ${NS[$g]} slots x 4,000 MiB"; return 1; }
  done
  ma=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo); [ "${ma:-0}" -ge 64 ] || { echo "host MemAvailable ${ma} GiB < 64"; return 1; }
  fa=$(df -P -k "$C" | awk 'NR == 2 {print int($4 / 1048576)}'); [ "${fa:-0}" -ge 20 ] || { echo "free space ${fa} GiB < 20 at $C"; return 1; }
  nc=$(nproc); [ "$nc" -ge $(( ${#GL[@]} * 4 )) ] || { echo "$nc CPUs < 4 x ${#GL[@]} slots"; return 1; }
  echo "GPU free MiB $(for g in $(echo "${!NS[@]}" | tr ' ' '\n' | sort); do printf '%s:%s ' "$g" "$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"; done)(slots ${#GL[@]}), MemAvailable ${ma} GiB, free ${fa} GiB, CPUs $nc"
}
m10=$(res_ok "$R10"); r10=$?
if [ "$GPUS" = "$R10" ]; then
  [ $r10 -eq 0 ] || { say "STOP: resources for R10: $m10 (R8 is allowed only in this case; or wait)"; exit 1; }
  say "resources (R10): $m10"
else
  [ $r10 -ne 0 ] || { say "STOP: R10 passes the resource check ($m10): R10 is the registered first choice"; exit 1; }
  m8=$(res_ok "$R8") || { say "STOP: resources for R8: $m8"; exit 1; }
  say "resources: R10 fails ($m10); R8: $m8"
fi
SHA=$(git rev-parse --short HEAD) || { say "STOP: git rev-parse failed"; exit 1; }
say "tag $TAG = $SHA; SHD npz $WANT_NPZ; env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
# Codex BQ P2-4: the syops / energy code the runs use (version and sha256 of its source files; recorded, not compared)
say "energy code: $(cd "$C" && "$PY" -I -B -c 'import hashlib, os, sys; sys.path.insert(0, "."); import syops, energy, rhythm_eval
fs = [energy.__file__, rhythm_eval.__file__] + sorted(os.path.join(dp, f) for dp, _, ff in os.walk(os.path.dirname(syops.__file__)) for f in ff if f.endswith(".py"))
import importlib.metadata as im; print("syops", im.version("syops"), os.path.dirname(syops.__file__), "files", len(fs), "sha256 of the sorted file hashes",
      hashlib.sha256("".join(hashlib.sha256(open(f, "rb").read()).hexdigest() + " " + os.path.basename(f) + "\n" for f in fs).encode()).hexdigest())' 2>&1 | tail -1)"
(cd "$C" && "$PY" -I -B summarize_qa32_shd.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: precheck failed"; exit 1; }
for st in 1 2; do
  Q=$QD/qa32-s$st-$TS.txt; W=$( [ $st = 1 ] && echo 1 || echo 10 ); JST=$C/results/flif-v1-qa32-jobs-s$st.txt
  POUT=$C/results/flif-v1-qa32-stage$st.log
  [ -e "$JST" ] || [ -e "$POUT" ] && { say "STOP: $JST / $POUT exists"; exit 1; }
  queue $st "$Q" || { say "STOP: stage $st queue"; exit 1; }
  N=$(grep -c . "$Q"); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  ( set -o noclobber; cat "$Q" > "$Q.registered" ) || { say "STOP: $Q.registered exists or cannot be written"; exit 1; }
  s=$( [ $st = 1 ] && echo "$SG" || echo "$SM" )
  mkdir "$C/results/$s" && ( set -o noclobber; : > "$C/results/$s/raw.txt" ) || { say "STOP: results/$s/raw.txt could not be created exclusively"; exit 1; }
  clean; head_ok
  say "stage $st start: $N jobs, gpu slots $GPUS, sha $SHA"
  pool "$Q" "$JST" "$GPUS" 2>&1 | tee "$POUT" | tee -a "$PL" > /dev/null
  PS=("${PIPESTATUS[@]}")
  clean; head_ok
  nd=$(awk '$1 == "0"' "$JST" | wc -l); nf=$(awk '$1 != "0"' "$JST" | wc -l)
  once=$(cmp -s <(cut -d' ' -f2- "$JST" | sort) <(sort "$Q.registered") && echo yes || echo no)
  RAW=$C/results/$s/raw.txt
  nr=$(grep -c '^RESULT' "$RAW"); nk=$(grep -vc '^RESULT' "$RAW"); msg=" $s RESULT $nr / $W, other lines $nk;"
  if [ "${PS[0]}" -ne 0 ] || [ "${PS[1]}" -ne 0 ] || [ "${PS[2]}" -ne 0 ] || [ "$nd" -ne "$W" ] || [ "$nf" -ne 0 ] || [ "$once" != yes ] \
     || [ "$nr" -ne "$W" ] || [ "$nk" -ne 0 ]; then
    say "STOP: stage $st pool / tee rc ${PS[*]}, jobs ok $nd / $W, failed $nf, each job once: $once,$msg"; exit 1
  fi
  say "stage $st done:$msg"
  if [ $st = 1 ]; then                                     # Codex BQ P1-4: the gate run's folder, config, files and weights too
    (cd "$C" && "$PY" -I -B summarize_qa32_shd.py --gate --raw "results/$SG/raw.txt" --ref "$SMOKE" --sha "$SHA" --gate_log_root "log/$SG") 2>&1 | tee -a "$PL"
    PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: SHD reproduction gate failed (rc ${PS[*]}), nothing else runs"; exit 1; }
    clean; head_ok
    m2=$(res_ok "$GPUS") || { say "STOP: resources before stage 2: $m2"; exit 1; }
    say "resources before stage 2: $m2"
  else                                                     # the weight files and the runs' own hash records right after training
    ( set -o noclobber; cd "$C" && find "log/$SG" "log/$SM" -type f \( -name '*.pt' -o -name '*.pth' -o -name run_hashes.sha256 \) -print0 \
        | sort -z | xargs -0 sha256sum > "$WL" ) || { say "STOP: weight list $WL could not be written"; exit 1; }
    nw=$(grep -c . "$WL"); say "weight list: $nw files -> $WL"
    [ "$nw" -eq 44 ] || { say "STOP: weight list has $nw files (want 44: 11 SHD runs x (3 weight files + run_hashes.sha256))"; exit 1; }
  fi
done
(cd "$C" && "$PY" -I -B summarize_qa32_shd.py --raw "results/$SM/raw.txt" --sha "$SHA" --out "results/$SM" \
   --npz "dataset/shd/shd_bin10ms_1s.npz" --log_root "log/$SM" --gate_raw "results/$SG/raw.txt" --ref "$SMOKE" \
   --weights "results/flif-v1-qa32-weights.sha256") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); JRC=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
clean; head_ok
(cd "$C" && sha256sum -c --quiet "results/flif-v1-qa32-weights.sha256") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: a weight file changed after stage 2 (rc ${PS[*]})"; exit 1; }
say "judge rc $JRC; summary results/$SM; weight list re-checked"
# Codex BQ P1-3: the official reading = this run's judge output with judge rc 0 and the weight list re-checked after it ("ALL DONE")
[ "$JRC" -eq 0 ] && say "ALL DONE (official reading: results/$SM/{decision.json, summary.md, manifest.json})"
exit "$JRC"
