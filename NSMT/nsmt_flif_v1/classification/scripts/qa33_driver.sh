#!/usr/bin/env bash
# MODI 2026-12-24 (qa33 / E35; pre-registered in docs/MODI_PROJECT_LOG.md; user decision 12-24 ~10:4x, the six pending items pasted
# back as the reply): one pool for four retraining parts, relative position bias off unless stated, seeds 42 7 2026 123 1024.
#   A  hippocampus repetitions T_h 1 / 2 (T_h 4 = the stored rows) of F (pop LIF (na) memd query) and D (Spikformer(DE)):
#      SHD COND=F|D HT=1|2 (run_shd_qa30.sh) and MIT-BIH COND=rd_pop_lif_memd|spkall_lif HT=1|2 (run_mitbih4.sh)       40 runs
#   B  SHD with the relative position bias: COND=F|D PE=1                                                             10 runs
#   C  SHD with the causal attention mask (Codex BP C-ii): COND=F|D CAUSAL=1                                          10 runs
#   K  MIT-BIH keys from the Neocortex membrane (qa32 on MIT-BIH): COND=rd_pop_lif_memd_nkm|_nkms                     10 runs
# Stored rows (not retrained): SHD F / D bias off (qa30), MIT-BIH F (rd + qa15t) and D (r1 + qa15t), bias off.
#   precheck  SHD npz sha256; summarize_qa33_shd.py --precheck and summarize_qa33_mitbih.py --precheck (stored rows: hashes and row
#             checks; config manifests; code at HEAD = BASE_SHA + the registered training files with the reviewed contents + the
#             registered non-training files)
#   stage 1   4 reproduction gates in one pool: SHD F and D seed 42 EPOCHS=1 (suite flif-v1-shd-qa33-gate; = the committed qa30 smoke
#             rows F_pe0 / D_pe0 in the 35 fields other than time_s / sha / dir) and MIT-BIH rd_pop_lif_memd and spkall_lif seed 42, 30
#             epochs (suite flif-v1-mitbih-qa33-repro; = the stored seed-42 rows in every field but time_s / sha / dir); any failure stops
#   stage 2   70 runs in one pool (SHD first, the T_h 4 SHD runs first; then MIT-BIH): suites flif-v1-shd-qa33 and flif-v1-mitbih-qa33t
#   reeval    right after stage 2 (Codex BV P1-1): reeval_qa33_mitbih.py loads each of the 32 MIT-BIH runs' config.pt / best+model.pt
#             (sha256 of the bytes it read), evaluates the test set on one GPU and requires the macro-F1 and per-class F1 of
#             final+result.csv (and measures the K_ms key-LIF test firing) -> results/flif-v1-qa33-mitbih-reeval.json
#   weights   then: sha256 of every SHD .pt / .pth / run_hashes.sha256 (42 runs x 4 = 168), of every MIT-BIH config.pt, best+model.pt,
#             best_log_0.csv, final+result.csv, neuron_energy.csv (32 runs x 5 = 160) and of the reeval json -> results/flif-v1-qa33-
#             weights.sha256 (329 files); the list's own sha256 -> results/flif-v1-qa33-weights-self.sha256
#   judges    summarize_qa33_shd.py and summarize_qa33_mitbih.py (code check, gates re-checked, artifacts, weight list, reeval json) ->
#             results/flif-v1-shd-qa33/ and results/flif-v1-qa33-mitbih/ (the K_ms key-LIF activity from each run's neuron_energy.csv
#             and from the reeval, test set, tested weights); then the joint reading summarize_qa33.py -> results/flif-v1-qa33/; then
#             the list's own sha256, the exact file set and count, and sha256sum -c of every listed file
# usage (from NSMT/ of a clean detached worktree at the pre-registration tag):
#   tmux new-session -d -s flif_qa33 "bash nsmt_flif_v1/classification/scripts/qa33_driver.sh <gpu slots csv>"
#   inputs (Codex BV P1-3): the read-only snapshot /dev/shm/claude_scratch_29521dc8/qa33_data (dirs 0555, files 0444): DATA = its
#   mitbih/ folder (= the manifest root_path; any other DATA stops) and classification/dataset = a link to its dataset/ folder; the
#   path, the modes and the content sha256 of the three input files are checked at the start, before and after each stage, after the
#   reeval and before ALL DONE. Environment (Codex BV P1-5): PY may not be set by the caller; PYTHONPATH / PYTHONHOME / PYTHONSTARTUP /
#   PYTHONUSERBASE / PYTHONSAFEPATH / PYTHONINSPECT / PYTHONEXECUTABLE / PYTHONPLATLIBDIR are removed and PYTHONNOUSERSITE=1 for every
#   child; the modules the trainers import are loaded once in that trainer environment before stage 1 and again after stage 2
#   (cwd = classification, no -I, like the runners): every loaded file must lie in classification/ or in the interpreter prefix, and
#   the record (file list and content hashes, syops included) must be the same both times and match the -I energy-code record.
#   <gpu slots csv>: registered lists only: R20 = 0,1,2,3 x 5 if the resource check passes for it, else R16 = 0,1,2,3 x 4. Resource
#   check before stage 1 and again before stage 2: free memory of every used GPU >= 4,000 MiB per slot on it, host MemAvailable >= 64 GiB,
#   free space of the worktree's file system >= 40 GiB, CPUs >= 4 per slot. A query that fails or gives no number (nvidia-smi,
#   /proc/meminfo, df, nproc) stops the driver; R16 is allowed only when R20 was measured and found short (Codex BV P2-1).
#   QONLY=<new file> STAGE=1|2: only write that stage's queue.
# Failure rule (fixed before any result): any STOP ends the driver; nothing is re-run automatically; a re-run needs a new dated log
# entry stating why, and new suite folders (an existing results / log folder stops).
# STOP unit (Codex BV P2-2): a job that fails does not stop the other workers of its stage; they drain that stage's queue, and the
# stage-end check then stops the driver before the next stage / the reeval / the judges (nothing is killed, nothing is re-run).
# Fail-closed (exit 1 = stopped before the judges): a second driver (lock), an existing result / log folder, pool log, queue file,
# joint output folder, reeval json or weight list, a git command that fails, HEAD other than the tag commit before / after every
# stage, tracked or untracked code that differs from it, a PY set by the caller, an input file whose path, mode or sha256 differs, a
# trainer-environment module outside classification/ or the interpreter prefix or a module record that changes, a failed environment
# record, a job with a non-zero exit or not run exactly once, a RESULT count other than the queue or any other line in a raw.txt, a
# failed gate, a failed tee or log write, a failed dequeue, any worker's non-zero exit, a failed reeval, a weight list other than the
# 329 files, a weight list whose own sha256, file set or any file changes before ALL DONE. The pool is qa32's.
# Official reading (Codex BV P2-4): only the judges' outputs of a driver run that printed ALL DONE; a judge run by hand gives its
# registered_reading flag, not the official reading (its git check covers tracked files only).
set -u -o pipefail
unset ALPHA ASM AUXS BS CAUSAL COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HT HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N \
      NEO_TAU PATCH PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
export PYTHONDONTWRITEBYTECODE=1                            # qa32 lesson (061a479f3): the runners call python without -B
[ -z "${PY+x}" ] || { echo "STOP: PY is set by the caller ($PY); the interpreter is fixed (Codex BV P1-5)"; exit 1; }
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE PYTHONSAFEPATH PYTHONINSPECT PYTHONEXECUTABLE PYTHONPLATLIBDIR
export PYTHONNOUSERSITE=1                                   # every child (runners, trainers, judges): no user site (Codex BV P1-5)
TAG=exp/nsmt-flif-neo-20261224-qa33-prereg
PY=/home/yschoi/.conda/envs/snn_recall/bin/python
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
C=$PWD/nsmt_flif_v1/classification; QD=$C/scripts/queues; TS=$(date +%Y%m%d)
RS=nsmt_flif_v1/classification/scripts/run_shd_qa30.sh; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
SG=flif-v1-shd-qa33-gate; SM=flif-v1-shd-qa33; MG=flif-v1-mitbih-qa33-repro; MT=flif-v1-mitbih-qa33t; OM=flif-v1-qa33-mitbih
OJ=flif-v1-qa33; RE=results/flif-v1-qa33-mitbih-reeval.json; N_WEIGHTS=329
SMOKE=$C/results/flif-v1-shd-qa30-smoke/raw.txt
SEEDS="42 7 2026 123 1024"
queue() {   # queue <stage> <new file>
  case $1 in 1|2) ;; *) echo "STAGE: 1 or 2"; return 1 ;; esac
  ( set -o noclobber; : > "$2" ) 2>/dev/null || { echo "queue file $2 exists or cannot be created"; return 1; }
  local s c h
  case $1 in
    1) { echo "COND=rd_pop_lif_memd SUITE=$MG bash $RM 42"; echo "COND=spkall_lif SUITE=$MG bash $RM 42"
         echo "COND=F EPOCHS=1 SUITE=$SG bash $RS 42"; echo "COND=D EPOCHS=1 SUITE=$SG bash $RS 42"; } >> "$2" ;;
    2) { for s in $SEEDS; do for c in F D; do echo "COND=$c PE=1 SUITE=$SM bash $RS $s"; echo "COND=$c CAUSAL=1 SUITE=$SM bash $RS $s"; done; done
         for h in 2 1; do for s in $SEEDS; do for c in F D; do echo "COND=$c HT=$h SUITE=$SM bash $RS $s"; done; done; done
         for s in $SEEDS; do for c in rd_pop_lif_memd_nkm rd_pop_lif_memd_nkms; do echo "COND=$c SUITE=$MT bash $RM $s"; done; done
         for h in 2 1; do for s in $SEEDS; do for c in rd_pop_lif_memd spkall_lif; do echo "COND=$c HT=$h SUITE=$MT bash $RM $s"; done; done; done
       } >> "$2" ;;
  esac
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit $?; fi
GPUS=${1:?gpu slots csv: the registered R20 or R16}
R20=0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3; R16=0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3
[ "$GPUS" = "$R20" ] || [ "$GPUS" = "$R16" ] || { echo "gpu slots: the registered R20 ($R20) or R16 ($R16) only"; exit 1; }
mkdir -p "$QD" "$C/results" || exit 1
exec 8>"$QD/qa33-driver.lock" || { echo "STOP: lock file"; exit 1; }
flock -n 8 || { echo "STOP: another qa33 driver holds $QD/qa33-driver.lock"; exit 1; }
PL=$C/results/flif-v1-qa33-pool.log
[ -e "$PL" ] && { echo "STOP: $PL exists (an earlier driver run; a re-run needs new suites and a dated log entry)"; exit 1; }
say() { echo "[qa33 $(date '+%F %T')] $*" | tee -a "$PL" || { echo "STOP: cannot write $PL" >&2; exit 1; }; }
pool() {   # pool <queue> <status file> <gpu csv>: one worker per slot; each job's exit code -> <status file> ("<rc> <job>") (= qa32)
  local q=$1 st=$2 g pids=() GA
  ( set -o noclobber; : > "$st" ) && : > "$q.lock" || return 1
  IFS=',' read -ra GA <<< "$3"
  for g in "${GA[@]}"; do
    ( while :; do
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
  for p in "${pids[@]}"; do wait "$p" || bad=1; done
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
  u=$(git ls-files --others -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'nsmt_flif_v1/*.bash' 'nsmt_flif_v1/*.so' 'nsmt_flif_v1/*.pyc' \
      'nsmt_flif_v1/*.ipynb' 'scripts/*.py' 'scripts/*.sh' 'scripts/*.bash' 'scripts/*.so' 'scripts/*.pyc' 'scripts/*.ipynb') \
    || { say "STOP: git ls-files failed"; exit 1; }
  [ -z "$u" ] || { say "STOP: untracked code files: $(echo $u | head -c 300)"; exit 1; }
}
SNAP=/dev/shm/claude_scratch_29521dc8/qa33_data           # read-only input snapshot (Codex BV P1-3)
MROOT=$SNAP/mitbih
export DATA=${DATA:-$MROOT}   # MIT-BIH csv folder: the registered manifest root_path only (config.pt is checked against it)
[ "$DATA" = "$MROOT" ] || { say "STOP: DATA $DATA is not the registered snapshot / manifest root_path $MROOT"; exit 1; }
NPZ=$C/dataset/shd/shd_bin10ms_1s.npz
WANT_NPZ=91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9
declare -A DSHA=([$MROOT/5class_mitbih_train_7_187.csv]=211f0902ea83543081575b26f22df9e1815257e3b464760311062ec867358906
                 [$MROOT/5class_mitbih_test_3_187.csv]=39a4b250246133bf8d8c19d020912c52cb3daf44babbaed34dbd69c0654a81e2
                 [$SNAP/dataset/shd/shd_bin10ms_1s.npz]=$WANT_NPZ)
data_ok() {   # data_ok <when>: snapshot link, modes and content sha256 of the three input files, else STOP
  local f h m
  [ "$(readlink -f "$C/dataset")" = "$SNAP/dataset" ] || { say "STOP ($1): classification/dataset is not a link to $SNAP/dataset"; exit 1; }
  [ "$(readlink -f "$NPZ")" = "$SNAP/dataset/shd/shd_bin10ms_1s.npz" ] || { say "STOP ($1): $NPZ does not resolve into the snapshot"; exit 1; }
  for f in "$SNAP" "$SNAP/mitbih" "$SNAP/dataset" "$SNAP/dataset/shd"; do
    m=$(stat -c %a "$f") && [ "$m" = 555 ] || { say "STOP ($1): snapshot folder $f mode ${m:-?} (want 555)"; exit 1; }
  done
  [ "$(ls -A "$SNAP/mitbih" | wc -l)" -eq 2 ] && [ "$(ls -A "$SNAP/dataset/shd" | wc -l)" -eq 1 ] || { say "STOP ($1): extra files in the snapshot"; exit 1; }
  for f in "${!DSHA[@]}"; do
    [ -f "$f" ] && [ ! -L "$f" ] || { say "STOP ($1): $f missing or a link"; exit 1; }
    m=$(stat -c %a "$f") && [ "$m" = 444 ] || { say "STOP ($1): $f mode ${m:-?} (want 444)"; exit 1; }
    h=$(sha256sum "$f" | cut -d' ' -f1) || { say "STOP ($1): sha256sum $f failed"; exit 1; }
    [ "$h" = "${DSHA[$f]}" ] || { say "STOP ($1): $f sha256 $h is not the registered ${DSHA[$f]}"; exit 1; }
  done
}
data_ok start
[ -s "$SMOKE" ] || { say "STOP: committed smoke rows $SMOKE missing (SHD gate reference)"; exit 1; }
for s in $SG $SM $MG $MT $OM $OJ; do
  [ -e "$C/results/$s" ] && { say "STOP: classification/results/$s exists"; exit 1; }
  [ -e "$C/log/$s" ] && { say "STOP: classification/log/$s exists (earlier run artifacts)"; exit 1; }
done
WL=$C/results/flif-v1-qa33-weights.sha256; WLS=$C/results/flif-v1-qa33-weights-self.sha256
for f in "$WL" "$WLS" "$C/$RE"; do [ -e "$f" ] && { say "STOP: $f exists"; exit 1; }; done
wl_names() {   # the registered weight-list file set, sorted, NUL-separated (paths relative to classification/)
  ( cd "$C" && { find "log/$SG" "log/$SM" -type f \( -name '*.pt' -o -name '*.pth' -o -name run_hashes.sha256 \) -print0
                 find "log/$MG" "log/$MT" -type f \( -name '*.pt' -o -name '*.pth' -o -name best_log_0.csv -o -name 'final+result.csv' \
                      -o -name neuron_energy.csv \) -print0
                 printf '%s\0' "$RE"; } | sort -z )
}
clean; head_ok
res_ok() {   # res_ok <slots csv>: 0 = enough, 1 = a measured shortage, 2 = a query error (= qa32 + Codex BV P2-1); prints the values
  local g fm ma fa nc out="" k=0 GS; declare -A NS=(); local GL; IFS=',' read -ra GL <<< "$1"; for g in "${GL[@]}"; do NS[$g]=$(( ${NS[$g]:-0} + 1 )); done
  GS=$(printf '%s\n' "${!NS[@]}" | sort -n) || { echo "QUERY ERROR: sort"; return 2; }
  for g in $GS; do k=$(( k + 1 ))
    fm=$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ') || { echo "QUERY ERROR: nvidia-smi gpu $g failed"; return 2; }
    [[ $fm =~ ^[0-9]+$ ]] || { echo "QUERY ERROR: nvidia-smi gpu $g gave '$fm'"; return 2; }
    [ "$fm" -ge $(( ${NS[$g]} * 4000 )) ] || { echo "GPU $g free $fm MiB < ${NS[$g]} slots x 4,000 MiB"; return 1; }
    out="$out$g:$fm "
  done
  [ "$k" -eq "${#NS[@]}" ] && [ "$k" -ge 1 ] || { echo "QUERY ERROR: checked $k of ${#NS[@]} GPUs"; return 2; }
  ma=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo) && [[ $ma =~ ^[0-9]+$ ]] || { echo "QUERY ERROR: MemAvailable '$ma'"; return 2; }
  [ "$ma" -ge 64 ] || { echo "host MemAvailable ${ma} GiB < 64"; return 1; }
  fa=$(df -P -k "$C" | awk 'NR == 2 {print int($4 / 1048576)}') && [[ $fa =~ ^[0-9]+$ ]] || { echo "QUERY ERROR: df '$fa'"; return 2; }
  [ "$fa" -ge 40 ] || { echo "free space ${fa} GiB < 40 at $C"; return 1; }
  nc=$(nproc) && [[ $nc =~ ^[0-9]+$ ]] || { echo "QUERY ERROR: nproc '$nc'"; return 2; }
  [ "$nc" -ge $(( ${#GL[@]} * 4 )) ] || { echo "$nc CPUs < 4 x ${#GL[@]} slots"; return 1; }
  echo "GPU free MiB ${out}(slots ${#GL[@]}), MemAvailable ${ma} GiB, free ${fa} GiB, CPUs ${nc}"
}
m20=$(res_ok "$R20"); r20=$?
[ $r20 -le 1 ] || { say "STOP: resource query for R20: $m20"; exit 1; }
if [ "$GPUS" = "$R20" ]; then
  [ $r20 -eq 0 ] || { say "STOP: resources for R20: $m20 (R16 is allowed only in this case; or wait)"; exit 1; }
  say "resources (R20): $m20"
else
  [ $r20 -eq 1 ] || { say "STOP: R20 passes the resource check ($m20): R20 is the registered first choice"; exit 1; }
  m16=$(res_ok "$R16") || { say "STOP: resources for R16: $m16"; exit 1; }
  say "resources: R20 short ($m20); R16: $m16"
fi
SHA=$(git rev-parse --short HEAD) || { say "STOP: git rev-parse failed"; exit 1; }
ENVR=$("$PY" -I -B -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1) \
  || { say "STOP: environment record failed: $(echo "$ENVR" | tail -2)"; exit 1; }
say "tag $TAG = $SHA; inputs: snapshot $SNAP (SHD npz $WANT_NPZ); env: $(echo "$ENVR" | tail -1)"
ECODE='import hashlib, os, sys; sys.path.insert(0, "."); import syops, energy, rhythm_eval
fs = [energy.__file__, rhythm_eval.__file__] + sorted(os.path.join(dp, f) for dp, _, ff in os.walk(os.path.dirname(syops.__file__)) for f in ff if f.endswith(".py"))
import importlib.metadata as im; print("syops", im.version("syops"), os.path.dirname(syops.__file__), "files", len(fs), "sha256 of the sorted file hashes",
      hashlib.sha256("".join(hashlib.sha256(open(f, "rb").read()).hexdigest() + " " + os.path.basename(f) + "\n" for f in fs).encode()).hexdigest())'
EC0=$(cd "$C" && "$PY" -I -B -c "$ECODE" 2>&1) || { say "STOP: energy-code record failed: $(echo "$EC0" | tail -2)"; exit 1; }
say "energy code (-I): $(echo "$EC0" | tail -1)"
# trainer environment (Codex BV P1-5): cwd = classification, no -I, the inherited environment of the runners; '' = the cwd comes first on
# sys.path as the script folder does for ./train.py and ./train_shd_qa30.py
TCODE='import hashlib, os, sys
import torch, numpy, syops, spikingjelly, timm, torcheval
import config, utils, dataloader, layers, neurons, energy, rhythm_data, rhythm_eval, load_model, test, model
from spikingjelly.clock_driven import functional, neuron
pre, here = os.path.realpath(sys.prefix) + os.sep, os.path.realpath(".") + os.sep
fs = sorted({os.path.realpath(m.__file__) for m in list(sys.modules.values()) if isinstance(getattr(m, "__file__", None), str)})
bad = [f for f in fs if not (f.startswith(pre) or f.startswith(here))]
if bad or sys.flags.no_user_site != 1 or os.environ.get("PYTHONPATH") or os.environ.get("PYTHONHOME") or os.path.realpath(sys.executable) != os.path.realpath(sys.argv[1]):
    sys.exit("trainer environment: user site %s, PYTHONPATH %r, executable %s, files outside classification/ and %s: %s" % (sys.flags.no_user_site, os.environ.get("PYTHONPATH"), sys.executable, pre, bad[:8]))
loc = [f for f in fs if f.startswith(here)]
h = hashlib.sha256("".join(hashlib.sha256(open(f, "rb").read()).hexdigest() + " " + f + "\n" for f in fs).encode()).hexdigest()
sy = os.path.realpath(os.path.dirname(syops.__file__)) + os.sep
print("trainer env: modules %d (local %d, syops %d) in classification/ or %s; sha256 of all loaded module files %s; syops %s"
      % (len(fs), len(loc), sum(f.startswith(sy) for f in fs), pre, h, sy))'
TE0=$(cd "$C" && "$PY" -B -c "$TCODE" "$PY" 2>&1) || { say "STOP: trainer-environment check failed: $(echo "$TE0" | tail -3)"; exit 1; }
EC0T=$(cd "$C" && "$PY" -B -c "$ECODE" 2>&1) || { say "STOP: energy-code record (trainer env) failed: $(echo "$EC0T" | tail -2)"; exit 1; }
[ "$(echo "$EC0T" | tail -1)" = "$(echo "$EC0" | tail -1)" ] || { say "STOP: energy code differs between -I and the trainer environment: $(echo "$EC0T" | tail -1)"; exit 1; }
say "$(echo "$TE0" | tail -1); energy code identical in the trainer environment"
(cd "$C" && "$PY" -I -B summarize_qa33_shd.py --precheck --sha "$SHA") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: SHD precheck failed"; exit 1; }
(cd "$C" && "$PY" -I -B summarize_qa33_mitbih.py --precheck --sha "$SHA" --data "$DATA") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: MIT-BIH precheck failed"; exit 1; }
for st in 1 2; do
  Q=$QD/qa33-s$st-$TS.txt; W=$( [ $st = 1 ] && echo 4 || echo 70 ); JST=$C/results/flif-v1-qa33-jobs-s$st.txt
  POUT=$C/results/flif-v1-qa33-stage$st.log
  [ -e "$JST" ] || [ -e "$POUT" ] && { say "STOP: $JST / $POUT exists"; exit 1; }
  queue $st "$Q" || { say "STOP: stage $st queue"; exit 1; }
  N=$(grep -c . "$Q"); [ "$N" -eq "$W" ] || { say "STOP: stage $st queue has $N lines (want $W)"; exit 1; }
  ( set -o noclobber; cat "$Q" > "$Q.registered" ) || { say "STOP: $Q.registered exists or cannot be written"; exit 1; }
  if [ $st = 1 ]; then SS="$SG $MG"; WS="2 2"; else SS="$SM $MT"; WS="40 30"; fi
  for s in $SS; do
    mkdir "$C/results/$s" && ( set -o noclobber; : > "$C/results/$s/raw.txt" ) || { say "STOP: results/$s/raw.txt could not be created exclusively"; exit 1; }
  done
  clean; head_ok; data_ok "before stage $st"
  say "stage $st start: $N jobs, gpu slots $GPUS, sha $SHA, DATA $DATA"
  pool "$Q" "$JST" "$GPUS" 2>&1 | tee "$POUT" | tee -a "$PL" > /dev/null
  PS=("${PIPESTATUS[@]}")
  clean; head_ok; data_ok "after stage $st"
  nd=$(awk '$1 == "0"' "$JST" | wc -l); nf=$(awk '$1 != "0"' "$JST" | wc -l)
  once=$(cmp -s <(cut -d' ' -f2- "$JST" | sort) <(sort "$Q.registered") && echo yes || echo no)
  msg=""; bad=0; set -- $WS
  for s in $SS; do
    RAW=$C/results/$s/raw.txt; nr=$(grep -c '^RESULT' "$RAW"); nk=$(grep -vc '^RESULT' "$RAW"); msg="$msg $s RESULT $nr / $1, other lines $nk;"
    { [ "$nr" -eq "$1" ] && [ "$nk" -eq 0 ]; } || bad=1; shift
  done
  if [ "${PS[0]}" -ne 0 ] || [ "${PS[1]}" -ne 0 ] || [ "${PS[2]}" -ne 0 ] || [ "$nd" -ne "$W" ] || [ "$nf" -ne 0 ] || [ "$once" != yes ] || [ $bad -ne 0 ]; then
    say "STOP: stage $st pool / tee rc ${PS[*]}, jobs ok $nd / $W, failed $nf, each job once: $once,$msg"; exit 1
  fi
  say "stage $st done:$msg"
  if [ $st = 1 ]; then
    (cd "$C" && "$PY" -I -B summarize_qa33_shd.py --gate --raw "results/$SG/raw.txt" --ref "$SMOKE" --sha "$SHA" --gate_log_root "log/$SG") 2>&1 | tee -a "$PL"
    PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: SHD reproduction gates failed (rc ${PS[*]}), nothing else runs"; exit 1; }
    (cd "$C" && "$PY" -I -B summarize_qa33_mitbih.py --gate-only --sha "$SHA") 2>&1 | tee -a "$PL"
    PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: MIT-BIH reproduction gates failed (rc ${PS[*]}), nothing else runs"; exit 1; }
    clean; head_ok
    m2=$(res_ok "$GPUS") || { say "STOP: resources before stage 2: $m2"; exit 1; }
    say "resources before stage 2: $m2"
  else
    TE2=$(cd "$C" && "$PY" -B -c "$TCODE" "$PY" 2>&1) || { say "STOP: trainer-environment check after stage 2 failed: $(echo "$TE2" | tail -3)"; exit 1; }
    [ "$(echo "$TE2" | tail -1)" = "$(echo "$TE0" | tail -1)" ] || { say "STOP: trainer-environment module record changed during the run: $(echo "$TE2" | tail -1)"; exit 1; }
    EC2=$(cd "$C" && "$PY" -I -B -c "$ECODE" 2>&1) && [ "$(echo "$EC2" | tail -1)" = "$(echo "$EC0" | tail -1)" ] \
      || { say "STOP: energy-code record after stage 2 differs or failed: $(echo "$EC2" | tail -1)"; exit 1; }
    say "trainer environment and energy code unchanged after stage 2"
    G0=${GPUS%%,*}
    (cd "$C" && CUDA_VISIBLE_DEVICES=$G0 "$PY" -I -B reeval_qa33_mitbih.py --sha "$SHA" --data "$DATA" --out "$RE") 2>&1 | tee -a "$PL"
    PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] && [ -s "$C/$RE" ] || { say "STOP: MIT-BIH re-evaluation failed (rc ${PS[*]})"; exit 1; }
    clean; head_ok; data_ok "after the reeval"
    ( set -o noclobber; cd "$C" && wl_names | xargs -0 sha256sum > "$WL" ) || { say "STOP: weight list $WL could not be written"; exit 1; }
    nw=$(grep -c . "$WL"); say "weight list: $nw files -> $WL"
    [ "$nw" -eq $N_WEIGHTS ] || { say "STOP: weight list has $nw files (want $N_WEIGHTS: SHD 42 runs x 4 + MIT-BIH 32 runs x 5 + the reeval json)"; exit 1; }
    ( set -o noclobber; cd "$C" && sha256sum "results/flif-v1-qa33-weights.sha256" > "$WLS" ) || { say "STOP: $WLS could not be written"; exit 1; }
    WLH=$(cut -d' ' -f1 "$WLS"); say "weight list sha256 $WLH -> $WLS"
  fi
done
(cd "$C" && "$PY" -I -B summarize_qa33_shd.py --raw "results/$SM/raw.txt" --sha "$SHA" --out "results/$SM" \
   --npz "dataset/shd/shd_bin10ms_1s.npz" --log_root "log/$SM" --gate_raw "results/$SG/raw.txt" --ref "$SMOKE" \
   --weights "results/flif-v1-qa33-weights.sha256") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); JS=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
(cd "$C" && "$PY" -I -B summarize_qa33_mitbih.py --sha "$SHA" --out "results/$OM" --weights "results/flif-v1-qa33-weights.sha256" \
   --data "$DATA" --reeval "$RE") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); JM=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
clean; head_ok
(cd "$C" && "$PY" -I -B summarize_qa33.py --sha "$SHA" --shd "results/$SM" --mitbih "results/$OM") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); JJ=${PS[0]}; [ "${PS[1]}" -eq 0 ] || { say "STOP: tee failed"; exit 1; }
clean; head_ok
(cd "$C" && sha256sum -c --quiet "results/flif-v1-qa33-weights-self.sha256") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] && [ "$(sha256sum "$WL" | cut -d' ' -f1)" = "$WLH" ] \
  || { say "STOP: the weight list itself changed (rc ${PS[*]})"; exit 1; }
cmp -s <(wl_names | tr '\0' '\n') <(cut -c67- "$WL") && [ "$(grep -c . "$WL")" -eq $N_WEIGHTS ] \
  || { say "STOP: the weight-list file set on disk is not the listed set of $N_WEIGHTS files"; exit 1; }
(cd "$C" && sha256sum -c --quiet "results/flif-v1-qa33-weights.sha256") 2>&1 | tee -a "$PL"
PS=("${PIPESTATUS[@]}"); [ "${PS[0]}" -eq 0 ] && [ "${PS[1]}" -eq 0 ] || { say "STOP: a weight file changed after stage 2 (rc ${PS[*]})"; exit 1; }
data_ok "before ALL DONE"
say "judge rc SHD $JS, MIT-BIH $JM, joint $JJ; weight list (own sha256, file set, $N_WEIGHTS files) and inputs re-checked"
# the official reading = these judges' outputs with every rc 0 and the weight list re-checked after them ("ALL DONE")
[ "$JS" -eq 0 ] && [ "$JM" -eq 0 ] && [ "$JJ" -eq 0 ] && say "ALL DONE (official reading: results/$SM, results/$OM, results/flif-v1-qa33/joint.json)"
[ "$JS" -eq 0 ] && [ "$JM" -eq 0 ] && [ "$JJ" -eq 0 ]
