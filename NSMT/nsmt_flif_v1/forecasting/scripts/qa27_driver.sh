#!/usr/bin/env bash
# MODI 2026-12-23 (qa27 M_cal; pre-registration draft /home/yschoi/codex_audit_qa16_20261215/parallel_20261223/mcal/prereg_draft.md, to be
# entered in docs/MODI_PROJECT_LOG.md by the coordinator; revised after Codex plan audit BE P1-4). MIT-BIH, stored protocol (VAL=0,
# 11 tokens = patch 32 / stride 16, 30 epochs with the cosine schedule's 6 warm-up epochs, last-epoch test, relative position bias off),
# pop LIF (나): the memoryless control M with a fixed, training-data-only Neocortex firing calibration (M_cal, condition
# rd_pop_lif_memd_nmlcal, classification/mcal.py). Nothing else is trained.
#   lock      one driver at a time: an exclusive flock on scripts/queues/qa27-driver.lock, taken before any output check
#   data      sha256 of the two MIT-BIH csv files = the registered values, else STOP
#   precheck  summarize_qa27.py --precheck (HEAD = the tag; code range, stored rows, manifest, weight spec)
#   stage 1   reproduction gate, seed 42 (1 run): suite flif-v1-mitbih-qa27-repro, rd_pop_lif_memd_nml (the default memoryless path
#             through the changed files); then the run's file hashes are recorded (results/flif-v1-qa27-stage1-record.txt) and
#             summarize_qa27.py --gate-only checks the row (= the stored M0 seed 42 row but time_s / sha / dir) and its artifacts
#   stage 2   5 runs, seeds 42 / 7 / 2026 / 123 / 1024: suite flif-v1-mitbih-qa27t, rd_pop_lif_memd_nmlcal; hashes recorded
#   judge     summarize_qa27.py -> forecasting/results/flif-v1-qa27/ (needs the qa29 F gate row, Codex BE P2-6: run at the qa29
#             tag's commit, an ancestor of this tag; its raw.txt copied to classification/results/flif-v1-mitbih-qa29-repro/)
# Every pipeline's exit codes are kept (PIPESTATUS) and checked; every queue line must have exactly one START and one DONE line (the
# pool's DONE(rc=N) is not an exit code, see below: success = the runner's RESULT line, SKIP 0); a failing git command stops.
# Run from NSMT/ of a clean detached worktree at the pre-registration tag:
#   tmux new-session -d -s flif_qa27 "DATA=<MIT-BIH csv dir> bash nsmt_flif_v1/forecasting/scripts/qa27_driver.sh <gpu slots>"
# QONLY=<file> STAGE=1|2: write that stage's queue to <file> and exit (check_qa27_cmd.sh). Every line goes to
# forecasting/results/flif-v1-qa27-pool.log (local). No commits and no code edits in this checkout while it runs.
set -u
unset ALPHA ASM AUXS BS COND CX DHLR DHTAU DROP DS E EMB EPOCHS FDE H HEAD HRANK HWD KDW LAYERS LOG LPAD LR LRF M MEM ML N NEO_TAU \
      PATCH PATIENCE PE PEFF PL POP_TAUS PT RB RES RX S SEQ SHA STRIDE SUITE T TAULR TG THREADS TL TS TX VAL VPE WD WDX WU
# slots: the 1-epoch smoke ran one M_cal job at a whole-GPU peak of 3,059 MiB (not a bound for 3 jobs); default = 3 slots on GPU 1
# (the GPU assigned to this stream; shared). The coordinator passes the list.
GPUS=${1:-1,1,1}; PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
F=$PWD/nsmt_flif_v1/forecasting; C=$PWD/nsmt_flif_v1/classification; QD=$F/scripts/queues; TS=$(date +%Y%m%d)
RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
PL=$F/results/flif-v1-qa27-pool.log
GM=flif-v1-mitbih-qa27-repro; ST=flif-v1-mitbih-qa27t
TAG=${QA27_TAG:-exp/nsmt-flif-neo-20261223-qa27-prereg}   # = summarize_qa27.TAG
B=rd_pop_lif_memd
SHA_TRAIN=211f0902ea83543081575b26f22df9e1815257e3b464760311062ec867358906   # 5class_mitbih_train_7_187.csv
SHA_TEST=39a4b250246133bf8d8c19d020912c52cb3daf44babbaed34dbd69c0654a81e2    # 5class_mitbih_test_3_187.csv
queue() {   # queue <stage> <file>
  : > "$2"
  local s
  if [ "$1" = 1 ]; then
    echo "COND=${B}_nml SUITE=$GM bash $RM 42" >> "$2"
    return
  fi
  for s in 42 7 2026 123 1024; do echo "COND=${B}_nmlcal SUITE=$ST bash $RM $s"; done >> "$2"
}
if [ -n "${QONLY:-}" ]; then queue "${STAGE:?STAGE=1|2}" "$QONLY"; exit 0; fi
mkdir -p "$QD" "$F/results" || exit 1
exec 8>"$QD/qa27-driver.lock" || { echo "STOP: cannot open the driver lock"; exit 1; }
flock -n 8 || { echo "STOP: another qa27 driver holds $QD/qa27-driver.lock"; exit 1; }
say() { echo "[qa27 $(date '+%F %T')] $*" | tee -a "$PL"; }
die() { say "STOP: $*"; exit 1; }
export DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
for f in 5class_mitbih_train_7_187.csv 5class_mitbih_test_3_187.csv; do [ -s "$DATA/$f" ] || die "$DATA/$f missing (set DATA)"; done
h1=$(sha256sum "$DATA/5class_mitbih_train_7_187.csv" | cut -d' ' -f1) && h2=$(sha256sum "$DATA/5class_mitbih_test_3_187.csv" | cut -d' ' -f1) \
  || die "sha256sum failed"
[ "$h1" = "$SHA_TRAIN" ] && [ "$h2" = "$SHA_TEST" ] || die "data sha256 differ from the registered values (train $h1, test $h2)"
cnt() { local n; n=$(grep -c "^$2" "$C/results/$1/raw.txt" 2>/dev/null); echo "${n:-0}"; }
for s in $GM $ST; do
  [ -e "$C/results/$s/raw.txt" ] && die "classification/results/$s/raw.txt exists"
  [ -e "$C/log/$s" ] && die "classification/log/$s exists (earlier run artifacts)"
done
[ -e "$F/results/flif-v1-qa27" ] && die "forecasting/results/flif-v1-qa27 exists"
for st in 1 2; do [ -e "$F/results/flif-v1-qa27-stage$st-record.txt" ] && die "forecasting/results/flif-v1-qa27-stage$st-record.txt exists"; done
clean() {   # tracked code = HEAD, no untracked code; a failing git command stops
  local s u
  s=$(git status --porcelain --untracked-files=no -- nsmt_flif_v1 scripts) || die "git status failed"
  [ -z "$s" ] || die "tracked code differs from HEAD (runs would record a sha that is not their code)"
  u=$(git ls-files --others --exclude-standard -- 'nsmt_flif_v1/*.py' 'nsmt_flif_v1/*.sh' 'scripts/*.py' 'scripts/*.sh' ':!*/results/*' ':!*/log/*' ':!*/queues/*') \
    || die "git ls-files failed"
  [ -z "$u" ] || die "untracked code files: $(echo $u)"; }
head_is_tag() { local h t; h=$(git rev-parse HEAD) || die "git rev-parse HEAD failed"
  t=$(git rev-parse -q --verify "$TAG^{commit}") || die "pre-registration tag $TAG not found"
  [ "$h" = "$t" ] || die "HEAD $h is not the pre-registration tag $TAG ($t)"; }
clean; head_is_tag
SHA=$(git rev-parse --short HEAD) || die "git rev-parse failed"
say "data sha256 = registered (train $h1, test $h2)"
say "env: $("$PY" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "numpy", numpy.__version__)' 2>&1 | tail -1); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
(cd "$F" && "$PY" -B summarize_qa27.py --precheck) 2>&1 | tee -a "$PL"; ps=("${PIPESTATUS[@]}")
[ "${ps[0]}" -eq 0 ] && [ "${ps[1]}" -eq 0 ] || die "precheck failed (${ps[*]})"
record() {   # record <stage> <suite>: sha256 of every run file of every RESULT row, right after the stage
  "$PY" -B - "$C/results/$2/raw.txt" "$2" "$F/results/flif-v1-qa27-stage$1-record.txt" <<'EOF'
import hashlib, os, sys
raw, suite, out = sys.argv[1:4]
files = ['model_state/config.pt', 'model_state/best+model.pt', 'log/final+result.csv', 'log/confusion_matrix.csv',
         'log/neuron_energy.csv', 'log/best_log_0.csv']
lines = []
for ln in open(raw):
    t = ln.split()
    if not t:
        continue
    if t[0] != 'RESULT':
        sys.exit(f'not a RESULT line in {raw}')
    d = dict(x.split('=', 1) for x in t[1:])
    extra = ['log/mcal_calib.json', 'log/mcal_train.csv', 'log/mcal_run.json'] if d['cond'].endswith('_nmlcal') else []
    for f in files + extra:
        p = os.path.join(d['dir'], f)
        if not os.path.isfile(p) or os.path.islink(p):
            sys.exit(f'missing / linked {p}')
        h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
        lines.append(f"suite={suite} seed={d['seed']} cond={d['cond']} sha={d['sha']} file={f} sha256={h}\n")
open(out, 'x').writelines(lines)
print(f'recorded {len(lines)} file hashes -> {out}')
EOF
}
for st in 1 2; do
  Q=$QD/qa27-s$st-$TS.txt
  [ -s "$Q" ] && die "queue $Q not empty"
  queue $st "$Q"
  N=$(grep -c . "$Q"); W=$(case $st in 1) echo 1 ;; 2) echo 5 ;; esac); [ "$N" -eq "$W" ] || die "stage $st queue has $N lines (want $W)"
  cp "$Q" "$Q.registered" || die "cannot copy the queue"
  clean; head_is_tag
  say "stage $st start: $N jobs, gpus $GPUS, sha $SHA, DATA $DATA"
  SL=$F/results/flif-v1-qa27-stage$st.log
  bash scripts/gpu_pool2.sh "$Q" "$GPUS" 2>&1 | tee "$SL" | tee -a "$PL"; ps=("${PIPESTATUS[@]}")
  [ "${ps[0]}" -eq 0 ] && [ "${ps[1]}" -eq 0 ] && [ "${ps[2]}" -eq 0 ] || die "stage $st: pool / log pipeline failed (${ps[*]})"
  clean; head_is_tag
  # every registered job: exactly one START and one DONE line with exactly that command. The rc in gpu_pool2.sh's DONE(rc=N) line is
  # NOT the job's exit code (the pool's echo runs $(date) before $?, so N is always 0; checked in the sandbox test T3): success is
  # decided below by the runner's own RESULT / SKIP lines and the per-seed checks of the judge, never by DONE(rc=N)
  ends() { awk -v j="$1" -v k="$2" '{ l = $0
      if (k == "START") r = sub(/^\[pool gpu[0-9]+ [0-9:]+\] START  /, "", l); else r = sub(/^\[pool gpu[0-9]+ [0-9:]+\] DONE\(rc=[0-9-]+\)  /, "", l)
      if (r && l == j) n++ } END { print n + 0 }' "$SL"; }
  while read -r job; do
    [ "$(ends "$job" START)" -eq 1 ] && [ "$(ends "$job" DONE)" -eq 1 ] \
      || die "stage $st: job '$job' has no single START / DONE line (see $SL)"
  done < "$Q.registered"
  [ "$(grep -c '\] START ' "$SL")" -eq "$W" ] && [ "$(grep -c '\] DONE(' "$SL")" -eq "$W" ] || die "stage $st: START / DONE count differs from $W"
  [ -z "$(grep -v '^[[:space:]]*$' "$Q")" ] || die "stage $st: queue not drained"
  if [ $st = 1 ]; then su=$GM; w=1; else su=$ST; w=5; fi
  r=$(cnt "$su" RESULT); k=$(cnt "$su" SKIP); say "$su: RESULT $r / $w, SKIP $k"
  [ "$r" -eq "$w" ] && [ "$k" -eq 0 ] && [ "$(grep -c . "$C/results/$su/raw.txt")" -eq "$w" ] || die "stage $st incomplete"
  record $st $su 2>&1 | tee -a "$PL"; ps=("${PIPESTATUS[@]}")
  [ "${ps[0]}" -eq 0 ] && [ "${ps[1]}" -eq 0 ] || die "stage $st: hash record failed (${ps[*]})"
  if [ $st = 1 ]; then
    (cd "$F" && "$PY" -B summarize_qa27.py --gate-only) 2>&1 | tee -a "$PL"; ps=("${PIPESTATUS[@]}")
    [ "${ps[0]}" -eq 0 ] && [ "${ps[1]}" -eq 0 ] || die "reproduction gate failed (${ps[*]})"
  fi
  say "stage $st done"
done
if [ ! -s "$C/results/flif-v1-mitbih-qa29-repro/raw.txt" ]; then
  say "qa29 F gate row (flif-v1-mitbih-qa29-repro/raw.txt, trained at the qa29 tag commit) not here yet: the judge needs it (Codex BE"
  say "P2-6). Copy that raw.txt to $C/results/flif-v1-mitbih-qa29-repro/ and run summarize_qa27.py (in $F)."
  exit 0
fi
(cd "$F" && "$PY" -B summarize_qa27.py) 2>&1 | tee -a "$PL"; ps=("${PIPESTATUS[@]}")
[ "${ps[0]}" -eq 0 ] && [ "${ps[1]}" -eq 0 ] || die "summary / audit failed (${ps[*]})"
say "ALL DONE"
