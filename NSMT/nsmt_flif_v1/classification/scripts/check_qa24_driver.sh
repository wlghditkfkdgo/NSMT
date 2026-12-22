#!/usr/bin/env bash
# MODI 2026-12-23 (qa24): fake-git / fake-python harness for scripts/qa24_x0m_run.sh. Runs the driver on a throw-away copy of the
# classification folder layout (only the driver; nothing real is executed) and checks (1) the exact python commands and GPU
# assignment of a valid run (GPUS unset -> 0 1 2 3), (2) every STOP path: wrong HEAD, missing tag, dirty code, git status failing,
# existing results / joint / log folders (fix1), bad GPUS (incl. set but empty), failing tests / preflight / shard / summary. usage: bash nsmt_flif_v1/classification/scripts/check_qa24_driver.sh
set -u
SRC="$(cd "$(dirname "$0")" && pwd)/qa24_x0m_run.sh"
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
NPASS=0; NFAIL=0
pass() { NPASS=$((NPASS + 1)); }
fail() { NFAIL=$((NFAIL + 1)); echo "FAIL: $*"; }
mkdir -p "$W/bin"
cat > "$W/bin/git" <<'EOF'
#!/usr/bin/env bash
case "$*" in
  "rev-parse HEAD") echo "${FAKE_HEAD:-aaaa}" ;;
  "rev-parse exp/nsmt-flif-neo-20261223-qa24-fix1^{commit}") [ -n "${FAKE_TAG-aaaa}" ] && echo "${FAKE_TAG-aaaa}" || exit 128 ;;
  "rev-parse exp/nsmt-flif-neo-20261223-qa24-prereg^{commit}") echo "${FAKE_PREREG-aaaa}" ;;   # never asked by the driver (fix1)
  "status --porcelain --untracked-files=all -- .") [ -n "${FAKE_STATUS_FAIL:-}" ] && exit 128; printf '%s' "${FAKE_DIRTY:-}" ;;
  *) echo "unexpected git $*" >&2; exit 2 ;;
esac
EOF
cat > "$W/bin/python" <<'EOF'
#!/usr/bin/env bash
echo "CUDA=${CUDA_VISIBLE_DEVICES:-none} $*" >> "$FAKE_LOG"
for a in "$@"; do case "$a" in "${FAKE_FAILON:-@@}") echo "fake failure" ; exit 3 ;; esac; done
echo "ALL PASS (fake)"
EOF
chmod +x "$W/bin/git" "$W/bin/python"
run() {   # run the driver in a fresh layout; extra env as arguments; prints the exit code
  local d="$W/case$RANDOM$RANDOM"
  mkdir -p "$d/classification/scripts" "$d/classification/log" "$d/classification/results"
  cp "$SRC" "$d/classification/scripts/"
  [ -n "${PRE_RESULTS:-}" ] && mkdir -p "$d/classification/results/flif-v1-mitbih-x0m"
  [ -n "${PRE_JOINT:-}" ] && mkdir -p "$d/classification/log/flif-v1-mitbih-x0m/joint"
  [ -n "${PRE_LOG:-}" ] && mkdir -p "$d/classification/log/flif-v1-mitbih-x0m" && : > "$d/classification/log/flif-v1-mitbih-x0m/driver.log"
  export FAKE_LOG="$d/calls.txt"
  : > "$FAKE_LOG"
  env -u GPUS PATH="$W/bin:$PATH" PY="$W/bin/python" "$@" bash "$d/classification/scripts/qa24_x0m_run.sh" > "$d/out.txt" 2>&1
  echo $? > "$d/rc"
  LAST="$d"
}
# 1. valid run, GPUS unset (env -u): default GPUs, exact command list (order of the parallel shards is not fixed -> sorted)
run
want=$(printf '%s\n' "CUDA=none -I -B test_qint_eval_x0m.py" "CUDA=none -I -B test_qint_eval.py" "CUDA=none -I -B qint_eval_x0m.py --preflight" \
  "CUDA=0 -X faulthandler -I -B qint_eval_x0m.py --shard 0 --nshard 4" "CUDA=1 -X faulthandler -I -B qint_eval_x0m.py --shard 1 --nshard 4" \
  "CUDA=2 -X faulthandler -I -B qint_eval_x0m.py --shard 2 --nshard 4" "CUDA=3 -X faulthandler -I -B qint_eval_x0m.py --shard 3 --nshard 4" \
  "CUDA=none -X faulthandler -I -B qint_eval_x0m.py --summarize" | sort)
got=$(sort "$LAST/calls.txt")
[ "$(cat "$LAST/rc")" = 0 ] && [ "$got" = "$want" ] && grep -q "ALL DONE" "$LAST/out.txt" && pass || fail "default run: $(cat "$LAST/rc") $got"
# 2. GPUS="2 0": two shards on GPUs 2 and 0
run GPUS="2 0"
want=$(printf '%s\n' "CUDA=none -I -B test_qint_eval_x0m.py" "CUDA=none -I -B test_qint_eval.py" "CUDA=none -I -B qint_eval_x0m.py --preflight" \
  "CUDA=2 -X faulthandler -I -B qint_eval_x0m.py --shard 0 --nshard 2" "CUDA=0 -X faulthandler -I -B qint_eval_x0m.py --shard 1 --nshard 2" \
  "CUDA=none -X faulthandler -I -B qint_eval_x0m.py --summarize" | sort)
got=$(sort "$LAST/calls.txt")
[ "$(cat "$LAST/rc")" = 0 ] && [ "$got" = "$want" ] && pass || fail "GPUS='2 0': $got"
# 3. STOP paths: non-zero exit, no shard started
stopcase() {   # description, env...
  local why="$1"; shift
  run "$@"
  if [ "$(cat "$LAST/rc")" != 0 ] && grep -q STOP "$LAST/out.txt" && ! grep -q -- "--shard" "$LAST/calls.txt"; then pass; else fail "$why: rc $(cat "$LAST/rc") $(cat "$LAST/calls.txt")"; fi
}
stopcase "HEAD is not the tag" FAKE_HEAD=bbbb
stopcase "missing tag" FAKE_TAG=
stopcase "dirty code" FAKE_DIRTY=" M qint_eval_x0m.py"
stopcase "bad GPU id" GPUS="0 7"
stopcase "duplicated GPU" GPUS="1 1"
stopcase "too many GPUs" GPUS="0 1 2 3 0"
stopcase "blank GPUS" GPUS=" "
stopcase "GPUS set but empty" GPUS=
stopcase "git status fails" FAKE_STATUS_FAIL=1
stopcase "x0m tests fail" FAKE_FAILON=test_qint_eval_x0m.py
stopcase "qa19 tests fail" FAKE_FAILON=test_qint_eval.py
stopcase "preflight fails" FAKE_FAILON=--preflight
PRE_RESULTS=1 stopcase "results folder exists"
PRE_JOINT=1 stopcase "joint folder exists"
PRE_LOG=1 stopcase "log folder of an earlier run exists (fix1)"
# fix1: HEAD at the pre-registration commit but not at the correction tag -> STOP
stopcase "HEAD = pre-registration commit, not the correction tag" FAKE_HEAD=pppp FAKE_TAG=aaaa FAKE_PREREG=pppp
# fix1: the earlier log folder is checked before anything is written into it
PRE_LOG=1 run
[ "$(cat "$LAST/rc")" != 0 ] && [ ! -s "$LAST/classification/log/flif-v1-mitbih-x0m/driver.log" ] && [ ! -s "$LAST/calls.txt" ] && pass || fail "earlier log touched"
# 4. a failing shard stops before the summary
run FAKE_FAILON=--shard
[ "$(cat "$LAST/rc")" != 0 ] && ! grep -q -- "--summarize" "$LAST/calls.txt" && pass || fail "shard failure"
# 5. a failing summary is reported
run FAKE_FAILON=--summarize
[ "$(cat "$LAST/rc")" != 0 ] && grep -q "STOP: summary failed" "$LAST/out.txt" && pass || fail "summary failure"
# 6. a dirty .txt file does not block (only .py / .sh)
run FAKE_DIRTY=" M notes.txt"
[ "$(cat "$LAST/rc")" = 0 ] && pass || fail "dirty non-code file"
echo "check_qa24_driver: $NPASS PASS, $NFAIL FAIL"
[ "$NFAIL" -eq 0 ]
