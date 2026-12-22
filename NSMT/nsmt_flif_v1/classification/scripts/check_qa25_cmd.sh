#!/usr/bin/env bash
# MODI 2026-12-23 (qa25 = X0; revised after the Codex plan audit BC): command check of scripts/qa25_qint_ett_run.sh with a fake python
# (records CUDA_VISIBLE_DEVICES and the arguments, fails or sleeps on request) and a fake git (HEAD / tag / status on request, status
# failure on request). Checks: the exact command sequence for GPUS "0" (default), "0 1 2 3" and "2" (pregate after preflight and before
# every shard, summary on the first GPU after every shard); rejected GPUS values; the STOP paths (HEAD != tag, missing tag, uncommitted
# code in the classification folder or the data_provider, a failing git status, results folder present, failing tests / parity /
# preflight / pregate / shard / summary); the run lock (held -> STOP without any python call and without removing it; removed after a
# successful and after a failing run; a second driver started while the first runs stops). No real python or git call is made by the
# driver here. usage (any folder): bash check_qa25_cmd.sh
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
DRV=$HERE/qa25_qint_ett_run.sh
RES=$HERE/../../forecasting/results/flif-v1-ett-qint
LOCKP=$HERE/../../../scripts/queues/qa25_qint_ett.lock
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
NPASS=0; NFAIL=0
pass() { NPASS=$((NPASS + 1)); echo "PASS $*"; }
fail() { NFAIL=$((NFAIL + 1)); echo "FAIL $*"; }
mkdir -p "$T/bin"
cat > "$T/bin/python" <<'EOF'
#!/usr/bin/env bash
echo "${CUDA_VISIBLE_DEVICES-<unset>}|$*" >> "$FAKELOG"
if [ -n "${SLEEP_PAT:-}" ] && [[ "$*" == *"$SLEEP_PAT"* ]]; then sleep 3; fi
if [ -n "${FAIL_PAT:-}" ] && [[ "$*" == *"$FAIL_PAT"* ]]; then echo "fake failure"; exit 1; fi
echo "fake ok"
EOF
cat > "$T/bin/git" <<'EOF'
#!/usr/bin/env bash
case "$*" in
  "rev-parse HEAD") echo "${FAKE_HEAD}";;
  "rev-parse exp/nsmt-flif-neo-20261223-qa25-prereg^{commit}") [ -n "${FAKE_TAGC}" ] && echo "${FAKE_TAGC}" || exit 128;;
  "status --porcelain --untracked-files=all -- . ../forecasting/data_provider")
    [ -n "${FAKE_GITFAIL:-}" ] && { echo "fatal: fake" >&2; exit 128; }
    printf '%s' "${FAKE_DIRTY:-}";;
  *) echo "unexpected git $*" >&2; exit 2;;
esac
EOF
chmod +x "$T/bin/python" "$T/bin/git"
[ -e "$RES" ] && { echo "STOP: $RES exists before the check"; exit 1; }
[ -e "$LOCKP" ] && { echo "STOP: $LOCKP exists before the check (a qa25 driver may be running)"; exit 1; }

run() {   # run <name> [env assignments...]; sets RC and LOG
  local name=$1; shift
  : > "$T/$name.log"
  env -i PATH="$T/bin:/usr/bin:/bin" HOME="$T" FAKELOG="$T/$name.log" PY="$T/bin/python" LOGD="$T/logd_$name" \
      FAKE_HEAD=aaaa1111 FAKE_TAGC=aaaa1111 "$@" bash "$DRV" > "$T/$name.out" 2>&1
  RC=$?
  LOG=$(cat "$T/$name.log")
}

seq_for() {   # expected fake-python lines for a GPU list
  local -a g; read -r -a g <<< "$1"
  echo "|-I -B test_qint_eval_ett.py"
  echo "|-I -B test_qint_eval.py"
  echo "${g[0]}|-I -B check_qa25_parity.py"
  echo "|-I -B qint_eval_ett.py --preflight"
  echo "${g[0]}|-I -B qint_eval_ett.py --pregate"
  local i
  for i in "${!g[@]}"; do echo "${g[$i]}|-I -B qint_eval_ett.py --shard $i --nshard ${#g[@]}"; done | sort
  echo "${g[0]}|-I -B qint_eval_ett.py --summarize"
}

norm() {   # the shard lines may come in any order: sort them in place, and require them between the pregate and the summary
  local log; log=$(cat)
  local pre sh1 shn su
  pre=$(echo "$log" | grep -n -- '--pregate' | cut -d: -f1 | head -1)
  sh1=$(echo "$log" | grep -n -- '--shard' | cut -d: -f1 | head -1)
  shn=$(echo "$log" | grep -n -- '--shard' | cut -d: -f1 | tail -1)
  su=$(echo "$log" | grep -n -- '--summarize' | cut -d: -f1 | head -1)
  if [ -n "$sh1" ] && { [ -z "$pre" ] || [ "$sh1" -le "$pre" ] || { [ -n "$su" ] && [ "$shn" -ge "$su" ]; }; }; then echo "ORDER BROKEN"; return; fi
  echo "$log" | grep -v -- '--shard' | grep -v -- '--summarize'
  echo "$log" | grep -- '--shard' | sort
  echo "$log" | grep -- '--summarize'
}

# c0-c2: command sequences; the lock is removed after a successful run
for case in "default|" "four|GPUS=0 1 2 3" "two|GPUS=2"; do
  nm=${case%%|*}; ev=${case#*|}
  if [ -z "$ev" ]; then run "$nm"; want=$(seq_for "0"); else run "$nm" "$ev"; want=$(seq_for "${ev#GPUS=}"); fi
  got=$(echo "$LOG" | norm)
  if [ $RC -eq 0 ] && [ "$got" = "$want" ] && grep -q "ALL DONE" "$T/$nm.out" && [ ! -e "$LOCKP" ]; then pass "c0 $nm: exact command sequence, lock released"; else
    fail "c0 $nm: rc $RC"; diff <(echo "$want") <(echo "$got"); cat "$T/$nm.out"; fi
done

# c3: rejected GPUS values (no python call)
for bad in "4" "0 0" "0,1" "" " 0" "0  1" "a" "0 1 2 3 0" "1 2 3 4" "-1" "0 1 "; do
  run rej "GPUS=$bad"
  if [ $RC -ne 0 ] && [ -z "$LOG" ] && grep -q "STOP: GPUS" "$T/rej.out"; then pass "c3 GPUS '$bad' rejected"; else fail "c3 GPUS '$bad': rc $RC log '$LOG'"; fi
done

# c4: provenance STOPs (no python call)
run head FAKE_HEAD=bbbb2222
[ $RC -ne 0 ] && [ -z "$LOG" ] && grep -q "is not the registration tag" "$T/head.out" && pass "c4 HEAD != tag stops" || fail "c4 HEAD != tag"
run notag FAKE_TAGC=
[ $RC -ne 0 ] && [ -z "$LOG" ] && grep -q "not found" "$T/notag.out" && pass "c4 missing tag stops" || fail "c4 missing tag"
run dirty "FAKE_DIRTY= M qint_eval_ett.py"
[ $RC -ne 0 ] && [ -z "$LOG" ] && grep -q "uncommitted code" "$T/dirty.out" && pass "c4 uncommitted .py stops" || fail "c4 uncommitted .py"
run dirty2 "FAKE_DIRTY=?? scripts/new.sh"
[ $RC -ne 0 ] && [ -z "$LOG" ] && pass "c4 untracked .sh stops" || fail "c4 untracked .sh"
run dirty4 'FAKE_DIRTY=?? "scripts/new file.sh"'
[ $RC -ne 0 ] && [ -z "$LOG" ] && pass "c4 untracked quoted .sh name stops" || fail "c4 quoted name"
run dirty5 "FAKE_DIRTY=R  old.py -> old.txt"
[ $RC -ne 0 ] && [ -z "$LOG" ] && pass "c4 a .py renamed away stops" || fail "c4 rename"
run dirty6 "FAKE_DIRTY=?? dataset
 M qint_eval_ett.py"
[ $RC -ne 0 ] && [ -z "$LOG" ] && pass "c4 second status line .py stops" || fail "c4 second line"
run dirty3 "FAKE_DIRTY= M ../forecasting/data_provider/data_loader.py"
[ $RC -ne 0 ] && [ -z "$LOG" ] && grep -q "uncommitted code" "$T/dirty3.out" && pass "c4 uncommitted data_provider .py stops" || fail "c4 data_provider"
run gitfail FAKE_GITFAIL=1
[ $RC -ne 0 ] && [ -z "$LOG" ] && grep -q "STOP: git status failed" "$T/gitfail.out" && pass "c4 failing git status stops" || fail "c4 failing git status"
run clean_other "FAKE_DIRTY=?? dataset"
[ $RC -eq 0 ] && pass "c4 an untracked non-code entry does not stop" || fail "c4 untracked non-code entry"
mkdir "$RES" && { run resx; rmdir "$RES"; }
[ $RC -ne 0 ] && [ -z "$LOG" ] && grep -q "exists" "$T/resx.out" && pass "c4 existing results folder stops" || fail "c4 existing results folder"
[ -e "$RES" ] && { fail "results folder left behind"; rmdir "$RES"; }

# c5: failing steps stop the driver before the next step; the lock is released after a failure
check_stop() {   # name pattern last_expected_line
  run "$1" "FAIL_PAT=$2"
  local last; last=$(echo "$LOG" | tail -1)
  if [ $RC -ne 0 ] && [ "$last" = "$3" ] && ! echo "$LOG" | grep -q -- "--summarize" && [ ! -e "$LOCKP" ]; then pass "c5 failing '$2' stops after it"; else
    fail "c5 failing '$2': rc $RC last '$last'"; fi
}
check_stop f_test "test_qint_eval_ett.py" "|-I -B test_qint_eval_ett.py"
check_stop f_qint "test_qint_eval.py" "|-I -B test_qint_eval.py"
check_stop f_par "check_qa25_parity.py" "0|-I -B check_qa25_parity.py"
check_stop f_pre "--preflight" "|-I -B qint_eval_ett.py --preflight"
check_stop f_gate "--pregate" "0|-I -B qint_eval_ett.py --pregate"
check_stop f_shard "--shard 0" "0|-I -B qint_eval_ett.py --shard 0 --nshard 1"
run f_sum "FAIL_PAT=--summarize"
[ $RC -ne 0 ] && grep -q "STOP: summary failed" "$T/f_sum.out" && ! grep -q "ALL DONE" "$T/f_sum.out" && [ ! -e "$LOCKP" ] && pass "c5 failing summary stops" || fail "c5 failing summary"
run f_gate4 "GPUS=0 1 2 3" "FAIL_PAT=--pregate"
[ $RC -ne 0 ] && ! echo "$LOG" | grep -q -- '--shard' && grep -q "no shard started" "$T/f_gate4.out" && pass "c5 failing pregate starts no shard" || fail "c5 failing pregate"
run f_shard4 "GPUS=0 1 2 3" "FAIL_PAT=--shard 2"
[ $RC -ne 0 ] && [ "$(echo "$LOG" | grep -c -- '--shard')" -eq 4 ] && ! echo "$LOG" | grep -q -- "--summarize" && pass "c5 one failing shard of 4 stops before the summary" || fail "c5 one failing shard of 4"

# c6: the run lock
mkdir "$LOCKP" && echo "someone" > "$LOCKP/owner" && { run held; }
[ $RC -ne 0 ] && [ -z "$LOG" ] && grep -q "run lock" "$T/held.out" && [ "$(cat "$LOCKP/owner" 2>/dev/null)" = "someone" ] && pass "c6 a held lock stops without a python call and stays" || fail "c6 held lock"
rm -rf "$LOCKP"
: > "$T/first.log"
env -i PATH="$T/bin:/usr/bin:/bin" HOME="$T" FAKELOG="$T/first.log" PY="$T/bin/python" LOGD="$T/logd_first" FAKE_HEAD=aaaa1111 FAKE_TAGC=aaaa1111 \
    SLEEP_PAT=--preflight bash "$DRV" > "$T/first.out" 2>&1 &
p1=$!
sleep 1
run second
wait $p1; rc1=$?
[ $rc1 -eq 0 ] && grep -q "ALL DONE" "$T/first.out" && [ $RC -ne 0 ] && [ -z "$LOG" ] && grep -q "run lock" "$T/second.out" && [ ! -e "$LOCKP" ] \
  && pass "c6 a second driver during a run stops; the first completes and releases the lock" || fail "c6 concurrent drivers: rc1 $rc1 rc2 $RC"
[ -e "$LOCKP" ] && { fail "lock left behind"; rm -rf "$LOCKP"; }

echo "$NPASS PASS, $NFAIL FAIL"
[ $NFAIL -eq 0 ] && echo "ALL PASS" || { echo "SOME FAILED"; exit 1; }
