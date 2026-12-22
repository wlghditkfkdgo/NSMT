#!/bin/bash
# MODI 2026-12-23 (qa28 X+; revised after the Codex plan audit AY P1-6 / P2-8): command check of scripts/run_xplus.sh and
#   scripts/qa28_xplus_driver.sh with fake pythons (nothing trains or evaluates). (1) F / M / L x the 5 registered seeds give exactly
#   the expected argument vector (the common options, plus nothing / --neo_memoryless / --neo_late_fuse 1); (2) wrong env values are
#   rejected before python; (3) the driver exits non-zero and stops at the right stage on: a held lock, unregistered code, invalid
#   analytic controls, one failed training job, a failed evaluation gate (exit 2), a STOP judge (exit 3, through tee), an existing
#   results folder; on success it passes analytic.json, raw.txt and 15 rows to the judge and releases the lock; (4) the tracked files of
#   the worktree are unchanged (git diff empty, git exit status checked), so every existing runner / training command is byte-identical.
#   Prints PASS / FAIL lines and 'ALL PASS'.
set -u
W=$(cd "$(dirname "$0")/.." && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
cat > "$T/fakepy" <<'PYEOF'
#!/bin/bash
printf '%s\n' "$@" > "$FAKE_ARGS"
echo "RESULT cond='X' seed=0 dir='/fake'"
PYEOF
chmod +x "$T/fakepy"
np=0; nf=0
pass() { echo "PASS $*"; np=$((np + 1)); }
fail() { echo "FAIL $*"; nf=$((nf + 1)); }
BASE="--xp_data_seed 1 --model myModel --seed SEED --log_dir LOGDIR/XPLUS --gating attn --attn SSA -s --print_epoch 1 -nd 0 -e 30 --warm_up_epoch 0 --num_channels 1 -bs 256 -lr 0.01 --max_lr 0.005 -emb 128 -nh 8 --mlp_ratios 1 --layers 1 --keep_ratio 0.15 --time_layers 2 --alpha 0 --patch_size 32 --no-bias --scheduler cosine --data XPLUS --seq_len 256 --num_classes 4 --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd"
TAIL="--ssa_pe 0 --wd_exclude_1d 1 --token_step 32 --head_pool last --tag xplus_COND_d1_e30 seedSEED"
for C in F M L; do
  case $C in F) X="" ;; M) X=" --neo_memoryless" ;; L) X=" --neo_late_fuse 1" ;; esac
  for S in 42 7 2026 123 1024; do
    export FAKE_ARGS=$T/args_$C$S
    COND=$C S=$S GPU=3 PY="$T/fakepy" RES=$T/res LOG=$T/log bash "$W/scripts/run_xplus.sh" > /dev/null 2>&1
    got=$(tr '\n' ' ' < "$FAKE_ARGS" | sed 's/ $//')
    exp="./train_xplus.py $(echo "$BASE$X $TAIL" | sed "s#SEED#$S#g; s#COND#$C#g; s#LOGDIR#$T/log#g")"
    [ "$got" = "$exp" ] && pass "cmd $C seed $S" || { fail "cmd $C seed $S"; diff <(echo "$exp" | tr ' ' '\n') <(echo "$got" | tr ' ' '\n') | head -5; }
  done
done
rej() { local d=$1; shift; out=$(env "$@" PY="$T/fakepy" FAKE_ARGS=$T/rej RES=$T/res LOG=$T/log bash "$W/scripts/run_xplus.sh" 2>&1); rc=$?
  [ $rc -ne 0 ] && [ ! -e "$T/rej" ] && pass "reject $d" || fail "reject $d ($out)"; rm -f "$T/rej"; }
rej "COND=X" COND=X S=42 GPU=3
rej "COND empty" S=42 GPU=3
rej "S=abc" COND=F S=abc GPU=3
rej "S=-1" COND=F S=-1 GPU=3
rej "GPU=" COND=F S=42 GPU=
rej "GPU=12" COND=F S=42 GPU=12
rej "DSEED=0" COND=F S=42 GPU=3 DSEED=0
rej "DSEED=9 in the registered suite" COND=F S=42 GPU=3 DSEED=9
rej "EPOCHS=1 in the registered suite" COND=F S=42 GPU=3 EPOCHS=1
rej "EPOCHS=0" COND=F S=42 GPU=3 EPOCHS=0 SUITE=scratch-qa28-smoke-x
rej "DSEED=1 in a pilot suite" COND=F S=99 GPU=3 SUITE=scratch-qa28-pilot-x
export FAKE_ARGS=$T/ok_smoke
COND=F S=99 GPU=3 DSEED=9 EPOCHS=1 SUITE=scratch-qa28-smoke-x PY="$T/fakepy" RES=$T/res LOG=$T/log bash "$W/scripts/run_xplus.sh" > /dev/null 2>&1 \
  && grep -qx -- "-e" "$FAKE_ARGS" && grep -qx "9" "$FAKE_ARGS" && pass "scratch smoke accepted (DSEED 9, EPOCHS 1)" || fail "scratch smoke"
# ---- driver (fake python for xplus_eval.py and train_xplus.py)
cat > "$T/fakedrv" <<'PYEOF'
#!/bin/bash
echo "$*" >> "$FAKE_LOG"
case " $* " in
  *" --require_registered "*) exit ${FAKE_REG:-0} ;;
  *" --analytic "*) exit ${FAKE_AN:-0} ;;
  *train_xplus.py*) seed=$(echo " $* " | sed -E 's/.* --seed ([0-9]+) .*/\1/'); c=F
    [[ " $* " == *" --neo_memoryless "* ]] && c=M; [[ " $* " == *" --neo_late_fuse "* ]] && c=L
    [ "$c$seed" = "${FAKE_FAILRUN:-}" ] && exit 1
    echo "RESULT cond='$c' seed=$seed dir='/fake/$c$seed'"; exit 0 ;;
  *" --ckpt "*) o=$(echo " $* " | sed -E 's/.* --out ([^ ]+) .*/\1/'); echo '{}' > "$o"
    [ -n "${FAKE_EVALFAIL:-}" ] && [[ " $* " == *" $FAKE_EVALFAIL "* ]] && exit 2; exit 0 ;;
  *" --summarize "*) echo '{"verdict": "fake"}'; exit ${FAKE_SUM:-0} ;;
esac
exit 9
PYEOF
chmod +x "$T/fakedrv"
drv() { local tag=$1; shift; rm -rf "$T/d_$tag"; mkdir -p "$T/d_$tag/q"; : > "$T/d_$tag/calls"
  env "$@" PY="$T/fakedrv" FAKE_LOG="$T/d_$tag/calls" RES="$T/d_$tag/res" LOG="$T/d_$tag/log" QDIR="$T/d_$tag/q" GPU=3 J=4 \
    bash "$W/scripts/qa28_xplus_driver.sh" > "$T/d_$tag/out" 2>&1; echo $?; }
ncall() { grep -c -- "$2" "$T/d_$1/calls"; }
rc=$(drv ok)
[ "$rc" = 0 ] && [ "$(ncall ok train_xplus.py)" = 15 ] && [ "$(ncall ok ' --ckpt ')" = 15 ] && [ "$(ncall ok ' --summarize ')" = 1 ] \
  && grep -q -- "--summarize $T/d_ok/res/analytic.json $T/d_ok/res/raw.txt $(printf "$T/d_ok/res/rows/row%s.json " $(seq 1 15) | sed 's/ $//') --out" "$T/d_ok/calls" \
  && [ ! -e "$T/d_ok/q/qa28_xplus.lock" ] && pass "driver: success -> exit 0, 15 runs, 15 evals, judge gets analytic.json raw.txt 15 rows, lock released" \
  || { fail "driver success (rc $rc)"; tail -5 "$T/d_ok/out"; }
rm -rf "$T/d_lock"; mkdir -p "$T/d_lock/q/qa28_xplus.lock"; : > "$T/d_lock/calls"
env PY="$T/fakedrv" FAKE_LOG="$T/d_lock/calls" RES="$T/d_lock/res" LOG="$T/d_lock/log" QDIR="$T/d_lock/q" GPU=3 J=4 bash "$W/scripts/qa28_xplus_driver.sh" > "$T/d_lock/out" 2>&1; rc=$?
[ $rc -ne 0 ] && [ ! -s "$T/d_lock/calls" ] && [ -d "$T/d_lock/q/qa28_xplus.lock" ] && pass "driver: held lock -> exit $rc, no python call, the other lock kept" || fail "driver lock (rc $rc)"
rc=$(drv reg FAKE_REG=3); [ "$rc" != 0 ] && [ "$(ncall reg ' --analytic ')" = 0 ] && pass "driver: unregistered code -> exit $rc before the analytic stage" || fail "driver reg (rc $rc)"
rc=$(drv an FAKE_AN=3); [ "$rc" != 0 ] && [ "$(ncall an train_xplus.py)" = 0 ] && pass "driver: invalid analytic controls (exit 3) -> exit $rc, no training" || fail "driver analytic (rc $rc)"
rc=$(drv run FAKE_FAILRUN=M7); [ "$rc" != 0 ] && [ "$(ncall run ' --ckpt ')" = 0 ] && grep -q "STOP: run M/7 failed" "$T/d_run/out" \
  && pass "driver: one failed training job (M seed 7) -> exit $rc, its PID status caught, no evaluation" || { fail "driver run (rc $rc)"; tail -3 "$T/d_run/out"; }
rc=$(drv ev FAKE_EVALFAIL=/fake/M42); [ "$rc" != 0 ] && [ "$(ncall ev ' --summarize ')" = 0 ] && [ "$(ncall ev ' --ckpt ')" -lt 15 ] \
  && pass "driver: a failed evaluation gate (exit 2) -> exit $rc, no judge" || fail "driver eval (rc $rc)"
rc=$(drv sum FAKE_SUM=3); [ "$rc" != 0 ] && grep -q "STOP: judge (exit 3" "$T/d_sum/out" && pass "driver: STOP judge (exit 3) through tee -> exit $rc" || fail "driver judge (rc $rc)"
rm -rf "$T/d_ex"; mkdir -p "$T/d_ex/q" "$T/d_ex/res"; : > "$T/d_ex/calls"
env PY="$T/fakedrv" FAKE_LOG="$T/d_ex/calls" RES="$T/d_ex/res" LOG="$T/d_ex/log" QDIR="$T/d_ex/q" GPU=3 J=4 bash "$W/scripts/qa28_xplus_driver.sh" > "$T/d_ex/out" 2>&1; rc=$?
[ $rc -ne 0 ] && [ "$(ncall ex ' --analytic ')" = 0 ] && pass "driver: existing results folder -> exit $rc before the analytic stage" || fail "driver existing (rc $rc)"
rej_d() { local d=$1; shift; rm -rf "$T/d_r"; mkdir -p "$T/d_r/q"; : > "$T/d_r/calls"
  env "$@" PY="$T/fakedrv" FAKE_LOG="$T/d_r/calls" RES="$T/d_r/res" LOG="$T/d_r/log" QDIR="$T/d_r/q" bash "$W/scripts/qa28_xplus_driver.sh" > /dev/null 2>&1; rc=$?
  [ $rc -ne 0 ] && [ ! -s "$T/d_r/calls" ] && pass "driver: reject $d" || fail "driver: reject $d"; }
rej_d "J=0" GPU=3 J=0
rej_d "J=9" GPU=3 J=9
rej_d "GPU=12" GPU=12 J=4
# ---- tracked files (git exit status checked: a failing git is not read as 'clean')
clean() { local out; out=$(git -C "$1" diff --stat HEAD -- "${2:-.}" 2>&1) || return 2; [ -z "$out" ]; }
clean "$T/not-a-repo"; [ $? -ne 0 ] && pass "a failing git command is not read as an unchanged tree" || fail "git failure read as clean"
clean "$W" . && pass "no tracked file changed below the classification folder (git diff HEAD empty, git exit 0)" || fail "tracked files changed below classification: $(git -C "$W" diff --stat HEAD -- . 2>&1)"
R=$(git -C "$W" rev-parse --show-toplevel) && clean "$R" . && pass "no tracked file changed in the worktree (git diff HEAD empty, git exit 0)" || fail "tracked files changed in the worktree"
echo "$np PASS, $nf FAIL"; [ $nf -eq 0 ] && echo "ALL PASS"
