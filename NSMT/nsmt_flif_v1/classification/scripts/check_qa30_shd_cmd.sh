#!/usr/bin/env bash
# MODI 2026-12-23 (qa30; rewritten after Codex plan audit BD P1-7 / P1-2 / P2-5 / P2-9): command check of the SHD runner / driver and of
# the --neo_linrec default; nothing trained. A fake python prints its arguments and fails; a fake git answers the driver tests.
#   k0 default path unchanged against the real reference commit BASE (BD P2-9):
#      (a) git diff BASE (the working tree, committed or not): every modified / deleted / renamed file is in ALLOW (default the three
#          qa30 shared files), no existing runner (.sh) changed; added files are listed
#      (b) every legacy command line (run_mitbih4.sh from the qa15 / qa16 drivers >= 134, run_rhythm.sh for 16 SHD / CinC conditions
#          = 32, run_ett_dual.sh from the qa17 driver >= 36) is parsed by the BASE config.py and the current one into the same
#          options (the current one adds only neo_linrec = 0) and the same run folder
#      (c) the same legacy lines through the BASE runners (git archive of BASE, read only) and the current runners give the same
#          python argv, byte for byte after the tree / scratch prefixes, the same exit code and the same stdout name
#   k1 every new runner line (6 conditions x PE 0 / 1 x 5 seeds) is read by the training parser and its effective options equal the
#      registered table; pairs differ from F only in the registered switches; PE 1 differs from PE 0 only in ssa_pe
#   k2 the driver queues are exactly the registered tables (stage 1: 2 gate lines, stage 2: 30); STAGE=3, ARM_PE1 other than 0 and an
#      existing queue file are refused
#   k3 the runner refuses wrong environment values / arguments before python (no stdout file written)
#   k4 the model built from each registered line (CPU) passes train_shd_qa30.check_model(args, model, cond) and has the registered
#      parameter counts; check_model refuses a wrong condition, mean pooling changed, memoryless removed, linrec off, ssa_pe off;
#      M and D (PE 0) give the same logits under frame permutations (float64; F = positive control; all sensitive to the input)
#   k5 the driver, in a scratch copy with a fake runner / feature script / git (BD P1-2): refusals (bias arm, gpu slots, the suite
#      lock, a missing tag, HEAD != tag, git failure, changed code, existing results), a failed job, a gate mismatch, a SKIP line,
#      HEAD moving during a stage, a failed feature baseline, and the judge's exit code returned
# usage (from NSMT/): BASE=<reference commit> bash nsmt_flif_v1/classification/scripts/check_qa30_shd_cmd.sh <scratch dir>
#   <scratch dir>: new or empty, outside any git checkout; the work goes into a new mktemp folder inside it, removed at the end
#   unless KEEP=1 (nothing else is ever removed). ALLOW="<repo paths>" replaces the k0a list (integration).
set -u
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
SPA=${1:?scratch dir (new or empty, outside any git checkout)}
BASE=${BASE:?BASE=<the reference commit, e.g. 6dd0070fc>}
git rev-parse -q --verify "$BASE^{commit}" >/dev/null || { echo "BASE $BASE is not a commit"; exit 1; }
if [ -e "$SPA" ] || [ -L "$SPA" ]; then
  [ -d "$SPA" ] && [ ! -L "$SPA" ] || { echo "$SPA exists and is not a plain directory: refused"; exit 1; }
  [ -z "$(ls -A "$SPA")" ] || { echo "$SPA exists and is not empty: refused"; exit 1; }
else
  mkdir -p "$SPA" || exit 1
fi
SPA=$(cd "$SPA" && pwd -P)
git -C "$SPA" rev-parse --is-inside-work-tree >/dev/null 2>&1 && { echo "$SPA is inside a git checkout: refused"; exit 1; }
SP=$(mktemp -d "$SPA/qa30cmd.XXXXXX") || exit 1
cleanup() { if [ "${KEEP:-0}" = 1 ]; then echo "kept $SP"; else case "$SP" in "$SPA"/qa30cmd.??????) rm -rf -- "$SP" ;; esac; fi; }
trap cleanup EXIT
mkdir -p "$SP/fakebin" "$SP/old" "$SP/oldtree" "$SP/fakegit"
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
CS=nsmt_flif_v1/classification/scripts; FS=nsmt_flif_v1/forecasting/scripts; RS=$CS/run_shd_qa30.sh
TOP=$(git rev-parse --show-toplevel) || exit 1
git show "$BASE:NSMT/nsmt_flif_v1/classification/config.py" > "$SP/old/config.py" || { echo "cannot read the base config.py"; exit 1; }
git -C "$TOP" archive "$BASE" NSMT/scripts NSMT/nsmt_flif_v1/classification/scripts NSMT/nsmt_flif_v1/forecasting/scripts | tar -x -C "$SP/oldtree" \
  || { echo "cannot extract the BASE runners"; exit 1; }
# k0a
git diff --name-status "$BASE" -- . > "$SP/diff.txt" || { echo "git diff failed"; exit 1; }
git ls-files --others --exclude-standard -- . | grep -vE '/(results|log|dataset|queues)/' > "$SP/untracked.txt"
echo "${ALLOW:-NSMT/nsmt_flif_v1/classification/config.py NSMT/nsmt_flif_v1/classification/load_model.py NSMT/nsmt_flif_v1/classification/neurons.py}" > "$SP/allow.txt"
# legacy lines
QONLY=$SP/l1.txt STAGE=1 bash $FS/qa16_driver.sh >/dev/null && QONLY=$SP/l2.txt STAGE=2 bash $FS/qa16_driver.sh >/dev/null || exit 1
QONLY=$SP/l3.txt STAGE=1 bash $FS/qa15_driver.sh >/dev/null && QONLY=$SP/l4.txt STAGE=2 bash $FS/qa15_driver.sh >/dev/null || exit 1
QONLY=$SP/l5.txt STAGE=2 bash $FS/qa17_driver.sh >/dev/null 2>&1 || QONLY=$SP/l5.txt bash $FS/qa17_driver.sh >/dev/null 2>&1 || : > "$SP/l5.txt"
cat "$SP/l1.txt" "$SP/l2.txt" "$SP/l3.txt" "$SP/l4.txt" | grep run_mitbih4 > "$SP/legacy.txt"
grep run_ett_dual "$SP/l5.txt" >> "$SP/legacy.txt"
for d in SHD CINC2017; do for c in nsmt_lif nsmt_flif nsmt_pop spk_ssa mix_flif_bidir mix_pop_bidir mix_lif_bidir mix_none spk_ssa_nope nsmt_lif_pe \
  mix_lif_bidir_pe mix_lif_rec_bidir mix_sjlif_bidir nsmt_pop_auxoff nsmt_pop_full nsmt_pop_psi0.5; do
  echo "DATA=$d COND=$c bash $CS/run_rhythm.sh 42"; done; done >> "$SP/legacy.txt"
# new lines and queues (k2)
for st in 1 2; do QONLY=$SP/q$st.txt STAGE=$st bash $CS/qa30_shd_driver.sh || { echo "driver QONLY stage $st failed"; exit 1; }; done
qref() { local tag=$1; shift; ( "$@" ) > "$SP/$tag.out" 2>&1; echo "$tag|$?|$( [ -e "$SP/$tag.q" ] && echo FILE || echo NOFILE )|$(head -1 "$SP/$tag.out" | cut -c1-90 | tr '|' '/')" >> "$SP/qref.txt"; }
: > "$SP/qref.txt"
qref r_stage3 env QONLY=$SP/r_stage3.q STAGE=3 bash $CS/qa30_shd_driver.sh
qref r_arm1 env ARM_PE1=1 QONLY=$SP/r_arm1.q STAGE=1 bash $CS/qa30_shd_driver.sh
qref r_armx env ARM_PE1=yes QONLY=$SP/r_armx.q STAGE=1 bash $CS/qa30_shd_driver.sh
qref r_arm0 env ARM_PE1=0 QONLY=$SP/r_arm0.q STAGE=1 bash $CS/qa30_shd_driver.sh
cp "$SP/q1.txt" "$SP/r_exist.q"; qref r_exist env QONLY=$SP/r_exist.q STAGE=1 bash $CS/qa30_shd_driver.sh
cmp -s "$SP/q1.txt" "$SP/r_exist.q" && echo "r_exist_unchanged|0||" >> "$SP/qref.txt" || echo "r_exist_unchanged|1||" >> "$SP/qref.txt"
for pe in 0 1; do for c in F M S P L D; do for s in 42 7 2026 123 1024; do echo "COND=$c PE=$pe SUITE=chk bash $RS $s"; done; done; done > "$SP/all.txt"
export PY=$SP/fakebin/python DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
RP=${RP:-/home/yschoi/.conda/envs/snn_recall/bin/python}; CLSDIR=$PWD/nsmt_flif_v1/classification; NSMT=$PWD
: > "$SP/argv.txt"; : > "$SP/argv_old.txt"
run() {   # run <tag> <command>: own RES / LOG per line; GPU 0 appended (the runner's 2nd argument)
  local tag=$1; shift; local d=$SP/run/$tag; mkdir -p "$d/res" "$d/log"
  ( export RES=$d/res LOG=$d/log; eval "$* 0" ) > "$d/runner.out" 2>&1
  local rc=$?
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  local n; n=$( [ -n "$f" ] && basename "$f" | sed -E 's/_[0-9a-f]*\.stdout$//' || echo NONE)
  echo "$tag|$rc|$n|$(head -1 "$d/runner.out" | cut -c1-90 | tr '|' '/')|$a" >> "$SP/argv.txt"
}
run_old() {   # the same through the BASE runners (k0c); RES / LOG under run_old
  local tag=$1; shift; local d=$SP/run_old/$tag; mkdir -p "$d/res" "$d/log"
  ( cd "$SP/oldtree/NSMT" && export RES=$d/res LOG=$d/log; eval "$* 0" ) > "$d/runner.out" 2>&1
  local rc=$?
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  local n; n=$( [ -n "$f" ] && basename "$f" | sed -E 's/_[0-9a-f]*\.stdout$//' || echo NONE)
  echo "$tag|$rc|$n|$(head -1 "$d/runner.out" | cut -c1-90 | tr '|' '/')|$a" >> "$SP/argv_old.txt"
}
j=0; while read -r l; do j=$((j+1)); run "L$j" "$l"; run_old "L$j" "$l"; done < "$SP/legacy.txt"
j=0; while read -r l; do j=$((j+1)); run "A$j" "$l"; done < "$SP/all.txt"
for st in 1 2; do j=0; while read -r l; do j=$((j+1)); run "Q${st}_$j" "$l"; done < "$SP/q$st.txt"; done
# k3 rejections (each must exit != 0 with no stdout file)
R=0
for e in "COND=" "COND=U" "COND=f" "COND='F '" "COND=F PE=2" "COND=F PE=01" "COND=F EPOCHS=0" "COND=F EPOCHS=abc" "COND=F EPOCHS=-1" \
         "COND=F EPOCHS=1.5" "COND=F LR=0.01" "COND=F BS=64" "COND=F WD=0" "COND=F SUITE='a b'" "COND=F SUITE=../x" "COND=F SUITE=.hidden" \
         "COND=F SUITE=.." "COND=F SUITE=-x"; do
  R=$((R+1)); run "X$R" "$e bash $RS 42"; done
R=$((R+1)); run "X$R" "COND=F bash $RS abc"; R=$((R+1)); run "X$R" "COND=F bash $RS -1"; R=$((R+1)); run "X$R" "COND=F bash $RS 01"
R=$((R+1)); d=$SP/run/X$R; mkdir -p "$d"; ( cd "$d" && COND=F RES=res LOG=log PY=$PY bash "$NSMT/$RS" 42 0 ) > "$d/runner.out" 2>&1
echo "X$R|$?|$(ls "$d"/log/*.stdout 2>/dev/null | head -1 || true)|$(head -1 "$d/runner.out" | cut -c1-90 | tr '|' '/')|" >> "$SP/argv.txt"
R=$((R+1)); d=$SP/run/X$R; mkdir -p "$d/res" "$d/log"; ( export RES=$d/res LOG=$d/log; COND=F bash $RS 42 10 ) > "$d/runner.out" 2>&1
echo "X$R|$?|$(ls "$d"/log/*.stdout 2>/dev/null | head -1 || echo NONE)|$(head -1 "$d/runner.out" | cut -c1-90 | tr '|' '/')|" >> "$SP/argv.txt"
R=$((R+1)); d=$SP/run/X$R; mkdir -p "$d/res" "$d/log"; ( export RES=$d/res LOG=$d/log; COND=F bash $RS 42 x ) > "$d/runner.out" 2>&1
echo "X$R|$?|$(ls "$d"/log/*.stdout 2>/dev/null | head -1 || echo NONE)|$(head -1 "$d/runner.out" | cut -c1-90 | tr '|' '/')|" >> "$SP/argv.txt"
echo "$R" > "$SP/nreject.txt"
# k5 driver fail-closed: a scratch copy (no git; a fake git on PATH), a fake runner and feature script, the real judge and pool
DT=$SP/drvtpl/NSMT; DC=$DT/nsmt_flif_v1/classification
mkdir -p "$DT/scripts" "$DC/scripts" "$DC/results/flif-v1-shd-qa30-smoke" "$DC/dataset/shd"
cp scripts/gpu_pool2.sh "$DT/scripts/"; cp $CS/qa30_shd_driver.sh "$DC/scripts/"; cp nsmt_flif_v1/classification/summarize_qa30_shd.py "$DC/"
cp nsmt_flif_v1/classification/results/flif-v1-shd-qa30-smoke/raw.txt "$DC/results/flif-v1-shd-qa30-smoke/"
ln -s "$(readlink -f nsmt_flif_v1/classification/dataset/shd/shd_bin10ms_1s.npz)" "$DC/dataset/shd/shd_bin10ms_1s.npz"
cat > "$DC/scripts/run_shd_qa30.sh" <<'EOF'
#!/usr/bin/env bash
# fake runner (k5): writes rows the way run_shd_qa30.sh does, per FAKE_MODE
S=$1; W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; RES=$W/results/$SUITE; mkdir -p "$RES"; M=${FAKE_MODE:-ok}
if [ "$SUITE" = flif-v1-shd-qa30-gate ]; then
  [ "$M" = gatefail ] && [ "$COND" = F ] && exit 1
  l=$(grep " cond=$COND pe=0 seed=42 " "$W/results/flif-v1-shd-qa30-smoke/raw.txt" | sed "s/ sha=6dd0070fc / sha=$(cat "$FAKE_DIR/short") /")
  [ "$M" = gatediff ] && [ "$COND" = F ] && l=$(echo "$l" | sed 's/ macro_f1=0.286096 / macro_f1=0.286097 /')
  echo "$l" >> "$RES/raw.txt"; exit 0
fi
[ "$M" = skip ] && [ "$COND" = D ] && [ "$S" = 1024 ] && { echo "SKIP(rc=1, no result) cond=$COND seed=$S" >> "$RES/raw.txt"; exit 1; }
[ "$M" = rc1 ] && [ "$COND" = L ] && [ "$S" = 7 ] && { echo "RESULT fake cond=$COND seed=$S" >> "$RES/raw.txt"; exit 1; }
[ "$M" = headmove ] && [ "$COND" = F ] && [ "$S" = 42 ] && echo 0000000000000000000000000000000000000002 > "$FAKE_DIR/head"
echo "RESULT exp=nsmt_flif_v1_shd_qa30 dataset=SHD cond=$COND pe=0 seed=$S fake=1 sha=$(cat "$FAKE_DIR/short")" >> "$RES/raw.txt"
EOF
cat > "$DC/shd_feature_baseline_qa30.py" <<'EOF'
import os, sys
a = sys.argv; out = a[a.index('--out') + 1]; sha = a[a.index('--sha') + 1]
if os.environ.get('FAKE_MODE') == 'featfail':
    sys.exit(3)
open(os.path.join(out, 'raw.txt'), 'x').write(f'RESULT exp=nsmt_flif_v1_shd_qa30_feat fake=1 sha={sha}\n')
EOF
cat > "$SP/fakegit/git" <<'EOF'
#!/usr/bin/env bash
# fake git (k5): HEAD / tag / short sha from FAKE_DIR files; status per FAKE_STATUS_RC / FAKE_DIRTY
case "$1 $2" in
  "rev-parse --verify") cat "$FAKE_DIR/head" ;;
  "rev-parse -q") [ -s "$FAKE_DIR/tag" ] && cat "$FAKE_DIR/tag" || exit 1 ;;
  "rev-parse --short") cat "$FAKE_DIR/short" ;;
  "status --porcelain") [ "${FAKE_STATUS_RC:-0}" = 0 ] || exit 128; [ -n "${FAKE_DIRTY:-}" ] && echo "$FAKE_DIRTY"; exit 0 ;;
  "ls-files --others") exit 0 ;;
  *) echo "fake git: unexpected $*" >&2; exit 99 ;;
esac
EOF
chmod +x "$SP/fakegit/git" "$DC/scripts/run_shd_qa30.sh"
: > "$SP/drv.txt"
drv() {   # drv <name> <env assignments...> -- <driver args...>
  local name=$1; shift; local c=$SP/drv/$name; mkdir -p "$c"; cp -a "$SP/drvtpl/NSMT" "$c/NSMT"; mkdir -p "$c/fake"
  echo 00000000000000000000000000000000000000a1 > "$c/fake/head"; cp "$c/fake/head" "$c/fake/tag"; echo 1234abc > "$c/fake/short"
  local envs=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  [ -n "${PRE:-}" ] && ( cd "$c/NSMT" && FAKE_DIR=$c/fake eval "$PRE" )
  ( cd "$c/NSMT" && env PATH="$SP/fakegit:$PATH" FAKE_DIR="$c/fake" PY="$RP" ${envs[@]+"${envs[@]}"} bash nsmt_flif_v1/classification/scripts/qa30_shd_driver.sh "$@" ) \
    > "$c/out.txt" 2>&1
  local rc=$?
  echo "$name|$rc|$(grep -E 'STOP|judge rc|gate PASS|another|ARM_PE1|gpu slots' "$c/out.txt" | tail -1 | cut -c1-160 | tr '|' '/')|$(ls "$c/NSMT/nsmt_flif_v1/classification/scripts/queues" 2>/dev/null | tr '\n' ' ')" >> "$SP/drv.txt"
}
drv d_arm ARM_PE1=1 -- 0,0
drv d_nogpu --
drv d_badgpu -- a,b
mkdir -p "$SP/lockhold"; PRE='mkdir -p nsmt_flif_v1/classification/scripts/queues; (flock -x 9; touch "$FAKE_DIR/held"; sleep 20) 9>nsmt_flif_v1/classification/scripts/queues/qa30-shd.lock & for i in $(seq 50); do [ -e "$FAKE_DIR/held" ] && break; sleep 0.1; done' \
  drv d_lock -- 0,0
PRE=': > "$FAKE_DIR/tag"' drv d_notag -- 0,0
PRE='echo 00000000000000000000000000000000000000b2 > "$FAKE_DIR/tag"' drv d_head -- 0,0
drv d_gitfail FAKE_STATUS_RC=128 -- 0,0
drv d_dirty "FAKE_DIRTY= M nsmt_flif_v1/classification/neurons.py" -- 0,0
PRE='mkdir -p nsmt_flif_v1/classification/results/flif-v1-shd-qa30' drv d_exists -- 0,0
PRE='mkdir -p nsmt_flif_v1/classification/log/flif-v1-shd-qa30-feat' drv d_existslog -- 0,0
drv d_gatefail FAKE_MODE=gatefail -- 0,0
drv d_gatediff FAKE_MODE=gatediff -- 0,0
drv d_skip FAKE_MODE=skip -- 0,0,0
drv d_rc1 FAKE_MODE=rc1 -- 0,0,0
drv d_headmove FAKE_MODE=headmove -- 0
drv d_featfail FAKE_MODE=featfail -- 0,0,0
drv d_judge -- 0,0,0,0
c=$SP/drv/d_judge; ( cd "$c/NSMT" && env PATH="$SP/fakegit:$PATH" FAKE_DIR="$c/fake" PY="$RP" bash nsmt_flif_v1/classification/scripts/qa30_shd_driver.sh 0,0 ) > "$c/out2.txt" 2>&1
echo "d_rerun|$?|$(grep -E 'STOP' "$c/out2.txt" | head -1 | cut -c1-160 | tr '|' '/')|" >> "$SP/drv.txt"
wait
cd "$SP" && LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 \
  "$RP" -B - "$SP" "$CLSDIR" "$NSMT" <<'EOF'
import importlib.util, io, contextlib, os, sys
sp, clsdir, nsmt = sys.argv[1:4]
sys.path.insert(0, clsdir)
import config as NEW                    # the training parser (current)
spec = importlib.util.spec_from_file_location('config_old', f'{sp}/old/config.py'); OLD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OLD)
import summarize_qa30_shd as J
CNT, FAIL, BY = [0, 0], [], {}
def ok(n, c, m=''):
    CNT[0 if c else 1] += 1
    k = n.split()[0]; BY.setdefault(k, [0, 0])[0 if c else 1] += 1
    if not c:
        FAIL.append(n); print('FAIL', n, m)
    elif os.environ.get('QA30_VERBOSE'):
        print('PASS', n, m)
def table(p):
    out = {}
    for ln in open(p):
        t, rc, n, m, a = ln.rstrip('\n').split('|', 4)
        out[t] = dict(rc=rc, name=n, msg=m, argv=a)
    return out
L, LO = table(f'{sp}/argv.txt'), table(f'{sp}/argv_old.txt')
def split(a):
    t = a.split(); i = next(k for k, x in enumerate(t) if x.endswith('.py'))
    return os.path.basename(t[i]), t[i + 1:]
def parse(mod, script, argv):
    old = sys.argv
    try:
        sys.argv = [script] + argv
        if script == 'train_forecast.py':
            import train_forecast
            train_forecast.split_args()
        with contextlib.redirect_stdout(io.StringIO()):
            cfg = mod.parse_arguments()
            c = mod.Config(); c.set_args(cfg)
        return vars(cfg), c.save_result_path
    finally:
        sys.argv = old
# ---------------- k0a: against the real BASE commit
allow = set(open(f'{sp}/allow.txt').read().split())
mod, added = [], []
for ln in open(f'{sp}/diff.txt'):
    st, *paths = ln.rstrip('\n').split('\t')
    (added if st == 'A' else mod).append((st, paths))
mpaths = [p for st, ps in mod for p in ps]
ok('k0a changed / deleted / renamed files vs BASE are all in ALLOW', set(mpaths) <= allow, str(sorted(set(mpaths) - allow)))
ok('k0a every ALLOW file is modified (M) vs BASE', allow <= {p for st, ps in mod if st == 'M' for p in ps}, str(sorted(allow)))
ok('k0a no existing runner (.sh) changed or deleted', not any(p.endswith('.sh') for p in mpaths), str(mpaths))
print('k0a added vs BASE (committed):', [p for _, ps in added for p in ps][:20], '| untracked:', [l.strip() for l in open(f'{sp}/untracked.txt')][:20])
# ---------------- k0b / k0c
fam = {'run_mitbih4': 0, 'run_rhythm': 0, 'run_ett_dual': 0}
legacy = [x.strip() for x in open(f'{sp}/legacy.txt') if x.strip()]
def norm(a):
    return a.replace(f'{sp}/oldtree/NSMT', nsmt).replace(f'{sp}/run_old/', f'{sp}/run/')
for j, l in enumerate(legacy, 1):
    t = f'L{j}'; d = L[t]; o = LO.get(t)
    f = next(k for k in fam if f'/{k}.sh' in l)
    ok(f'k0b {t} legacy line reached python', d['argv'] != '', d['msg'])
    ok(f'k0c {t} BASE runner: same argv byte for byte (prefixes normalised)', o is not None and norm(o['argv']) == d['argv'],
       '' if o is None else f"{norm(o['argv'])[:200]} vs {d['argv'][:200]}")
    ok(f'k0c {t} BASE runner: same exit code and stdout name', o is not None and (o['rc'], o['name']) == (d['rc'], d['name']),
       '' if o is None else f"{o['rc']} {o['name']} vs {d['rc']} {d['name']}")
    if not d['argv']:
        continue
    s, av = split(d['argv'])
    vo, po = parse(OLD, s, av); vn, pn = parse(NEW, s, av)
    extra = set(vn) - set(vo)
    ok(f'k0b {t} only neo_linrec added', extra == {'neo_linrec'} and set(vo) <= set(vn), str(set(vn) ^ set(vo)))
    ok(f'k0b {t} neo_linrec = 0', vn.get('neo_linrec') == 0)
    ok(f'k0b {t} same options', all(vo[k] == vn[k] for k in vo), str([k for k in vo if vo[k] != vn.get(k)]))
    ok(f'k0b {t} same run folder', po == pn, f'{po} vs {pn}')
    ok(f'k0b {t} no _nlr', '_nlr' not in pn)
    fam[f] += 1
print(f'k0b legacy lines parsed per family: {fam}')
ok('k0b MIT-BIH run_mitbih4 lines >= 134', fam['run_mitbih4'] >= 134, str(fam))
ok('k0b run_rhythm lines = 32 (16 conditions x SHD / CinC)', fam['run_rhythm'] == 32, str(fam))
ok('k0b ETT run_ett_dual lines >= 36', fam['run_ett_dual'] >= 36, str(fam))
# ---------------- k1
COMMON = dict(data='SHD', patch_size=1, token_step=1, token_pad=0, embed_dim=128, num_heads=8, mlp_ratios=1.0, keep_ratio=0.0, alpha=0.0,
              tau=2.0, bias=False, scheduler='cosine', batch_size=32, eval_bs=32, lr=0.001, weight_decay=1e-4, wd_exclude_1d=1, epoch=50,
              hippo_T=4, neuron_all='lif', gating='attn', warm_up_epoch=0, pos_emb=False, model='myModel', best_save=True, neo_mtq='none')
NEO = dict(neo_neuron='pop_lif', neo_where='both', pop_soma_init=0.5, hippo_xattn=True, hippo_xattn_mode='query', neo_grad=1.0,
           neo_res='ms', neo_readout='memd', neo_linrec=1, hippo_ssa=False)
SW = dict(neo_memoryless=False, neo_shuffle=False, neo_qpos=0, neo_late_fuse=0)
TAB = {'F': dict(NEO, **SW), 'M': dict(NEO, **dict(SW, neo_memoryless=True)), 'S': dict(NEO, **dict(SW, neo_shuffle=True)),
       'P': dict(NEO, **dict(SW, neo_memoryless=True, neo_qpos=1)), 'L': dict(NEO, **dict(SW, neo_late_fuse=1)),
       'D': dict(SW, hippo_ssa=True, hippo_xattn=False, neo_linrec=0)}
DIFF = {'M': {'neo_memoryless'}, 'S': {'neo_shuffle'}, 'P': {'neo_memoryless', 'neo_qpos'}, 'L': {'neo_late_fuse'}}
SEEDS = ('42', '7', '2026', '123', '1024')
ALL = [x.strip() for x in open(f'{sp}/all.txt') if x.strip()]
V, FOLD, NAMES = {}, {}, {}
for j, l in enumerate(ALL, 1):
    d = L[f'A{j}']; tok = dict(x.split('=', 1) for x in l.split() if '=' in x); c, pe = tok['COND'], tok['PE']; s = l.split()[-1]
    ok(f'k1 {c}{pe} s{s} reached python', d['argv'] != '' and d['rc'] != '0', d['msg'])
    sc, av = split(d['argv'])
    ok(f'k1 {c}{pe} s{s} script train_shd_qa30.py', sc == 'train_shd_qa30.py', sc)
    v, p = parse(NEW, sc, av)
    want = dict(COMMON, **TAB[c], ssa_pe=int(pe), seed=int(s), tag=[f'{c}_pe{pe}', f'seed{s}'])
    bad = {k: (v.get(k), w) for k, w in want.items() if v.get(k) != w or type(v.get(k)) is not type(w)}
    ok(f'k1 {c}{pe} s{s} effective options = registered', not bad, str(bad))
    ok(f'k1 {c}{pe} s{s} options added by streams merged before qa30 at their defaults (qa29 neo_key_neo 0 when present)',
       v.get('neo_key_neo', 0) == 0, str(v.get('neo_key_neo')))
    V[(c, pe, s)], FOLD[(c, pe, s)], NAMES[(c, pe, s)] = v, p, d['name']
    base = os.path.basename(p)
    ok(f'k1 {c}{pe} s{s} folder _nlr iff not D', ('_nlr' in base) == (c != 'D'), base)
    ok(f'k1 {c}{pe} s{s} folder _nope iff PE 0', ('_nope' in base) == (pe == '0'), base)
    if pe == '0':
        ok(f'k1 {c}{pe} s{s} folder = the judge registered name', base == J.BASE[c].format(s=s), base)
    ok(f'k1 {c}{pe} s{s} stdout name', d['name'] == f'SHD_{c}_pe{pe}_seed{s}_e50_' + d['name'].split('_e50_')[-1] and '_e50_' in d['name'], d['name'])
skip = {'tag', 'seed', 'log_dir'}   # log_dir: each checked line has its own scratch LOG
for (c, pe, s), v in V.items():
    if c in DIFF:
        f = V[('F', pe, s)]
        dk = {k for k in set(v) | set(f) if v.get(k) != f.get(k)} - skip
        ok(f'k1 pair {c}{pe} - F{pe} s{s} differ only in {sorted(DIFF[c])}', dk == DIFF[c], str(sorted(dk)))
    if pe == '1':
        z = V[(c, '0', s)]
        dk = {k for k in set(v) | set(z) if v.get(k) != z.get(k)} - skip
        ok(f'k1 pair {c}1 - {c}0 s{s} differ only in ssa_pe', dk == {'ssa_pe'}, str(sorted(dk)))
ok('k1 folders distinct', len(set(FOLD.values())) == len(FOLD))
ok('k1 stdout names distinct', len(set(NAMES.values())) == len(NAMES))
# ---------------- k2
def qrows(st):
    out = []
    for j, l in enumerate([x.strip() for x in open(f'{sp}/q{st}.txt') if x.strip()], 1):
        tok = dict(x.split('=', 1) for x in l.split() if '=' in x)
        out.append((tok.get('COND'), tok.get('PE', '0'), l.split()[-1], tok.get('SUITE'), tok.get('EPOCHS', '50'), f'Q{st}_{j}'))
    return out
q1, q2 = qrows(1), qrows(2)
ok('k2 stage 1 = F / D seed 42, 1 epoch, gate suite', sorted(r[:5] for r in q1) == [('D', '0', '42', 'flif-v1-shd-qa30-gate', '1'), ('F', '0', '42', 'flif-v1-shd-qa30-gate', '1')], str(q1))
ok('k2 stage 2 = 6 conditions x 5 seeds, PE 0, main suite, 50 epochs',
   sorted(r[:5] for r in q2) == sorted((c, '0', s, 'flif-v1-shd-qa30', '50') for c in 'FMSPLD' for s in SEEDS), str(len(q2)))
for r in q1 + q2:
    d = L[r[5]]
    ok(f'k2 {r[5]} reached python', d['argv'] != '', d['msg'])
    sc, av = split(d['argv']); v, p = parse(NEW, sc, av)
    want = dict(COMMON, **TAB[r[0]], ssa_pe=int(r[1]), seed=int(r[2]), epoch=int(r[4]))
    bad = {k: (v.get(k), w) for k, w in want.items() if v.get(k) != w}
    ok(f'k2 {r[5]} options = registered', not bad, str(bad))
    ok(f'k2 {r[5]} log folder inside its suite', f'/run/{r[5]}/log/SHD/' in p, p)
QR = {}
for ln in open(f'{sp}/qref.txt'):
    t, rc, f, m = (ln.rstrip('\n').split('|') + ['', '', ''])[:4]
    QR[t] = (rc, f, m)
for t, what in (('r_stage3', 'STAGE=3'), ('r_arm1', 'ARM_PE1=1'), ('r_armx', 'ARM_PE1=yes')):
    ok(f'k2 {what} refused, no queue file', QR[t][0] != '0' and QR[t][1] == 'NOFILE', str(QR[t]))
ok('k2 ARM_PE1=0 accepted', QR['r_arm0'][0] == '0' and QR['r_arm0'][1] == 'FILE', str(QR['r_arm0']))
ok('k2 an existing queue file is refused and left unchanged', QR['r_exist'][0] != '0' and QR['r_exist_unchanged'][0] == '0', str(QR['r_exist']))
# ---------------- k3
n = int(open(f'{sp}/nreject.txt').read())
for j in range(1, n + 1):
    d = L.get(f'X{j}')
    ok(f'k3 X{j} refused before python ({d["msg"][:50] if d else "?"})', d is not None and d['rc'] != '0' and d['argv'] == '' and d['name'] in ('NONE', ''), str(d))
# ---------------- k4 (CPU)
import torch
import train_shd_qa30 as T
from load_model import LOAD_MODEL
from neurons import PopulationFLIF
from spikingjelly.clock_driven import functional
PARAMS1 = {'F': (391736, 302136), 'M': (391736, 302136), 'P': (404536, 314936)}      # PE 1 (the smoke row F_pe1; not registered)
def build(c, pe):
    d = L[[f'A{j}' for j, l in enumerate(ALL, 1) if f'COND={c} PE={pe} ' in l and l.endswith(' 42')][0]]
    sc, av = split(d['argv'])
    old = sys.argv; sys.argv = [sc] + av
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = NEW.parse_arguments(); a = NEW.Config(); a.set_args(cfg)
        a.num_classes, a.num_channels, a.seq_len = 20, 700, 100
        a.device = torch.device('cpu')
        torch.manual_seed(0)
        m = LOAD_MODEL[a.model](a, True)
    sys.argv = old
    return a, m
def refused(a, m, c):
    try:
        T.check_model(a, m, c)
    except SystemExit as e:
        return True, str(e)
    return False, ''
MOD = {}
for (c, pe) in [(c, '0') for c in 'FMSPLD'] + [(c, '1') for c in 'FMP']:
    a, m = build(c, pe)
    MOD[(c, pe)] = (a, m)
    try:
        T.check_model(a, m, c); good = True; msg = ''
    except SystemExit as e:
        good, msg = False, str(e)
    except Exception as e:  # noqa: BLE001
        good, msg = False, repr(e)
    ok(f'k4 {c}{pe} check_model', good, msg)
    npar = sum(p.numel() for p in m.parameters() if p.requires_grad)
    nuse = sum(p.numel() for k, p in m.named_parameters() if p.requires_grad and not k.startswith('weak_decoder.'))
    want = J.PARAMS[c] if pe == '0' else PARAMS1[c]
    ok(f'k4 {c}{pe} params {npar} / {nuse} = registered {want}', (npar, nuse) == want)
    pops = [x for _, x in m.named_modules() if isinstance(x, PopulationFLIF)]
    ok(f'k4 {c}{pe} population neurons ({len(pops)}) all linear', all(getattr(x, 'linrec', False) for x in pops) and len(pops) == (0 if c == 'D' else 3))
# negative cases (BD P2-5)
aF, mF = MOD[('F', '0')]; aM, mM = MOD[('M', '0')]; aD, mD = MOD[('D', '0')]; aP, mP = MOD[('P', '0')]
for name, fn, c in (('M model checked as F', lambda: (aM, mM), 'F'), ('F model checked as M', lambda: (aF, mF), 'M'),
                    ('S model checked as F', lambda: MOD[('S', '0')], 'F'), ('L model checked as F', lambda: MOD[('L', '0')], 'F'),
                    ('P model checked as M', lambda: (aP, mP), 'M'), ('F (PE 1) checked with ssa_pe 0 args', lambda: (aF, MOD[('F', '1')][1]), 'F')):
    a, m = fn()
    r = refused(a, m, c)
    ok(f'k4 refuse: {name}', r[0], r[1])
import copy
def mutated(a, m, c, what, f):
    m2 = copy.deepcopy(m); a2 = copy.copy(a); f(a2, m2)
    r = refused(a2, m2, c)
    ok(f'k4 refuse: {c} with {what}', r[0], r[1])
mutated(aF, mF, 'F', "head_pool 'last'", lambda a, m: setattr(m, 'head_pool', 'last'))
mutated(aM, mM, 'M', 'neo_memoryless removed', lambda a, m: setattr(m, 'neo_memoryless', False))
mutated(aF, mF, 'F', 'one population neuron not linear', lambda a, m: setattr([x for x in m.modules() if isinstance(x, PopulationFLIF)][0], 'linrec', False))
mutated(aF, mF, 'F', '--neo_linrec 0 in the args', lambda a, m: setattr(a, 'neo_linrec', 0))
mutated(aD, mD, 'D', '--neo_linrec 1 in the args', lambda a, m: setattr(a, 'neo_linrec', 1))
mutated(aF, mF, 'F', '--ssa_pe 1 in the args', lambda a, m: setattr(a, 'ssa_pe', 1))
mutated(aF, mF, 'F', 'res_mode add', lambda a, m: setattr(m, 'res_mode', 'add'))
mutated(aF, mF, 'F', "neo_mtq 'member' (12-21 multi-timescale query)", lambda a, m: setattr(m, 'neo_mtq', 'member'))
mutated(aD, mD, 'D', 'neo_key_neo on (qa29 option; attribute set by hand before that merge)', lambda a, m: setattr(m, 'neo_key_neo', True))
mutated(aP, mP, 'P', 'a non-zero position table at build', lambda a, m: m.neo_qpos_table.data.add_(1.))
mutated(aF, mF, 'F', 'soma weights moved at build', lambda a, m: [x.soma.weight.data.add_(.1) for x in m.modules() if isinstance(x, PopulationFLIF)])
mutated(aF, mF, 'F', 'late fusion on', lambda a, m: setattr(m.data_block[0].ssa, 'late_fuse', True))
# permutation invariance of M and D (PE 0), float64 (BD P2-5). Untrained models are made input-sensitive first (BatchNorm
# weights x 3, 20 train-mode warm-up passes on Poisson inputs), else the logits hardly move and the test is vacuous.
# Positive control at the Neocortex: the query source of F (neo_forward output) is NOT permutation-equivariant, that of M is.
# F logits are not tested here: at init the hippocampus attention neurons are silent in eval mode, so untrained F is also
# order-invariant at the logits (debug 12-23: perm gap 0 with sensitivity 3e-2). The logits-level positive control is in
# check_qa30_linrec.py reload (the 1-epoch smoke F: a frame permutation changes the logits).
g = torch.Generator().manual_seed(5)
x1 = torch.poisson(0.3 * torch.ones(2, 700, 100), generator=g).double()
x2 = torch.poisson(0.3 * torch.ones(2, 700, 100), generator=g).double()
perms = [torch.randperm(100, generator=g) for _ in range(3)]
for c in ('M', 'D'):
    a, m = MOD[(c, '0')]
    m = copy.deepcopy(m).double()
    for b in m.modules():
        if isinstance(b, torch.nn.modules.batchnorm._BatchNorm) and b.affine:
            b.weight.data.mul_(3.)
    m.train(); m.train_mode = 'testing'
    with torch.no_grad():
        for _ in range(20):
            m(x1); functional.reset_net(m)
    gaps = [T.perm_gap(m, x1, p) for p in perms]
    with torch.no_grad():
        m.eval(); z1 = m(x1); functional.reset_net(m); z2 = m(x2); functional.reset_net(m)
        z1 = z1[0] if isinstance(z1, tuple) else z1; z2 = z2[0] if isinstance(z2, tuple) else z2
    sens = float((z1 - z2).abs().max() / (1. + z1.abs().max()))
    ok(f'k4 {c} responds to its input (two inputs: {sens:.2e} > 1e-4)', sens > 1e-4)
    ok(f'k4 {c} order-invariant under 3 frame permutations (max {max(gaps):.2e} <= 1e-10, float64)', max(gaps) <= 1e-10)
def neo_q(m, x):
    box, orig = [], m.neo_forward
    m.neo_forward = lambda *a, **k: (lambda r: (box.append(r[1].detach().clone()), r)[1])(orig(*a, **k))
    try:
        with torch.no_grad():
            m(x); functional.reset_net(m)
    finally:
        del m.neo_forward
    return box[0]
for c, want_eq in (('F', False), ('M', True)):
    a, m = MOD[(c, '0')]
    m = copy.deepcopy(m).double(); m.eval(); m.train_mode = 'testing'
    y = neo_q(m, x1)
    eq = [float((neo_q(m, x1[..., p]) - y[p]).abs().max() / (1. + y.abs().max())) for p in perms]
    ok(f'k4 {c} Neocortex query source [N, B, 1, D]', tuple(y.shape) == (100, 2, 1, 128), str(tuple(y.shape)))
    if want_eq:
        ok(f'k4 M Neocortex query source permutation-equivariant (max {max(eq):.2e} <= 1e-12)', max(eq) <= 1e-12)
    else:
        ok(f'k4 F Neocortex query source NOT equivariant (positive control; min {min(eq):.2e} > 1e-3)', min(eq) > 1e-3)
# trainer fail-closed helpers (BD P1-4): probabilities before argmax, diag missing values, a non-finite loss / gradient before opt.step()
import numpy as np
def stops(fn):
    try:
        fn()
    except SystemExit as e:
        return True, str(e)
    return False, ''
P5, Y5, U5, I5 = np.full((5, 20), 0.05), np.arange(5), np.arange(5), np.arange(5)
ok('k4 check_probs accepts a valid table', not stops(lambda: T.check_probs(P5, Y5, U5, I5, np.arange(5), 'x'))[0])
Pn = P5.copy(); Pn[2, 3] = np.nan
for what, args in (('NaN', (Pn, Y5, U5)), ('rows summing to 1.1', (P5 * 1.1, Y5, U5)), ('other units', (P5, Y5, U5[::-1])),
                   ('other labels', (P5, (Y5 + 1) % 20, U5)), ('shape [5, 19]', (P5[:, :19], Y5, U5))):
    r = stops(lambda: T.check_probs(*args, I5, np.arange(5), 'x'))
    ok(f'k4 check_probs refuses {what}', r[0], r[1])
d0 = dict(epoch=-1, **{'fr:a': 0.1, 'silent:b': 0.2, 'q_norm': 3.0, 'gnorm_neo': float('nan')})
d1 = dict(epoch=0, **{'fr:a': 0.1, 'silent:b': 0.2, 'q_norm': 3.0, 'gnorm_neo': 0.5})
ok('k4 check_diag accepts the epoch -1 gradient NaN', not stops(lambda: T.check_diag([d0, d1], 'F'))[0])
for what, row, c in (('a NaN firing rate', dict(d1, **{'fr:a': float('nan')}), 'F'), ('a NaN query norm for F', dict(d1, q_norm=float('nan')), 'F'),
                     ('an epoch-0 gradient NaN', dict(d1, gnorm_neo=float('nan')), 'F'), ('silent-unit columns for D', d1, 'D')):
    r = stops(lambda: T.check_diag([d0, row], c))
    ok(f'k4 check_diag refuses {what}', r[0], r[1])
ok('k4 check_diag allows the missing query norm for D', not stops(lambda: T.check_diag([{'epoch': 0, 'fr:a': .1, 'q_norm': float('nan'), 'gnorm_neo': .5}], 'D'))[0])
for what, loss, key in (('loss', lambda z, t: z.sum() * float('nan'), 'loss'), ('gradient', lambda z, t: torch.sqrt((z * 0.).sum()), 'gradient')):
    a, m = MOD[('F', '0')]; m2 = copy.deepcopy(m)
    w0 = {k: p.detach().clone() for k, p in m2.named_parameters()}
    opt = torch.optim.SGD(m2.parameters(), lr=1.0)
    xb = torch.poisson(0.1 * torch.ones(2, 700, 100), generator=torch.Generator().manual_seed(3)); yb = torch.tensor([0, 1])
    r = stops(lambda: T.train_epoch(m2, [(xb, yb)], loss, opt, 'cpu'))
    ok(f'k4 train_epoch stops on a non-finite {what}', r[0] and key in r[1], r[1])
    ok(f'k4 train_epoch non-finite {what}: no optimizer step (parameters unchanged)', all(torch.equal(p.detach(), w0[k]) for k, p in m2.named_parameters()))
# ---------------- k5 driver
D5 = {}
for ln in open(f'{sp}/drv.txt'):
    t, rc, m, q = (ln.rstrip('\n').split('|') + ['', '', ''])[:4]
    D5[t] = (rc, m, q)
want5 = {'d_arm': ('1', 'bias arm'), 'd_nogpu': (None, 'gpu slots'), 'd_badgpu': ('1', 'gpu slots'), 'd_lock': ('1', 'another qa30 SHD driver'),
         'd_notag': ('1', 'missing'), 'd_head': ('1', 'is not exp/nsmt-flif-neo-20261223-qa30-prereg'), 'd_gitfail': ('1', 'git status failed'),
         'd_dirty': ('1', 'tracked code differs'), 'd_exists': ('1', 'results/flif-v1-shd-qa30 exists'),
         'd_existslog': ('1', 'log/flif-v1-shd-qa30-feat exists'), 'd_gatefail': ('1', 'stage 1 pool'),
         'd_gatediff': ('1', 'reproduction gate failed'), 'd_skip': ('1', 'other lines 1'), 'd_rc1': ('1', 'failed 1'),
         'd_headmove': ('1', 'is not exp/nsmt-flif-neo-20261223-qa30-prereg'), 'd_featfail': ('1', 'feature baseline failed'),
         'd_judge': ('2', 'judge rc 2'), 'd_rerun': ('1', 'exists')}
for t, (rc, msg) in want5.items():
    got = D5.get(t, ('?', '', ''))
    ok(f'k5 {t}: exit {rc or "!= 0"}, "{msg}"', (got[0] == rc if rc else got[0] not in ('0', '?')) and msg in got[1], str(got))
o = open(f'{sp}/drv/d_judge/out.txt').read()
ok('k5 d_judge: gate passed, 30 RESULT, feature done, judge STOP returned as exit 2', 'gate PASS' in o and 'stage 2 done: RESULT 30 / 30' in o
   and 'stage 3 done' in o and 'judge rc 2' in o, o[-400:])
ok('k5 d_gatefail: no stage-2 queue written', 'qa30-shd-s2' not in D5['d_gatefail'][2], D5['d_gatefail'][2])
ok('k5 d_lock: no queue written', 'qa30-shd-s1' not in D5['d_lock'][2], D5['d_lock'][2])
print('\n' + '  '.join(f'{k}: {v[0]} PASS / {v[1]} FAIL' for k, v in BY.items()))
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
sys.exit(1 if FAIL else 0)
EOF
