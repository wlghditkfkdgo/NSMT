#!/usr/bin/env bash
# MODI 2026-12-15 (qa16_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   k0 the runner gained the suffixes _lf / _lfnml / _npos. The runner of the base commit (BASE, default 9cea663ae) and the current one
#      must give the same command line and stdout name for every line both accept: the 4 gate lines and the MIT-BIH lines of the
#      earlier pools (qa15_driver.sh stages 1 and 2, qa13_driver.sh, qa13tok0_driver.sh). The 30 stage-2 lines must be rejected by the
#      base runner ('bad cond') and accepted by the current one.
#   k1 every queue line is read by the training parser (classification/config.py) and its effective options equal the registered
#      condition (summarize_qa16.expect_cfg); a destination given twice with different values is a conflict
#   k2 the queue is exactly the registered table (summarize_qa16.NEW / GATES): one line per suite x condition x seed, 30 + 4; stdout
#      names and (suite, tag, seed) are distinct
#   k3 pairs: a bias-on line and its bias-off twin differ only in ssa_pe; _lf and the base model, _lfnml and _nml differ only in
#      neo_late_fuse; _npos and _nml only in neo_qpos (and names)
#   kn the checker rejects wrong commands (mutations of a real line) and the runner refuses the new suffixes on other models
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa16_cmd.sh <scratch dir outside any git checkout>
set -u
SP=${1:?scratch dir}; rm -rf "$SP"; mkdir -p "$SP/fakebin" "$SP/old/nsmt_flif_v1/classification/scripts"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
BASE=${BASE:-9cea663ae}
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
FS=nsmt_flif_v1/forecasting/scripts; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
git show "$BASE:NSMT/$RM" > "$SP/old/$RM" || { echo "cannot read the base runner at $BASE"; exit 1; }
QONLY=$SP/q1.txt STAGE=1 bash $FS/qa16_driver.sh >/dev/null && QONLY=$SP/q2.txt STAGE=2 bash $FS/qa16_driver.sh >/dev/null || exit 1
QONLY=$SP/l1.txt STAGE=2 bash $FS/qa13_driver.sh >/dev/null && QONLY=$SP/l2.txt STAGE=2 bash $FS/qa13tok0_driver.sh >/dev/null || exit 1
QONLY=$SP/l3.txt STAGE=1 bash $FS/qa15_driver.sh >/dev/null && QONLY=$SP/l4.txt STAGE=2 bash $FS/qa15_driver.sh >/dev/null || exit 1
grep run_mitbih4 "$SP/l1.txt" > "$SP/legacy.txt"; cat "$SP/l2.txt" "$SP/l3.txt" "$SP/l4.txt" >> "$SP/legacy.txt"
export PY=$SP/fakebin/python DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
RP=${RP:-/home/yschoi/.conda/envs/snn_recall/bin/python}; CLSDIR=$PWD/nsmt_flif_v1/classification; FDIR=$PWD/nsmt_flif_v1/forecasting
: > "$SP/argv.txt"
run() {   # run <tag> <new|old> <command>: own RES / LOG per line; GPU 0 appended (the runner's 2nd argument)
  local tag=$1 which=$2; shift 2; local d=$SP/run/$tag; mkdir -p "$d/res" "$d/log"
  local cmd="$*"; [ "$which" = old ] && cmd=${cmd//bash $RM/bash $SP/old/$RM}
  ( export RES=$d/res LOG=$d/log; eval "$cmd 0" ) > "$d/runner.out" 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  local n; n=$( [ -n "$f" ] && basename "$f" | sed -E 's/_[0-9a-f]*\.stdout$//' || echo NONE)
  echo "$tag|$n|$(head -1 "$d/runner.out" | cut -c1-80)|$a" >> "$SP/argv.txt"
}
j=0; while read -r l; do j=$((j+1)); run "G$j" new "$l"; run "g$j" old "$l"; done < "$SP/q1.txt"
j=0; while read -r l; do j=$((j+1)); run "Q$j" new "$l"; run "q$j" old "$l"
  run "P$j" new "${l/ PE=1/}"                                               # bias-off twin
  c=$(sed -E 's/.*COND=([^ ]+).*/\1/' <<<"$l"); case $c in *_lf) t=rd_pop_lif_memd ;; *_lfnml|*_npos) t=rd_pop_lif_memd_nml ;; esac
  run "B$j" new "${l/COND=$c /COND=$t }"                                    # the same line on the stored twin condition
done < "$SP/q2.txt"
j=0; while read -r l; do j=$((j+1)); run "L$j" new "$l"; run "l$j" old "$l"; done < "$SP/legacy.txt"
run X1 new "COND=rd_lif_memd_lf SUITE=x bash $RM 42"
run X2 new "COND=rd_pop_lif_spk_lf SUITE=x bash $RM 42"
run X3 new "COND=rd_pop_lif_memd_acc_npos SUITE=x bash $RM 42"
run X4 new "COND=rd_pop_lif_memr_lfnml SUITE=x bash $RM 42"
LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= "$RP" -B - "$SP" "$CLSDIR" "$FDIR" <<'EOF'
import argparse, re, sys
sp, clsdir, fdir = sys.argv[1:4]
sys.path.insert(0, fdir); sys.path.insert(0, clsdir)   # 'config' must be the classification parser (the forecasting folder has one too)
import config as C                     # the training parser (classification/config.py)
import summarize_qa16 as J
_orig = argparse.ArgumentParser.parse_args
CAP = {}
def _cap(self, args=None, namespace=None):
    CAP['p'] = self
    return _orig(self, args, namespace)
argparse.ArgumentParser.parse_args = _cap
L, OUT, MSG = {}, {}, {}
for ln in open(f'{sp}/argv.txt'):
    t, n, m, a = ln.rstrip('\n').split('|', 3)
    L[t], OUT[t], MSG[t] = a, n, m
rd = lambda f: [x.strip() for x in open(f'{sp}/{f}') if x.strip()]
Q1, Q2, LG = rd('q1.txt'), rd('q2.txt'), rd('legacy.txt')
fail = []
VERB, CNT = False, [0, 0]
def ok(n, c, m=''):
    if not c or VERB:
        print(('PASS ' if c else 'FAIL ') + n + (f'  {m}' if m and not c else ''))
    CNT[0 if c else 1] += 1
    if not c: fail.append(n)
class Bad(Exception):
    pass
def opts(a):
    t = a.split()
    i = next((k for k, x in enumerate(t) if x.endswith('.py')), None)
    if i is None:
        raise Bad('no .py in the line')
    argv = t[i + 1:]
    old = sys.argv
    sys.argv = ['train.py'] + argv
    try:
        ns = vars(C.parse_arguments())
    except SystemExit as e:
        raise Bad(f'parse error {e}')
    finally:
        sys.argv = old
    acts = CAP['p']._option_string_actions
    isopt = lambda x: x.startswith('-') and not re.fullmatch(r'-\d.*', x)
    seen = {}
    for k, x in enumerate(argv):
        if isopt(x) and x in acts:
            d = acts[x].dest
            j = k + 1
            while j < len(argv) and not isopt(argv[j]):
                j += 1
            try:
                val = getattr(CAP['p'].parse_known_args([x] + argv[k + 1:j])[0], d)
            except SystemExit as e:
                raise Bad(f'{x}: parse error {e}')
            if d in seen and seen[d][1] != val:
                raise Bad(f'{d} given twice with different values ({seen[d][0]} {seen[d][1]}, {x} {val})')
            seen.setdefault(d, (x, val))
        elif isopt(x):
            raise Bad(f'unknown option {x}')
    return ns
def safe(a):
    try:
        return opts(a), None
    except Bad as e:
        return None, str(e)
def env(l):
    e = dict(x.split('=', 1) for x in l.split() if re.fullmatch(r'[A-Z]+=\S+', x))
    return e, l.split()[-1]
def spec_of(l):
    e, s = env(l)
    bad = any(k in e for k in ('PATCH', 'STRIDE', 'LPAD', 'VAL', 'EPOCHS', 'LR', 'BS', 'WU', 'HWD', 'DROP', 'PT', 'KDW', 'ASM', 'TAULR'))
    return dict(cond=e['COND'], pe=e.get('PE', '0'), val='0'), s, e['SUITE'], bad
def cfg_ok(q, x, s):
    w = J.expect_cfg(x, s)
    bad = {k: (q[k], v) for k, v in w.items() if k in q and not J.same(q[k], v)}
    miss = [k for k in w if k not in q]
    return not bad and not miss, f'{bad} missing {miss}'
# ---- k0
norm = lambda t: L[t].replace(f'{sp}/run/{t}/', '<RUN>/')          # each line ran with its own RES / LOG folder
same = lambda a, b: norm(a) == norm(b) and OUT[a] == OUT[b] and L[a] != '' and OUT[a] != 'NONE' and '<RUN>/' in norm(a)
for j in range(1, len(Q1) + 1):
    ok(f'k0 gate line {j}: base runner = current runner', same(f'G{j}', f'g{j}'), Q1[j - 1])
for j, l in enumerate(Q2, 1):
    ok(f'k0 Q{j}: refused by the base runner (bad cond), accepted by the current one',
       L[f'q{j}'] == '' and MSG[f'q{j}'].startswith('bad cond') and L[f'Q{j}'] != '', f'{MSG[f"q{j}"]} | {l}')
for j in range(1, len(LG) + 1):
    ok(f'k0 legacy line {j}: base runner = current runner', same(f'L{j}', f'l{j}'), LG[j - 1])
ok('k0 legacy lines: 63 (qa13 MIT-BIH) + 9 (tok0) + 7 + 93 (qa15)', len(LG) == 172, str(len(LG)))
# ---- k1 / k2
ok('k2 queues: 4 + 30 lines', len(Q1) == 4 and len(Q2) == 30, f'{len(Q1)} / {len(Q2)}')
seen = {}
for pre, Q in (('G', Q1), ('Q', Q2)):
    for j, l in enumerate(Q, 1):
        x, s, su, bad = spec_of(l)
        q, eq = safe(L[f'{pre}{j}'])
        ok(f'k1 {pre}{j} parsed by the training parser, no conflicting repeat, no extra runner option', q is not None and not bad, f'{l} {eq or ""}')
        if q is None:
            continue
        g, m = cfg_ok(q, x, s)
        ok(f'k1 {pre}{j} effective options = the registered condition', g, f'{l} {m}')
        ok(f'k1 {pre}{j} run tag = the judge tag', q.get('tag') == [J.tag_of(x), f'seed{s}'] or q.get('tag') == J.tag_of(x), f"{q.get('tag')} vs {J.tag_of(x)}")
        key = (su, x['cond'], x['pe'], s)
        ok(f'k2 {pre}{j} not repeated', key not in seen, l)
        seen[key] = OUT[f'{pre}{j}']
want = {(su, x['cond'], x['pe'], s) for su, specs in J.NEW.items() for x, seeds in specs.values() for s in seeds}
want |= {(su, x['cond'], x['pe'], '42') for x, _, su in J.GATES}
ok('k2 queue = the registered table (suite x condition x seed)', set(seen) == want, f'only queue {sorted(set(seen) - want)[:3]} only table {sorted(want - set(seen))[:3]}')
names = [(k[0], v) for k, v in seen.items()]
ok('k2 distinct stdout names within a suite', len(set(names)) == len(names) and all(v != 'NONE' for _, v in names))
# ---- k3
NAMEOPT = {'tag', 'log_dir'}
for j, l in enumerate(Q2, 1):
    q, _ = safe(L[f'Q{j}'])
    if q is None:
        continue
    if ' PE=1' in l:
        p, ep = safe(L[f'P{j}'])
        d = {k for k in set(q) | set(p or {}) if q.get(k) != (p or {}).get(k)}
        ok(f'k3 Q{j} vs its bias-off twin: only ssa_pe (+ names)', p is not None and d - NAMEOPT == {'ssa_pe'} and q['ssa_pe'] == 1 and p['ssa_pe'] == 0, str(sorted(d)))
    b, eb = safe(L[f'B{j}'])
    d = {k for k in set(q) | set(b or {}) if q.get(k) != (b or {}).get(k)}
    want_d = {'neo_qpos'} if '_npos' in l else {'neo_late_fuse'}
    ok(f'k3 Q{j} vs the stored twin condition: only {sorted(want_d)} (+ names)', b is not None and d - NAMEOPT == want_d
       and all(q[k] == 1 and b[k] == 0 for k in want_d), str(sorted(d)))
# ---- kn
j0 = next(j for j, l in enumerate(Q2, 1) if 'COND=rd_pop_lif_memd_lf ' in l and 'PE=1' not in l)
a1 = L[f'Q{j0}']; x0, s0, _, _ = spec_of(Q2[j0 - 1])
def rejected(a):
    q, e = safe(a)
    return q is None or not cfg_ok(q, x0, s0)[0]
ok('kn the unmutated line passes', not rejected(a1), a1[:80])
for name, m in (('-e 90', a1.replace(' -e 30 ', ' -e 90 ')), ('-lr 0.02', a1.replace(' -lr 0.01 ', ' -lr 0.02 ')), ('-bs 256', a1.replace(' -bs 512 ', ' -bs 256 ')),
                ('--neo_late_fuse 0', a1.replace('--neo_late_fuse 1', '--neo_late_fuse 0')), ('--neo_qpos 1 added', a1 + ' --neo_qpos 1'),
                ('--ssa_pe 0 removed (bias on)', a1.replace(' --ssa_pe 0', '')), ('--neo_memoryless added', a1 + ' --neo_memoryless'),
                ('--neo_query_u0 1 added', a1 + ' --neo_query_u0 1'), ('--mitbih_val added', a1 + ' --mitbih_val'),
                ('--patch_size 16 added', a1 + ' --patch_size 16'), ('conflict --neo_late_fuse 1 then 0', a1 + ' --neo_late_fuse 0'),
                ('--seed 7', re.sub(r'--seed \d+', '--seed 7', a1) if s0 != '7' else re.sub(r'--seed \d+', '--seed 42', a1))):
    ok(f'kn mutation {name} is rejected', m != a1 and rejected(m))
ok('kn alias --epoch 30 appended is accepted', not rejected(a1 + ' --epoch 30'))
for t, c in (('X1', 'rd_lif_memd_lf'), ('X2', 'rd_pop_lif_spk_lf'), ('X3', 'rd_pop_lif_memd_acc_npos'), ('X4', 'rd_pop_lif_memr_lfnml')):
    ok(f'kn runner refuses {c}', L[t] == '' and MSG[t].startswith('bad cond'), MSG[t])
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
print('ALL PASS' if not fail else f'FAILED {len(fail)}')
sys.exit(1 if fail else 0)
EOF
