#!/usr/bin/env bash
# MODI 2026-12-15 (qa15_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   k0 the runner's STRIDE rule changed (patch / 2 accepted with LPAD). The runner of the base commit (BASE, default 1ac4b8a4b) and the
#      current one must give the same command line and stdout name for every line both accept: the 7 gate lines, every stage-2 line
#      except the c16 ones, and the MIT-BIH lines of the two earlier pools (qa13_driver.sh, qa13tok0_driver.sh). The c16 lines must
#      be rejected by the base runner (its STRIDE message) and accepted by the current one.
#   k1 every queue line is read by the training parser (classification/config.py) and its effective options equal the registered
#      condition (summarize_qa15.expect_cfg: patch / token step / end pad / left pad / position bias / validation fold / Neocortex
#      control / seed, and the stored protocol: 30 epochs, lr 0.01, batch 512, cosine, no head regularisation); a destination given
#      twice with different values is a conflict, except the runner's fixed '--patch_size 32' followed once by the PATCH value
#   k2 the queue is exactly the registered table (summarize_qa15.NEW / GATES): one line per suite x condition x seed, 93 + 7; stdout
#      names and (suite, tag, seed) are distinct
#   k3 pairs: a bias-on line and its bias-off twin differ only in ssa_pe (and names); a cell line and its 11-token twin differ only in
#      patch_size / token_step / token_pad / token_lpad (and names)
#   kn the checker rejects wrong commands: mutations of a real line (-e 90, -lr 0.02, --token_lpad 16, --ssa_pe 1 on a bias-off line,
#      --neo_memoryless on the model line, '--epoch 31' after '-e 30') and runner inputs the runner must refuse (PATCH=16 STRIDE=8
#      without LPAD, LPAD without STRIDE)
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa15_cmd.sh <scratch dir outside any git checkout>
set -u
SP=${1:?scratch dir}; rm -rf "$SP"; mkdir -p "$SP/fakebin" "$SP/old/nsmt_flif_v1/classification/scripts"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
BASE=${BASE:-1ac4b8a4b}
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
FS=nsmt_flif_v1/forecasting/scripts; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
git show "$BASE:NSMT/$RM" > "$SP/old/$RM" || { echo "cannot read the base runner at $BASE"; exit 1; }
QONLY=$SP/q1.txt STAGE=1 bash $FS/qa15_driver.sh >/dev/null && QONLY=$SP/q2.txt STAGE=2 bash $FS/qa15_driver.sh >/dev/null || exit 1
QONLY=$SP/l1.txt STAGE=2 bash $FS/qa13_driver.sh >/dev/null && QONLY=$SP/l2.txt STAGE=2 bash $FS/qa13tok0_driver.sh >/dev/null || exit 1
grep run_mitbih4 "$SP/l1.txt" > "$SP/legacy.txt"; cat "$SP/l2.txt" >> "$SP/legacy.txt"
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
  run "B$j" new "$(sed -E 's/ (PATCH|STRIDE|LPAD)=[^ ]+//g' <<<"$l")"       # 11-token twin
done < "$SP/q2.txt"
j=0; while read -r l; do j=$((j+1)); run "L$j" new "$l"; run "l$j" old "$l"; done < "$SP/legacy.txt"
run X1 new "COND=rd_pop_lif_memd PATCH=16 STRIDE=8 VAL=1 SUITE=x bash $RM 42"
run X2 new "COND=rd_pop_lif_memd PATCH=16 LPAD=8 VAL=1 SUITE=x bash $RM 42"
run X3 new "COND=rd_pop_lif_memd PATCH=16 STRIDE=8 LPAD=16 VAL=1 SUITE=x bash $RM 42"
LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= "$RP" -B - "$SP" "$CLSDIR" "$FDIR" <<'EOF'
import argparse, re, sys
sp, clsdir, fdir = sys.argv[1:4]
sys.path.insert(0, fdir); sys.path.insert(0, clsdir)   # 'config' must be the classification parser (the forecasting folder has one too)
import config as C                     # the training parser (classification/config.py)
import summarize_qa15 as J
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
def ok(n, c, m=''):
    if not c or VERB:
        print(('PASS ' if c else 'FAIL ') + n + (f'  {m}' if m and not c else ''))
    CNT[0 if c else 1] += 1
    if not c: fail.append(n)
VERB, CNT = False, [0, 0]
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
            if d in seen and seen[d][1] != val and not (d == 'patch_size' and seen[d][1] == 32 and len(seen[d]) == 2):
                raise Bad(f'{d} given twice with different values ({seen[d][0]} {seen[d][1]}, {x} {val})')
            if d in seen and seen[d][1] != val:      # the runner's fixed '--patch_size 32' followed once by the PATCH value (argparse keeps
                seen[d] = (x, val, 'override')       # the last; the effective value is compared with the registered condition in k1)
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
    cell = {(None, None, None): None, ('8', '8', None): 'c8', ('16', '8', '8'): 'c16', ('32', '8', '24'): 'c32'}.get(
        (e.get('PATCH'), e.get('STRIDE'), e.get('LPAD')), 'BAD')
    return dict(cond=e['COND'], pe=e.get('PE', '0'), val=e.get('VAL', '0'), cell=cell), s, e['SUITE']
DERIVED = ()   # registered config.pt keys the parser does not define (filled only with keys the training script sets after parsing)
def cfg_ok(q, x, s):
    # every registered key must come out of the parser with the registered value (Codex plan audit P: a key the parser does not
    # return is a failure, not a skip)
    w = J.expect_cfg(x, s)
    bad = {k: (q[k], v) for k, v in w.items() if k in q and not J.same(q[k], v)}
    miss = [k for k in w if k not in q and k not in DERIVED]
    return not bad and not miss, f'{bad} missing {miss}'
# ---- k0
norm = lambda t: L[t].replace(f'{sp}/run/{t}/', '<RUN>/')          # each line ran with its own RES / LOG folder
same = lambda a, b: norm(a) == norm(b) and OUT[a] == OUT[b] and L[a] != '' and OUT[a] != 'NONE' and '<RUN>/' in norm(a)
for j in range(1, len(Q1) + 1):
    ok(f'k0 gate line {j}: base runner = current runner', same(f'G{j}', f'g{j}'), Q1[j - 1])
nc16 = 0
for j, l in enumerate(Q2, 1):
    if 'PATCH=16' in l:
        nc16 += 1
        ok(f'k0 Q{j} (c16): refused by the base runner, accepted by the current one',
           L[f'q{j}'] == '' and MSG[f'q{j}'].startswith('STRIDE:') and L[f'Q{j}'] != '', f'{MSG[f"q{j}"]} | {l}')
    else:
        ok(f'k0 Q{j}: base runner = current runner', same(f'Q{j}', f'q{j}'), l)
ok('k0 3 c16 lines', nc16 == 3, str(nc16))
for j in range(1, len(LG) + 1):
    ok(f'k0 legacy line {j}: base runner = current runner', same(f'L{j}', f'l{j}'), LG[j - 1])
ok('k0 legacy lines: 63 (qa13 MIT-BIH) + 9 (tok0)', len(LG) == 72, str(len(LG)))
# ---- k1 / k2
ok('k2 queues: 7 + 93 lines', len(Q1) == 7 and len(Q2) == 93, f'{len(Q1)} / {len(Q2)}')
seen = {}
for pre, Q in (('G', Q1), ('Q', Q2)):
    for j, l in enumerate(Q, 1):
        x, s, su = spec_of(l)
        q, eq = safe(L[f'{pre}{j}'])
        ok(f'k1 {pre}{j} parsed by the training parser, no conflicting repeat', q is not None and x['cell'] != 'BAD', f'{l} {eq or ""}')
        if q is None:
            continue
        g, m = cfg_ok(q, x, s)
        ok(f'k1 {pre}{j} effective options = the registered condition', g, f'{l} {m}')
        ok(f'k1 {pre}{j} run tag = the judge tag', q.get('tag') == [J.tag_of(x), f'seed{s}'] or q.get('tag') == J.tag_of(x), f"{q.get('tag')} vs {J.tag_of(x)}")
        key = (su, x['cond'], x['pe'], x['val'], x['cell'], s)
        ok(f'k2 {pre}{j} not repeated', key not in seen, l)
        seen[key] = OUT[f'{pre}{j}']
want = {(su, x['cond'], x['pe'], x['val'], x['cell'], s) for su, specs in J.NEW.items() for x, seeds in specs.values() for s in seeds}
want |= {(J.GM, x['cond'], x['pe'], x['val'], x['cell'], '42') for x, _ in J.GATES}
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
    if 'PATCH=' in l:
        b, eb = safe(L[f'B{j}'])
        d = {k for k in set(q) | set(b or {}) if q.get(k) != (b or {}).get(k)}
        ok(f'k3 Q{j} vs its 11-token twin: only the token options (+ names)',
           b is not None and d - NAMEOPT <= {'patch_size', 'token_step', 'token_pad', 'token_lpad'} and 'token_step' in d and b['token_step'] == 0
           and b['patch_size'] == 32, str(sorted(d)))
# ---- kn
j0 = next(j for j, l in enumerate(Q2, 1) if 'COND=rd_pop_lif_memd ' in l and 'PATCH=32' in l and 'PE=1' not in l)
a1 = L[f'Q{j0}']; x0, s0, _ = spec_of(Q2[j0 - 1])
def rejected(a):
    q, e = safe(a)
    return q is None or not cfg_ok(q, x0, s0)[0]
ok('kn the unmutated line passes', not rejected(a1), a1[:80])
for name, m in (('-e 90', a1.replace(' -e 30 ', ' -e 90 ')), ('-lr 0.02', a1.replace(' -lr 0.01 ', ' -lr 0.02 ')), ('-bs 256', a1.replace(' -bs 512 ', ' -bs 256 ')),
                ('--token_lpad 16', a1.replace('--token_lpad 24', '--token_lpad 16')), ('--token_step 4', a1.replace('--token_step 8', '--token_step 4')),
                ('--ssa_pe 0 removed (bias on)', a1.replace(' --ssa_pe 0', '')), ('--neo_memoryless added', a1 + ' --neo_memoryless'),
                ('--neo_shuffle added', a1 + ' --neo_shuffle'), ('--mitbih_val removed', a1.replace(' --mitbih_val', '')),
                ('--cls_head_dropout 0.3 added', a1 + ' --cls_head_dropout 0.3'), ('conflict -e 30 then --epoch 31', a1 + ' --epoch 31'),
                ('--seed 7', re.sub(r'--seed \d+', '--seed 7', a1) if s0 != '7' else re.sub(r'--seed \d+', '--seed 42', a1))):
    ok(f'kn mutation {name} is rejected', m != a1 and rejected(m))
ok('kn alias --epoch 30 appended is accepted', not rejected(a1 + ' --epoch 30'))
ok('kn runner refuses PATCH=16 STRIDE=8 without LPAD', L['X1'] == '' and MSG['X1'].startswith('STRIDE:'), MSG['X1'])
ok('kn runner refuses LPAD without STRIDE', L['X2'] == '' and MSG['X2'].startswith('LPAD:'), MSG['X2'])
ok('kn runner refuses LPAD = PATCH', L['X3'] == '' and MSG['X3'].startswith('LPAD:'), MSG['X3'])
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
print('ALL PASS' if not fail else f'FAILED {len(fail)}')
sys.exit(1 if fail else 0)
EOF
