#!/usr/bin/env bash
# MODI 2026-12-14 (qa13tok0_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   k1 every stage-2 line vs the same line with VAL=1 (= the qa13 item-6 validation-stage line): the options differ only in
#      --mitbih_val and the run tag / log folder (v0 vs v1);
#   k2 every stage-2 line vs its stored 11-token line (the same COND, no PATCH / STRIDE / LPAD / VAL): the options differ only in
#      --token_step 4 --token_pad 1 --token_lpad 24 and the run tag / log folder (--patch_size 32 in both);
#   k3 the 9 lines have distinct stdout names and run tags; 3 per condition, seeds 42 / 7 / 2026;
#   k4 the stage-1 gate line vs the qa13 gate line (COND=rd_pop_lif_memd SUITE=flif-v1-mitbih-qa13-repro, seed 42; its run reproduced
#      the stored row on 12-13): the options differ only in the run tag / log folder;
#   kp every line: the stored protocol (-e 30, -lr 0.01, -bs 512, cosine, no head regularisation, no validation fold); short and long
#      options are both parsed, a missing option fails;
#   kn the checker itself: mutated copies of a real stage-2 command line (-e 90, -lr 0.02, -bs 256, --cls_head_dropout 0.3, -e removed,
#      --token_lpad 16, --mitbih_val added) must each fail k2 or kp (Codex audit K P2-5).
# Codex M1 P2-3 (2026-12-14, after the run): the option lists are read by the training parser itself (classification/config.py
#   parse_arguments, with RP = the snn_recall python), so short and long aliases (-e / --epoch, -lr / --learning_rate, -bs /
#   --batch_size, ...) map to one destination and the compared values are the effective ones (argparse: the last one wins). kn adds the alias cases ('--epoch 90' / '--learning_rate 0.02' / '--batch_size 256' appended to the
#   real line and to its 11-token line). A destination given more than once is accepted only with the same value each time (the runner
#   itself passes '--model myModel' twice), else rejected as a conflict ('-e 30 ... --epoch 90').
# Codex M2 (2026-12-14): the repeated values are compared as the typed values the parser sets for each occurrence (P2-3: '--no-bias'
#   then '--bias' is a conflict although neither carries a value string; P3: '-lr 0.01' and '--learning_rate 0.010' are the same value).
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa13tok0_cmd.sh <scratch dir>
set -u
SP=${1:?scratch dir}; rm -rf "$SP"; mkdir -p "$SP/fakebin"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
D=nsmt_flif_v1/forecasting/scripts/qa13tok0_driver.sh; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
QONLY=$SP/q1.txt STAGE=1 bash $D >/dev/null && QONLY=$SP/q.txt STAGE=2 bash $D >/dev/null || exit 1
export PY=$SP/fakebin/python DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
RP=${RP:-/home/yschoi/.conda/envs/snn_recall/bin/python}; CLSDIR=$PWD/nsmt_flif_v1/classification
: > "$SP/argv.txt"
run() {   # run <tag> <command>: own RES / LOG per line so stdout names can be compared; GPU 0 appended (the runner's 2nd argument)
  local tag=$1; shift; local d=$SP/run/$tag; mkdir -p "$d/res" "$d/log"
  ( export RES=$d/res LOG=$d/log; eval "$* 0" ) > "$d/runner.out" 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  [ -z "$a" ] && a=$(grep '^ARGV' "$d/runner.out" | sed 's/^ARGV //')
  echo "$tag $( [ -n "$f" ] && basename "$f" || echo NONE) $a" >> "$SP/argv.txt"
}
j=0; while read -r l; do j=$((j+1)); run "Q$j" "$l"
  run "V$j" "${l/VAL=0/VAL=1}"
  run "B$j" "$(sed -E 's/ (PATCH|STRIDE|LPAD|VAL)=[^ ]+//g' <<<"$l")"; done < "$SP/q.txt"
run G1 "$(head -1 "$SP/q1.txt")"
run H1 "COND=rd_pop_lif_memd SUITE=flif-v1-mitbih-qa13-repro bash $RM 42"
LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/home/yschoi/.conda/envs/snn_recall/lib} "$RP" -B - "$SP" "$CLSDIR" <<'EOF'
import argparse, re, sys
sp, clsdir = sys.argv[1], sys.argv[2]
sys.path.insert(0, clsdir)
import config as C                     # the training parser (classification/config.py)
_orig = argparse.ArgumentParser.parse_args
CAP = {}
def _cap(self, args=None, namespace=None):
    CAP['p'] = self
    return _orig(self, args, namespace)
argparse.ArgumentParser.parse_args = _cap
L, OUT = {}, {}
for ln in open(f'{sp}/argv.txt'):
    p = ln.rstrip('\n').split(' ', 2)
    L[p[0]], OUT[p[0]] = (p[2] if len(p) > 2 else ''), p[1]
Q = [ln.strip() for ln in open(f'{sp}/q.txt') if ln.strip()]
Q1 = [ln.strip() for ln in open(f'{sp}/q1.txt') if ln.strip()]
fail = []
def ok(n, c, m=''):
    print(('PASS ' if c else 'FAIL ') + n + (f'  {m}' if m else ''))
    if not c: fail.append(n)
class Bad(Exception):
    pass
def opts(a):
    """effective options of a command line by the training parser: {dest: value}; a dest given twice (alias or repeat) with different
    values, an unknown option or a parse error raises Bad"""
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
            try:     # the typed value this occurrence sets (Codex M2 P2-3 / P3: '--no-bias' vs '--bias', '0.01' vs '0.010')
                val = getattr(CAP['p'].parse_known_args([x] + argv[k + 1:j])[0], d)
            except SystemExit as e:
                raise Bad(f'{x}: parse error {e}')
            if d in seen and seen[d][1] != val:
                raise Bad(f'{d} given twice with different values ({seen[d][0]} {seen[d][1]}, {x} {val})')
            seen.setdefault(d, (x, val))
        elif isopt(x):
            raise Bad(f'unknown option {x}')
    return ns
NAMEOPT = {'tag', 'log_dir'}
WANT = {'token_step': 4, 'token_pad': 1, 'token_lpad': 24}
def k2(q, b):
    db = {k for k in set(q) | set(b) if q.get(k) != b.get(k)}
    return (db - NAMEOPT == set(WANT) and all(q.get(k) == x for k, x in WANT.items()) and all(b.get(k) == 0 for k in WANT)
            and q.get('patch_size') == b.get('patch_size') == 32), sorted(db)
def kp(q):
    return (q.get('epoch') == 30 and q.get('lr') == 0.01 and q.get('batch_size') == 512 and q.get('scheduler') == 'cosine'
            and q.get('cls_head_dropout') == 0.0 and q.get('head_wd') is None and q.get('mitbih_val') is False)
def safe(a):
    try:
        return opts(a), None
    except Bad as e:
        return None, str(e)
ok('k3 queue: 9 lines; gate queue: 1 line', len(Q) == 9 and len(Q1) == 1, f'{len(Q)} / {len(Q1)}')
conds = [re.search(r'COND=(\S+)', l).group(1) for l in Q]
seeds = [l.split()[-1] for l in Q]
ok('k3 3 per condition, seeds 42 / 7 / 2026', all(sorted(s for c, s in zip(conds, seeds) if c == x) == sorted(['42', '7', '2026'])
   for x in ('rd_pop_lif_memd', 'rd_pop_lif_memd_nml', 'rd_pop_lif_memd_nqu')) and len(set(conds)) == 3)
for j in range(1, len(Q) + 1):
    (q, eq), (v, ev), (b, eb) = (safe(L[f'{x}{j}']) for x in 'QVB')
    ok(f'Q{j} python reached, parsed by the training parser, no conflicting repeat', q is not None and v is not None and b is not None,
       f'{Q[j - 1]} {eq or ""} {ev or ""} {eb or ""}')
    if q is None or v is None or b is None:
        continue
    dv = {k for k in set(q) | set(v) if q.get(k) != v.get(k)}
    ok(f'k1 Q{j} vs VAL=1: only mitbih_val + names', dv - NAMEOPT == {'mitbih_val'} and q.get('mitbih_val') is False and v.get('mitbih_val') is True,
       str(sorted(dv)))
    g, db = k2(q, b)
    ok(f'k2 Q{j} vs 11-token line: only token_step / token_pad / token_lpad + names; patch 32 in both', g, str(db))
    ok(f'kp Q{j} stored protocol (effective values)', kp(q), str({k: q.get(k) for k in ('epoch', 'lr', 'batch_size', 'scheduler')}))
(g, eg), (h, eh) = safe(L['G1']), safe(L['H1'])
dg = {k for k in set(g or {}) | set(h or {}) if (g or {}).get(k) != (h or {}).get(k)}
ok('k4 gate line vs the qa13 gate line: only names', g is not None and h is not None and dg <= NAMEOPT and kp(g) and g.get('token_step') == 0,
   f'{sorted(dg)} {eg or ""} {eh or ""}')
qo = [OUT[f'Q{j}'] for j in range(1, len(Q) + 1)] + [OUT['G1']]
qt = [tuple((safe(L[f'Q{j}'])[0] or {}).get('tag') or ()) for j in range(1, len(Q) + 1)]
ok('k3 distinct stdout names (9 + gate)', len(set(qo)) == len(qo) and 'NONE' not in qo, str(qo[:3]))
ok('k3 distinct (tag, seed)', len({(t, s) for t, s in zip(qt, seeds)}) == len(Q) and all(qt))
# kn: the checker must reject wrong commands (mutations of the real Q1 argv, compared with the real B1 or its same mutation)
a1, bl = L['Q1'], L['B1']
for name, m, mb in (('-e 90', a1.replace(' -e 30 ', ' -e 90 '), bl), ('-lr 0.02', a1.replace(' -lr 0.01 ', ' -lr 0.02 '), bl),
                    ('-bs 256', a1.replace(' -bs 512 ', ' -bs 256 '), bl), ('--cls_head_dropout 0.3', a1 + ' --cls_head_dropout 0.3', bl),
                    ('-e removed', a1.replace(' -e 30 ', ' '), bl), ('--token_lpad 16', a1.replace('--token_lpad 24', '--token_lpad 16'), bl),
                    ('--mitbih_val added', a1 + ' --mitbih_val', bl),
                    ('alias --epoch 90 on both lines', a1 + ' --epoch 90', bl + ' --epoch 90'),
                    ('alias --learning_rate 0.02 on both lines', a1 + ' --learning_rate 0.02', bl + ' --learning_rate 0.02'),
                    ('alias --batch_size 256 on both lines', a1 + ' --batch_size 256', bl + ' --batch_size 256'),
                    ('conflict -e 30 then --epoch 31 on the real line only', a1 + ' --epoch 31', bl)):
    q, eq = safe(m)
    b, _ = safe(mb)
    rej = q is None or b is None or not (k2(q, b)[0] and kp(q))
    ok(f'kn mutation {name} is rejected', m != a1 and rej, eq or '')
# an alias alone or a same-value repeat is not an error: '--epoch 30' in place of '-e 30', and '--epoch 30' appended
b, _ = safe(bl)
for name, m in (('alias --epoch 30 in place of -e 30', a1.replace(' -e 30 ', ' --epoch 30 ')), ('repeat --epoch 30 appended', a1 + ' --epoch 30')):
    q, eq = safe(m)
    ok(f'kn {name} is accepted', m != a1 and q is not None and k2(q, b)[0] and kp(q), eq or '')
q, eq = safe(a1 + ' --epoch 31')
ok('kn conflict message names the destination', q is None and 'epoch given twice with different values' in (eq or ''), eq or '')
# Codex M2: a boolean conflict ('--bias' after the real '--no-bias', on both lines) is rejected; a typed-equal repeat is accepted
ok('kn the real lines carry --no-bias (the boolean case below is a real conflict)', '--no-bias' in a1.split() and '--no-bias' in bl.split())
q, eq = safe(a1 + ' --bias')
b2, eb2 = safe(bl + ' --bias')
ok('kn boolean conflict --no-bias then --bias (both lines) is rejected', q is None and b2 is None and 'bias given twice with different values' in (eq or ''),
   eq or str(q and q.get('bias')))
for name, m in (('repeat -lr 0.010 (typed 0.01)', a1 + ' -lr 0.010'), ('alias --learning_rate 0.010 (typed 0.01)', a1 + ' --learning_rate 0.010'),
                ('repeat --no-bias', a1 + ' --no-bias')):
    q, eq = safe(m)
    ok(f'kn {name} is accepted', q is not None and k2(q, b)[0] and kp(q), eq or '')
print('stdout names:', *sorted(set(qo)), sep='\n  ')
print('ALL PASS' if not fail else f'FAILED {len(fail)}')
sys.exit(1 if fail else 0)
EOF
