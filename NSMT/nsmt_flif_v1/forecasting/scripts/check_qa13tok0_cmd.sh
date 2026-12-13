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
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa13tok0_cmd.sh <scratch dir>
set -u
SP=${1:?scratch dir}; rm -rf "$SP"; mkdir -p "$SP/fakebin"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
D=nsmt_flif_v1/forecasting/scripts/qa13tok0_driver.sh; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
QONLY=$SP/q1.txt STAGE=1 bash $D >/dev/null && QONLY=$SP/q.txt STAGE=2 bash $D >/dev/null || exit 1
export PY=$SP/fakebin/python DATA=${DATA:-$PWD/nsmt_base/classification/ECG/data}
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
python3 - "$SP" <<'EOF'
import re, sys
sp = sys.argv[1]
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
def opts(a):
    t = a.split()
    i = next((k for k, x in enumerate(t) if x.endswith('.py')), None)
    t = t[i + 1:] if i is not None else t
    o, k = {}, 0
    while k < len(t):    # long and short options (-e 30, -lr 0.01, -s); no option value here starts with '-'
        if t[k].startswith('-'):
            if k + 1 < len(t) and not t[k + 1].startswith('-'):
                o[t[k]] = t[k + 1]; k += 2
            else:
                o[t[k]] = True; k += 1
        else:
            k += 1
    return o
NAMEOPT = {'--tag', '--log_dir'}
WANT = {'--token_step': '4', '--token_pad': '1', '--token_lpad': '24'}
def k2(q, b):
    db = {k for k in set(q) | set(b) if q.get(k) != b.get(k)}
    return (db - NAMEOPT == set(WANT) and all(q.get(k) == x for k, x in WANT.items()) and not any(k in b for k in WANT)
            and q.get('--patch_size') == b.get('--patch_size') == '32'), sorted(db)
def kp(q):
    return (q.get('-e') == '30' and q.get('-lr') == '0.01' and q.get('-bs') == '512' and q.get('--scheduler') == 'cosine'
            and not any(k.startswith('--head_') or k.startswith('--cls_head') for k in q) and '--mitbih_val' not in q)
ok('k3 queue: 9 lines; gate queue: 1 line', len(Q) == 9 and len(Q1) == 1, f'{len(Q)} / {len(Q1)}')
conds = [re.search(r'COND=(\S+)', l).group(1) for l in Q]
seeds = [l.split()[-1] for l in Q]
ok('k3 3 per condition, seeds 42 / 7 / 2026', all(sorted(s for c, s in zip(conds, seeds) if c == x) == sorted(['42', '7', '2026'])
   for x in ('rd_pop_lif_memd', 'rd_pop_lif_memd_nml', 'rd_pop_lif_memd_nqu')) and len(set(conds)) == 3)
for j in range(1, len(Q) + 1):
    q, v, b = (opts(L[f'{x}{j}']) for x in 'QVB')
    ok(f'Q{j} python reached', bool(q) and bool(v) and bool(b), Q[j - 1])
    dv = {k for k in set(q) | set(v) if q.get(k) != v.get(k)}
    ok(f'k1 Q{j} vs VAL=1: only --mitbih_val + names', dv - NAMEOPT == {'--mitbih_val'} and '--mitbih_val' not in q and v.get('--mitbih_val') is True,
       str(sorted(dv)))
    g, db = k2(q, b)
    ok(f'k2 Q{j} vs 11-token line: only stride / pad / lpad + names; patch 32 in both', g, str(db))
    ok(f'kp Q{j} stored protocol', kp(q), str({k: q.get(k) for k in ('-e', '-lr', '-bs', '--scheduler')}))
g, h = opts(L['G1']), opts(L['H1'])
dg = {k for k in set(g) | set(h) if g.get(k) != h.get(k)}
ok('k4 gate line vs the qa13 gate line: only names', bool(g) and dg <= NAMEOPT and kp(g) and '--token_step' not in g, str(sorted(dg)))
qo = [OUT[f'Q{j}'] for j in range(1, len(Q) + 1)] + [OUT['G1']]
qt = [opts(L[f'Q{j}']).get('--tag') for j in range(1, len(Q) + 1)]
ok('k3 distinct stdout names (9 + gate)', len(set(qo)) == len(qo) and 'NONE' not in qo, str(qo[:3]))
ok('k3 distinct (tag, seed)', len({(t, s) for t, s in zip(qt, seeds)}) == len(Q))
# kn: the checker must reject wrong commands (mutations of the real Q1 argv, compared with the real B1)
a1, b1 = L['Q1'], opts(L['B1'])
for name, m in (('-e 90', a1.replace(' -e 30 ', ' -e 90 ')), ('-lr 0.02', a1.replace(' -lr 0.01 ', ' -lr 0.02 ')),
                ('-bs 256', a1.replace(' -bs 512 ', ' -bs 256 ')), ('--cls_head_dropout 0.3', a1 + ' --cls_head_dropout 0.3'),
                ('-e removed', a1.replace(' -e 30 ', ' ')), ('--token_lpad 16', a1.replace('--token_lpad 24', '--token_lpad 16')),
                ('--mitbih_val added', a1 + ' --mitbih_val')):
    q = opts(m)
    ok(f'kn mutation {name} is rejected', m != a1 and not (k2(q, b1)[0] and kp(q)))
print('stdout names:', *sorted(set(qo)), sep='\n  ')
print('ALL PASS' if not fail else f'FAILED {len(fail)}')
sys.exit(1 if fail else 0)
EOF
