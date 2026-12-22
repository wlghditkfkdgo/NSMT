#!/usr/bin/env bash
# MODI 2026-12-23 (qa29 X1, qa29_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   k0 the runner gained the suffix _nqk (rd_pop_lif_spk only). The runner of the base commit (BASE, default 6dd0070fc) and the current
#      one must give the same command line and stdout name for every line both accept: the gate line, the 5 Qs lines (rd_pop_lif_spk,
#      an existing condition), the MIT-BIH lines of the earlier pools (qa13, qa13tok0, qa15 stages 1 / 2, qa16 stages 1 / 2, qa17 and
#      qa22 MIT-BIH lines) and hand-written lines of the spike-readout family (nsmt4q_pop_lif_msn_sde, rd_pop_lif_spk with PE=1 /
#      _nml / _nshuf / _acc, rd_pop_lif_spkd, rd_pop_lif_memr, rd_lif_spk). The 5 QKs lines must be refused by the base runner
#      ('bad cond') and accepted by the current one.
#   k1 every queue line is read by the training parser (classification/config.py) without unknown options or conflicting repeats, and
#      its effective options equal the registered condition (summarize_qa29.expect_cfg; the gate: the same with neo_readout memd)
#   k2 the queue is exactly the registered table (summarize_qa29.NEW / GATES): 1 + 10 lines; stdout names and run tags distinct
#   k3 twins: a QKs line and its Qs twin (same seed) differ only in neo_key_neo (1 / 0) and names; a Qs line and the same line with
#      COND=nsmt4q_pop_lif_msn_sde (the stored Qs condition) differ only in names; a Qs line and COND=rd_pop_lif_memd (F) only in
#      neo_readout (spike / memd) and names
#   kn the checker rejects wrong commands (mutations of a real line); the runner refuses _nqk on other models and wrong env values;
#      the parser refuses a bad --neo_key_neo value
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa29_cmd.sh <existing scratch parent outside any git checkout>
#   (a new folder qa29cmd.XXXXXX is made under it and printed; nothing existing is deleted). Run WITHOUT the conda LD_LIBRARY_PATH in
#   the shell (qa16 note: bash's libtinfo warning would become the runner's first output line).
set -u
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
[ -d "${1:?scratch parent}" ] || { echo "scratch parent $1 does not exist"; exit 1; }
SP=$(mktemp -d "$1/qa29cmd.XXXXXX") || exit 1; mkdir -p "$SP/fakebin"; echo "scratch: $SP"
BASE=${BASE:-6dd0070fc}
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
FS=nsmt_flif_v1/forecasting/scripts; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
mkdir -p "$SP/old/$(dirname $RM)"; git show "$BASE:NSMT/$RM" > "$SP/old/$RM" || { echo "cannot read the base runner at $BASE"; exit 1; }
QONLY=$SP/q1.txt STAGE=1 bash $FS/qa29_driver.sh >/dev/null && QONLY=$SP/q2.txt STAGE=2 bash $FS/qa29_driver.sh >/dev/null || exit 1
: > "$SP/legacy.txt"
for x in qa13:2 qa13tok0:2 qa15:1 qa15:2 qa16:1 qa16:2 qa17:1 qa17:2 qa22:1 qa22:2; do d=${x%%:*}; st=${x##*:}
  QONLY=$SP/l_${d}_${st}.txt STAGE=$st bash $FS/${d}_driver.sh >/dev/null 2>&1 || { echo "cannot write the $d stage $st queue"; exit 1; }
  grep -E "run_mitbih4.sh" "$SP/l_${d}_${st}.txt" >> "$SP/legacy.txt"; done
for c in nsmt4q_pop_lif_msn_sde rd_pop_lif_spk rd_pop_lif_spk_nml rd_pop_lif_spk_nshuf rd_pop_lif_spk_acc rd_pop_lif_spkd rd_pop_lif_memr rd_lif_spk; do
  echo "COND=$c SUITE=x bash $RM 42"; done >> "$SP/legacy.txt"
echo "COND=rd_pop_lif_spk PE=1 SUITE=x bash $RM 42" >> "$SP/legacy.txt"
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
  c=$(sed -E 's/.*COND=([^ ]+).*/\1/' <<<"$l")
  case $c in
    rd_pop_lif_spk_nqk) run "B$j" new "${l/COND=$c /COND=rd_pop_lif_spk }" ;;                      # its Qs twin
    rd_pop_lif_spk) run "O$j" new "${l/COND=$c /COND=nsmt4q_pop_lif_msn_sde }"                      # the stored Qs condition
                    run "M$j" new "${l/COND=$c /COND=rd_pop_lif_memd }" ;;                          # F
  esac
done < "$SP/q2.txt"
j=0; while read -r l; do j=$((j+1)); run "L$j" new "$l"; run "l$j" old "$l"; done < "$SP/legacy.txt"
# kn: the runner refuses _nqk on other models and wrong env values
n=0
for c in rd_pop_lif_memd_nqk rd_lif_spk_nqk rd_flif_spk_nqk rd_pop_lif_mem_nqk rd_pop_lif_spkd_nqk rd_pop_lif_memr_nqk rd_pop_lif_spk_acc_nqk \
         rd_pop_lif_spk_nqk_nml rd_pop_lif_spk_nml_nqk rd_dh_memd_nqk nsmt4q_pop_lif_msn_sde_nqk; do
  n=$((n+1)); run "X$n" new "COND=$c SUITE=x bash $RM 42"; done
for e in "PE=2" "WDX=2" "VPE=4" "STRIDE=16" "KDW=0.1" "PT=4,8,16,32" "TAULR=0.01" "AUXS=1" "LPAD=8" "ASM=1"; do
  n=$((n+1)); run "X$n" new "COND=rd_pop_lif_spk_nqk $e SUITE=x bash $RM 42"; done
LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= "$RP" -B - "$SP" "$CLSDIR" "$FDIR" "$n" <<'EOF'
import argparse, re, sys
sp, clsdir, fdir, nx = sys.argv[1:5]
nx = int(nx)
sys.path.insert(0, fdir); sys.path.insert(0, clsdir)   # 'config' must be the classification parser (the forecasting folder has one too)
import config as C                     # the training parser (classification/config.py)
import summarize_qa29 as J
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
CNT = [0, 0]
def ok(n, c, m=''):
    if not c:
        print('FAIL ' + n + (f'  {m}' if m else ''))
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
    bad = any(k in e for k in ('PATCH', 'STRIDE', 'LPAD', 'VAL', 'EPOCHS', 'LR', 'BS', 'WU', 'HWD', 'DROP', 'PT', 'KDW', 'ASM', 'TAULR',
                               'PE', 'WDX', 'AUXS', 'VPE', 'ALPHA', 'LAYERS', 'THREADS'))
    return dict(cond=e['COND'], pe='0', val='0'), s, e['SUITE'], bad
def want_cfg(x, s):
    w = J.expect_cfg(x, s)
    if x['cond'] == J.POP:                                 # the gate: F, the same protocol with the memd readout
        w.update(neo_readout='memd', neo_key_neo=0)
    return w
def cfg_ok(q, x, s):
    w = want_cfg(x, s)
    bad = {k: (q[k], v) for k, v in w.items() if k in q and not J.same(q[k], v)}
    miss = [k for k in w if k not in q]
    return not bad and not miss, f'{bad} missing {miss}'
# ---- k0
norm = lambda t: L[t].replace(f'{sp}/run/{t}/', '<RUN>/')          # each line ran with its own RES / LOG folder
same = lambda a, b: norm(a) == norm(b) and OUT[a] == OUT[b] and L[a] != '' and OUT[a] != 'NONE' and '<RUN>/' in norm(a)
for j in range(1, len(Q1) + 1):
    ok(f'k0 gate line {j}: base runner = current runner', same(f'G{j}', f'g{j}'), Q1[j - 1])
for j, l in enumerate(Q2, 1):
    if 'COND=rd_pop_lif_spk_nqk ' in l:
        ok(f'k0 Q{j}: refused by the base runner (bad cond), accepted by the current one',
           L[f'q{j}'] == '' and MSG[f'q{j}'].startswith('bad cond') and L[f'Q{j}'] != '', f'{MSG[f"q{j}"]} | {l}')
    else:
        ok(f'k0 Q{j} (Qs, an existing condition): base runner = current runner', same(f'Q{j}', f'q{j}'), l)
for j in range(1, len(LG) + 1):
    ok(f'k0 legacy line {j}: base runner = current runner', same(f'L{j}', f'l{j}'), LG[j - 1])
NLEG = 63 + 9 + 7 + 93 + 4 + 30 + 1 + 15 + 1 + 17 + 9
ok(f'k0 legacy lines: {NLEG} (qa13 63, tok0 9, qa15 7 + 93, qa16 4 + 30, qa17 1 + 15, qa22 1 + 17, hand-written 9)', len(LG) == NLEG, str(len(LG)))
# ---- k1 / k2
ok('k2 queues: 1 + 10 lines', len(Q1) == 1 and len(Q2) == 10, f'{len(Q1)} / {len(Q2)}')
seen, tags = {}, set()
for pre, Q in (('G', Q1), ('Q', Q2)):
    for j, l in enumerate(Q, 1):
        x, s, su, bad = spec_of(l)
        q, eq = safe(L[f'{pre}{j}'])
        ok(f'k1 {pre}{j} parsed by the training parser, no conflicting repeat, no extra runner option', q is not None and not bad, f'{l} {eq or ""}')
        if q is None:
            continue
        g, m = cfg_ok(q, x, s)
        ok(f'k1 {pre}{j} effective options = the registered condition', g, f'{l} {m}')
        ok(f'k1 {pre}{j} run tag = the judge tag', q.get('tag') == [J.tag_of(x), f'seed{s}'], f"{q.get('tag')} vs {J.tag_of(x)}")
        key = (su, x['cond'], s)
        ok(f'k2 {pre}{j} not repeated', key not in seen, l)
        seen[key] = OUT[f'{pre}{j}']
        tags.add((su, tuple(q.get('tag') or ())))
want = {(su, x['cond'], s) for su, specs in J.NEW.items() for x, seeds in specs.values() for s in seeds}
want |= {(su, x['cond'], '42') for x, _, su in J.GATES}
ok('k2 queue = the registered table (suite x condition x seed)', set(seen) == want, f'only queue {sorted(set(seen) - want)[:3]} only table {sorted(want - set(seen))[:3]}')
names = [(k[0], v) for k, v in seen.items()]
ok('k2 distinct stdout names within a suite', len(set(names)) == len(names) and all(v != 'NONE' for _, v in names))
ok('k2 distinct run tags within a suite', len(tags) == len(seen))
# ---- k3
NAMEOPT = {'tag', 'log_dir'}
def diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
for j, l in enumerate(Q2, 1):
    q, _ = safe(L[f'Q{j}'])
    if q is None:
        continue
    if 'COND=rd_pop_lif_spk_nqk ' in l:
        b, _ = safe(L[f'B{j}'])
        d = diff(q, b or {})
        ok(f'k3 Q{j} QKs vs its Qs twin: only neo_key_neo (+ names)', b is not None and d - NAMEOPT == {'neo_key_neo'}
           and q['neo_key_neo'] == 1 and b['neo_key_neo'] == 0, str(sorted(d)))
    else:
        o, _ = safe(L[f'O{j}'])
        d = diff(q, o or {})
        ok(f'k3 Q{j} Qs vs the stored Qs condition nsmt4q_pop_lif_msn_sde: only names', o is not None and d - NAMEOPT == set()
           and 'tag' in d, str(sorted(d)))
        mm, _ = safe(L[f'M{j}'])
        d = diff(q, mm or {})
        ok(f'k3 Q{j} Qs vs F (rd_pop_lif_memd): only neo_readout (+ names)', mm is not None and d - NAMEOPT == {'neo_readout'}
           and q['neo_readout'] == 'spike' and mm['neo_readout'] == 'memd', str(sorted(d)))
# ---- kn
j0 = next(j for j, l in enumerate(Q2, 1) if 'COND=rd_pop_lif_spk_nqk ' in l)
a1 = L[f'Q{j0}']; x0, s0, _, _ = spec_of(Q2[j0 - 1])
def rejected(a):
    q, e = safe(a)
    return q is None or not cfg_ok(q, x0, s0)[0]
ok('kn the unmutated line passes', not rejected(a1), a1[:80])
for name, m in (('-e 1', a1.replace(' -e 30 ', ' -e 1 ')), ('-lr 0.02', a1.replace(' -lr 0.01 ', ' -lr 0.02 ')), ('-bs 256', a1.replace(' -bs 512 ', ' -bs 256 ')),
                ('--neo_key_neo 0', a1.replace('--neo_key_neo 1', '--neo_key_neo 0')), ('--neo_readout memd added', a1 + ' --neo_readout memd'),
                ('--ssa_pe 0 removed (bias on)', a1.replace(' --ssa_pe 0', '')), ('--neo_memoryless added', a1 + ' --neo_memoryless'),
                ('--neo_shuffle added', a1 + ' --neo_shuffle'), ('--mitbih_val added', a1 + ' --mitbih_val'),
                ('--patch_size 16 added', a1 + ' --patch_size 16'), ('conflict --neo_key_neo 1 then 0', a1 + ' --neo_key_neo 0'),
                ('--wd_exclude_1d 1 removed', a1.replace(' --wd_exclude_1d 1', '')), ('--neo_grad 0.5', a1.replace('--neo_grad 1.0', '--neo_grad 0.5')),
                ('--aux_past rand added', a1 + ' --aux_past rand'), ('--neo_mtq soma added', a1 + ' --neo_mtq soma'),
                ('--seed 7', re.sub(r'--seed \d+', '--seed 7', a1) if s0 != '7' else re.sub(r'--seed \d+', '--seed 42', a1))):
    ok(f'kn mutation {name} is rejected', m != a1 and rejected(m))
ok('kn alias --epoch 30 appended is accepted', not rejected(a1 + ' --epoch 30'))
q, e = safe(a1.replace('--neo_key_neo 1', '--neo_key_neo 2'))
ok('kn the parser refuses --neo_key_neo 2', q is None and 'parse error' in (e or ''), str(e))
for k in range(1, nx + 1):
    t = f'X{k}'
    ok(f'kn runner refuses {t} ({MSG[t][:70]})', L[t] == '' and MSG[t] != '' and not MSG[t].startswith('ARGV'), MSG[t])
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
print('ALL PASS' if not fail else f'FAILED {len(fail)}')
sys.exit(1 if fail else 0)
EOF
