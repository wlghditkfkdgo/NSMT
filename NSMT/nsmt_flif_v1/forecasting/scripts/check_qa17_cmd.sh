#!/usr/bin/env bash
# MODI 2026-12-16 (qa17_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   k0 the ETT runners gained PREFIX / PUSE / PMODE and (run_ett_dual.sh) the suffixes _lf / _npos; run_mitbih4.sh is unchanged
#      (byte-identical to BASE, default f8edac271). The runners of BASE and the current ones give the same command line and stdout name
#      for every line both accept: the 4 gate lines, the 30 ETT P32 / D P8 lines, the 15 MIT-BIH lines, and the ETT lines of the earlier
#      pools (hd01, hdrop8, ordctl, abl336b, lenp8, nswap, lowrank, dhtau, hwd5, hdrop, hwd, nqu, qa13, fabk drivers). E18 lines: the
#      BASE runner ignores PREFIX / PUSE / PMODE; its line = the current line without --prefix_len / --prefix_use / --prefix_mode and
#      without the _pf240<use>[_<mode>] name part; _lf / _npos lines are refused by BASE ('bad cond')
#   k1 every queue line is read by the training parsers (train_forecast.split_args + classification/config.py, or config.py alone for
#      MIT-BIH) and its effective options equal the registered cell: every key of the manifest cell (qa17_config_manifest.json) the
#      parser sets, with value and type, and the hand-written registered subset (summarize_qa17.expect_cfg); an option given twice with
#      different values is a conflict; unknown options fail
#   k2 the queue is exactly the registered table (summarize_qa17.NEW x seeds 42 / 7 / 2026, GATES seed 42): 75 + 4 lines; stdout names
#      and run tags are distinct within a suite
#   k3 pairs differ only in the registered option: E18 F / FR, F / FC, F / FS, L / F, LR / FR, M / FR, P / M, D83 / D24; P32 F32 / gate
#      F (same horizon), D32 / D8; MIT-BIH F32 / F16, bias on / off
#   kn mutations of a real line are rejected by k1, and the runners refuse wrong combinations
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa17_cmd.sh <scratch dir outside any git checkout>
set -u
SP=${1:?scratch dir}
if [ -e "$SP" ]; then [ -f "$SP/.check_qa17_cmd" ] || { echo "refused: $SP exists and is not an earlier scratch dir of this checker"; exit 2; }; rm -rf "$SP"; fi   # 12-16 (Codex W P2-10)
mkdir -p "$SP/fakebin" "$SP/old/nsmt_flif_v1/forecasting/scripts" "$SP/old/nsmt_flif_v1/classification/scripts" "$SP/leg"; touch "$SP/.check_qa17_cmd"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
BASE=${BASE:-f8edac271}
printf '#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
FS=nsmt_flif_v1/forecasting/scripts; RD=$FS/run_ett_dual.sh; RX=$FS/run_ett_mixer.sh; RM=nsmt_flif_v1/classification/scripts/run_mitbih4.sh
for f in $RD $RX $RM; do git show "$BASE:NSMT/$f" > "$SP/old/$f" || { echo "cannot read $f at $BASE"; exit 1; }; done
ln -s "$PWD/nsmt_flif_v1/forecasting/dataset" "$SP/old/nsmt_flif_v1/forecasting/dataset"
cmp -s "$SP/old/$RM" "$RM" && echo "MITSAME 1" > "$SP/mitsame.txt" || echo "MITSAME 0" > "$SP/mitsame.txt"
QONLY=$SP/q1.txt STAGE=1 bash $FS/qa17_driver.sh >/dev/null && QONLY=$SP/q2.txt STAGE=2 bash $FS/qa17_driver.sh >/dev/null || exit 1
for f in hd01 hdrop8 ordctl abl336b lenp8 nswap lowrank dhtau hwd5 hdrop hwd; do QONLY=$SP/leg/$f.txt bash $FS/${f}_driver.sh >/dev/null 2>&1 || { echo "legacy $f failed"; exit 1; }; done
for f in nqu-1 nqu-2 qa13-1 qa13-2 fabk-1 fabk-2 fabk-3; do QONLY=$SP/leg/$f.txt STAGE=${f##*-} bash $FS/${f%-*}_driver.sh >/dev/null 2>&1 || { echo "legacy $f failed"; exit 1; }; done
cat "$SP"/leg/*.txt | grep -E 'run_ett_(dual|mixer)\.sh' | sed -E 's/[[:space:]]+$//' | sort -u > "$SP/legacy.txt"
export PY=$SP/fakebin/python DATA=${DATA:-$(cd "$(git rev-parse --git-common-dir)/.." && pwd)/NSMT/nsmt_base/classification/ECG/data}   # = qa17_driver.sh
RP=${RP:-/home/yschoi/.conda/envs/snn_recall/bin/python}; CLSDIR=$PWD/nsmt_flif_v1/classification; FDIR=$PWD/nsmt_flif_v1/forecasting
: > "$SP/argv.txt"
run() {   # run <tag> <new|old> <command>: own RES / LOG per line; GPU 0 appended
  local tag=$1 which=$2; shift 2; local d=$SP/run/$tag; mkdir -p "$d/res" "$d/log"
  local cmd="$*"
  if [ "$which" = old ]; then cmd=${cmd//bash $RD/bash $SP/old/$RD}; cmd=${cmd//bash $RX/bash $SP/old/$RX}; cmd=${cmd//bash $RM/bash $SP/old/$RM}; fi
  ( export RES=$d/res LOG=$d/log; eval "$cmd 0" ) > "$d/runner.out" 2>&1
  local f; f=$(ls "$d"/log/*.stdout 2>/dev/null | head -1)
  local a; a=$( [ -n "$f" ] && grep '^ARGV' "$f" | sed 's/^ARGV //')
  local n; n=$( [ -n "$f" ] && basename "$f" | sed -E 's/_[0-9]{8}_[0-9a-f]*\.stdout$//' || echo NONE)
  echo "$tag|$n|$(head -1 "$d/runner.out" | cut -c1-90)|$a" >> "$SP/argv.txt"
}
j=0; while read -r l; do j=$((j+1)); run "G$j" new "$l"; run "g$j" old "$l"; done < "$SP/q1.txt"
j=0; while read -r l; do j=$((j+1)); run "Q$j" new "$l"; run "q$j" old "$l"; done < "$SP/q2.txt"
j=0; while read -r l; do j=$((j+1)); run "L$j" new "$l"; run "l$j" old "$l"; done < "$SP/legacy.txt"
# kn runner refusals (current runners)
E="HWD=10 DROP=0.1 PE=1 SEQ=336 PREFIX=240"
run X1 new "COND=rd_pop_lif_memd $E PUSE=none PMODE=blank SUITE=x bash $RD ETTh2 96 42"
run X2 new "COND=rd_pop_lif_memd_nml $E PUSE=neo SUITE=x bash $RD ETTh2 96 42"
run X3 new "COND=rd_pop_lif_memd HWD=10 DROP=0.1 PE=1 PREFIX=240 PUSE=neo SUITE=x bash $RD ETTh2 96 42"
run X4 new "COND=rd_pop_lif_memd HWD=10 DROP=0.1 PE=1 SEQ=240 PREFIX=240 PUSE=neo SUITE=x bash $RD ETTh2 96 42"
run X5 new "COND=rd_pop_lif_memd $E PUSE=all SUITE=x bash $RD ETTh2 96 42"
run X6 new "COND=spkall_lif $E PUSE=neo SUITE=x bash $RX ETTh2 96 42"
run X7 new "COND=spkall_lif $E PUSE=none PMODE=shuffle SUITE=x bash $RX ETTh2 96 42"
run X8 new "COND=rd_lif_memd $E PUSE=neo SUITE=x bash $RD ETTh2 96 42"
run X9 new "COND=rd_pop_lif_spk_lf SUITE=x bash $RD ETTh2 96 42"
run X10 new "COND=rd_lif_memd_npos SUITE=x bash $RD ETTh2 96 42"
run X11 new "COND=rd_pop_lif_memd HWD=10 PUSE=neo SUITE=x bash $RD ETTh2 96 42"
run X12 new "COND=rd_pop_lif_memd $E SUITE=x bash $RD ETTh2 96 42"
run X13 new "COND=rd_pop_lif_memd $E PUSE=neo PMODE=reverse SUITE=x bash $RD ETTh2 96 42"
LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= "$RP" -B - "$SP" "$CLSDIR" "$FDIR" "$PWD" <<'EOF'
import argparse, re, sys, os
sp, clsdir, fdir, nsmt = sys.argv[1:5]
sys.path.insert(0, fdir); sys.path.insert(0, clsdir)   # 'config' must be the classification parser (the forecasting folder has one too)
_orig_pa, _orig_pka = argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args
CAP = []
def _pa(self, args=None, namespace=None):
    CAP.append(self); return _orig_pa(self, args, namespace)
def _pka(self, args=None, namespace=None):
    CAP.append(self); return _orig_pka(self, args, namespace)
argparse.ArgumentParser.parse_args, argparse.ArgumentParser.parse_known_args = _pa, _pka
import config as C                     # the training parser (classification/config.py)
import train_forecast as TF            # split_args (forecasting options) + config
import summarize_qa17 as J
L, OUT, MSG = {}, {}, {}
for ln in open(f'{sp}/argv.txt'):
    t, n, m, a = ln.rstrip('\n').split('|', 3)
    L[t], OUT[t], MSG[t] = a, n, m
rd = lambda f: [x.strip() for x in open(f'{sp}/{f}') if x.strip()]
Q1, Q2, LG = rd('q1.txt'), rd('q2.txt'), rd('legacy.txt')
fail, CNT = [], [0, 0]
def ok(n, c, m=''):
    if not c:
        print('FAIL ' + n + (f'  {m}' if m else ''))
        fail.append(n)
    else:
        print('PASS ' + n)
    CNT[0 if c else 1] += 1
class Bad(Exception):
    pass
def env(l):
    e = dict(x.split('=', 1) for x in l.split() if re.fullmatch(r'[A-Z]+=\S+', x))
    t = l.split()
    i = next(k for k, x in enumerate(t) if x.endswith('.sh'))
    return e, t[i], t[i + 1:]
REPEAT = {'ett': {'patch_size'}}   # run_ett_dual / run_ett_mixer: PATCH appends --patch_size after the dataset HP (argparse keeps the last)
def parse(a, task):
    """effective options of an argv: forecasting options (split_args) + config.py, conflicts of repeated options"""
    t = a.split()
    i = next((k for k, x in enumerate(t) if x.endswith('.py')), None)
    if i is None:
        raise Bad('no .py in the line')
    argv = t[i + 1:]
    old = sys.argv
    del CAP[:]
    try:
        sys.argv = ['x.py'] + argv
        if task == 'ett':
            fc = TF.split_args()
            ns = vars(C.parse_arguments()); ns.update(vars(fc))
        else:
            ns = vars(C.parse_arguments())
    except SystemExit as e:
        raise Bad(f'parse error {e}')
    finally:
        sys.argv = old
    acts = {}
    for p in CAP:
        for s_, act in p._option_string_actions.items():
            acts.setdefault(s_, (p, act))
    isopt = lambda x: x.startswith('-') and not re.fullmatch(r'-\d.*', x)
    seen = {}
    for k, x in enumerate(argv):
        if isopt(x) and x in acts:
            p, act = acts[x]
            j = k + 1
            while j < len(argv) and not isopt(argv[j]):
                j += 1
            req = [(a_, a_.required) for a_ in p._actions]          # this option alone: the parser's required options off
            try:
                for a_, _ in req:
                    a_.required = False
                val = getattr(_orig_pka(p, [x] + argv[k + 1:j])[0], act.dest)
            except SystemExit as e:
                raise Bad(f'{x}: parse error {e}')
            finally:
                for a_, r_ in req:
                    a_.required = r_
            if act.dest in seen and seen[act.dest][1] != val and act.dest not in REPEAT.get(task, ()):
                raise Bad(f'{act.dest} given twice with different values ({seen[act.dest][0]} {seen[act.dest][1]}, {x} {val})')
            seen[act.dest] = (x, val)
        elif isopt(x):                                                 # 12-16 (Codex W P2-10): inside the loop; '--opt=v' and
            raise Bad(f'unknown option {x}')                           # abbreviations are not option strings -> refused
    for d_, (x_, v_) in seen.items():                                  # the last value is the effective one (argparse)
        if d_ in ns and not J.same(ns[d_], v_):
            raise Bad(f'{d_}: effective {ns[d_]!r} != last given {x_} {v_!r}')
    return ns
def safe(a, task):
    try:
        return parse(a, task), None
    except Bad as e:
        return None, str(e)
def cell_of(l):
    """(cell key, seed) of a queue line: the registered table looked up from the line's own environment and arguments"""
    e, sc, args = env(l)
    if sc.endswith('run_mitbih4.sh'):
        x = dict(task='mit', cond=e['COND'], suite=e['SUITE'], pe=e.get('PE', '0'), val=e.get('VAL', '0'), patch=e.get('PATCH'),
                 stride=e.get('STRIDE'))
        s = args[0]
    else:
        x = dict(task='ett', cond=e['COND'], ds=args[0], pl=args[1], suite=e['SUITE'], seq=e.get('SEQ', '96'), pe=e.get('PE', '0'),
                 patch=e.get('PATCH'), stride=e.get('STRIDE'), prefix=e.get('PREFIX'), puse=e.get('PUSE'),
                 pmode=(e.get('PMODE', 'real') if e.get('PREFIX') else None))
        s = args[2]
    ks = [k for k, y in list(J.NEW.items()) + [(gk, g[0]) for gk, g in J.GATES.items()] if y == x]
    extra = set(e) - {'COND', 'SUITE', 'PE', 'VAL', 'PATCH', 'STRIDE', 'SEQ', 'PREFIX', 'PUSE', 'PMODE', 'HWD', 'DROP'}
    okenv = (e.get('HWD'), e.get('DROP')) == ((None, None) if x['task'] == 'mit' else ('10', '0.1'))
    return (ks[0] if len(ks) == 1 else None), s, not extra and okenv
POST = {'prefix_tokens', 'prefix_attn', 'device'}     # set after parsing (train_forecast.main / train.py; in the manifest and the judge)
POSTT = {'ett': {'num_classes', 'num_channels'}, 'mit': set()}   # train_forecast.main: num_classes, num_channels = 1, 1 (checked below)
def cfg_ok(q, k, s):
    """every manifest key the parser sets = the manifest value (type and value); the registered subset; seed"""
    x = J.cell(k)
    man = J.manifest()['cells'][k]['config']
    post = POST | POSTT[x['task']]
    bad = {kk: (q[kk], v) for kk, v in man.items() if kk in q and kk not in ('epoch',) and kk not in post and not J.same(q[kk], v)}
    if x['task'] == 'ett' and not (J.same(man.get('num_classes'), 1) and J.same(man.get('num_channels'), 1)):
        bad['post:num_classes/num_channels'] = (man.get('num_classes'), man.get('num_channels'))
    if not J.same(q.get('epoch'), man['epoch']):
        bad['epoch'] = (q.get('epoch'), man['epoch'])
    miss = sorted(kk for kk in man if kk not in q and kk not in post)
    w = J.expect_cfg(x, s)
    bad.update({f'expect:{kk}': (q.get(kk, '<absent>'), v) for kk, v in w.items() if kk not in post and not J.same(q.get(kk), v)})
    return not bad and not miss, f'{dict(list(bad.items())[:5])} missing {miss[:5]}'
# ---- k0
norm = lambda t: L[t].replace(f'{sp}/run/{t}/', '<RUN>/').replace(f'{sp}/old/', '<NSMT>/').replace(f'{nsmt}/', '<NSMT>/')   # root_path of the old / new runner
same = lambda a, b: norm(a) == norm(b) and OUT[a] == OUT[b] and L[a] != '' and OUT[a] != 'NONE' and '<RUN>/' in norm(a)
ok('k0 run_mitbih4.sh byte-identical to BASE', open(f'{sp}/mitsame.txt').read().split() == ['MITSAME', '1'])
for j in range(1, len(Q1) + 1):
    ok(f'k0 gate line {j}: BASE runner = current runner', same(f'G{j}', f'g{j}'), Q1[j - 1])
PF = re.compile(r' --prefix_len 240 --prefix_use (neo|none|all)( --prefix_mode (blank|shuffle))?')
for j, l in enumerate(Q2, 1):
    if 'PREFIX=' not in l:
        ok(f'k0 Q{j}: BASE runner = current runner', same(f'Q{j}', f'q{j}'), l)
        continue
    e, _, _ = env(l)
    if e['COND'].endswith(('_lf', '_npos')):
        ok(f'k0 Q{j}: refused by the BASE runner (bad cond), accepted by the current one', L[f'q{j}'] == '' and MSG[f'q{j}'].startswith('bad cond')
           and L[f'Q{j}'] != '', f'{MSG[f"q{j}"]} | {l}')
        continue
    nm = '_pf240' + e['PUSE'] + (f"_{e['PMODE']}" if 'PMODE' in e else '')
    cur = norm(f'Q{j}')
    m = PF.findall(cur)
    stripped = PF.sub('', cur).replace(nm + ' seed', ' seed')
    ok(f'k0 Q{j}: BASE line = current line without the prefix options and name part', len(m) == 1 and stripped == norm(f'q{j}')
       and OUT[f'Q{j}'].replace(nm + '_seed', '_seed') == OUT[f'q{j}'] and nm in OUT[f'Q{j}'], f'{l}\n  {cur}\n  {norm(f"q{j}")}')
for j in range(1, len(LG) + 1):
    ok(f'k0 legacy line {j}: BASE runner = current runner', same(f'L{j}', f'l{j}'), LG[j - 1])
ok('k0 legacy lines: at least 600 distinct ETT lines', len(LG) >= 600, str(len(LG)))
# ---- k1 / k2
ok('k2 queues: 4 + 75 lines', len(Q1) == 4 and len(Q2) == 75, f'{len(Q1)} / {len(Q2)}')
seen, names, PQ = {}, set(), {}
for pre, Q in (('G', Q1), ('Q', Q2)):
    for j, l in enumerate(Q, 1):
        k, s, envok = cell_of(l)
        ok(f'k2 {pre}{j} is one registered cell, no extra runner variable', k is not None and envok, l)
        if k is None:
            continue
        task = J.cell(k)['task']
        q, eq = safe(L[f'{pre}{j}'], task)
        ok(f'k1 {pre}{j} parsed by the training parsers, no conflicting repeat', q is not None, f'{l} {eq or ""}')
        if q is None:
            continue
        PQ[(k, s)] = q
        g, m = cfg_ok(q, k, s)
        ok(f'k1 {pre}{j} effective options = the registered cell {k}', g, f'{l} {m}')
        key = (k, s)
        ok(f'k2 {pre}{j} not repeated', key not in seen, l)
        seen[key] = l
        su = J.cell(k)['suite']
        nk = (su, OUT[f'{pre}{j}'])
        ok(f'k2 {pre}{j} distinct stdout name within the suite', nk not in names and OUT[f'{pre}{j}'] != 'NONE', str(nk))
        names.add(nk)
want = {(k, s) for k in J.NEW for s in J.S3} | {(gk, '42') for gk in J.GATES}
ok('k2 queue = the registered table (cell x seed)', set(seen) == want, f'only queue {sorted(set(seen) - want)[:3]} only table {sorted(want - set(seen))[:3]}')
# ---- k3
NAMEOPT = {'tag', 'log_dir'}
def dif(a, b):
    qa, qb = PQ.get(a), PQ.get(b)
    if qa is None or qb is None:
        return None
    return {kk for kk in set(qa) | set(qb) if qa.get(kk) != qb.get(kk)} - NAMEOPT
pairs = [('E18:F', 'E18:FR', {'prefix_use'}), ('E18:F', 'E18:FC', {'prefix_mode'}), ('E18:F', 'E18:FS', {'prefix_mode'}),
         ('E18:L', 'E18:F', {'neo_late_fuse'}), ('E18:LR', 'E18:FR', {'neo_late_fuse'}), ('E18:M', 'E18:FR', {'neo_memoryless'}),
         ('E18:P', 'E18:M', {'neo_qpos'}), ('E18:D83', 'E18:D24', {'prefix_use'}),
         ('P32:F32:ETTh2:96', 'G:F:ETTh2:96', {'patch_size', 'token_step', 'token_pad'}),
         ('P32:F32:ETTh2:720', 'G:F:ETTh2:720', {'patch_size', 'token_step', 'token_pad'}),
         ('P32:D32:ETTh2:720', 'G:D:ETTh2:720', {'patch_size', 'token_step', 'token_pad'}),
         ('P32:D32:ETTm2:96', 'P32:D8:ETTm2:96', {'patch_size', 'token_step', 'token_pad'}),
         ('MIT:F32:1', 'MIT:F16:1', {'token_step', 'token_pad'}), ('MIT:D32:1', 'MIT:D16:1', {'token_step', 'token_pad'}),
         ('MIT:F32:1', 'MIT:F32:0', {'ssa_pe'})]
for a, b, w in pairs:
    d = dif((a, '42'), (b, '42'))
    ok(f'k3 {a} vs {b}: only {sorted(w)} (+ names)', d == w, str(sorted(d) if d is not None else None))
d = dif(('E18:FR', '42'), ('G:F:ETTh2:96', '42'))
ok('k3 E18 FR vs the gate F (input 96, bias off): seq_len, ssa_pe and the prefix options only', d == {'seq_len', 'ssa_pe', 'prefix_len'}, str(sorted(d or [])))
# ---- kn
j0 = next(j for j, l in enumerate(Q2, 1) if 'PUSE=neo ' in l and 'COND=rd_pop_lif_memd ' in l and 'PMODE' not in l)
a1 = L[f'Q{j0}']; k0, s0, _ = cell_of(Q2[j0 - 1])
def rejected(a):
    q, e = safe(a, 'ett')
    return q is None or not cfg_ok(q, k0, s0)[0]
ok('kn the unmutated E18 F line passes', not rejected(a1), a1[:80])
for name, m in (('-e 50', a1.replace(' -e 100 ', ' -e 50 ')), ('-lr 0.001', a1.replace(' -lr 0.0005 ', ' -lr 0.001 ')),
                ('--seq_len 96', a1.replace('--seq_len 336', '--seq_len 96')), ('--prefix_len 120', a1.replace('--prefix_len 240', '--prefix_len 120')),
                ('--prefix_use none', a1.replace('--prefix_use neo', '--prefix_use none')), ('--prefix_mode blank added', a1 + ' --prefix_mode blank'),
                ('--ssa_pe 0 added', a1 + ' --ssa_pe 0'), ('--neo_late_fuse 1 added', a1 + ' --neo_late_fuse 1'),
                ('--neo_memoryless added', a1 + ' --neo_memoryless'), ('--head_dropout 0.2', a1.replace('--head_dropout 0.1', '--head_dropout 0.2')),
                ('--patch_size 16', a1.replace('--patch_size 8', '--patch_size 16')), ('conflict --prefix_use neo then none', a1 + ' --prefix_use none'),
                ('unknown option', a1 + ' --no_such_option 1'),
                ('same value in --opt=v form', a1 + ' --prefix_use=neo'),                     # 12-16 (Codex W P2-10): refused even when
                ('abbreviation --prefix_u neo', a1 + ' --prefix_u neo'),                    # argparse would read the same value
                ('--prefix_use=none hidden before the real value', a1.replace('--prefix_use neo', '--prefix_use=none --prefix_use neo')),
                ('--seed 7', re.sub(r'--seed \d+', '--seed 7', a1) if s0 != '7' else re.sub(r'--seed \d+', '--seed 42', a1))):
    ok(f'kn mutation {name} is rejected', m != a1 and rejected(m), name)
for t, want in (('X1', 'PMODE'), ('X2', 'memoryless'), ('X3', 'PREFIX'), ('X4', 'PREFIX'), ('X5', 'PUSE'), ('X6', 'PUSE'), ('X7', 'PMODE'),
                ('X8', 'PREFIX'), ('X9', 'bad cond'), ('X10', 'bad cond'), ('X11', 'PUSE'), ('X12', 'PUSE'), ('X13', 'PMODE')):
    ok(f'kn runner refuses {t} ({want})', L[t] == '' and want in MSG[t], MSG[t])
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
print('ALL PASS' if not fail else f'FAILED {len(fail)}')
sys.exit(1 if fail else 0)
EOF
