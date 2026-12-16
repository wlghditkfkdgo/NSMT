#!/usr/bin/env bash
# MODI 2026-12-16 (qa18_driver.sh): command check, nothing trained. A fake python prints its arguments and fails.
#   k0 the ETT runners gained SYNC (= --step_loss 1, name part _sync). The runners of BASE (default 9565bfd18) and the current ones give
#      the same command line and stdout name for every line both read the same way: the 3 gate lines, the 120 PS lines, and the ETT
#      lines of the earlier pools (hd01, hdrop8, ordctl, abl336b, lenp8, nswap, lowrank, dhtau, hwd5, hdrop, hwd, nqu, qa13, fabk, qa17
#      drivers). SY lines: the BASE runner ignores SYNC; its line = the current line without --step_loss 1 and without the _sync part
#   k1 every queue line is read by the training parsers (train_forecast.split_args + classification/config.py) and its effective options
#      equal the registered cell: every key of the manifest cell (qa18_config_manifest.json) the parser sets, with value and type, and
#      the hand-written registered subset (summarize_qa18.expect_cfg); an option given twice with different values is a conflict;
#      unknown options fail
#   k2 the queue is exactly the registered table (summarize_qa18.NEW x seeds 42 / 7 / 2026, GATES seed 42): 144 + 3 lines; stdout names
#      are distinct within a suite
#   k3 pairs differ only in the registered option: F32/S8 vs F8 gate (patch_size, token_step, token_pad), F32/S16 vs F8 (patch_size),
#      F32/S1 vs F32/S8 (token_step), D32/S4 vs D8 gate, F8y / D8y vs F8 / D8 gates (step_loss), gate F32/S32 vs F32/S8 (token_step)
#   kn mutations of a real line are rejected by k1, and the runners refuse wrong combinations
# usage (from NSMT/): bash nsmt_flif_v1/forecasting/scripts/check_qa18_cmd.sh <scratch dir outside any git checkout>
set -u
SP=${1:?scratch dir}
if [ -e "$SP" ]; then [ -f "$SP/.check_qa18_cmd" ] || { echo "refused: $SP exists and is not an earlier scratch dir of this checker"; exit 2; }; rm -rf "$SP"; fi
mkdir -p "$SP/fakebin" "$SP/old/nsmt_flif_v1/forecasting/scripts" "$SP/leg"; touch "$SP/.check_qa18_cmd"
[ -f scripts/gpu_pool2.sh ] || { echo "run from NSMT/"; exit 1; }
BASE=${BASE:-9565bfd18}
printf '#!/usr/bin/env bash\nfor a in "$@"; do case "$a" in *[[:space:]]*) echo "ARGWS $a";; esac; done\necho "ARGV $*"\nexit 1\n' > "$SP/fakebin/python"; chmod +x "$SP/fakebin/python"
FS=nsmt_flif_v1/forecasting/scripts; RD=$FS/run_ett_dual.sh; RX=$FS/run_ett_mixer.sh
for f in $RD $RX; do git show "$BASE:NSMT/$f" > "$SP/old/$f" || { echo "cannot read $f at $BASE"; exit 1; }; done
ln -s "$PWD/nsmt_flif_v1/forecasting/dataset" "$SP/old/nsmt_flif_v1/forecasting/dataset"
QONLY=$SP/q1.txt STAGE=1 bash $FS/qa18_driver.sh >/dev/null && QONLY=$SP/q2.txt STAGE=2 bash $FS/qa18_driver.sh >/dev/null || exit 1
for f in hd01 hdrop8 ordctl abl336b lenp8 nswap lowrank dhtau hwd5 hdrop hwd; do QONLY=$SP/leg/$f.txt bash $FS/${f}_driver.sh >/dev/null 2>&1 || { echo "legacy $f failed"; exit 1; }; done
for f in nqu-1 nqu-2 qa13-1 qa13-2 fabk-1 fabk-2 fabk-3 qa17-1 qa17-2; do QONLY=$SP/leg/$f.txt STAGE=${f##*-} bash $FS/${f%-*}_driver.sh >/dev/null 2>&1 || { echo "legacy $f failed"; exit 1; }; done
cat "$SP"/leg/*.txt | grep -E 'run_ett_(dual|mixer)\.sh' | sed -E 's/[[:space:]]+$//' | sort -u > "$SP/legacy.txt"
export PY=$SP/fakebin/python
RP=${RP:-/home/yschoi/.conda/envs/snn_recall/bin/python}; CLSDIR=$PWD/nsmt_flif_v1/classification; FDIR=$PWD/nsmt_flif_v1/forecasting
: > "$SP/argv.txt"
run() {   # run <tag> <new|old> <command>: own RES / LOG per line; GPU 0 appended
  local tag=$1 which=$2; shift 2; local d=$SP/run/$tag; mkdir -p "$d/res" "$d/log"
  local cmd="$*"
  if [ "$which" = old ]; then cmd=${cmd//bash $RD/bash $SP/old/$RD}; cmd=${cmd//bash $RX/bash $SP/old/$RX}; fi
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
run X1 new "COND=rd_pop_lif_memd HWD=10 DROP=0.1 SYNC=2 SUITE=x bash $RD ETTh2 96 42"
run X2 new "COND=rd_pop_lif_memd SYNC=1 HEAD=mean SUITE=x bash $RD ETTh2 96 42"   # no HWD / DROP: both refuse HEAD=mean before SYNC is read
run X3 new "COND=rd_pop_lif_memd_kd KDW=0.1 HWD=10 DROP=0.1 SYNC=1 SUITE=x bash $RD ETTh2 96 42"
run X4 new "COND=rd_pop_lif_memd HWD=10 DROP=0.1 SYNC=1 PE=1 SEQ=336 PREFIX=240 PUSE=neo SUITE=x bash $RD ETTh2 96 42"
run X5 new "COND=rd_pop_lif_memd_acc HWD=10 DROP=0.1 SYNC=1 SUITE=x bash $RD ETTh2 96 42"
run X6 new "COND=mix_lif_bidir SYNC=1 SUITE=x bash $RX ETTh2 96 42"
run X7 new "COND=spkall_lif HWD=10 DROP=0.1 SYNC=1 PE=1 SEQ=336 PREFIX=240 PUSE=all SUITE=x bash $RX ETTh2 96 42"
run X8 new "COND=spkall_lif HWD=10 DROP=0.1 SYNC=yes SUITE=x bash $RX ETTh2 96 42"
run X9 new "COND=rd_pop_lif_memd HWD=10 DROP=0.1 PATCH=32 STRIDE=16 SUITE=x bash $RD ETTh2 96 42"
WS=$(cat "$SP"/run/*/log/*.stdout 2>/dev/null | grep -c '^ARGWS')   # Codex AC P2-10: an argument with whitespace would be re-split below
LD_LIBRARY_PATH="$(dirname "$(dirname "$RP")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" CUDA_VISIBLE_DEVICES= "$RP" -B - "$SP" "$CLSDIR" "$FDIR" "$PWD" "$WS" <<'EOF'
import argparse, hashlib, re, sys, os
sp, clsdir, fdir, nsmt, nws = sys.argv[1:6]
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
import summarize_qa18 as J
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
REPEAT = {'patch_size': (8, 32)}   # PATCH=32 appends --patch_size 32 after the dataset HP 8 (argparse keeps the last); only 8 -> 32, once
def parse(a):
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
        fc = TF.split_args()
        ns = vars(C.parse_arguments()); ns.update(vars(fc))
    except SystemExit as e:
        raise Bad(f'parse error {e}')
    finally:
        sys.argv = old
    acts = {}
    for p in CAP:
        for s_, act in p._option_string_actions.items():
            acts.setdefault(s_, (p, act))
    isopt = lambda x: x.startswith('-') and not re.fullmatch(r'-\d.*', x)
    seen, rep = {}, set()
    for k, x in enumerate(argv):
        if isopt(x) and x in acts:
            p, act = acts[x]
            j = k + 1
            while j < len(argv) and not isopt(argv[j]):
                j += 1
            req = [(a_, a_.required) for a_ in p._actions]
            try:
                for a_, _ in req:
                    a_.required = False
                val = getattr(_orig_pka(p, [x] + argv[k + 1:j])[0], act.dest)
            except SystemExit as e:
                raise Bad(f'{x}: parse error {e}')
            finally:
                for a_, r_ in req:
                    a_.required = r_
            if act.dest in seen and seen[act.dest][1] != val:
                if REPEAT.get(act.dest) != (seen[act.dest][1], val) or act.dest in rep:
                    raise Bad(f'{act.dest} given twice with different values ({seen[act.dest][0]} {seen[act.dest][1]}, {x} {val})')
                rep.add(act.dest)
            seen[act.dest] = (x, val)
        elif isopt(x):
            raise Bad(f'unknown option {x}')
    for d_, (x_, v_) in seen.items():
        if d_ in ns and not J.same(ns[d_], v_):
            raise Bad(f'{d_}: effective {ns[d_]!r} != last given {x_} {v_!r}')
    return ns
def safe(a):
    try:
        return parse(a), None
    except Bad as e:
        return None, str(e)
def cell_of(l):
    """(cell key, seed) of a queue line: the registered table looked up from the line's own environment and arguments"""
    e, sc, args = env(l)
    x = dict(task='ett', cond=e['COND'], ds=args[0], pl=args[1], suite=e['SUITE'], seq=e.get('SEQ', '96'), pe=e.get('PE', '0'),
             patch=e.get('PATCH'), stride=e.get('STRIDE'), sync=e.get('SYNC'))
    s = args[2]
    ks = [k for k, y in list(J.NEW.items()) + [(gk, g[0]) for gk, g in J.GATES.items()] if y == x]
    extra = set(e) - {'COND', 'SUITE', 'PE', 'PATCH', 'STRIDE', 'SEQ', 'SYNC', 'HWD', 'DROP'}
    okenv = (e.get('HWD'), e.get('DROP')) == ('10', '0.1')
    return (ks[0] if len(ks) == 1 else None), s, not extra and okenv
POST = {'prefix_tokens', 'prefix_attn', 'device', 'num_classes', 'num_channels'}   # set after parsing (train_forecast.main)
def cfg_ok(q, k, s):
    x = J.cell(k)
    man = J.manifest()['cells'][k]['config']
    bad = {kk: (q[kk], v) for kk, v in man.items() if kk in q and kk not in ('epoch',) and kk not in POST and not J.same(q[kk], v)}
    if not (J.same(man.get('num_classes'), 1) and J.same(man.get('num_channels'), 1)):
        bad['post:num_classes/num_channels'] = (man.get('num_classes'), man.get('num_channels'))
    if 'prefix_tokens' in man or 'prefix_attn' in man:          # set only with --prefix_len (train_forecast.main); no qa18 cell has one
        bad['post:prefix_tokens/prefix_attn present'] = (man.get('prefix_tokens'), man.get('prefix_attn'))
    if not J.same(q.get('epoch'), man['epoch']):
        bad['epoch'] = (q.get('epoch'), man['epoch'])
    miss = sorted(kk for kk in man if kk not in q and kk not in POST)
    w = J.expect_cfg(x, s)
    bad.update({f'expect:{kk}': (q.get(kk, '<absent>'), v) for kk, v in w.items() if kk not in POST and not J.same(q.get(kk), v)})
    return not bad and not miss, f'{dict(list(bad.items())[:5])} missing {miss[:5]}'
# ---- k0
norm = lambda t: L[t].replace(f'{sp}/run/{t}/', '<RUN>/').replace(f'{sp}/old/', '<NSMT>/').replace(f'{nsmt}/', '<NSMT>/')
same = lambda a, b: norm(a) == norm(b) and OUT[a] == OUT[b] and L[a] != '' and OUT[a] != 'NONE' and '<RUN>/' in norm(a)
for j in range(1, len(Q1) + 1):
    ok(f'k0 gate line {j}: BASE runner = current runner', same(f'G{j}', f'g{j}'), Q1[j - 1])
for j, l in enumerate(Q2, 1):
    if 'SYNC=' not in l:
        ok(f'k0 Q{j}: BASE runner = current runner', same(f'Q{j}', f'q{j}'), l)
        continue
    cur = norm(f'Q{j}')
    stripped = cur.replace(' --step_loss 1', '', 1).replace('_sync seed', ' seed', 1)
    ok(f'k0 Q{j}: BASE line = current line without --step_loss 1 and the _sync name part', cur.count(' --step_loss 1') == 1
       and stripped == norm(f'q{j}') and OUT[f'Q{j}'].replace('_sync_seed', '_seed') == OUT[f'q{j}'] and '_sync_seed' in OUT[f'Q{j}'],
       f'{l}\n  {cur}\n  {norm(f"q{j}")}')
for j in range(1, len(LG) + 1):
    ok(f'k0 legacy line {j}: BASE runner = current runner', same(f'L{j}', f'l{j}'), LG[j - 1])
ok('k0 legacy lines: at least 600 distinct ETT lines', len(LG) >= 600, str(len(LG)))
# ---- k1 / k2
ok('k2 queues: 3 + 144 lines', len(Q1) == 3 and len(Q2) == 144, f'{len(Q1)} / {len(Q2)}')
seen, names, PQ = {}, set(), {}
for pre, Q in (('G', Q1), ('Q', Q2)):
    for j, l in enumerate(Q, 1):
        k, s, envok = cell_of(l)
        ok(f'k2 {pre}{j} is one registered cell, no extra runner variable', k is not None and envok, l)
        if k is None:
            continue
        q, eq = safe(L[f'{pre}{j}'])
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
pairs = [('PS:F32s8:ETTh2:96', 'G:F8:ETTh2:96', {'patch_size', 'token_step', 'token_pad'}),
         ('PS:F32s16:ETTh2:96', 'G:F8:ETTh2:96', {'patch_size'}),
         ('PS:F32s1:ETTh2:96', 'PS:F32s8:ETTh2:96', {'token_step'}),
         ('PS:D32s4:ETTh2:96', 'G:D8:ETTh2:96', {'patch_size', 'token_step', 'token_pad'}),
         ('SY:F8y:ETTh2:96', 'G:F8:ETTh2:96', {'step_loss'}),
         ('SY:D8y:ETTh2:96', 'G:D8:ETTh2:96', {'step_loss'}),
         ('G:F32s32:ETTh2:96', 'PS:F32s8:ETTh2:96', {'token_step'})]
for a, b, w in pairs:
    d = dif((a, '42'), (b, '42'))
    ok(f'k3 {a} vs {b}: only {sorted(w)} (+ names)', d == w, str(sorted(d) if d is not None else None))
# ---- kn
j0 = next(j for j, l in enumerate(Q2, 1) if 'SYNC=1 ' in l and 'COND=rd_pop_lif_memd ' in l and ' ETTh2 96 ' in l)
a1 = L[f'Q{j0}']; k0, s0, _ = cell_of(Q2[j0 - 1])
def rejected(a):
    q, e = safe(a)
    return q is None or not cfg_ok(q, k0, s0)[0]
ok('kn the unmutated SY F line passes', not rejected(a1), a1[:80])
for name, m in (('--step_loss 0', a1.replace('--step_loss 1', '--step_loss 0')), ('-e 50', a1.replace(' -e 100 ', ' -e 50 ')),
                ('-lr 0.001', a1.replace(' -lr 0.0005 ', ' -lr 0.001 ')), ('--seq_len 336', a1.replace('--seq_len 96', '--seq_len 336')),
                ('--patch_size 16', a1.replace('--patch_size 8', '--patch_size 16')), ('--token_step 2 added', a1 + ' --token_step 2 --token_pad 1'),
                ('--ssa_pe 1', a1.replace('--ssa_pe 0', '--ssa_pe 1')), ('--head_dropout 0.2', a1.replace('--head_dropout 0.1', '--head_dropout 0.2')),
                ('--neo_memoryless added', a1 + ' --neo_memoryless'), ('conflict --step_loss 1 then 0', a1 + ' --step_loss 0'),
                ('unknown option', a1 + ' --no_such_option 1'), ('same value in --opt=v form', a1 + ' --step_loss=1'),
                ('abbreviation --step_l 1', a1 + ' --step_l 1'),
                ('--seed 7', re.sub(r'--seed \d+', '--seed 7', a1) if s0 != '7' else re.sub(r'--seed \d+', '--seed 42', a1))):
    ok(f'kn mutation {name} is rejected', m != a1 and rejected(m), name)
a2 = next(L[f'Q{j}'] for j, l in enumerate(Q2, 1) if cell_of(l)[:2] == ('PS:F32s8:ETTh2:96', '42'))
k2_, s2_ = 'PS:F32s8:ETTh2:96', '42'
q_, e_ = safe(a2)
ok('kn the unmutated F32/S8 line passes (patch_size 8 then 32)', q_ is not None and cfg_ok(q_, k2_, s2_)[0], str(e_))
for name, m in (('patch_size 8 -> 32 -> 8', a2 + ' --patch_size 8'), ('patch_size 8 -> 32 -> 16', a2 + ' --patch_size 16'),
                ('patch_size 8 -> 16', a2.replace('--patch_size 32', '--patch_size 16'))):
    q_, e_ = safe(m)
    ok(f'kn repeated patch_size {name} is rejected', m != a2 and (q_ is None or not cfg_ok(q_, k2_, s2_)[0]), name)
ok('k1 no runner argument contains whitespace (the fake python saw each argument)', nws == '0', nws)
# ---- build-check input (Codex AC P2-10): the argv of check_qa18_build.py, taken from this check's own lines by registered cell
BUILD = (('F8', 'G:F8:ETTh2:96', '42', Q1, 'G'), ('D8', 'G:D8:ETTh2:96', '42', Q1, 'G'), ('F8s', 'SY:F8y:ETTh2:96', '42', Q2, 'Q'),
         ('D8s', 'SY:D8y:ETTh2:96', '42', Q2, 'Q'), ('F32s1', 'PS:F32s1:ETTm2:720', '42', Q2, 'Q'))
with open(f'{sp}/build_argv.txt', 'w') as f:
    for tag, key, sd, Q, pre in BUILD:
        js = [j for j, l in enumerate(Q, 1) if cell_of(l)[:2] == (key, sd)]
        ok(f'build argv {tag} = exactly one line of {key} seed {sd}', len(js) == 1 and L[f'{pre}{js[0]}'].startswith('./train_forecast.py '), str(js))
        if len(js) == 1:
            f.write(f"{tag}|{L[f'{pre}{js[0]}']}\n")
            print(f'build argv {tag} <- {pre}{js[0]} ({key} seed {sd})')
print('build_argv.txt sha256', hashlib.sha256(open(f'{sp}/build_argv.txt', 'rb').read()).hexdigest())
for t, want in (('X1', 'SYNC: 1'), ('X2', 'SYNC: flat head'), ('X3', 'SYNC: not with the aux / kd'), ('X4', 'SYNC: flat head, no PREFIX'),
                ('X5', 'SYNC: not with the aux / kd'), ('X6', 'SYNC: Spikformer-style'), ('X7', 'SYNC: flat head, no PREFIX'),
                ('X8', 'SYNC: 1'), ('X9', 'STRIDE')):
    ok(f'kn runner refuses {t} ({want})', L[t] == '' and want in MSG[t], MSG[t])
print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
print('ALL PASS' if not fail else f'FAILED {len(fail)}')
sys.exit(1 if fail else 0)
EOF
