"""MODI 2026-12-29 (qa40 / E42): run_mitbih4.sh and run_ett_dual.sh with the _qr16 / _qr32 / _qr64 suffixes give every earlier command line unchanged.

usage (from NSMT/): python3 -I -B nsmt_flif_v1/classification/scripts/check_qa40_cmd.py [--old_mit <file> --old_ett <file>]   (old = HEAD's)
  1. every condition that ever wrote a stored row of the runner x several environments: old argv == new argv, or both refuse with the same text
  2. the registered lines (MIT-BIH 5 seeds; ETT 4 datasets x 4 horizons x 3 seeds, HWD=10 DROP=0.1, NW=0) and other settings:
     rd_pop_lif_mem_qr<r> = the rd_pop_lif_mem line + '--neo_qrank r' and its own tag, = the rd_pop_lif_memd line (F) with '--neo_readout memd'
     -> 'mem' + '--neo_qrank r' and its own tag, and with NW=0 also '--num_workers 0' before '--tag'; nothing else differs
  3. every other rank or base is refused before python, and so is an NW that is not a whole number
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.abspath(os.path.join(HERE, '..', '..'))
RUNNER = {'mit': 'classification/scripts/run_mitbih4.sh', 'ett': 'forecasting/scripts/run_ett_dual.sh'}
SCRIPT = {'mit': './train.py', 'ett': './train_forecast.py'}
FAIL, N, LOCK = [], [0], threading.Lock()
LOCAL = threading.local()


def ok(name, c, msg=''):
    with LOCK:
        N[0] += 1
        if not c:
            FAIL.append(name)
            print('FAIL', name, str(msg)[-900:])


def run(task, runner, env_line, args, tmp):
    """(training argvs, printed text) of one call with a fake python that records its argv and fails."""
    if not hasattr(LOCAL, 'd'):
        LOCAL.d = tempfile.mkdtemp(dir=tmp)
        with open(os.path.join(LOCAL.d, 'fakepy'), 'w') as f:
            f.write(f'#!/usr/bin/env python3\nimport json, sys\nopen({os.path.join(LOCAL.d, "argv.jsonl")!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")\nsys.exit(1)\n')
        os.chmod(os.path.join(LOCAL.d, 'fakepy'), 0o755)
    d, rec = LOCAL.d, os.path.join(LOCAL.d, 'argv.jsonl')
    if os.path.exists(rec):
        os.remove(rec)
    env = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'PY': os.path.join(d, 'fakepy'), 'RES': os.path.join(d, 'res'), 'LOG': os.path.join(d, 'log'), 'DATA': '/data'}
    env.update(kv.split('=', 1) for kv in env_line.split())
    p = subprocess.run(['bash', runner] + [str(a) for a in args], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=d)
    calls = [json.loads(l) for l in open(rec)] if os.path.exists(rec) else []
    calls = [c for c in calls if c and c[0] == SCRIPT[task]]
    # paths of the two copies and of this thread's folder are made equal; the printed text matters only for a refusal
    root = runner[:runner.index('/NSMT/')]
    fix = lambda s: s.replace(root, '<root>').replace(d, '<tmp>')
    return [[fix(x) for x in c] for c in calls], '' if calls else re.sub(r'line \d+', 'line N', fix(p.stdout))


def conds(task):
    out = set()
    top = os.path.join(V1, 'classification' if task == 'mit' else 'forecasting', 'results', '**', 'raw.txt')
    for f in glob.glob(top, recursive=True):
        for l in open(f, errors='ignore'):
            if l.startswith('RESULT') and (('dataset=MITBIH' in l) if task == 'mit' else ('exp=nsmt_flif_v1_ett_dual ' in l)):
                out.add(re.search(r' cond=(\S+)', l).group(1))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old_mit'); ap.add_argument('--old_ett')
    a = ap.parse_args()
    old = {'mit': a.old_mit, 'ett': a.old_ett}
    with tempfile.TemporaryDirectory(prefix='qa40cmd.') as tmp:
        R = {}
        for t, rel in RUNNER.items():
            for k in ('old', 'new'):
                p = os.path.join(tmp, k, 'NSMT', 'nsmt_flif_v1', rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                os.makedirs(os.path.join(tmp, k, 'NSMT', 'nsmt_flif_v1', 'classification'), exist_ok=True)
                src = open(os.path.join(V1, rel)).read() if k == 'new' else (open(old[t]).read() if old[t] else subprocess.run(
                    ['git', '-C', V1, 'show', f'HEAD:./{rel}'], stdout=subprocess.PIPE, text=True, check=True).stdout)
                if k == 'old' and '_qr16' in src:
                    raise SystemExit(f'the old {rel} already has the new conditions')
                open(p, 'w').write(src)
                R[t, k] = p
        ex = cf.ThreadPoolExecutor(24)
        go = lambda t, k, c, e, args: run(t, R[t, k], f'COND={c} SUITE=qa40cmd {e}'.strip(), args, tmp)
        # 1
        ENV = {'mit': ['', 'TLAST=1', 'VAL=1', 'PE=1', 'WDX=0', 'PATCH=8 STRIDE=8 VAL=1', 'PATCH=16 STRIDE=8 LPAD=8 VAL=1 PE=1', 'HWD=10 DROP=0.1', 'KDW=1', 'HT=2', 'LR=0.005 EPOCHS=5', 'TAULR=0.02'],
               'ett': ['', 'HWD=10 DROP=0.1', 'PE=1', 'WDX=0 VPE=1', 'PATCH=32', 'PATCH=32 STRIDE=32', 'SEQ=336', 'LR=0.0001 BS=32 WU=1', 'KDW=1', 'PATIENCE=3 VPE=1', 'HEAD=mean', 'EMB=128 TL=1',
                       'SEQ=336 PREFIX=240 PUSE=neo', 'SYNC=1', 'TAULR=0.02', 'PT=2,4,8,16', 'AUXS=1']}
        ARGS = {'mit': [['42', '0']], 'ett': [['ETTh1', '96', '42', '0'], ['ETTh2', '720', '7', '1'], ['ETTm1', '192', '2026', '2'], ['ETTm2', '336', '42', '3']]}
        for t in RUNNER:
            cs = conds(t)
            fut = {(c, e, tuple(g)): [ex.submit(go, t, k, c, e, g) for k in ('old', 'new')] for c in cs for e in ENV[t] for g in ARGS[t]}
            nl = nr = 0
            for key, (x, y) in fut.items():
                x, y = x.result(), y.result()
                ok(f'{t} {key}', x == y and (len(y[0]) == 1 or (not y[0] and y[1])), f'{x}\n{y}')
                nl += bool(y[0]); nr += not y[0]
            print(f'{t}: {len(cs)} stored conditions x {len(ENV[t])} environments x {len(ARGS[t])} runs: {nl} equal command lines, {nr} equal refusals')

        # 2
        def edit(l, c0, c1, r, nw):                                     # the line of condition c0 -> the line expected for c1 (qr<r>)
            l = list(l)
            if nw:
                l[l.index('--tag'):l.index('--tag')] = ['--num_workers', '0']
            i = l.index('--neo_readout')
            l[i + 1] = 'mem'
            l[i + 2:i + 2] = ['--neo_qrank', str(r)]
            j = l.index('--tag') + 1
            if not re.match(re.escape(c0) + r'(_|$)', l[j]):
                raise SystemExit(f'tag {l[j]}')
            l[j] = c1 + l[j][len(c0):]
            return l
        B, F = 'rd_pop_lif_mem', 'rd_pop_lif_memd'
        reg = [('mit', 'TLAST=1', [s, '0']) for s in ('42', '7', '2026', '123', '1024')]
        reg += [('ett', 'HWD=10 DROP=0.1 NW=0', [d, h, s, '0']) for d in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2') for h in ('96', '192', '336', '720') for s in ('42', '7', '2026')]
        other = [('mit', e, ['42', '0']) for e in ('', 'VAL=1', 'PE=1', 'PATCH=8 STRIDE=8 VAL=1')] + [('ett', e, ['ETTh1', '96', '42', '0']) for e in ('', 'PE=1', 'PATCH=32', 'SEQ=336')]
        fut = {(i, c): ex.submit(go, t, 'new', c, e, g) for i, (t, e, g) in enumerate(reg + other) for c in [f'{B}_qr{r}' for r in (16, 32, 64)]}
        fut.update({(i, c): ex.submit(go, t, 'old', c, e.replace(' NW=0', ''), g) for i, (t, e, g) in enumerate(reg + other) for c in (B, F)})   # the old runners
        seen = set()
        for i, (t, e, g) in enumerate(reg + other):
            m, f = fut[i, B].result()[0], fut[i, F].result()[0]
            for r in (16, 32, 64):
                c = f'{B}_qr{r}'
                q = fut[i, c].result()[0]
                ok(f'{t} {c} [{e}] {g}', len(q) == len(m) == len(f) == 1 and q[0] == edit(m[0], B, c, r, 'NW=0' in e) == edit(f[0], F, c, r, 'NW=0' in e)
                   and q[0].count('--neo_qrank') == 1 and q[0].count('--num_workers') == ('NW=0' in e) and not {'--neo_qrank', '--num_workers'} & set(m[0] + f[0]), f'{m}\n{f}\n{q}')
                if i < len(reg) and q:
                    seen.add(json.dumps(q[0]))
        ok('159 different registered lines', len(seen) == 159, len(seen))
        # 3
        bad = [f'{b}_qr{r}' for r in (16, 32, 64) for b in (F, 'rd_pop_lif_spk', 'rd_lif_mem', 'rd_flif_mem', 'rd_pop_lif_mem_acc', 'rd_pop_lif_mem_nml', 'rd_pop_lif_mem_nshuf', 'spkall_lif', 'rd_pop_lif', 'rd_dh_mem')]
        bad += [f'{B}_qr{r}' for r in ('', '0', '1', '8', '24', '48', '96', '128', '384', '16_', '16x', '016', '-16')] + [f'{B}_qr16_{x}' for x in ('nml', 'nshuf', 'acc', 'qr16', 'npos', 'ltau')]
        fut = {(t, c): ex.submit(go, t, 'new', c, 'TLAST=1' if t == 'mit' else 'HWD=10 DROP=0.1', ARGS[t][0]) for t in RUNNER for c in bad}
        for (t, c), x in fut.items():
            q, o = x.result()
            ok(f'{t} refused {c}', not q and 'bad cond' in o, f'{q} {o[-300:]}')
        for v in ('x', '-1', '01', '2.0', '0x'):
            q, o = go('ett', 'new', F, f'HWD=10 DROP=0.1 NW={v}', ARGS['ett'][0])
            ok(f'ett refused NW={v}', not q and 'NW: data loader worker processes' in o, f'{q} {o[-300:]}')
        ex.shutdown()
    print(f'{N[0]} checks, {len(FAIL)} failed')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
