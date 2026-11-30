"""MODI 2026-11-30: planted tests of summarize_ctl.py on a fake tree: copies of the real reference raw.txt files (flif-v1-mitbih-rd / -r1,
flif-v1-sleep5 and the Sleep reference suites) and synthetic flif-v1-mitbih-ctl / flif-v1-sleep-ctl suites made from the stored base rows
with planted macro-F1 offsets (the reproduction rows are exact copies with a new time / sha).
usage (classification folder): python test_summarize_ctl.py
"""
import io
import os
import re
import shutil
import sys
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_ctl as SC  # noqa: E402
import summarize_rd as SR  # noqa: E402

REAL = os.path.dirname(HERE)
REFS = ('flif-v1-mitbih-rd', 'flif-v1-mitbih-r1', 'flif-v1-sleep5') + SR.SLEEP_REF
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def base_rows(task):
    suite = 'flif-v1-mitbih-rd' if task == 'mitbih' else 'flif-v1-sleep5'
    c = SC.COND[task]['base']
    return [l.rstrip('\n') for l in open(os.path.join(HERE, 'results', suite, 'raw.txt')) if l.startswith('RESULT') and f' cond={c} ' in l]


def edit(l, task, cond, off, sha='abc1234', time_s='999'):
    l = l.replace(f' cond={SC.COND[task]["base"]} ', f' cond={cond} ')
    keys = ('f1',) if task == 'mitbih' else ('macro_f1', 'score')
    for k in keys:
        l = re.sub(rf' {k}=([0-9.]+)', lambda m: f' {k}={float(m.group(1)) + off:.6f}', l, count=1)
    l = re.sub(r' time_s=\S+', f' time_s={time_s}', l)
    l = re.sub(r' dir=\S+', ' dir=/new/run/folder', l)                # MODI 11-30 10:58: the new runs have new paths (dir, Sleep out)
    l = re.sub(r' out=\S+', ' out=/new/run.stdout', l)
    return re.sub(r' sha=\S+', f' sha={sha}', l)


def tree(offs, hook=None):
    root = tempfile.mkdtemp(prefix='ctltest_')
    for s in REFS:
        os.makedirs(os.path.join(root, 'classification', 'results', s))
        shutil.copy(os.path.join(HERE, 'results', s, 'raw.txt'), os.path.join(root, 'classification', 'results', s, 'raw.txt'))
    for task in ('mitbih', 'sleep'):
        B = base_rows(task)
        L = []
        for m in ('nml', 'nshuf'):
            for l in B:
                L.append(edit(l, task, SC.COND[task][m], offs.get((task, m), 0.)))
        rep = [l for l in B if (' seed=42 ' in l if task == 'mitbih' else ' fold=0 ' in l)]
        assert len(rep) == 1
        L.append(edit(rep[0], task, SC.COND[task]['base'], offs.get((task, 'repro'), 0.)))
        if hook:
            L = hook(task, L)
        os.makedirs(os.path.join(root, 'classification', 'results', SC.NEW[task]))
        open(os.path.join(root, 'classification', 'results', SC.NEW[task], 'raw.txt'), 'w').write('\n'.join(L) + '\n')
    return root


def run(root):
    try:
        with redirect_stdout(io.StringIO()):
            return SC.main(['--root', root]), None
    except SystemExit as e:
        return None, str(e)


def cmp(d, task, cid):
    return d['tasks'][task]['comparisons'][cid]


def main():
    ok('3 MIT-BIH and 5 Sleep base rows', len(base_rows('mitbih')) == 3 and len(base_rows('sleep')) == 5)
    # t1: both controls 0.3 %p below the base -> memory and order gain shown (adoption), not "clear" (needs 0.5 / 1.0)
    root = tree({(t, m): -0.003 for t in ('mitbih', 'sleep') for m in ('nml', 'nshuf')})
    d, e = run(root)
    ok('t1 runs', d is not None, str(e))
    for t in ('mitbih', 'sleep'):
        ok(f't1 {t}: C1 / C2 gain +0.30 pass, no clear difference',
           d and abs(cmp(d, t, 'C1')['gain'] - 0.30) < 1e-6 and cmp(d, t, 'C1')['adoption'] == 'pass' and cmp(d, t, 'C2')['adoption'] == 'pass'
           and cmp(d, t, 'C1')['verdict'] == 'no clear difference', str(e))
        ok(f't1 {t}: contribution shown (C3 pass as 11-29)', d and cmp(d, t, 'C3')['adoption'] == 'pass' and d['tasks'][t]['contribution'] == 'shown', str(e))
    ok('t1 MIT-BIH C3 = 11-29 value +0.51', d and abs(cmp(d, 'mitbih', 'C3')['gain'] - 0.51) < 0.006, str(d and cmp(d, 'mitbih', 'C3')['gain']))
    shutil.rmtree(root)
    # t2: controls equal to the base -> nothing shown
    root = tree({})
    d, e = run(root)
    ok('t2 nothing shown', d and all(d['tasks'][t]['memory_gain'] == 'not shown' and d['tasks'][t]['order_gain'] == 'not shown'
                                     and d['tasks'][t]['contribution'] == 'not shown' for t in ('mitbih', 'sleep')), str(e))
    ok('t2 C1 gain 0, below', d and abs(cmp(d, 'mitbih', 'C1')['gain']) < 1e-9 and cmp(d, 'mitbih', 'C1')['adoption'] == 'below', str(e))
    shutil.rmtree(root)
    # t3: only the order control lower by 0.6 (MIT-BIH) / 1.2 (Sleep) -> order gain shown and "better"; memory not shown
    root = tree({('mitbih', 'nshuf'): -0.006, ('sleep', 'nshuf'): -0.012})
    d, e = run(root)
    ok('t3 order shown + better, memory not shown', d and all(d['tasks'][t]['order_gain'] == 'shown' and cmp(d, t, 'C2')['verdict'] == 'better'
                                                              and d['tasks'][t]['memory_gain'] == 'not shown' for t in ('mitbih', 'sleep')), str(e))
    shutil.rmtree(root)
    # t4: controls better than the base -> C1 worse (MIT-BIH -0.6 %p, 3/3)
    root = tree({('mitbih', 'nml'): +0.006})
    d, e = run(root)
    ok('t4 MIT-BIH C1 worse, not shown', d and cmp(d, 'mitbih', 'C1')['verdict'] == 'worse' and d['tasks']['mitbih']['memory_gain'] == 'not shown', str(e))
    shutil.rmtree(root)
    stops = {
        'missing row': lambda t, L: L[1:] if t == 'mitbih' else L,
        'duplicate row': lambda t, L: L + [L[0]] if t == 'sleep' else L,
        'SKIP line': lambda t, L: L + ['SKIP(rc=1, no result) cond=rd_pop_lif_memd_nml seed=7 out=x'] if t == 'mitbih' else L,
        'NaN macro-F1': lambda t, L: [re.sub(r' f1=[0-9.]+', ' f1=nan', L[0], count=1)] + L[1:] if t == 'mitbih' else L,
        'two shas in a suite': lambda t, L: [L[0].replace('sha=abc1234', 'sha=def5678')] + L[1:] if t == 'sleep' else L,
        'different shas between suites': lambda t, L: [l.replace('sha=abc1234', 'sha=def5678') for l in L] if t == 'sleep' else L,
        'unexpected cond': lambda t, L: L + [L[0].replace(' cond=rd_pop_lif_memd_nml ', ' cond=rd_pop_lif_memd_acc ')] if t == 'mitbih' else L,
        'wrong lr': lambda t, L: [L[0].replace(' lr=0.01 ', ' lr=0.003 ', 1)] + L[1:] if t == 'mitbih' else L,
        'wrong epochs (Sleep)': lambda t, L: [L[0].replace(' epochs=30 ', ' epochs=1 ', 1)] + L[1:] if t == 'sleep' else L,
    }
    for nm, hook in stops.items():
        root = tree({}, hook)
        d, e = run(root)
        ok(f'stop: {nm}', d is None and e is not None and e.startswith('STOP'), str(e)[:140])
        shutil.rmtree(root)
    for t in ('mitbih', 'sleep'):
        root = tree({(t, 'repro'): -0.000001})
        d, e = run(root)
        ok(f'stop: {t} reproduction differs by 1e-6', d is None and e is not None and 'reproduction differs' in e, str(e)[:140])
        shutil.rmtree(root)
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
