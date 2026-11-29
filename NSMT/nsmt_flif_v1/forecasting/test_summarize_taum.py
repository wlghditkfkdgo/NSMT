"""MODI 2026-11-30: planted tests of summarize_taum.py on a fake tree: copies of the real flif-v1-ett-memdtune / flif-v1-ett-p32 raw.txt
and a synthetic flif-v1-ett-taum made from the 12 current-base rows (their run folders, so the spike-rate files exist) with planted
test values.
usage (forecasting folder): python test_summarize_taum.py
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
import summarize_taum as ST  # noqa: E402

REAL = os.path.dirname(HERE)
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def base_rows():
    return [l.rstrip('\n') for l in open(os.path.join(REAL, 'forecasting', 'results', 'flif-v1-ett-memdtune', 'raw.txt'))
            if l.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in l and ' patch=32 ' in l and not re.search(r' (emb|tl|lr)=', l)]


def edit(l, cond, pt, off, sha='abc1234'):
    l = l.replace(' cond=rd_pop_lif_memd ', f' cond={cond} ')
    if pt:
        l = l.replace(' pe=', f' pt={pt} pe=', 1)
    for k in ('mse', 'mae'):
        l = re.sub(rf' {k}=([0-9.]+)', lambda m: f' {k}={float(m.group(1)) + off:.6f}', l, count=1)
    return re.sub(r' sha=\S+', f' sha={sha}', l)


def tree(offs, hook=None):
    root = tempfile.mkdtemp(prefix='taumtest_')
    for s in ('flif-v1-ett-memdtune', 'flif-v1-ett-p32'):
        os.makedirs(os.path.join(root, 'forecasting', 'results', s))
        shutil.copy(os.path.join(REAL, 'forecasting', 'results', s, 'raw.txt'), os.path.join(root, 'forecasting', 'results', s, 'raw.txt'))
    B = base_rows()
    L = []
    for m, c in ST.NEW.items():
        for l in B:
            L.append(edit(l, c, ST.PTV if m.startswith('taum') else None, offs.get(m, 0.)))
    if hook:
        L = hook(L)
    os.makedirs(os.path.join(root, 'forecasting', 'results', ST.SU))
    open(os.path.join(root, 'forecasting', 'results', ST.SU, 'raw.txt'), 'w').write('\n'.join(L) + '\n')
    return root


def run(root):
    try:
        with redirect_stdout(io.StringIO()):
            return ST.main(['--root', root]), None
    except SystemExit as e:
        return None, str(e)


def main():
    ok('12 current-base rows found', len(base_rows()) == 12, str(len(base_rows())))
    # t1: taum 0.002 below the current base, controls equal to the current base -> D1 replaces, D2 shown (T2 vs SF-de +0.0013 / +0.0019)
    root = tree({'taum': -0.002})
    d, e = run(root)
    ok('t1 D1 taum replaces', d and d['D1'].startswith('taum replaces'), str(e))
    ok('t1 D2 shown', d and d['D2'] == 'shown' and d['comparisons']['T3']['adoption'] == 'pass', str(e))
    # 0.002 lower is R about -0.7 % (12/12 lower): adoption pass but not a "clear" difference (needs R <= -1 %); values have 6 decimals
    ok('t1 T1 margins 0.002, adoption pass, R -0.7 % no clear difference',
       d and abs(d['comparisons']['T1']['margin_mse'] - 0.002) < 1e-5 and abs(d['comparisons']['T1']['margin_mae'] - 0.002) < 1e-5
       and d['comparisons']['T1']['lower'] == 12 and d['comparisons']['T1']['verdict'] == 'no clear difference', str(e))
    root2 = tree({'taum': -0.004})
    d2, e2 = run(root2)
    ok('t1b 0.004 lower -> R <= -1 %, better', d2 and d2['comparisons']['T1']['verdict'] == 'better', str(e2))
    shutil.rmtree(root2)
    ok('t1 rates present (12 runs, layer 0)', d and d['rates']['taum']['layer 0'] is not None, str(e))
    shutil.rmtree(root)
    # t2: taum = current -> base unchanged, contribution not shown
    root = tree({})
    d, e = run(root)
    ok('t2 D1 unchanged, D2 not shown', d and d['D1'].startswith('base unchanged') and d['D2'] == 'not shown', str(e))
    ok('t2 T1 no clear difference, below', d and d['comparisons']['T1']['verdict'] == 'no clear difference' and d['comparisons']['T1']['adoption'] == 'below', str(e))
    shutil.rmtree(root)
    # t3: taum beats SF-de but its memoryless and shuffled controls are as good -> D2 not shown
    root = tree({'taum': -0.002, 'taum_nml': -0.002, 'taum_nshuf': -0.0015})
    d, e = run(root)
    ok('t3 D2 not shown (controls as good)', d and d['D2'] == 'not shown' and d['comparisons']['T2']['adoption'] == 'pass', str(e))
    shutil.rmtree(root)
    # t4: LIF Neocortex 0.002 below -> candidate
    root = tree({'lif32': -0.002})
    d, e = run(root)
    ok('t4 D3 LIF candidate, f-LIF not shown', d and d['D3']['lif32'].startswith('candidate') and d['D3']['flif32'] == 'not shown', str(e))
    shutil.rmtree(root)
    stops = {
        'missing row': lambda L: L[1:],
        'duplicate row': lambda L: L + [L[0]],
        'unexpected cond': lambda L: L + [L[0].replace('cond=rd_pop_lif_memd ', 'cond=rd_pop_lif_memd_acc ')],
        'two shas': lambda L: [L[0].replace('sha=abc1234', 'sha=def5678')] + L[1:],
        'SKIP line': lambda L: L + ['SKIP(rc=1, no result) ds=ETTh2 pl=96 cond=rd_pop_lif_memd seed=42 out=x'],
        'NaN mse': lambda L: [re.sub(r' mse=[0-9.]+', ' mse=nan', L[0], count=1)] + L[1:],
        'wrong pt': lambda L: [L[0].replace(f'pt={ST.PTV}', 'pt=2,4,8,16')] + L[1:],
        'pt on LIF row': lambda L: [l.replace(' pe=', f' pt={ST.PTV} pe=', 1) if ' cond=rd_lif_memd ' in l else l for l in L],
        'stride row': lambda L: [L[0].replace(' pe=', ' stride=8 pe=', 1)] + L[1:],
    }
    for nm, hook in stops.items():
        root = tree({}, hook)
        d, e = run(root)
        ok(f'stop: {nm}', d is None and e is not None and e.startswith('STOP'), str(e)[:120])
        shutil.rmtree(root)
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
