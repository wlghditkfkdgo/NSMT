"""MODI 2026-11-30: planted tests of summarize_bdlt.py on a fake tree: copies of the real reference raw.txt files (flif-v1-mitbih-rd / -r1,
flif-v1-ett-memdtune / -p32) and synthetic flif-v1-mitbih-bdlt / flif-v1-ett-bdlt suites made from the stored unidirectional rows with
planted offsets (reproduction rows: exact copies with a new time / sha / dir / out).
usage (classification folder): python test_summarize_bdlt.py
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
import summarize_bdlt as SB  # noqa: E402

ROOT = os.path.dirname(HERE)
REFS = (('classification', 'flif-v1-mitbih-rd'), ('classification', 'flif-v1-mitbih-r1'), ('forecasting', 'flif-v1-ett-memdtune'),
        ('forecasting', 'flif-v1-ett-p32'))
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def mitbih_base(n):
    return [l.rstrip('\n') for l in open(os.path.join(HERE, 'results', 'flif-v1-mitbih-rd', 'raw.txt'))
            if l.startswith('RESULT') and f' cond=rd_{n}_memd ' in l]


def ett_base():
    out = []
    for l in open(os.path.join(ROOT, 'forecasting', 'results', 'flif-v1-ett-memdtune', 'raw.txt')):
        if l.startswith('RESULT'):
            d = kv(l)
            if d['cond'] == 'rd_pop_lif_memd' and d.get('patch') == '32' and not any(k in d for k in ('emb', 'tl', 'lr', 'stride', 'pt')):
                out.append(l.rstrip('\n'))
    return out


def renew(l, sha='abc1234'):
    l = re.sub(r' time_s=\S+', ' time_s=999', l)
    l = re.sub(r' dir=\S+', ' dir=/new/run/folder', l)
    l = re.sub(r' out=\S+', ' out=/new/run.stdout', l)
    return re.sub(r' sha=\S+', f' sha={sha}', l)


def shift(l, keys, off):
    for k in keys:
        l = re.sub(rf' {k}=([0-9.]+)', lambda m: f' {k}={float(m.group(1)) + off:.6f}', l, count=1)
    return l


def tree(off_m=None, off_e=None, hook=None, energy=None):
    """off_m[(n, v)] = macro-F1 offset (fraction); off_e[v] = (mse, mae, val) offsets; energy[(task, v)] = factor on syn_energy_uJ."""
    off_m, off_e, energy = off_m or {}, off_e or {}, energy or {}
    root = tempfile.mkdtemp(prefix='bdlttest_')
    for sub, s in REFS:
        os.makedirs(os.path.join(root, sub, 'results', s))
        shutil.copy(os.path.join(ROOT, sub, 'results', s, 'raw.txt'), os.path.join(root, sub, 'results', s, 'raw.txt'))
    L = []
    for n in ('pop_lif', 'lif'):
        B = mitbih_base(n)
        for v in SB.VAR:
            for l in B:
                x = renew(shift(l.replace(f' cond=rd_{n}_memd ', f' cond=rd_{n}_memd_{v} '), ('f1',), off_m.get((n, v), 0.)))
                f = energy.get(('mitbih', v))
                if f:
                    x = re.sub(r' syn_energy_uJ=([0-9.]+)', lambda m: f' syn_energy_uJ={float(m.group(1)) * f:.4f}', x, count=1)
                L.append(x)
        L.append(renew([l for l in B if ' seed=42 ' in l][0]))
    E = []
    B = ett_base()
    for v in SB.VAR:
        dm, da, dv = off_e.get(v, (0., 0., 0.))
        for l in B:
            x = l.replace(' cond=rd_pop_lif_memd ', f' cond=rd_pop_lif_memd_{v} ')
            x = shift(shift(shift(x, ('mse',), dm), ('mae',), da), ('val_loss_best',), dv)
            E.append(renew(x))
    E.append(renew([l for l in B if ' ds=ETTh2 ' in l and ' pl=96 ' in l and ' seed=42 ' in l][0]))
    if hook:
        L, E = hook(L, E)
    for sub, s, rows in (('classification', SB.NEW['mitbih'], L), ('forecasting', SB.NEW['ett'], E)):
        os.makedirs(os.path.join(root, sub, 'results', s))
        open(os.path.join(root, sub, 'results', s, 'raw.txt'), 'w').write('\n'.join(rows) + '\n')
    return root


def run(root):
    try:
        with redirect_stdout(io.StringIO()):
            return SB.main(['--root', root, '--no-tau']), None
    except SystemExit as e:
        return None, str(e)


def dec(d, task, n):
    return d['tasks'][task]['decisions'][n]


def cmp(d, task, key):
    return d['tasks'][task]['comparisons'][key]


def main():
    ok('3 + 3 MIT-BIH base rows, 12 ETT base rows', len(mitbih_base('pop_lif')) == 3 and len(mitbih_base('lif')) == 3 and len(ett_base()) == 12)
    # t1: no offsets -> nothing shown, reproductions pass, sum = mean
    root = tree(); d, e = run(root)
    ok('t1 runs', d is not None, str(e))
    ok('t1 nothing shown', d and all(dec(d, t, n)['bidirectional'] == 'not shown' and dec(d, t, n)['learnable_tau'] == 'not adopted'
                                     for t in ('mitbih', 'ett') for n in SB.NEU[t]), str(e))
    ok('t1 bdsum vs bdmean no clear difference', d and cmp(d, 'mitbih', 'pop_lif:bdsum vs pop_lif:bdmean')['verdict'] == 'no clear difference')
    ok('t1 MIT-BIH pop LIF vs SF = 11-29 value +0.51', d and abs(cmp(d, 'mitbih', 'pop_lif: vs SF')['gain'] - 0.51) < 0.006,
       str(d and cmp(d, 'mitbih', 'pop_lif: vs SF')['gain']))
    shutil.rmtree(root)
    # t2: pop LIF bdmean +0.3 %p on MIT-BIH -> shown (no clear difference); LIF not shown
    root = tree(off_m={('pop_lif', 'bdmean'): 0.003}); d, e = run(root)
    c = d and cmp(d, 'mitbih', 'pop_lif:bdmean vs pop_lif:')
    ok('t2 pop LIF bidirectional shown, gain +0.30, no clear difference', d and dec(d, 'mitbih', 'pop_lif')['bidirectional'] == 'shown'
       and abs(c['gain'] - 0.30) < 1e-6 and c['verdict'] == 'no clear difference' and dec(d, 'mitbih', 'lif')['bidirectional'] == 'not shown', str(e))
    shutil.rmtree(root)
    # t3: only the gate passes -> not shown, candidate gate; +0.6 %p 3/3 -> "better"
    root = tree(off_m={('lif', 'bdgate'): 0.006}); d, e = run(root)
    ok('t3 LIF: not shown, candidate bdgate, gate better', d and dec(d, 'mitbih', 'lif')['bidirectional'] == 'not shown'
       and dec(d, 'mitbih', 'lif')['bidirectional_candidates_chosen_on_test'] == ['bdgate']
       and cmp(d, 'mitbih', 'lif:bdgate vs lif:')['verdict'] == 'better', str(e))
    shutil.rmtree(root)
    # t4: energy x2 on bdmean with +0.3 %p -> energy over
    root = tree(off_m={('pop_lif', 'bdmean'): 0.003}, energy={('mitbih', 'bdmean'): 2.0}); d, e = run(root)
    ok('t4 energy over', d and cmp(d, 'mitbih', 'pop_lif:bdmean vs pop_lif:')['adoption'] == 'energy over'
       and dec(d, 'mitbih', 'pop_lif')['bidirectional'] == 'not shown', str(e))
    shutil.rmtree(root)
    # t5: ETT bdmean and ltau -0.0015 MSE / MAE -> shown / adopt; bdhalf lowest validation -> validation-selected bdhalf (test below)
    root = tree(off_e={'bdmean': (-0.0015, -0.0015, 0.), 'ltau': (-0.0015, -0.0015, 0.), 'bdhalf': (0., 0., -0.01)}); d, e = run(root)
    ok('t5 ETT bidirectional shown, ltau adopt', d and dec(d, 'ett', 'pop_lif')['bidirectional'] == 'shown'
       and dec(d, 'ett', 'pop_lif')['learnable_tau'] == 'adopt', str(e))
    ok('t5 ETT validation-selected bdhalf, test below', d and dec(d, 'ett', 'pop_lif')['validation_selected_merge']['merge'] == 'bdhalf'
       and dec(d, 'ett', 'pop_lif')['validation_selected_merge']['test_adoption'] == 'below', str(d and dec(d, 'ett', 'pop_lif')))
    ok('t5 ETT margins +0.0015', d and abs(cmp(d, 'ett', 'pop_lif:bdmean vs pop_lif:')['margin_mse'] - 0.0015) < 1e-9)
    shutil.rmtree(root)
    # t6: ETT MSE -0.0015 but MAE -0.0005 -> below
    root = tree(off_e={'bdmean': (-0.0015, -0.0005, 0.)}); d, e = run(root)
    ok('t6 ETT one margin short -> below', d and cmp(d, 'ett', 'pop_lif:bdmean vs pop_lif:')['adoption'] == 'below', str(e))
    shutil.rmtree(root)
    stops = {
        'MIT-BIH missing row': lambda L, E: (L[1:], E),
        'MIT-BIH duplicate row': lambda L, E: (L + [L[0]], E),
        'MIT-BIH SKIP line': lambda L, E: (L + ['SKIP(rc=1, no result) cond=rd_lif_memd_bdsum seed=7 out=x'], E),
        'MIT-BIH NaN macro-F1': lambda L, E: ([re.sub(r' f1=[0-9.]+', ' f1=nan', L[0], count=1)] + L[1:], E),
        'MIT-BIH unexpected cond': lambda L, E: (L + [L[0].replace(' cond=rd_pop_lif_memd_bdmean ', ' cond=rd_pop_lif_memd_bdmax ')], E),
        'MIT-BIH wrong lr': lambda L, E: ([L[0].replace(' lr=0.01 ', ' lr=0.003 ', 1)] + L[1:], E),
        'MIT-BIH two shas': lambda L, E: ([L[0].replace('sha=abc1234', 'sha=def5678')] + L[1:], E),
        'shas differ between suites': lambda L, E: (L, [l.replace('sha=abc1234', 'sha=def5678') for l in E]),
        'ETT missing row': lambda L, E: (L, E[:5] + E[6:]),
        'ETT SKIP line': lambda L, E: (L, E + ['SKIP(rc=1, no result) ds=ETTh2 pl=96 cond=rd_pop_lif_memd_ltau seed=7 out=x']),
        'ETT NaN mse': lambda L, E: (L, [re.sub(r' mse=[0-9.]+', ' mse=nan', E[0], count=1)] + E[1:]),
        'ETT unexpected cond': lambda L, E: (L, E + [E[0].replace(' cond=rd_pop_lif_memd_bdmean ', ' cond=rd_lif_memd_bdmean ')]),
        'ETT wrong patch': lambda L, E: (L, [E[0].replace(' patch=32 ', ' patch=8 ', 1)] + E[1:]),
        'ETT extra override (pt)': lambda L, E: (L, [E[0].replace(' patch=32 ', ' patch=32 pt=1.5,2,4,8 ', 1)] + E[1:]),
        'ETT two reproduction rows': lambda L, E: (L, E + [E[-1]]),
    }
    for nm, hook in stops.items():
        root = tree(hook=hook); d, e = run(root)
        ok(f'stop: {nm}', d is None and e is not None and e.startswith('STOP'), str(e)[:150])
        shutil.rmtree(root)
    for label, hook in (('MIT-BIH pop LIF', lambda L, E: (L[:18] + [shift(L[18], ('f1',), -0.000001)] + L[19:], E)),
                        ('ETT', lambda L, E: (L, E[:-1] + [shift(E[-1], ('mse',), 0.000001)]))):
        root = tree(hook=hook)
        rows = open(os.path.join(root, 'classification', 'results', SB.NEW['mitbih'], 'raw.txt')).read().splitlines()
        ok(f'(row 18 is the pop LIF reproduction)', ' cond=rd_pop_lif_memd ' in rows[18] and ' seed=42 ' in rows[18])
        d, e = run(root)
        ok(f'stop: {label} reproduction differs by 1e-6', d is None and e is not None and 'reproduction differs' in e, str(e)[:150])
        shutil.rmtree(root)
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
