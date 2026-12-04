"""MODI 2026-12-04: test of summarize_lenp8.py with planted answers (no training). Builds throw-away results folders in a temp dir:
input 96 = the real flif-v1-ett-nswap raw.txt (all conditions, so the filter is exercised), input 336 / 720 = rows made from its
pop LIF (나) / Spikformer(DE) P8/S4 rows with scaled MSE / MAE, and fake refit JSONs (trained head = the RESULT values, wd3 = planted).
Checks the four overall labels, G1 / G2 / G3 / G4 numbers, and every stop case.  usage (forecasting folder): python test_summarize_lenp8.py
"""
import copy
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_lenp8 as S  # noqa: E402

REAL = os.path.join(HERE, 'results', 'flif-v1-ett-nswap', 'raw.txt')
TOK = {96: 24, 336: 84, 720: 180}
OK = 0


def base_rows():
    rows = {S.POP: {}, S.SF: {}}
    for ln in open(REAL):
        if not ln.startswith('RESULT'):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        if d['cond'] in rows and not any(k in d for k in S.OVERRIDES) and d['ds'] in ('ETTh1', 'ETTm1'):
            rows[d['cond']][(d['ds'], int(d['pl']), int(d['seed']))] = d
    return rows


def line(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items() if not k.startswith('_')) + '\n'


def make(tmp, f, wd3=0.99, mutate=None):
    """f: {L: (pop factor, sf factor)} on MSE and MAE relative to input 96; wd3: factor of the wd3 test on the trained head."""
    res = os.path.join(tmp, 'res')
    shutil.rmtree(res, ignore_errors=True)
    os.makedirs(os.path.join(res, S.SUITES[96]))
    shutil.copy(REAL, os.path.join(res, S.SUITES[96], 'raw.txt'))
    os.makedirs(os.path.join(res, S.REFIT))
    B = base_rows()
    rows = {96: B}
    for L in (336, 720):
        os.makedirs(os.path.join(res, S.SUITES[L]))
        rows[L] = {}
        for c, fac in ((S.POP, f[L][0]), (S.SF, f[L][1])):
            rows[L][c] = {}
            for k, d in B[c].items():
                e = dict(d)
                e.update(seq_len=str(L), sha='abc1234', dir=d['dir'] + f'_L{L}', mse=f'{float(d["mse"]) * fac:.6f}', mae=f'{float(d["mae"]) * fac:.6f}',
                         syn_energy_uJ=f'{float(d["syn_energy_uJ"]) * TOK[L] / 24:.6f}')
                rows[L][c][k] = e
        text = ''.join(line(rows[L][c][k]) for c in (S.POP, S.SF) for k in S.KEYS)
        if mutate:
            text = mutate('raw', L, text)
        open(os.path.join(res, S.SUITES[L], 'raw.txt'), 'w').write(text)
    for L in S.LENGTHS:
        for k in S.KEYS:
            d = rows[L][S.POP][k]
            h = (float(d['mse']), float(d['mae']))
            r = dict(ds=k[0], pl=k[1], seed=k[2], seq_len=L, dir=d['dir'], feat_dim=TOK[L] * S.EMB[k[0]],
                     head=dict(test=list(h)), wd3=dict(beta=3.0, epoch=1, test=[h[0] * wd3, h[1] * wd3]), sha='r1')
            if mutate:
                r = mutate('refit', L, r, k)
            if r is None:
                continue
            json.dump(r, open(os.path.join(res, S.REFIT, f'run_L{L}_{k[0]}_{k[1]}_{k[2]}.json'), 'w'))
    if mutate:
        mutate('done', None, res)
    return res


def expect(name, cond):
    global OK
    if not cond:
        raise SystemExit(f'FAIL: {name}')
    OK += 1
    print(f'ok  {name}')


def expect_stop(name, tmp, f, mutate, needle):
    global OK
    res = make(tmp, f, mutate=mutate)
    try:
        S.build(res)
    except SystemExit as e:
        msg = str(e)
        if msg.startswith('STOP') and needle in msg:
            OK += 1
            print(f'ok  stop: {name} ({msg[:110]})')
            return
        raise SystemExit(f'FAIL: {name}: stopped with "{msg}", expected "{needle}"')
    raise SystemExit(f'FAIL: {name}: did not stop')


def main():
    tmp = tempfile.mkdtemp(prefix='lenp8test_')
    try:
        flat = {336: (1.0, 1.0), 720: (1.0, 1.0)}
        # 1. supported: our model -3 % at 336, Spikformer(DE) unchanged; 720 neutral
        D = S.build(make(tmp, {336: (0.97, 1.0), 720: (1.0, 1.0)}))
        expect('supported: overall', D['overall'] == 'supported')
        expect('supported: G1 336 better, R -3 %', D['G1'][336]['verdict'] == 'better' and abs(D['G1'][336]['R'] + 3) < 1e-3
               and D['G1'][336]['lower'] == 12)
        expect('supported: G1 720 no clear difference', D['G1'][720]['verdict'] == 'no clear difference' and abs(D['G1'][720]['R']) < 1e-9)
        expect('supported: G2 336 grows', D['G2'][336]['verdict'] == 'grows' and D['G2'][336]['negative'] == 12 and D['G2'][336]['g'] < -2)
        expect('supported: G2 720 no change', D['G2'][720]['verdict'] == 'no change' and abs(D['G2'][720]['g']) < 1e-9)
        expect('supported: G4 336 no clear difference', D['G4'][336]['verdict'] == 'no clear difference')
        expect('supported: energy ratio of G1 336 = 84 / 24', abs(D['G1'][336]['energy_x'] - 3.5) < 1e-4)
        expect('supported: tokens', D['tokens'] == {'96': [24], '336': [84], '720': [180]})
        # wd3 = 0.99 x trained at every L -> report wd3 - trained R = -1 %, margins positive
        expect('report: wd3 - trained R -1 %', abs(D['report']['wd3_vs_trained'][96]['R'] + 1) < 1e-6)
        # G3 margin sign: + = A better
        g3 = D['G3'][96]
        expect('G3 margin sign', abs(g3['margin'][0] - (g3['B'][0] - g3['A'][0])) < 1e-12)
        # 2. opposite: Spikformer(DE) -3 % at 720, ours unchanged
        D = S.build(make(tmp, {336: (0.97, 1.0), 720: (1.0, 0.97)}))
        expect('opposite: overall (shrinks wins over supported)', D['overall'] == 'opposite' and D['G2'][720]['verdict'] == 'shrinks')
        expect('opposite: G4 720 better', D['G4'][720]['verdict'] == 'better')
        # 3. both gain equally
        D = S.build(make(tmp, {336: (0.97, 0.97), 720: (1.0, 1.0)}))
        expect('both gain: overall', D['overall'] == 'longer input helps, not specific to our model')
        expect('both gain: G2 no change', D['G2'][336]['verdict'] == 'no change')
        # 4. nothing changes
        D = S.build(make(tmp, flat))
        expect('flat: overall not supported', D['overall'] == 'not supported')
        # 5. small gain below the rule (-0.5 %) -> not supported
        D = S.build(make(tmp, {336: (0.995, 1.0), 720: (1.0, 1.0)}))
        expect('small: G1 no clear difference', D['G1'][336]['verdict'] == 'no clear difference' and D['overall'] == 'not supported')
        # adoption bar check on a planted G3: ours 0.97 at 336, energies equal factor -> A/B energy as input
        D = S.build(make(tmp, {336: (0.97, 1.0), 720: (1.0, 1.0)}))
        c = D['G3'][336]
        expect('G3 bar consistent', c['bar'] == ('pass' if c['margin'][0] >= 0.001 and c['margin'][1] >= 0.001 and c['energy_x'] <= 1.5 else 'below'))
        # stop cases
        drop1 = lambda kind, L, x, *a: (''.join(x.splitlines(True)[1:]) if kind == 'raw' and L == 336 else x)   # noqa: E731

        def dup(kind, L, x, *a):
            return x + x.splitlines(True)[0] if kind == 'raw' and L == 336 else x

        def nan(kind, L, x, *a):
            if kind == 'raw' and L == 720:
                ls = x.splitlines(True)
                ls[3] = ls[3].replace(' mse=', ' mse=nan X=').replace('X=', 'old_mse=')
                return ''.join(ls)
            return x

        def skip(kind, L, x, *a):
            return x + 'SKIP something\n' if kind == 'raw' and L == 336 else x

        def twosha(kind, L, x, *a):
            if kind == 'raw' and L == 336:
                ls = x.splitlines(True)
                ls[0] = ls[0].replace('sha=abc1234', 'sha=def5678')
                return ''.join(ls)
            return x

        def badseq(kind, L, x, *a):
            if kind == 'raw' and L == 720:
                ls = x.splitlines(True)
                ls[2] = ls[2].replace('seq_len=720', 'seq_len=336')
                return ''.join(ls)
            return x

        def extra(kind, L, x, *a):
            if kind == 'raw' and L == 336:
                ls = x.splitlines(True)
                return x + ls[0].replace('cond=rd_pop_lif_memd', 'cond=rd_lif_memd')
            return x

        def override(kind, L, x, *a):
            if kind == 'raw' and L == 336:
                ls = x.splitlines(True)
                return x + ls[0].replace(' pe=0', ' patch=16 pe=0')
            return x

        def refit_head(kind, L, x, *a):
            if kind == 'refit' and L == 336 and a[0] == ('ETTm1', 720, 7):
                x['head']['test'][0] += 1e-5
            return x

        def refit_missing(kind, L, x, *a):
            return None if kind == 'refit' and L == 720 and a[0] == ('ETTh1', 96, 42) else x

        def refit_sha(kind, L, x, *a):
            if kind == 'refit' and L == 96 and a[0] == ('ETTh1', 96, 42):
                x['sha'] = 'r2'
            return x

        def refit_nan(kind, L, x, *a):
            if kind == 'refit' and L == 720 and a[0] == ('ETTh1', 720, 7):
                x['wd3']['test'][0] = float('nan')
            return x

        def refit_beta(kind, L, x, *a):
            if kind == 'refit' and L == 96 and a[0] == ('ETTm1', 96, 2026):
                x['wd3']['beta'] = 1.0
            return x

        def refit_dir(kind, L, x, *a):
            if kind == 'refit' and L == 336 and a[0] == ('ETTh1', 720, 2026):
                x['dir'] = x['dir'] + '_other'
            return x

        def refit_extra(kind, L, x, *a):
            if kind == 'done':
                json.dump({}, open(os.path.join(x, S.REFIT, 'run_L999_ETTh1_96_42.json'), 'w'))
            return x

        def no_suite(kind, L, x, *a):
            if kind == 'done':
                os.remove(os.path.join(x, S.SUITES[720], 'raw.txt'))
            return x

        for name, m, needle in (('missing row', drop1, 'missing'), ('duplicate row', dup, 'duplicate'), ('NaN mse', nan, 'non-finite'),
                                ('SKIP line', skip, 'SKIP'), ('two shas', twosha, 'code shas'), ('wrong seq_len', badseq, 'seq_len'),
                                ('unexpected condition', extra, 'unexpected row'), ('override row', override, 'unexpected row'),
                                ('refit trained head differs', refit_head, 'trained head'), ('refit missing', refit_missing, 'refit missing'),
                                ('refit two shas', refit_sha, 'refit code shas'), ('refit NaN', refit_nan, 'values'),
                                ('refit beta', refit_beta, 'beta'), ('refit dir', refit_dir, 'does not match'),
                                ('extra refit file', refit_extra, 'refit files'), ('suite missing', no_suite, 'missing')):
            expect_stop(name, tmp, flat, m, needle)
        print(f'{OK} / {OK} checks passed')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
