"""MODI 2026-12-06: planted-answer test of summarize_hdrop.py (no training). The stored suites it reads (flif-v1-ett-hwd5, the hwd06
rows, the refit JSONs) are linked into a temporary results folder; the gate and the two dropout suites are planted from the stored
head wd 10 H720 rows with known changes.
  t1  plant A: 0.1 = MSE / MAE x 0.98 (-> better, 12 / 12, bar pass), 0.3 = identical (-> no clear difference, 0 / 0, bar fail);
      lowest test MSE 0.1, not the grid edge; gate passes with 33+ fields; SpikF / hwd06 / refit rows filled
  t2  plant B: 0.3 = x 1.02 (-> worse, 12 / 12); plant C: 0.3 = x 0.97 (-> lowest is the grid edge)
  t3  stops: gate value differs, gate missing, gate with dropout, SKIP line, missing row, duplicate row, extra override, wrong drop value,
      hwd 5 row, two shas in a suite, gate sha differs from the suites, nan, run folder outside its suite, run folder reused
usage (forecasting folder, snn_recall python): python test_summarize_hdrop.py --tmp <dir>
"""
import argparse
import os
import shutil
import sys

import summarize_hdrop as S

HERE = os.path.dirname(os.path.abspath(__file__))
LINK = ('flif-v1-ett-hwd5', 'flif-v1-ett-nswap', 'flif-v1-ett-rd', 'flif-v1-ett-lenp8-refit', 'flif-v1-ett-hwd3grid')
N_OK = [0]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'test failed: {name}')
    N_OK[0] += 1


def kv(ln):
    return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)


def line(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items())


def base_rows():
    out = [kv(ln) for ln in open(os.path.join(HERE, 'results', 'flif-v1-ett-hwd5', 'raw.txt'))
           if ln.startswith('RESULT') and ' hwd=10 ' in ln and ' pl=720 ' in ln]
    assert len(out) == 12, len(out)
    return out


def planted(d, p, f, sha='abc1234'):
    e = dict(d)
    e['mse'] = f'{float(d["mse"]) * f:.6f}'; e['mae'] = f'{float(d["mae"]) * f:.6f}'
    e['sha'] = sha
    items = list(e.items())
    i = [k for k, _ in items].index('hwd')
    items.insert(i, ('drop', p))
    e = dict(items)
    tail = d['dir'].split('/flif-v1-ett-hwd5/', 1)[1]
    e['dir'] = d['dir'].split('/flif-v1-ett-hwd5/', 1)[0] + f'/flif-v1-ett-hdrop{p}/' + tail
    return e


def write(res, f1=0.98, f3=1.0, mut=None):
    shutil.rmtree(res, ignore_errors=True); os.makedirs(res)
    for s in LINK:
        os.symlink(os.path.join(HERE, 'results', s), os.path.join(res, s))
    B = base_rows()
    g = dict(next(d for d in B if d['ds'] == 'ETTh1' and d['seed'] == '42'))
    g['sha'] = 'abc1234'; g['time_s'] = '1'; g['dir'] = g['dir'].replace('/flif-v1-ett-hwd5/', '/flif-v1-ett-hdrop-repro/')
    suites = {'gate': [g], '0.1': [planted(d, '0.1', f1) for d in B], '0.3': [planted(d, '0.3', f3) for d in B]}
    extra = {'gate': [], '0.1': [], '0.3': []}
    if mut:
        mut(suites, extra)
    for k, rs in suites.items():
        name = S.GATE if k == 'gate' else S.SUITES[k]
        os.makedirs(os.path.join(res, name))
        with open(os.path.join(res, name, 'raw.txt'), 'w') as fo:
            for d in rs:
                fo.write(line(d) + '\n')
            for x in extra[k]:
                fo.write(x + '\n')


def stops(res, name, mut):
    write(res, mut=mut)
    try:
        S.build(res)
        ok(f't3 stop: {name}', False)
    except SystemExit as e:
        ok(f't3 stop: {name} ({str(e)[:110]})', str(e).startswith('STOP'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    res = os.path.join(a.tmp, 'res')
    write(res)
    o = S.build(res)
    c1, c3 = o['per_p']['0.1'], o['per_p']['0.3']
    ok(f't1 0.1: better, 12 / 12 lower, R {c1["R"]:.3f} = -2 %, bar pass, energy 1.000',
       c1['verdict'] == 'better' and c1['lower'] == 12 and abs(c1["R"] + 2) < 5e-3 and c1['bar'] == 'pass' and abs(c1['energy_x'] - 1) < 1e-12)
    ok(f't1 0.1: margins {c1["margin"]} = 0.02 x the 4-cell means (+-1e-6 rounding)',
       abs(c1['margin'][0] - 0.02 * o['rows']['0']['mse']) < 2e-6 and abs(c1['margin'][1] - 0.02 * o['rows']['0']['mae']) < 2e-6)
    ok(f't1 0.3: no clear difference, 0 / 0, R 0, bar fail', c3['verdict'] == 'no clear difference' and c3['lower'] == 0
       and c3['higher'] == 0 and abs(c3['R']) < 1e-9 and c3['bar'] == 'fail')
    ok(f't1 base 4-cell MSE {o["rows"]["0"]["mse"]:.5f} = mean of the stored head wd 10 H720 cells (summarize_hwd --five values)',
       abs(o['rows']['0']['mse'] - (0.4664 + 0.4243 + 0.4608 + 0.4027) / 4) < 1e-4)
    ok('t1 lowest test MSE 0.1, not the edge', o['lowest_test_mse'] == '0.1' and not o['lowest_is_edge'])
    ok(f't1 gate passes ({o["gate"]["fields"]} fields)', o['gate']['fields'] >= 33)
    ok(f't1 SpikF H720 mean {o["spikf"]["mse"]:.4f} = (0.474 + 0.416 + 0.461 + 0.405) / 4',
       abs(o['spikf']['mse'] - (0.474 + 0.416 + 0.461 + 0.405) / 4) < 1e-9)
    ok(f't1 refit wd3 H720 mean {o["refit"]["mse"]:.4f} = (0.4687 + 0.4178 + 0.4541 + 0.4024) / 4 (+-1e-4)',
       abs(o['refit']['mse'] - (0.4687 + 0.4178 + 0.4541 + 0.4024) / 4) < 1e-4)
    ok(f't1 hwd06 H720 mean {o["hwd06"]["mse"]:.4f} = (0.4799 + 0.4208 + 0.4653 + 0.4037) / 4 (+-1e-4)',
       abs(o['hwd06']['mse'] - (0.4799 + 0.4208 + 0.4653 + 0.4037) / 4) < 1e-4)
    md = S.markdown(o)
    ok('t1 markdown has the verdict table and seed order note', '| 0.1 | -2.00 % | 12 / 0 | better |' in md and 'seeds 42, 7, 2026' in md)
    write(res, f3=1.02)
    o = S.build(res)
    ok('t2 plant B: 0.3 worse, 12 / 12 higher', o['per_p']['0.3']['verdict'] == 'worse' and o['per_p']['0.3']['higher'] == 12)
    write(res, f3=0.97)
    o = S.build(res)
    ok('t2 plant C: lowest test MSE 0.3 = grid edge', o['lowest_test_mse'] == '0.3' and o['lowest_is_edge'])

    def setf(k, i, f, v):
        def m(su, ex):
            su[k][i][f] = v
        return m

    def drop(k, i):
        def m(su, ex):
            su[k].pop(i)
        return m

    def dup(k, i):
        def m(su, ex):
            su[k].append(dict(su[k][i]))
        return m

    def skip(k):
        def m(su, ex):
            ex[k].append('SKIP(rc=1, no result) ds=ETTh1 pl=720 cond=rd_pop_lif_memd seed=42 out=x')
        return m

    def gate_drop(su, ex):
        items = list(su['gate'][0].items()); i = [k for k, _ in items].index('hwd'); items.insert(i, ('drop', '0.1'))
        su['gate'][0] = dict(items)

    def reuse(su, ex):
        su['0.1'][1]['dir'] = su['0.1'][0]['dir']

    def outside(su, ex):
        su['0.1'][0]['dir'] = su['0.1'][0]['dir'].replace('/flif-v1-ett-hdrop0.1/', '/flif-v1-ett-hdrop0.3/')

    cases = [('gate mse differs', setf('gate', 0, 'mse', '0.123456')), ('gate missing', lambda su, ex: su['gate'].clear()),
             ('gate with dropout', gate_drop), ('SKIP line', skip('0.1')), ('missing row', drop('0.3', 5)), ('duplicate row', dup('0.1', 3)),
             ('extra override lr', setf('0.1', 2, 'lr', '0.001')), ('wrong drop value', setf('0.1', 4, 'drop', '0.3')),
             ('hwd 5 row', setf('0.3', 0, 'hwd', '5')), ('two shas in a suite', setf('0.3', 7, 'sha', 'def5678')),
             ('gate sha differs', setf('gate', 0, 'sha', 'def5678')), ('nan mse', setf('0.1', 6, 'mse', 'nan')),
             ('run folder outside its suite', outside), ('run folder reused', reuse)]
    for name, m in cases:
        stops(res, name, m)
    shutil.rmtree(a.tmp, ignore_errors=True)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    sys.exit(main())
