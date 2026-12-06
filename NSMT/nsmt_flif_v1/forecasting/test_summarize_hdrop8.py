"""MODI 2026-12-06: planted-answer test of summarize_hdrop8.py (no training). The stored suites it reads (flif-v1-ett-hwd5, the H720
dropout 0.1 suite flif-v1-ett-hdrop0.1, the hwd06 rows, the refit JSONs) are linked into a temporary results folder; the gate and the
H96 dropout suite are planted from stored rows with known changes.
  t1  plant H96 = the stored head wd 10 H96 rows (x 1.00): 8-cell R = (H720 R) / 2, 9 / 3 pairs, no clear difference, margins = (H720
      margins) / 2, bar fail; the H720 half equals the stored dropout result (summarize_hdrop); gate G1 / G2 pass
  t2  plant H96 x 0.98: R = (-2 % + H720 R) / 2, 21 lower, better, bar pass
  t3  stops: G1 differs, G2 differs, third gate row, G2 missing, gate rows from two shas, H96 sha != gate sha, SKIP, missing row,
      duplicate row, H720 row in the H96 suite, H96 row without dropout, hwd 5, extra override, nan, run folder outside its suite, reuse
usage (forecasting folder, snn_recall python): python test_summarize_hdrop8.py --tmp <dir>
"""
import argparse
import json
import os
import shutil
import sys

import summarize_hdrop8 as S

HERE = os.path.dirname(os.path.abspath(__file__))
LINK = ('flif-v1-ett-hwd5', 'flif-v1-ett-hdrop0.1', 'flif-v1-ett-nswap', 'flif-v1-ett-rd', 'flif-v1-ett-lenp8-refit', 'flif-v1-ett-hwd3grid')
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


def stored(suite, **want):
    return [kv(ln) for ln in open(os.path.join(HERE, 'results', suite, 'raw.txt'))
            if ln.startswith('RESULT') and all(f' {k}={v} ' in ln for k, v in want.items())]


def with_drop(d):
    items = list(d.items()); i = [k for k, _ in items].index('hwd'); items.insert(i, ('drop', '0.1'))
    return dict(items)


def write(res, f=1.0, mut=None):
    shutil.rmtree(res, ignore_errors=True); os.makedirs(res)
    for s in LINK:
        os.symlink(os.path.join(HERE, 'results', s), os.path.join(res, s))
    b96 = stored('flif-v1-ett-hwd5', hwd='10', pl='96')
    assert len(b96) == 12
    h96 = []
    for d in b96:
        e = with_drop(d)
        e['mse'] = f'{float(d["mse"]) * f:.6f}'; e['mae'] = f'{float(d["mae"]) * f:.6f}'; e['sha'] = 'abc1234'
        e['dir'] = d['dir'].replace('/flif-v1-ett-hwd5/', f'/{S.SU96}/')
        h96.append(e)
    g1 = dict(next(d for d in b96 if d['ds'] == 'ETTh1' and d['seed'] == '42'))
    g1['sha'] = 'abc1234'; g1['time_s'] = '1'; g1['dir'] = g1['dir'].replace('/flif-v1-ett-hwd5/', f'/{S.GATE}/')
    g2 = dict(stored('flif-v1-ett-hdrop0.1', ds='ETTh1', pl='720', seed='42')[0])
    g2['sha'] = 'abc1234'; g2['time_s'] = '1'; g2['dir'] = g2['dir'].replace('/flif-v1-ett-hdrop0.1/', f'/{S.GATE}/')
    su = {'gate': [g2, g1], 'h96': h96}
    ex = {'gate': [], 'h96': []}
    if mut:
        mut(su, ex)
    for k, name in (('gate', S.GATE), ('h96', S.SU96)):
        os.makedirs(os.path.join(res, name))
        with open(os.path.join(res, name, 'raw.txt'), 'w') as fo:
            for d in su[k]:
                fo.write(line(d) + '\n')
            for x in ex[k]:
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
    h = json.load(open(os.path.join(HERE, 'results', 'flif-v1-ett-hdrop-decision.json')))['per_p']['0.1']
    write(res)
    o = S.build(res)
    c = o['decision']
    ok(f't1 x1.00: R {c["R"]:.5f} = H720 R / 2 = {h["R"] / 2:.5f}, 9 / 3, no clear difference, bar fail',
       abs(c['R'] - h['R'] / 2) < 1e-9 and c['lower'] == h['lower'] and c['higher'] == h['higher'] and c['need'] == 16
       and c['verdict'] == 'no clear difference' and c['bar'] == 'fail')
    ok(f't1 x1.00: margins {c["margin"]} = H720 margins / 2', all(abs(c['margin'][i] - h['margin'][i] / 2) < 1e-9 for i in (0, 1)))
    ok('t1 H720 half = the stored dropout 0.1 result', all(abs(o['half']['720'][k] - h[k]) < 1e-12 for k in ('R', 'energy_x'))
       and o['half']['720']['margin'] == h['margin'] and o['half']['720']['verdict'] == h['verdict'])
    ok('t1 H96 half x1.00: R 0, 0 / 0, no clear difference', abs(o['half']['96']['R']) < 1e-12 and o['half']['96']['lower'] == 0
       and o['half']['96']['higher'] == 0)
    ok(f't1 gate G1 {o["gate"]["G1"]["fields"]} / G2 {o["gate"]["G2"]["fields"]} fields', o['gate']['G1']['fields'] >= 33
       and o['gate']['G2']['fields'] >= 33)
    ok(f't1 dropout 0 8-cell MSE {o["rows"]["0"]["mse"]:.4f} = stage-1b head wd 10 (0.3640)', abs(o['rows']['0']['mse'] - 0.3640) < 5e-5)
    ok(f't1 refit 8-cell {o["refit"]["mse"]:.4f} = 0.3618, SpikF {o["spikf"]["mse"]:.4f} = 0.3646',
       abs(o['refit']['mse'] - 0.3618) < 5e-5 and abs(o['spikf']['mse'] - 0.3646) < 5e-5)
    md = S.markdown(o)
    ok('t1 markdown has the decision row', '| no clear difference |' in md and 'seeds 42, 7, 2026' in md)
    write(res, f=0.98)
    o = S.build(res)
    c = o['decision']
    ok(f't2 x0.98: R {c["R"]:.4f} = (-2 + {h["R"]:.4f}) / 2 (+-5e-3), 21 lower, better, bar pass',
       abs(c['R'] - (-2 + h['R']) / 2) < 5e-3 and c['lower'] == 21 and c['verdict'] == 'better' and c['bar'] == 'pass')

    def setf(k, i, f, v):
        def m(su, ex):
            su[k][i][f] = v
        return m

    def setall(k, f, v):
        def m(su, ex):
            for d in su[k]:
                d[f] = v
        return m

    def nodrop(su, ex):
        su['h96'][3].pop('drop')

    def reuse(su, ex):
        su['h96'][1]['dir'] = su['h96'][0]['dir']

    def outside(su, ex):
        su['h96'][0]['dir'] = su['h96'][0]['dir'].replace(f'/{S.SU96}/', '/flif-v1-ett-hdrop0.1/')

    cases = [('G1 differs', setf('gate', 1, 'mae', '0.111111')), ('G2 differs', setf('gate', 0, 'mse', '0.222222')),
             ('third gate row', lambda su, ex: su['gate'].append(dict(su['gate'][1]))), ('G2 missing', lambda su, ex: su['gate'].pop(0)),
             ('gate rows from two shas', setf('gate', 0, 'sha', 'def5678')), ('H96 sha != gate sha', setall('h96', 'sha', 'def5678')),
             ('SKIP line', lambda su, ex: ex['h96'].append('SKIP(rc=1, no result) ds=ETTh1 pl=96 cond=rd_pop_lif_memd seed=42 out=x')),
             ('missing row', lambda su, ex: su['h96'].pop(4)), ('duplicate row', lambda su, ex: su['h96'].append(dict(su['h96'][2]))),
             ('H720 row in the H96 suite', setf('h96', 5, 'pl', '720')), ('H96 row without dropout', nodrop),
             ('hwd 5', setf('h96', 6, 'hwd', '5')), ('extra override', setf('h96', 7, 'emb', '32')),
             ('nan', setf('h96', 8, 'mae', 'nan')), ('run folder outside its suite', outside), ('run folder reused', reuse)]
    for name, m in cases:
        stops(res, name, m)
    shutil.rmtree(a.tmp, ignore_errors=True)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    sys.exit(main())
