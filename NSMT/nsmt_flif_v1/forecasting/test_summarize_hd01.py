"""MODI 2026-12-08: planted-answer test of summarize_hd01.py (no training). The stored suites it reads (flif-v1-ett-hdrop0.1h96,
flif-v1-ett-hdrop0.1, flif-v1-ett-hwd-repro) are linked into a temporary results folder; the gate and the six new suites are planted
from stored rows with known factors on test MSE / MAE.
  t1  main table, mid = the stored H96 rows relabelled H192 / H336 (x 1.00): 16-cell mean = hand computation from the stored rows;
      SpikF 16-cell mean = the hand-typed SpikF paper values (Tables 9 / 10 = Table 12); margins = SpikF - ours; ranks of one cell by hand;
      energy rule pass; gates pass
  t2  ablation, planted full336 x 0.97 (rest x 1.00): B no clear difference (R 0), A(336) better (R -3 %, 6 / 0), bar pass, G(336)
      grows, A(720) / G(720) no change -> claim supported
  t3  w/o336 x 0.97: A(336) worse, G(336) shrinks -> opposite;  t4  all x 1.00 -> not supported
  t5  w/o96 x 1.02: B better (R -1.96 %, 12 / 0), bar pass; G(336) / G(720) shrink -> opposite
  t6  stops: G1 differs, G2 differs, third gate row, gate rows from two shas, a new suite at another sha, SKIP, missing row, duplicate
      row, hwd 5, no dropout, wrong seq_len, extra override, nan, run folder outside its suite, reused run folder, w/o row with the
      pop cond, H96 row in the mid suite, ETTh2 / ETTm2 row in a long-input suite;
      gate run folders (added 12-08 23:2x, audit NF-006-HDROP-GATE-DIR): G1 / G2 share one folder, G1 / G2 folders swapped, G2 folder
      missing on disk, G1 folder not normalised, G1 folder = the stored H96 folder (each must stop with its own message). The planted
      gate folders are created under --tmp so that the on-disk check sees them.
      Folder identity (added 12-09, audit NF-008-ADHD01-GATE-DIR / NF-006): G1 folder = a normally named symbolic link to the stored
      H96 folder, G2 folder = a symbolic link to the planted G1 folder, the gate date folder = a symbolic link (each must stop).
usage (forecasting folder, snn_recall python): python test_summarize_hd01.py --tmp <dir>
"""
import argparse
import os
import shutil
import statistics as st
import sys

import summarize_hd01 as S

HERE = os.path.dirname(os.path.abspath(__file__))
LINK = (S.H96, S.H720, S.G2REF)
SHA = 'abc1234'
SPIKF16 = {'ETTh1': [(0.379, 0.391), (0.432, 0.421), (0.473, 0.441), (0.474, 0.459)],
           'ETTh2': [(0.290, 0.336), (0.367, 0.385), (0.414, 0.420), (0.416, 0.436)],
           'ETTm1': [(0.317, 0.345), (0.372, 0.372), (0.401, 0.394), (0.461, 0.430)],
           'ETTm2': [(0.175, 0.251), (0.242, 0.296), (0.302, 0.336), (0.405, 0.397)]}
N_OK = [0]
GATE_ROOT = [None]          # <tmp>/log: planted gate run folders live (and exist) here


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'test failed: {name}')
    N_OK[0] += 1


def kv(ln):
    return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)


def line(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items())


def stored(suite):
    return [kv(ln) for ln in open(os.path.join(HERE, 'results', suite, 'raw.txt')) if ln.startswith('RESULT')]


def scaled(d, f, **kw):
    e = dict(d)
    e['mse'] = f'{float(d["mse"]) * f:.6f}'; e['mae'] = f'{float(d["mae"]) * f:.6f}'; e['sha'] = SHA
    e.update(kw)
    return e


def gdir(stored_dir):
    return os.path.join(GATE_ROOT[0], S.GATE, 'ETTh1', 'p96', '261208', *stored_dir.split('/')[-2:])


def plant(f=None):
    """{suite: [row dicts]}; f = {suite: factor}"""
    f = f or {}
    h96, h720 = stored(S.H96), stored(S.H720)
    su = {}
    g1 = dict(next(d for d in h96 if d['ds'] == 'ETTh1' and d['seed'] == '42'))
    g1.update(sha=SHA, time_s='1', dir=gdir(g1['dir']))
    g2 = dict(next(d for d in stored(S.G2REF) if d['cond'] == S.WO))
    g2.update(sha=SHA, time_s='1', dir=gdir(g2['dir']))
    su[S.GATE] = [g1, g2]
    su[S.MID] = [scaled(d, f.get(S.MID, 1.0), pl=pl, dir=d['dir'].replace(f'/{S.H96}/{d["ds"]}/p96/', f'/{S.MID}/{d["ds"]}/p{pl}/'))
                 for pl in ('192', '336') for d in h96]
    for L, name in S.FULL.items():
        su[name] = [scaled(d, f.get(name, 1.0), seq_len=L, dir=d['dir'].replace(f'/{S.H720}/', f'/{name}/'))
                    for d in h720 if d['ds'] in S.LDS]
    for L, name in S.WOS.items():
        su[name] = [scaled(d, f.get(name, 1.0), cond=S.WO, seq_len=L, dir=d['dir'].replace(f'/{S.H720}/', f'/{name}/').replace(
            f'+{S.POP}_hwd10+', f'+{S.WO}_hwd10+')) for d in h720 if L == '96' or d['ds'] in S.LDS]
    return su


def write(res, su, extra=None):
    shutil.rmtree(res, ignore_errors=True); os.makedirs(res)
    for s in LINK:
        os.symlink(os.path.join(HERE, 'results', s), os.path.join(res, s))
    for name, rs in su.items():
        os.makedirs(os.path.join(res, name))
        with open(os.path.join(res, name, 'raw.txt'), 'w') as fo:
            for d in rs:
                fo.write(line(d) + '\n')
            for x in (extra or {}).get(name, []):
                fo.write(x + '\n')


def stops(res, name, mut, want=''):
    su, ex = plant(), {}
    mut(su, ex)
    write(res, su, ex)
    try:
        S.build(res)
        ok(f't6 stop: {name}', False)
    except SystemExit as e:
        ok(f't6 stop: {name} ({str(e)[:110]})', str(e).startswith('STOP') and want in str(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    res = os.path.join(a.tmp, 'res')
    GATE_ROOT[0] = os.path.join(os.path.abspath(a.tmp), 'log')
    for d in plant()[S.GATE]:
        os.makedirs(d['dir'], exist_ok=True)
    write(res, plant())
    o = S.build(res)
    m = o['main']
    h96 = {(d['ds'], d['seed']): d for d in stored(S.H96)}
    h720 = {(d['ds'], d['seed']): d for d in stored(S.H720)}
    cell = {(ds, pl): st.mean(float((h720 if pl == '720' else h96)[(ds, s)][x]) for s in S.SEEDS)
            for ds in S.DSS for pl in S.PL4 for x in ('mse',)}
    hand = st.mean(cell.values())
    ok(f't1 16-cell mean MSE {m["mean16"]["mse"]:.6f} = hand {hand:.6f}', abs(m['mean16']['mse'] - hand) < 1e-12)
    sp = [st.mean(v[i] for vs in SPIKF16.values() for v in vs) for i in (0, 1)]
    r = m['rows']['SpikF']
    ok(f't1 SpikF 16-cell {r["mse"]:.5f} / {r["mae"]:.5f} = hand-typed paper values {sp[0]:.5f} / {sp[1]:.5f}',
       abs(r['mse'] - sp[0]) < 1e-12 and abs(r['mae'] - sp[1]) < 1e-12)
    ok('t1 SpikF margin = SpikF - ours', abs(r['margin'][0] - (sp[0] - m['mean16']['mse'])) < 1e-12
       and abs(r['margin'][1] - (sp[1] - m['mean16']['mae'])) < 1e-12 and r['line'] == ('pass' if min(r['margin']) >= 0.001 else 'fail'))
    c = m['cells']['ETTh1 720']
    refs = S.refs()
    hand_rank = 1 + sum(refs[b][('ETTh1', '720')][0] < c['mse'] for b in S.BASE)
    ok(f't1 rank ETTh1 720 MSE {c["rank_mse"]} = hand {hand_rank}; SNN rank {c["rank_snn_mse"]}', c['rank_mse'] == hand_rank
       and c['rank_snn_mse'] == 1 + sum(refs[b][('ETTh1', '720')][0] < c['mse'] for b in S.SNN))
    ok(f't1 energy rule {m["energy_rule"]} ({m["energy_x_spikf"]:.4f} x SpikF)', m['energy_rule'] == 'pass' and m['energy_x_spikf'] < 0.1)
    ok(f't1 gates G1 {o["gate"]["G1"]["fields"]} / G2 {o["gate"]["G2"]["fields"]} fields', o['gate']['G1']['fields'] >= 33
       and o['gate']['G2']['fields'] >= 30)
    ok('t1 markdown has the main table and the claim', '| **16-cell mean** |' in S.markdown(o) and '**Claim:' in S.markdown(o))

    write(res, plant({S.FULL['336']: 0.97}))
    ab = S.build(res)['ablation']
    a336 = ab['A']['336']
    ok(f't2 B R {ab["B"]["R"]:+.4f} no clear difference, bar fail', abs(ab['B']['R']) < 1e-9 and ab['B']['verdict'] == 'no clear difference'
       and ab['B']['bar'] == 'fail' and ab['B']['need'] == 8)
    ok(f't2 A(336) R {a336["R"]:+.3f} = -3 % (+-5e-3), 6 / 0, better, bar pass', abs(a336['R'] + 3) < 5e-3 and a336['lower'] == 6
       and a336['need'] == 4 and a336['verdict'] == 'better' and a336['bar'] == 'pass')
    ok(f't2 G(336) {ab["G"]["336"]["g"]:+.3f} grows, A(720) / G(720) unchanged, claim {ab["claim"]}', ab['G']['336']['verdict'] == 'grows'
       and ab['A']['720']['verdict'] == 'no clear difference' and ab['G']['720']['verdict'] == 'no change' and ab['claim'] == 'supported')
    write(res, plant({S.WOS['336']: 0.97}))
    ab = S.build(res)['ablation']
    ok(f't3 A(336) {ab["A"]["336"]["verdict"]}, G(336) {ab["G"]["336"]["verdict"]}, claim {ab["claim"]}',
       ab['A']['336']['verdict'] == 'worse' and ab['G']['336']['verdict'] == 'shrinks' and ab['claim'] == 'opposite')
    write(res, plant())
    ok('t4 all x 1.00: claim not supported', S.build(res)['ablation']['claim'] == 'not supported')
    write(res, plant({S.WOS['96']: 1.02}))
    ab = S.build(res)['ablation']
    ok(f't5 B R {ab["B"]["R"]:+.3f} = -1.96 %, {ab["B"]["lower"]} / 12, better, bar {ab["B"]["bar"]}; claim {ab["claim"]}',
       abs(ab['B']['R'] - 100 * (1 / 1.02 - 1)) < 5e-3 and ab['B']['lower'] == 12 and ab['B']['verdict'] == 'better'
       and ab['B']['bar'] == 'pass' and ab['G']['336']['verdict'] == 'shrinks' and ab['claim'] == 'opposite')

    def setf(name, i, k, v):
        def f(su, ex):
            su[name][i][k] = v
        return f

    def drop(name, i, k):
        def f(su, ex):
            su[name][i].pop(k)
        return f

    def reuse(su, ex):
        su[S.MID][1]['dir'] = su[S.MID][0]['dir']

    def outside(su, ex):
        su[S.WOS['720']][0]['dir'] = su[S.WOS['720']][0]['dir'].replace(f'/{S.WOS["720"]}/', f'/{S.WOS["336"]}/')

    def popcond(su, ex):
        d = su[S.WOS['96']][2]
        d['cond'] = S.POP; d['dir'] = d['dir'].replace(f'+{S.WO}_hwd10+', f'+{S.POP}_hwd10+')

    def mid96(su, ex):
        d = su[S.MID][3]
        d['pl'] = '96'; d['dir'] = d['dir'].replace('/p192/', '/p96/').replace('/p336/', '/p96/')

    def h2long(su, ex):
        d = dict(su[S.WOS['96']][3])          # an ETTh2 w/o row moved into the input-720 suite
        d['seq_len'] = '720'; d['dir'] = d['dir'].replace(f'/{S.WOS["96"]}/', f'/{S.WOS["720"]}/')
        su[S.WOS['720']].append(d)

    cases = [('G1 differs', setf(S.GATE, 0, 'mae', '0.111111')), ('G2 differs', setf(S.GATE, 1, 'mse', '0.222222')),
             ('third gate row', lambda su, ex: su[S.GATE].append(dict(su[S.GATE][0]))),
             ('gate rows from two shas', setf(S.GATE, 1, 'sha', 'def5678')),
             ('a new suite at another sha', lambda su, ex: [d.update(sha='def5678') for d in su[S.FULL['720']]]),
             ('SKIP line', lambda su, ex: ex.setdefault(S.MID, []).append('SKIP(rc=1, no result) ds=ETTh1 pl=192 cond=x seed=42 out=x')),
             ('missing row', lambda su, ex: su[S.WOS['336']].pop(2)), ('duplicate row', lambda su, ex: su[S.MID].append(dict(su[S.MID][5]))),
             ('hwd 5', setf(S.FULL['336'], 1, 'hwd', '5')), ('no dropout', drop(S.WOS['96'], 4, 'drop')),
             ('wrong seq_len', setf(S.FULL['720'], 2, 'seq_len', '336')), ('extra override', setf(S.MID, 7, 'emb', '32')),
             ('nan', setf(S.WOS['720'], 1, 'mse', 'nan')), ('run folder outside its suite', outside), ('run folder reused', reuse),
             ('w/o row with the pop cond', popcond), ('H96 row in the mid suite', mid96), ('ETTh2 / ETTm2 row in a long-input suite', h2long)]
    for name, mut in cases:
        stops(res, name, mut)

    def gswap(su, ex):
        g = su[S.GATE]; g[0]['dir'], g[1]['dir'] = g[1]['dir'], g[0]['dir']

    def gshare(su, ex):
        su[S.GATE][1]['dir'] = su[S.GATE][0]['dir']

    def gstored(su, ex):
        su[S.GATE][0]['dir'] = next(d for d in stored(S.H96) if d['ds'] == 'ETTh1' and d['seed'] == '42')['dir']

    gcases = [('G1 / G2 share one folder', gshare, 'share one run folder'),
              ('G1 / G2 folders swapped', gswap, f'G1: run folder is not a {S.POP}_hwd10 seed 42 folder'),
              ('G2 folder missing on disk', setf(S.GATE, 1, 'dir', plant()[S.GATE][1]['dir'].replace('/261208/', '/261209/')),
               'G2: run folder missing on disk'),
              ('G1 folder not normalised', setf(S.GATE, 0, 'dir', plant()[S.GATE][0]['dir'].replace('/p96/261208/', '/p96/x/../261208/')),
               'G1: run folder is not an absolute normalised path'),
              ('G1 folder = the stored H96 folder', gstored, f'G1: run folder outside {S.GATE}')]
    for name, mut, want in gcases:
        stops(res, name, mut, want)

    # folder identity (12-09, audit NF-008-ADHD01-GATE-DIR / NF-006): normally named aliases must stop
    def alias(i, target, day):
        def f(su, ex):
            g = su[S.GATE][i]
            p = g['dir'].replace('/p96/261208/', f'/p96/{day}/')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            if not os.path.lexists(p):
                os.symlink(target(su), p)
            g['dir'] = p
        return f

    def gdate(su, ex):
        d = os.path.join(GATE_ROOT[0], S.GATE, 'ETTh1', 'p96')
        if not os.path.lexists(os.path.join(d, '261206')):
            os.symlink(os.path.join(d, '261208'), os.path.join(d, '261206'))
        for g in su[S.GATE]:
            g['dir'] = g['dir'].replace('/p96/261208/', '/p96/261206/')

    stored_g1 = next(d for d in stored(S.H96) if d['ds'] == 'ETTh1' and d['seed'] == '42')['dir']
    icases = [('G1 folder = symbolic link to the stored H96 folder', alias(0, lambda su: stored_g1, '261207'), 'G1: run folder is or passes through a symbolic link'),
              ('G2 folder = symbolic link to the G1 folder', alias(1, lambda su: su[S.GATE][0]['dir'], '261205'), 'G2: run folder is or passes through a symbolic link'),
              ('gate date folder = symbolic link', gdate, 'run folder is or passes through a symbolic link')]
    for name, mut, want in icases:
        stops(res, name, mut, want)
    g1dir = plant()[S.GATE][0]['dir']            # the stored rows cannot be planted here (linked suites): test distinct() directly
    try:
        S.distinct([('G1', g1dir), ('stored', g1dir)])
        ok('t6 stop: distinct() on one folder named twice', False)
    except SystemExit as e:
        ok(f't6 stop: distinct() on one folder named twice ({str(e)[:60]})', str(e).startswith('STOP') and 'same folder on disk' in str(e))
    shutil.rmtree(a.tmp, ignore_errors=True)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    sys.exit(main())
