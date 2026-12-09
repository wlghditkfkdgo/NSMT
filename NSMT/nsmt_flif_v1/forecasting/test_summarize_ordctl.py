"""MODI 2026-12-09: planted-answer and stop-case test of summarize_ordctl.py (no real runs read).
Builds a fake nsmt_flif_v1 root in --tmp with every raw.txt the summarizer reads, run folders on disk, and the order / probe json.
Planted: S worse than F by 2 % (MSE) and 0.002 (MAE) in all 12 pairs -> O1 better + pass; M equal to F -> O2 no clear difference + below;
D worse by 0.5 % and 0.0015 MAE -> O3 no clear difference + pass -> order shown yes, memory no, Neocortex contribution yes.
Then every stop case must end with SystemExit('STOP: ...') containing its expected text.
usage: python test_summarize_ordctl.py --tmp <scratch dir>"""
import argparse
import copy
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_ordctl as S  # noqa: E402

SEEDS, CELLS = S.SEEDS, S.CELLS
BASE = {('ETTh1', '96'): 0.38, ('ETTh1', '720'): 0.47, ('ETTm1', '96'): 0.31, ('ETTm1', '720'): 0.44}
SD = {'42': 0.0, '7': 0.003, '2026': -0.002}


def row(cond, ds, pl, seed, mse, mae, en, dirp, sha, extra=None, recipe=True):
    kv = dict(exp='x', ds=ds, pl=pl, cond=cond, seed=seed, mse=f'{mse:.6f}', mae=f'{mae:.6f}', syn_energy_uJ=f'{en:.6f}',
              rho_neo='0.05' if cond != 'spkall_lif' else 'None', time_s='100')
    if recipe:
        kv.update(seq_len='96', drop='0.1', wdx='1', vpe='4', hwd='10', pe='0')
    else:
        kv.update(patch='32', seq_len='96', pe='0')
    kv.update(extra or {})
    kv.update(sha=sha, dir=dirp)
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in kv.items())


def build(tmp):
    root = os.path.join(tmp, 'nsmt_flif_v1')
    shutil.rmtree(tmp, ignore_errors=True)
    R = {}
    tag = {'F': 'rd_pop_lif_memd_hwd10', 'S': 'rd_pop_lif_memd_nshuf_hwd10', 'M': 'rd_pop_lif_memd_nml_hwd10', 'D': 'spkall_lif_hwd10'}

    def newdir(suite, m, ds, pl, s):
        d = os.path.join(root, 'forecasting', 'log', suite, ds, f'p{pl}', f'x+{tag[m]}+seed{s}+y', f'seed{s}_nope')
        os.makedirs(d, exist_ok=True)
        return d

    def add(suite, line):
        R.setdefault(suite, []).append(line)

    for ds, pl in CELLS:
        for s in SEEDS:
            f = BASE[(ds, pl)] + SD[s]
            fa = f + 0.01
            st = os.path.join('/stored', ds, pl, s)
            add(S.F96 if pl == '96' else S.F720, row('rd_pop_lif_memd', ds, pl, s, f, fa, 5.0, st + '/F_nope', 'aaa'))
            add(S.SU, row('rd_pop_lif_memd_nshuf', ds, pl, s, f * 1.02, fa + 0.002 + f * 0.02, 5.1, newdir(S.SU, 'S', ds, pl, s), 'bbb'))
            add(S.SU, row('rd_pop_lif_memd_nml', ds, pl, s, f, fa, 4.9, newdir(S.SU, 'M', ds, pl, s), 'bbb'))
            if pl == '96':
                add(S.SU, row('spkall_lif', ds, pl, s, f * 1.005, fa + 0.0015, 4.8, newdir(S.SU, 'D', ds, pl, s), 'bbb'))
            else:
                add(S.D720, row('spkall_lif', ds, pl, s, f * 1.005, fa + 0.0015, 4.8, st + '/D_nope', 'ccc'))
            for c, k in (('rd_pop_lif_memd', 1.0), ('rd_pop_lif_memd_nshuf', 1.004), ('rd_pop_lif_memd_nml', 0.999), ('spkall_lif', 1.003)):
                add(S.M1, row(c, ds, pl, s, (f + 0.01) * k, fa * k, 5.5, '/old', 'ddd', recipe=False))
    # stored rows of other datasets (ignored) and the gate
    add(S.D720, row('spkall_lif', 'ETTh2', '720', '42', 0.4, 0.43, 5.0, '/stored/h2', 'ccc'))
    add(S.SG, row('rd_pop_lif_memd', 'ETTh1', '96', '42', BASE[('ETTh1', '96')], BASE[('ETTh1', '96')] + 0.01, 5.0,
                  os.path.join(root, 'forecasting', 'log', S.SG, 'g1', 'x+rd_pop_lif_memd_hwd10+seed42+y'), 'bbb'))
    add(S.SG, row('spkall_lif', 'ETTh1', '720', '42', BASE[('ETTh1', '720')] * 1.005, BASE[('ETTh1', '720')] + 0.0115, 4.8,
                  os.path.join(root, 'forecasting', 'log', S.SG, 'g2', 'x+spkall_lif_hwd10+seed42+y'), 'bbb'))
    for sub in ('g1/x+rd_pop_lif_memd_hwd10+seed42+y', 'g2/x+spkall_lif_hwd10+seed42+y'):
        os.makedirs(os.path.join(root, 'forecasting', 'log', S.SG, sub), exist_ok=True)
    keys = [[ds, int(pl), int(s)] for ds, pl in CELLS for s in SEEDS]
    fm = [BASE[(ds, str(pl))] + SD[str(s)] for ds, pl, s in keys]
    order = {'R': 5, 'models': {'F': dict(body=[1.0] * 12, all=[50.] * 12, memoff=[2.0] * 12, normal=fm, keys=keys, order_reading='relies',
                                          memory_reading='relies'),
                                'D': dict(body=[0.] * 12, all=[50.] * 12, normal=fm, keys=keys),
                                'M': dict(body=[0.] * 12, all=[50.] * 12, normal=fm, keys=keys)}}
    rd = {str(d): dict(K_mem=[0.1] * 12, K_dyn=[0.1] * 12, K_in=[0.1] * 12, mem='shown', dyn='shown', F=[0.3] * 12, Fmemoff=[0.2] * 12,
                       M=[0.2] * 12, input=[0.2] * 12, input_M=[0.2] * 12) for d in (0, 1, 2, 3, 4, 6, 8, 12, 16, 20)}
    probe = dict(lags=[0, 1, 2, 3, 4, 6, 8, 12, 16, 20], minlag=2, horizon=4, keys=keys, readings=rd)
    return root, R, order, probe


def write(root, R, order, probe):
    for suite, lines in R.items():
        p = os.path.join(root, 'forecasting', 'results', suite)
        os.makedirs(p, exist_ok=True)
        open(os.path.join(p, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    res = os.path.join(root, 'forecasting', 'results')
    if order is not None:
        json.dump(order, open(os.path.join(res, f'{S.SU}-order.json'), 'w'))
    if probe is not None:
        json.dump(probe, open(os.path.join(res, f'{S.SU}-probe.json'), 'w'))


def run(root):
    try:
        S.main(['--root', root])
    except SystemExit as e:
        return str(e)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    tmp = ap.parse_args().tmp
    fails = 0

    def check(name, ok, detail=''):
        nonlocal fails
        fails += not ok
        print(('PASS ' if ok else 'FAIL ') + name + (f' ({detail})' if detail and not ok else ''))

    root, R, order, probe = build(tmp)
    write(root, R, order, probe)
    out = run(root)
    check('planted fixture runs', out is None, out)
    if out is None:
        dec = json.load(open(os.path.join(root, 'forecasting', 'results', f'{S.SU}-decision.json')))
        c = dec['comparisons']
        check('O1 better + pass', c['O1']['verdict'] == 'better' and c['O1']['adoption'] == 'pass', c['O1'])
        check('O2 no clear difference + below', c['O2']['verdict'] == 'no clear difference' and c['O2']['adoption'] == 'below', c['O2'])
        check('O3 no clear difference + pass', c['O3']['verdict'] == 'no clear difference' and c['O3']['adoption'] == 'pass', c['O3'])
        check('O1 R = -2 %', abs(c['O1']['R'] + 100 * (1 - 1 / 1.02)) < 1e-6, c['O1']['R'])
        check('decisions', dec['order_gain_shown'] and not dec['memory_gain_shown'] and dec['neocortex_contribution_shown'])
        check('per-dataset rows', all(f'{o}_{ds}' in c for o in ('O1', 'O2', 'O3') for ds in ('ETTh1', 'ETTm1')))
        check('old config computed', set(dec['old_config']) == {'O1', 'O2', 'O3'})
        check('probe horizon carried', dec['probe_horizon'] == 4 and '0' not in map(str, dec['probe']))
        g = S.main(['--root', root, '--gate-only'])
        check('gate-only returns 0', g == 0)

    def case(name, want, mut):
        r, o, p = copy.deepcopy(R), copy.deepcopy(order), copy.deepcopy(probe)
        rt, _, _, _ = build(tmp)
        res = mut(rt, r, o, p)
        if res is not None:
            r, o, p = res
        write(rt, r, o, p)
        got = run(rt)
        check(f'stop: {name}', got is not None and got.startswith('STOP') and want in got, got)

    def swap(r, suite, i, f):
        r[suite][i] = f(r[suite][i])
        return r

    case('SKIP line', 'SKIP line', lambda rt, r, o, p: (r[S.SU].append('SKIP x'), (r, o, p))[1])
    case('missing row', '29 RESULT rows', lambda rt, r, o, p: (r[S.SU].pop(0), (r, o, p))[1])
    case('duplicate row', 'RESULT rows', lambda rt, r, o, p: (r[S.SU].append(r[S.SU][0]), (r, o, p))[1])
    case('NaN mse', 'mse = nan', lambda rt, r, o, p: (swap(r, S.SU, 1, lambda l: re.sub(r' mse=[^ ]+', ' mse=nan', l, count=1)), (r, o, p))[1])
    case('non-recipe row', 'not a recipe row', lambda rt, r, o, p: (swap(r, S.SU, 1, lambda l: l.replace('drop=0.1', 'drop=0')), (r, o, p))[1])
    case('extra key', 'not a recipe row', lambda rt, r, o, p: (swap(r, S.SU, 1, lambda l: l.replace('pe=0', 'pe=0 patch=16')), (r, o, p))[1])
    case('two shas', 'want exactly one', lambda rt, r, o, p: (swap(r, S.SU, 2, lambda l: l.replace('sha=bbb', 'sha=eee')), (r, o, p))[1])
    case('unexpected condition', 'unexpected condition', lambda rt, r, o, p: (r[S.SU].append(r[S.SU][0].replace('cond=rd_pop_lif_memd_nshuf', 'cond=rd_pop_lif_memd')), (r, o, p))[1])
    case('D H720 in new suite', 'unexpected row', lambda rt, r, o, p: (r[S.SU].append(next(x for x in r[S.SU] if 'cond=spkall_lif' in x).replace(' pl=96 ', ' pl=720 ')), (r, o, p))[1])
    case('stored F row missing', 'missing', lambda rt, r, o, p: (r[S.F720].pop(), (r, o, p))[1])
    case('new run folder not on disk', 'not on disk', lambda rt, r, o, p: (swap(r, S.SU, 0, lambda l: l.replace('/seed42_nope', '/gone_nope')), (r, o, p))[1])
    case('new run folder outside suite', 'outside', lambda rt, r, o, p: (swap(r, S.SU, 0, lambda l: l.replace(f'/log/{S.SU}/', f'/log/{S.SG}/')), (r, o, p))[1])
    case('gate field differs', 'fields differ', lambda rt, r, o, p: (swap(r, S.SG, 0, lambda l: l.replace('mse=0.380000', 'mse=0.380001')), (r, o, p))[1])
    case('gate folder missing', 'on disk', lambda rt, r, o, p: (shutil.rmtree(os.path.join(rt, 'forecasting', 'log', S.SG, 'g2')), (r, o, p))[1])
    case('gate folder wrong tag', 'tagged', lambda rt, r, o, p: (swap(r, S.SG, 1, lambda l: l.replace('g2/x+spkall_lif_hwd10', 'g1/x+rd_pop_lif_memd_hwd10')), (r, o, p))[1])
    case('gate folder not normalised', 'normalised', lambda rt, r, o, p: (swap(r, S.SG, 0, lambda l: l.replace('/g1/', '/g1/./')), (r, o, p))[1])
    case('gate row missing', 'want 2', lambda rt, r, o, p: (r[S.SG].pop(), (r, o, p))[1])
    case('gate sha differs from pool', 'gate sha', lambda rt, r, o, p: ([swap(r, S.SG, i, lambda l: l.replace('sha=bbb', 'sha=fff')) for i in (0, 1)], (r, o, p))[1])
    case('order json missing', 'missing', lambda rt, r, o, p: (r, None, p))
    case('probe json missing', 'missing', lambda rt, r, o, p: (r, o, None))
    case('order json normal mismatch', 'order json normal', lambda rt, r, o, p: (o['models']['F']['normal'].__setitem__(0, 0.5), (r, o, p))[1])
    case('order json rows', 'order json', lambda rt, r, o, p: (o['models']['M']['keys'].pop(), (r, o, p))[1])
    case('probe json rows', 'probe json', lambda rt, r, o, p: (p['keys'].pop(), (r, o, p))[1])
    case('probe json no minlag', 'no minlag', lambda rt, r, o, p: (p.pop('minlag'), (r, o, p))[1])
    case('old config missing row', 'want 12', lambda rt, r, o, p: (r[S.M1].pop(), (r, o, p))[1])
    print('ALL PASS' if fails == 0 else f'{fails} FAIL')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
