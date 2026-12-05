"""MODI 2026-12-05: planted-answer test of summarize_hwd.py on fake results trees (no real data read; SpikF values planted).
Plant: hwd06 MSE = MAE = base; head wd v = base x f(v), f = 0.97 / 0.995 / 1.02 for 0.3 / 1 / 3 (val the other way round, energy 1.0x)
  -> 0.3: R -3 % (24 / 0) better, margins > 0.001, bar pass; 1: R -0.5 % no clear difference but margins 0.0023 >= 0.001, bar pass
  (the two verdicts are separate); 3: R +2 % worse, bar fail; lowest test MSE 0.3,
  val would choose 3. Then every stop case must stop.
2026-12-06 (stage 1b, --five): plant suite flif-v1-ett-hwd5 with 5 / 10 at f = 0.96 / 0.98 (sha new5) on top of plant 1 -> five values,
  lowest test MSE 5, not the edge; 5 vs 3: R (0.96 / 1.02 - 1) better; 10 vs 3 better; per-suite stops (missing, two shas, wrong value,
  stage-1 value in the 1b suite).
usage (forecasting folder): python test_summarize_hwd.py
"""
import json
import os
import shutil
import tempfile

import summarize_hwd as S

F = {'0.3': 0.97, '1': 0.995, '3': 1.02}
VALF = {'0.3': 1.02, '1': 1.0, '3': 0.97}


def base(ds, pl, s):
    return 0.40 + 0.02 * S.DSS.index(ds) + 0.05 * (pl == '720') + 0.001 * S.SEEDS.index(s)


def line(cond, ds, pl, s, mse, val, d, extra=''):
    return (f'RESULT exp=x ds={ds} pl={pl} cond={cond} seed={s} mse={mse} mae={mse} val_loss_best={val} syn_energy_uJ=10.0 '
            f'best_epoch_val_epochs=3:{val}:13:538/538 params=1 time_s=1 seq_len=96{extra} wdx=1 vpe=4 pe=0 sha={{sha}} dir={d}\n')


def plant(res):
    raw = {}
    for ds in S.DSS:
        for pl in S.PLS:
            for s in S.SEEDS:
                b = base(ds, pl, s)
                rd = f'/x/log/{S.REF_SUITE[ds]}/{ds}/p{pl}/d/d+{S.POP}+seed{s}+e/seed{s}_wdx_vpe4'
                raw.setdefault(S.REF_SUITE[ds], []).append(line(S.POP, ds, pl, s, b, 0.5, rd).format(sha='old'))
                raw[S.REF_SUITE[ds]].append(line(S.POP, ds, pl, s, 9.9, 0.5, rd + 'p32', ' patch=32').format(sha='old'))   # ignored
                fn = S.refit_path(res, ds, pl, s)
                os.makedirs(os.path.dirname(fn), exist_ok=True)
                json.dump(dict(dir=rd, wd3=dict(beta=3.0, test=[b * 0.99, b * 0.99])), open(fn, 'w'))
                for v in S.VALS:
                    d = f'/x/log/{S.SUITE}/{ds}/p{pl}/d/d+{S.POP}_hwd{v}+seed{s}+e/seed{s}_wdx_hwd{float(v):g}_vpe4'
                    raw.setdefault(S.SUITE, []).append(line(S.POP, ds, pl, s, b * F[v], 0.5 * VALF[v], d, f' hwd={v}').format(sha='new'))
    for suite, ls in raw.items():
        os.makedirs(os.path.join(res, suite), exist_ok=True)
        open(os.path.join(res, suite, 'raw.txt'), 'w').writelines(ls)


S.spikf = lambda: {(ds, pl): (0.45, 0.45) for ds in S.DSS for pl in S.PLS}


def expect_stop(res, mutate, name):
    t = tempfile.mkdtemp()
    shutil.copytree(res, t, dirs_exist_ok=True)
    mutate(t)
    try:
        S.build(t)
    except SystemExit as e:
        assert str(e).startswith('STOP'), (name, e)
        print(f'PASS stop: {name}: {str(e)[:110]}')
        return
    finally:
        shutil.rmtree(t)
    raise AssertionError(f'no stop: {name}')


def edit_raw(t, suite, fn):
    p = os.path.join(t, suite, 'raw.txt')
    ls = open(p).readlines()
    open(p, 'w').writelines(fn(ls))


def main():
    res = tempfile.mkdtemp()
    plant(res)
    o = S.build(res)
    pv = o['per_value']
    c = {v: pv[v]['vs_hwd06'] for v in S.VALS}
    assert c['0.3']['verdict'] == 'better' and abs(c['0.3']['R'] + 3) < 1e-9 and c['0.3']['lower'] == 24 and c['0.3']['bar'] == 'pass', c['0.3']
    assert c['1']['verdict'] == 'no clear difference' and abs(c['1']['R'] + 0.5) < 1e-9 and c['1']['bar'] == 'pass', c['1']
    assert abs(c['1']['margin'][0] - 0.005 * o['ref']['mean'][0]) < 1e-12
    assert c['3']['verdict'] == 'worse' and abs(c['3']['R'] - 2) < 1e-9 and c['3']['higher'] == 24 and c['3']['bar'] == 'fail', c['3']
    assert c['0.3']['need'] == 16 and abs(c['0.3']['energy_x'] - 1) < 1e-12
    assert o['lowest_test_mse'] == '0.3' and o['lowest_test_mae'] == '0.3' and o['val_would_choose'] == '3', o
    m06 = o['ref']['mean'][0]
    assert abs(pv['0.3']['mean'][0] - 0.97 * m06) < 1e-9 and abs(o['refit']['mean'][0] - 0.99 * m06) < 1e-9
    assert abs(pv['3']['vs_spikf'][0] - (0.45 - 1.02 * m06)) < 1e-9
    assert pv['1']['best_epoch']['ETTh1'] == 3 and pv['1']['epochs']['ETTm2'] == 13
    md = S.markdown(o)
    assert '| head wd 0.3 |' in md and 'validation would choose head wd 3' in md
    print('PASS plant: 0.3 better -3 % (24 / 0) bar pass, 1 ncd -0.5 % bar pass, 3 worse +2 % bar fail; lowest test 0.3, val 3; refit / SpikF rows')
    expect_stop(res, lambda t: edit_raw(t, S.SUITE, lambda ls: ls[:-1]), 'missing run')
    expect_stop(res, lambda t: edit_raw(t, S.SUITE, lambda ls: ls + ls[-1:]), 'duplicate run')
    expect_stop(res, lambda t: edit_raw(t, S.SUITE, lambda ls: ls + ['SKIP(rc=1, no result) ds=ETTh1\n']), 'SKIP line')
    expect_stop(res, lambda t: edit_raw(t, S.SUITE, lambda ls: [ls[0].replace('sha=new', 'sha=other')] + ls[1:]), 'two shas')
    expect_stop(res, lambda t: edit_raw(t, S.SUITE, lambda ls: [ls[0].replace(' mse=', ' mse=nan x=')] + ls[1:]), 'NaN mse')
    expect_stop(res, lambda t: edit_raw(t, S.SUITE, lambda ls: [ls[0].replace(' seq_len=96', ' seq_len=96 lr=0.001')] + ls[1:]), 'override field')
    expect_stop(res, lambda t: edit_raw(t, S.SUITE, lambda ls: [ls[0].replace(' hwd=0.3', ' hwd=10')] + ls[1:]), 'unexpected hwd value')
    reuse = lambda ls: [ls[0], ls[1].split(' dir=')[0] + ' dir=' + ls[0].split(' dir=')[1]] + ls[2:]   # noqa: E731
    expect_stop(res, lambda t: edit_raw(t, S.SUITE, reuse), 'run folder reused by another run')
    expect_stop(res, lambda t: edit_raw(t, S.SUITE, lambda ls: [ls[0].replace('_hwd0.3_vpe4', '_vpe4')] + ls[1:]), 'folder without _hwd suffix')
    expect_stop(res, lambda t: edit_raw(t, 'flif-v1-ett-rd', lambda ls: ls[2:]), 'missing reference row')
    expect_stop(res, lambda t: edit_raw(t, 'flif-v1-ett-nswap', lambda ls: ls + ls[:1]), 'duplicate reference row')
    expect_stop(res, lambda t: os.remove(S.refit_path(t, 'ETTm2', '720', '7')), 'missing refit file')
    expect_stop(res, lambda t: json.dump(dict(dir='/other', wd3=dict(beta=3.0, test=[0.4, 0.4])), open(S.refit_path(t, 'ETTh1', '96', '42'), 'w')),
                'refit of another run')
    expect_stop(res, lambda t: json.dump(dict(dir=json.load(open(S.refit_path(t, 'ETTh2', '96', '42')))['dir'], wd3=dict(beta=1.0, test=[0.4, 0.4])),
                                         open(S.refit_path(t, 'ETTh2', '96', '42'), 'w')), 'refit beta != 3')
    # 2026-12-06 stage 1b (--five)
    F5 = {'5': 0.96, '10': 0.98}
    ls = []
    for ds in S.DSS:
        for pl in S.PLS:
            for sd in S.SEEDS:
                for v in S.VALS5:
                    d = f'/x/log/{S.SUITE5}/{ds}/p{pl}/d/d+{S.POP}_hwd{v}+seed{sd}+e/seed{sd}_wdx_hwd{float(v):g}_vpe4'
                    ls.append(line(S.POP, ds, pl, sd, base(ds, pl, sd) * F5[v], 0.5, d, f' hwd={v}').format(sha='new5'))
    os.makedirs(os.path.join(res, S.SUITE5), exist_ok=True)
    open(os.path.join(res, S.SUITE5, 'raw.txt'), 'w').writelines(ls)
    parts = ((S.SUITE, S.VALS), (S.SUITE5, S.VALS5))
    o5 = S.build(res, parts)
    assert o5['values'] == ['0.3', '1', '3', '5', '10'] and o5['sha'] == {S.SUITE: 'new', S.SUITE5: 'new5'}, (o5['values'], o5['sha'])
    assert o5['lowest_test_mse'] == '5' and o5['lowest_is_edge'] is False
    assert abs(o5['vs_3']['5']['R'] - 100 * (0.96 / 1.02 - 1)) < 1e-9 and o5['vs_3']['5']['verdict'] == 'better' and o5['vs_3']['5']['lower'] == 24
    assert o5['vs_3']['10']['verdict'] == 'better' and set(o5['vs_3']) == {'0.3', '1', '5', '10'}
    assert o5['per_value']['5']['vs_hwd06']['verdict'] == 'better' and abs(o5['per_value']['5']['vs_hwd06']['R'] + 4) < 1e-9
    assert o5['per_value']['3']['mean'] == o['per_value']['3']['mean']            # stage-1 values unchanged inside the five-value build
    md5 = S.markdown(o5)
    assert 'vs head wd 3' in md5 and 'grid edge (largest value): no' in md5 and '+ 1b' in md5
    print('PASS plant 1b: five values, lowest 5 (not edge), 5 / 10 better vs 3, stage-1 numbers unchanged')

    def stop5(mutate, name):
        t = tempfile.mkdtemp()
        shutil.copytree(res, t, dirs_exist_ok=True)
        mutate(t)
        try:
            S.build(t, parts)
        except SystemExit as e:
            assert str(e).startswith('STOP'), (name, e)
            print(f'PASS stop (1b): {name}: {str(e)[:110]}')
            return
        finally:
            shutil.rmtree(t)
        raise AssertionError(f'no stop (1b): {name}')
    stop5(lambda t: edit_raw(t, S.SUITE5, lambda ls: ls[:-1]), 'missing 1b run')
    stop5(lambda t: edit_raw(t, S.SUITE5, lambda ls: [ls[0].replace('sha=new5', 'sha=x')] + ls[1:]), 'two shas in the 1b suite')
    stop5(lambda t: edit_raw(t, S.SUITE5, lambda ls: [ls[0].replace(' hwd=5', ' hwd=3').replace('_hwd5', '_hwd3')] + ls[1:]), 'stage-1 value in the 1b suite')
    stop5(lambda t: edit_raw(t, S.SUITE5, lambda ls: [ls[0].replace(' hwd=5', ' hwd=20')] + ls[1:]), 'unexpected value in the 1b suite')
    shutil.rmtree(res)
    print('ALL PASS')


if __name__ == '__main__':
    main()
