"""MODI 2026-12-05: planted-answer test of summarize_ablneo.py on a fake results tree (no real data read).
P8/S4: full wd3 = 0.98 x w/o wd3 in every pair (M1 better, R -2 %, 12 / 0); P32/S16: equal (M2 no clear difference); M3 larger at P8/S4
(-2 %p, 12 / 0). Then each stop case must stop: missing file, beta != 3, run used twice, NaN, trained head != logged, wrong run folder.
usage (forecasting folder): python test_summarize_ablneo.py
"""
import json
import os
import shutil
import tempfile

import summarize_ablneo as S

SUF = {'full': '_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx_vpe4', 'wo': '_ssaT4_nope_nalif_wdx_vpe4'}


def plant(res):
    os.makedirs(os.path.join(res, 'flif-v1-ett-m1'))
    raw = []
    for model in ('full', 'wo'):
        for setting in S.SETS:
            P = 8 if setting == 'p8_s4' else 32
            for ds, s in S.KEYS:
                fn = S.src(res, model, setting, ds, s)
                os.makedirs(os.path.dirname(fn), exist_ok=True)
                base = 0.40 + 0.01 * S.DSS.index(ds) + 0.001 * S.SEEDS.index(s)
                w = base * (0.98 if (model == 'full' and setting == 'p8_s4') else 1.0)
                d = f'/x/log/s/{ds}/p720/1/1+c+seed{s}+patch_size+{P}+e/{model}{setting}{SUF[model]}'
                r = dict(ds=ds, pl=720, seed=s, dir=d, logged=[base + 0.01, base], head=dict(test=[base + 0.01, base]), sha='abc')
                if 'lenp8' in fn or 'ablneo' in fn:
                    r['wd3'] = dict(beta=3.0, test=[w, w - 0.01], epoch=1)
                else:
                    r['l1_rows'] = [dict(beta=1.0, test=[9, 9], epoch=0), dict(beta=3.0, test=[w, w - 0.01], epoch=2)]
                if 'headrefit' in fn:
                    raw.append(f'RESULT ds={ds} pl=720 cond=rd_pop_lif_memd seed={s} syn_energy_uJ=10.0 patch=32 pe=0 dir={d}')
                else:
                    r['syn_energy_uJ'] = 10.0
                json.dump(r, open(fn, 'w'))
    open(os.path.join(res, 'flif-v1-ett-m1', 'raw.txt'), 'w').write('\n'.join(raw) + '\n')


def expect_stop(res, mutate, name):
    t = tempfile.mkdtemp()
    shutil.copytree(res, t, dirs_exist_ok=True)
    mutate(t)
    try:
        S.build(t)
    except SystemExit as e:
        assert str(e).startswith('STOP'), (name, e)
        print(f'PASS stop: {name}: {e}')
        return
    finally:
        shutil.rmtree(t)
    raise AssertionError(f'no stop: {name}')


def edit(path, f):
    r = json.load(open(path))
    f(r)
    json.dump(r, open(path, 'w'))


def main():
    res = tempfile.mkdtemp()
    plant(res)
    o = S.build(res)
    assert o['M1']['verdict'] == 'better' and abs(o['M1']['R'] + 2) < 1e-9 and o['M1']['lower'] == 12, o['M1']
    assert o['M2']['verdict'] == 'no clear difference' and abs(o['M2']['R']) < 1e-9 and o['M2']['lower'] == 0, o['M2']
    assert o['M3']['verdict'] == 'larger at P8/S4' and abs(o['M3']['g'] + 2) < 1e-9 and o['M3']['negative'] == 12, o['M3']
    assert o['M1']['bar'] == 'pass' and o['M2']['bar'] == 'below' and abs(o['M1']['energy_x'] - 1) < 1e-12
    print('PASS planted verdicts: M1 better -2 % pass, M2 no clear difference below, M3 larger at P8/S4')
    S.markdown(o)
    one = lambda t, m='wo', s='p8_s4', ds='ETTh1', x=42: S.src(t, m, s, ds, x)   # noqa: E731
    expect_stop(res, lambda t: os.remove(one(t)), 'missing file')
    expect_stop(res, lambda t: edit(one(t), lambda r: r['wd3'].update(beta=1.0)), 'beta != 3')
    expect_stop(res, lambda t: edit(one(t, 'full', 'p8_s4', 'ETTh2'), lambda r: r['l1_rows'][1].update(test=[float('nan'), 0.3])), 'NaN')
    expect_stop(res, lambda t: edit(one(t), lambda r: r['head'].update(test=[0.5, 0.5])), 'trained head != logged')
    expect_stop(res, lambda t: edit(one(t, x=7), lambda r: r.update(dir=json.load(open(one(t)))['dir'])), 'run used twice')
    expect_stop(res, lambda t: edit(one(t, 'wo', 'p32_s16', 'ETTm2'), lambda r: r.update(dir=r['dir'].replace('patch_size+32', 'patch_size+8'))),
                'wrong run folder')
    expect_stop(res, lambda t: open(os.path.join(t, 'flif-v1-ett-m1', 'raw.txt'), 'w').write(''), 'no energy for the m1 refits')
    shutil.rmtree(res)
    print('ALL PASS')


if __name__ == '__main__':
    main()
