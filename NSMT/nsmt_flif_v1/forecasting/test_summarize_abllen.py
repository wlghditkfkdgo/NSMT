"""MODI 2026-12-05: planted-answer test of summarize_abllen.py on fake results trees (no real data read).
Plant 1: full wd3 = f(L) x w/o wd3 with f = 1.00 / 0.985 / 0.96 at input 96 / 336 / 720 -> A(96) no clear difference, A(336) better
-1.5 %, A(720) better -4 % (6 / 0, pass), G grows at both -> claim supported. Plant 2: f = 1.00 / 1.00 / 1.03 -> A(720) worse, G(720)
shrinks -> opposite. Plant 3: f = 1 everywhere -> not supported. Then each stop case must stop.
usage (forecasting folder): python test_summarize_abllen.py
"""
import json
import os
import shutil
import tempfile

import summarize_abllen as S


def plant(res, f):
    for model in ('full', 'wo'):
        for L in S.LS:
            for ds in S.DSS:
                for pl in S.PLS:
                    for s in S.SEEDS:
                        fn = S.src(res, model, L, ds, pl, s)
                        os.makedirs(os.path.dirname(fn), exist_ok=True)
                        base = 0.40 + 0.02 * S.DSS.index(ds) + 0.001 * S.SEEDS.index(s) + 0.05 * (pl == 720)
                        w = base * (f[L] if model == 'full' else 1.0)
                        emb = 32 if ds == 'ETTh1' else 64
                        r = dict(ds=ds, pl=pl, seed=s, seq_len=L, feat_dim=S.TOK[L] * emb, logged=[base + 0.01, base],
                                 dir=f'/x/log/{ds}/p{pl}/1/1+c+seed{s}+L{L}+patch_size+8+e/{model}{S.SUF[model]}',
                                 head=dict(test=[base + 0.01, base]), wd3=dict(beta=3.0, test=[w, w], epoch=1), syn_energy_uJ=10.0, sha='abc')
                        json.dump(r, open(fn, 'w'))


def build(f):
    t = tempfile.mkdtemp()
    plant(t, f)
    return t, S.build(t)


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


def edit(path, fn):
    r = json.load(open(path))
    fn(r)
    json.dump(r, open(path, 'w'))


def main():
    res, o = build({96: 1.0, 336: 0.985, 720: 0.96})
    A, G = o['A'], o['G']
    assert A['96']['verdict'] == 'no clear difference' and abs(A['96']['R']) < 1e-9, A['96']
    assert A['336']['verdict'] == 'better' and abs(A['336']['R'] + 1.5) < 1e-9 and A['336']['lower'] == 6 and A['336']['n'] == 6
    assert A['720']['verdict'] == 'better' and abs(A['720']['R'] + 4) < 1e-9 and A['720']['bar'] == 'pass', A['720']
    assert G['336']['verdict'] == 'grows' and G['720']['verdict'] == 'grows' and abs(G['720']['g'] + 4) < 1e-9
    assert o['claim'] == 'supported', o['claim']
    assert o['report']['both wd3, H96 + H720 (12 pairs)']['A']['720']['n'] == 12 and o['report']['both wd3, H96 + H720 (12 pairs)']['A']['720']['need'] == 8
    S.markdown(o)
    print('PASS plant 1: A(96) ncd, A(336) better -1.5 %, A(720) better -4 % pass, G grows, claim supported; 12-pair report needs 8')
    t2, o2 = build({96: 1.0, 336: 1.0, 720: 1.03})
    assert o2['A']['720']['verdict'] == 'worse' and o2['G']['720']['verdict'] == 'shrinks' and o2['claim'] == 'opposite', o2['claim']
    print('PASS plant 2: A(720) worse, G(720) shrinks, claim opposite')
    t3, o3 = build({96: 1.0, 336: 1.0, 720: 1.0})
    assert o3['claim'] == 'not supported', o3['claim']
    print('PASS plant 3: claim not supported')
    for t in (t2, t3):
        shutil.rmtree(t)
    one = lambda t, m='wo', L=720, ds='ETTh1', pl=720, s=42: S.src(t, m, L, ds, pl, s)   # noqa: E731
    expect_stop(res, lambda t: os.remove(one(t)), 'missing file')
    expect_stop(res, lambda t: edit(one(t), lambda r: r['wd3'].update(beta=10.0)), 'beta != 3')
    expect_stop(res, lambda t: edit(one(t, 'full'), lambda r: r['wd3'].update(test=[float('nan'), 0.4])), 'NaN')
    expect_stop(res, lambda t: edit(one(t), lambda r: r['head'].update(test=[0.9, 0.9])), 'trained head != logged')
    expect_stop(res, lambda t: edit(one(t, s=7), lambda r: r.update(dir=json.load(open(one(t)))['dir'])), 'run used twice')
    expect_stop(res, lambda t: edit(one(t, 'wo', 96, 'ETTm1', 720), lambda r: r.update(dir=r['dir'].replace(S.SUF['wo'], S.SUF['full']))),
                'w/o file points at a full-model run')
    expect_stop(res, lambda t: edit(one(t, 'full', 336), lambda r: r.update(seq_len=720)), 'seq_len mismatch')
    expect_stop(res, lambda t: edit(one(t, 'wo', 336, 'ETTm1', 96), lambda r: r.update(feat_dim=24 * 64)), 'token count mismatch')
    shutil.rmtree(res)
    print('ALL PASS')


if __name__ == '__main__':
    main()
