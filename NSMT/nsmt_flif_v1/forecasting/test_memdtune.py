"""MODI 2026-11-29 (ETT tuning, plan 1-snuggly-galaxy.md step 5.3): planted-answer and stop-case tests of select_memdtune.py and
summarize_memdtune.py on a fake nsmt_flif_v1 tree (the real flif-v1-ett-rd / -r1 raw.txt copied, a synthetic tuning raw.txt). The current
setting rows are the real rd rows; a tuning row = the same (dataset, horizon, seed) current row with val_loss_best x (1 + dv) and
test MSE / MAE x (1 + dt). Also checks that every config any stage could run gets its own stdout name and run folder.
usage (forecasting folder): python test_summarize_memdtune.py <scratch dir>
"""
import contextlib
import io
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import select_memdtune as ST  # noqa: E402
import summarize_memdtune as SU  # noqa: E402

T = sys.argv[1]
ROOT = os.path.join(T, 'root')
RES = os.path.join(ROOT, 'forecasting', 'results')
REAL = os.path.join(HERE, 'results')
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def fresh():
    shutil.rmtree(ROOT, ignore_errors=True)
    for s in ('flif-v1-ett-rd', 'flif-v1-ett-r1'):
        os.makedirs(os.path.join(RES, s)); shutil.copy(os.path.join(REAL, s, 'raw.txt'), os.path.join(RES, s, 'raw.txt'))
    os.makedirs(os.path.join(RES, ST.SUITE))


def base_rows():
    B = {}
    for ln in open(os.path.join(REAL, 'flif-v1-ett-rd', 'raw.txt')):
        if ln.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in ln:
            r = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
            B[(r['ds'], r['pl'], r['seed'])] = (ln.rstrip('\n'), r)
    return B


BASE = base_rows()


def row(ds, key, pl, s, dv, dt, sha='abc1234', **over):
    ln, r = BASE[(ds, pl, s)]
    c = ST.full(ds, key)
    f = ln.split()
    out = []
    for t in f:
        k, _, v = t.partition('=')
        if k == 'val_loss_best':
            t = f'val_loss_best={float(v) * (1 + dv):.6f}'
        elif k == 'best_epoch_val_epochs':
            p = v.split(':'); p[1] = f'{float(p[1]) * (1 + dv):.6f}'; t = 'best_epoch_val_epochs=' + ':'.join(p)
        elif k in ('mse', 'mae'):
            t = f'{k}={float(v) * (1 + dt):.6f}'
        elif k == 'sha':
            t = f'sha={sha}'
        elif k == 'dir':
            d = v.replace(f'+patch_size+{ST.DEF[ds]["patch"]}+time_num_layers+{ST.DEF[ds]["tl"]}+embed_dim+{ST.DEF[ds]["emb"]}+',
                          f'+patch_size+{c["patch"]}+time_num_layers+{c["tl"]}+embed_dim+{c["emb"]}+')
            d = d.replace(f'+lr+{ST.DEF[ds]["lr"]}+', f'+lr+{c["lr"]}+')
            t = 'dir=' + d
        if k in over:
            t = f'{k}={over[k]}'
        out.append(t)
    extra = ' '.join(f'{a}={v}' for a, v in key)
    return ' '.join(out[:-2] + ([extra] if extra else []) + out[-2:])


# planted validation / test changes, scenario A (ETTh2: emb 128 and patch 16 win and extend, tl 2 wins; 2a: patch 32 better, emb 256
# worse; combination wins; ETTm2: nothing wins)
DV1 = {'ETTh2': {('lr', '0.00025'): .005, ('lr', '0.001'): .002, ('emb', '32'): .003, ('emb', '128'): -.008, ('patch', '4'): .01,
                 ('patch', '16'): -.004, ('tl', '2'): -.002, ('tl', '3'): .001},
       'ETTm2': {('lr', '0.00025'): .004, ('lr', '0.001'): .001, ('emb', '32'): .002, ('emb', '128'): .003, ('patch', '4'): .02,
                 ('patch', '16'): .001, ('tl', '1'): .001, ('tl', '3'): .002}}
DV2 = {('emb', '256'): -.005, ('patch', '32'): -.009}
COMBO = (('emb', '128'), ('patch', '32'), ('tl', '2'))


def write(lines, name='raw.txt'):
    open(os.path.join(RES, ST.SUITE, name), 'w').write(''.join(l + '\n' for l in lines))


def stage_rows(dt_combo=-.001, dt=0.0):
    s1 = [row(d, ((a, v),), pl, s, dv, dt) for d in ST.DSS for (a, v), dv in DV1[d].items() for pl in ST.PLS for s in ST.SEEDS]
    s2 = [row('ETTh2', ((a, v),), pl, s, dv, dt) for (a, v), dv in DV2.items() for pl in ST.PLS for s in ST.SEEDS]
    s3 = [row('ETTh2', COMBO, pl, s, -.015, dt_combo) for pl in ST.PLS for s in ST.SEEDS]
    return s1, s2, s3


def run(stage, q=None):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ST.main(['--stage', stage, '--root', ROOT] + (['--queue', q] if q else []))
    return buf.getvalue()


def stops(fn):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn()
    except SystemExit as e:
        return str(e).startswith('STOP')
    return False


def main():
    os.makedirs(T, exist_ok=True)
    # 0. the search patterns match the real rows: the current setting loads (12 rows, dir patterns, sha) on the real tree
    V, _ = ST.load(os.path.dirname(HERE), {}, strict=True)
    ok('t0 real current-setting rows load', len(V) == 12)
    # 1-4. scenario A
    fresh(); s1, s2, s3 = stage_rows()
    write(s1); q2a, q2b = os.path.join(T, 'q2a.txt'), os.path.join(T, 'q2b.txt')
    run('1', q2a); j1 = json.load(open(os.path.join(RES, ST.SUITE, 'select_1.json')))
    w = {d: {a: j1['stage1'][d][a]['winner'] for a in ST.AXES} for d in ST.DSS}
    ok('t1 stage-1 winners', w == {'ETTh2': {'lr': None, 'emb': '128', 'patch': '16', 'tl': '2'},
                                   'ETTm2': {'lr': None, 'emb': None, 'patch': None, 'tl': None}}, str(w))
    q = open(q2a).read().splitlines()
    ok('t2 2a queue = ETTh2 emb 256 and patch 32, 6 runs each', len(q) == 12 and sum('EMB=256' in l for l in q) == 6
       and sum('PATCH=32' in l for l in q) == 6 and all(' ETTh2 ' in l for l in q), f'{len(q)} lines')
    write(s1 + s2); run('2a', q2b); j2 = json.load(open(os.path.join(RES, ST.SUITE, 'select_2a.json')))
    q = open(q2b).read().splitlines()
    ok('t3 2b = combination emb 128 + patch 32 + layers 2 (ETTh2 only)', j2['stage2a']['ETTh2']['combo'] == ST.name(COMBO)
       and j2['stage2a']['ETTm2']['combo'] is None and len(q) == 6 and all('EMB=128 PATCH=32 TL=2' in l for l in q), str(j2['stage2a']))
    write(s1 + s2 + s3); run('final'); jf = json.load(open(os.path.join(RES, ST.SUITE, 'select_final.json')))
    ok('t4 final: ETTh2 combination, ETTm2 current', jf['final']['ETTh2']['chosen_name'] == ST.name(COMBO)
       and jf['final']['ETTm2']['chosen_name'] == 'current')
    with contextlib.redirect_stdout(io.StringIO()):
        SU.main(['--root', ROOT])
    d = json.load(open(os.path.join(RES, ST.SUITE, 'decision.json')))
    ok('t5 small test gain: not passed -> pop LIF (나)+aux', d['user_rule']['passed'] is False and d['user_rule']['base_model'].startswith('pop LIF (나)+aux'),
       f"{d['user_rule']['tuned_mse']:.5f} / {d['user_rule']['tuned_mae']:.5f}")
    # 6. scenario B: a large planted test gain on the ETTh2 combination passes the rule
    fresh(); s1, s2, s3 = stage_rows(dt_combo=-.06); write(s1 + s2 + s3)
    with contextlib.redirect_stdout(io.StringIO()):
        SU.main(['--root', ROOT])
    d = json.load(open(os.path.join(RES, ST.SUITE, 'decision.json')))
    ok('t6 large test gain: passed -> tuned pop LIF (나)', d['user_rule']['passed'] is True,
       f"{d['user_rule']['tuned_mse']:.5f} / {d['user_rule']['tuned_mae']:.5f} vs {d['user_rule']['threshold_mse']:.4f} / {d['user_rule']['threshold_mae']:.4f}")
    ok('t7 T: -6 % on the 6 ETTh2 pairs only = R -3 % with 6/12 lower -> "no clear difference" (rule needs 8/12)',
       d['T']['verdict'] == 'no clear difference' and d['T']['pos'] == 6 and abs(d['T']['stat'] + 3.) < 0.01, f"{d['T']['stat']:.3f} {d['T']['pos']}")
    # 8. stop cases
    cases = {
        'missing row': lambda L: L[1:],
        'duplicate row': lambda L: L + [L[0]],
        'NaN validation': lambda L: [L[0].replace('val_loss_best=', 'val_loss_best=nan x=')] + L[1:],
        'SKIP line': lambda L: L + ['SKIP(rc=1, no result) ds=ETTh2 pl=96 cond=rd_pop_lif_memd seed=42 out=x'],
        'unexpected row': lambda L: L + [row('ETTh2', (('emb', '512'),), '96', '42', 0, 0)],
        'two code versions': lambda L: [L[0].replace('sha=abc1234', 'sha=def5678')] + L[1:],
        'settings (vpe 1)': lambda L: [L[0].replace(' vpe=4 ', ' vpe=1 ')] + L[1:],
        'run folder without the patch': lambda L: [L[0].replace('+patch_size+', '+patch_sizeX+')] + L[1:],
    }
    for nm, f in cases.items():
        fresh(); s1, _, _ = stage_rows(); write(f(s1))
        ok(f's {nm} stops', stops(lambda: run('1', q2a)))
    fresh(); s1, _, _ = stage_rows(); write(s1)
    p = os.path.join(RES, 'flif-v1-ett-rd', 'raw.txt'); L = open(p).read().splitlines()
    i = next(k for k, l in enumerate(L) if ' cond=rd_pop_lif_memd ' in l); open(p, 'w').write('\n'.join(L[:i] + L[i + 1:]) + '\n')
    ok('s current setting short stops', stops(lambda: run('1', q2a)))
    fresh(); s1, s2, s3 = stage_rows(); write(s1); run('1', q2a)
    f = os.path.join(RES, ST.SUITE, 'select_1.json'); j = json.load(open(f)); j['stage1']['ETTh2']['emb']['winner'] = '32'; json.dump(j, open(f, 'w'))
    write(s1 + s2); ok('s altered select_1.json stops', stops(lambda: run('2a', q2b)))
    # 9. outputs: every config any stage could run has its own stdout name and run folder (runner naming: TX = _e _p _tl, then _lr)
    seen_out, seen_dir = set(), set()
    n = 0
    for d, keys in ST.possible_configs().items():
        for k in keys:
            c = dict(k)
            tx = ''.join(f'_{p}{c[a]}' for a, p in (('emb', 'e'), ('patch', 'p'), ('tl', 'tl')) if a in c)
            for pl in ST.PLS:
                for s in ST.SEEDS:
                    n += 1
                    seen_out.add(f'ett_{d}_p{pl}_{ST.COND}{tx}{"_lr" + c["lr"] if "lr" in c else ""}_seed{s}')
                    seen_dir.add((d, pl, f'{ST.COND}{tx}', s, ST.full(d, k)['lr']))
    ok('t9 distinct stdout names and run folders over every possible config', len(seen_out) == n and len(seen_dir) == n, f'{n} runs')
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
