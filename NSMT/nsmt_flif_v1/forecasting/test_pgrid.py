"""MODI 2026-11-29: planted tests of summarize_pgrid.py on a fake tree: copies of the real rd / memdtune / r1 raw.txt, a synthetic
flif-v1-ett-p32 (Spikformer(DE) patch 32 rows) and a synthetic flif-v1-ett-pgrid made from the tuned patch-32 rows with planted values.
usage (forecasting folder, or with summarize_pgrid.py next to it): python test_pgrid.py [--real <nsmt_flif_v1 dir>]
"""
import argparse
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def toks(ln):
    return [t.split('=', 1) if '=' in t else [t, None] for t in ln.split()]


def edit(ln, **kw):
    """set / replace key=value tokens; patch / stride inserted before pe=; keys with value None removed."""
    out, seen = [], set()
    for k, v in toks(ln):
        if v is None:
            out.append(k); continue
        if k in kw:
            seen.add(k)
            if kw[k] is None:
                continue
            v = kw[k]
        out.append(f'{k}={v}')
    for k, v in kw.items():
        if k not in seen and v is not None:
            i = next(i for i, t in enumerate(out) if t.startswith('pe='))
            out.insert(i, f'{k}={v}')
    return ' '.join(out)


def tuned_rows(real):
    return [ln.rstrip('\n') for ln in open(os.path.join(real, 'forecasting', 'results', 'flif-v1-ett-memdtune', 'raw.txt'))
            if ln.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in ln and ' patch=32 ' in ln and ' emb=' not in ln and ' tl=' not in ln]


def ref_val(real):
    out = {}
    for ln in open(os.path.join(real, 'forecasting', 'results', 'flif-v1-ett-rd', 'raw.txt')):
        if ln.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in ln:
            d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
            out[(d['ds'], d['pl'], d['seed'])] = (float(d['val_loss_best']), float(d['mse']), float(d['mae']))
    return out


def tree(SP, real, val_f, test_d=None, sf_points=None, hook=None, sha='abc1234'):
    """val_f: {grid point: factor on the reference val loss} (default 1.01); test_d: {grid point: mse / mae offset vs the current
    (32, 16) row}; sf_points: {ds: point} Spikformer(DE) rows to add to the grid suite."""
    root = tempfile.mkdtemp(prefix='pgridtest_')
    for s in ('flif-v1-ett-rd', 'flif-v1-ett-memdtune', 'flif-v1-ett-r1'):
        os.makedirs(os.path.join(root, 'forecasting', 'results', s))
        shutil.copy(os.path.join(real, 'forecasting', 'results', s, 'raw.txt'), os.path.join(root, 'forecasting', 'results', s, 'raw.txt'))
    T = tuned_rows(real); RV = ref_val(real)
    os.makedirs(os.path.join(root, 'forecasting', 'results', SP.P32))
    open(os.path.join(root, 'forecasting', 'results', SP.P32, 'raw.txt'), 'w').write(
        '\n'.join(edit(ln, cond='spkall_lif', sha='p32sha0') for ln in T) + '\n')
    L = []
    for g in SP.NEW:
        for ln in T:
            d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
            v = RV[(d['ds'], d['pl'], d['seed'])][0] * val_f.get(g, 1.01)
            off = (test_d or {}).get(g, 0.)
            L.append(edit(ln, patch=str(g[0]), stride=(None if g[1] * 2 == g[0] else str(g[1])), val_loss_best=f'{v:.6f}',
                          best_epoch_val_epochs=f'1:{v:.6f}:12:1/1', mse=f'{float(d["mse"]) + off:.6f}', mae=f'{float(d["mae"]) + off:.6f}', sha=sha))
    for ds, g in (sf_points or {}).items():
        for ln in T:
            if f' ds={ds} ' in ln:
                L.append(edit(ln, cond='spkall_lif', patch=str(g[0]), stride=(None if g[1] * 2 == g[0] else str(g[1])), sha=sha))
    if hook:
        L = hook(L)
    os.makedirs(os.path.join(root, 'forecasting', 'results', SP.SUITE))
    open(os.path.join(root, 'forecasting', 'results', SP.SUITE, 'raw.txt'), 'w').write('\n'.join(L) + '\n')
    return root


def run(SP, root, *args):
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            return SP.main(['--root', root] + list(args)), None
    except SystemExit as e:
        return None, str(e)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--real', default=os.path.dirname(HERE)); ag = ap.parse_args()
    import summarize_pgrid as SP
    q = os.path.join(tempfile.mkdtemp(), 'q.txt')
    # t1: (24, 12) best on validation for both datasets -> 12 Spikformer(DE) queue lines; test lower by 0.002 -> replaces P32 S16
    g = (24, 12)
    root = tree(SP, ag.real, {g: 0.98})
    d, e = run(SP, root, '--stage', 'select', '--queue', q)
    lines = open(q).read().splitlines() if d else []
    ok('t1 select: chosen P24 S12 on both', d and all(tuple(d['select'][x]['chosen']) == g for x in SP.DSS), str(e))
    ok('t1 queue: 12 Spikformer(DE) lines at PATCH=24, no STRIDE', len(lines) == 12 and all('COND=spkall_lif' in x and 'PATCH=24 bash' in x for x in lines), str(lines[:1]))
    shutil.rmtree(root)
    root = tree(SP, ag.real, {g: 0.98}, test_d={g: -0.002}, sf_points={'ETTm2': g, 'ETTh2': g})
    run(SP, root, '--stage', 'select', '--queue', q) if False else None
    sel_root = root
    json.dump(dict(select=d['select'], sf_needed=d['sf_needed'], shas=d['shas']), open(os.path.join(root, 'forecasting', 'results', SP.SUITE, 'select.json'), 'w'))
    d2, e = run(SP, root, '--stage', 'final')
    ok('t1 final: replaces P32 S16 (margins 0.002)', d2 and d2['final'] == {'ETTm2': [24, 12], 'ETTh2': [24, 12]} and d2['T']['adoption'] == 'pass', str(e))
    ok('t1 final: Spikformer(DE) same-setting comparison present', d2 and 'verdict' in d2['same_setting_spikformer'], str(e))
    shutil.rmtree(sel_root)
    # t2: small test gain -> P32 S16 stays
    root = tree(SP, ag.real, {g: 0.98}, test_d={g: -0.0005}, sf_points={'ETTm2': g, 'ETTh2': g})
    json.dump(dict(select=d['select'], sf_needed=d['sf_needed'], shas=d['shas']), open(os.path.join(root, 'forecasting', 'results', SP.SUITE, 'select.json'), 'w'))
    d2, e = run(SP, root, '--stage', 'final')
    ok('t2 small gain: P32 S16 stays', d2 and d2['final'] == {'ETTm2': [32, 16], 'ETTh2': [32, 16]} and d2['T']['adoption'] == 'below', str(e))
    shutil.rmtree(root)
    # t3: every new point worse -> the real (32, 16) wins on validation -> no queue, no change
    root = tree(SP, ag.real, {})
    d3, e = run(SP, root, '--stage', 'select', '--queue', q)
    ok('t3 select: P32 S16 chosen, empty queue', d3 and all(tuple(d3['select'][x]['chosen']) == (32, 16) for x in SP.DSS) and open(q).read() == '', str(e))
    d4, e = run(SP, root, '--stage', 'final')
    ok('t3 final: no change', d4 and d4['decision'].startswith('no change') and d4['T']['adoption'] == 'same setting', str(e))
    ok('t3 tokens: P32 S16 = 6, P8 S2 = 46, P48 S48 = 3', SP.ntok((32, 16)) == 6 and SP.ntok((8, 2)) == 46 and SP.ntok((48, 48)) == 3)
    shutil.rmtree(root)
    # t4: a stride point (P16 S4) chosen -> queue with STRIDE=4
    root = tree(SP, ag.real, {(16, 4): 0.97})
    d5, e = run(SP, root, '--stage', 'select', '--queue', q)
    lines = open(q).read().splitlines() if d5 else []
    ok('t4 stride point chosen -> PATCH=16 STRIDE=4 lines', len(lines) == 12 and all('PATCH=16 STRIDE=4 bash' in x for x in lines), str(e or lines[:1]))
    shutil.rmtree(root)
    stops = {
        'missing row': lambda L: L[1:],
        'duplicate row': lambda L: L + [L[0]],
        'unexpected cond': lambda L: L + [L[0].replace('cond=rd_pop_lif_memd', 'cond=rd_pop_lif_memd_acc')],
        'stride = patch / 2 explicit': lambda L: L + [edit(L[0], patch='12', stride='6')],
        'lr override': lambda L: [L[0].replace(' wdx=1 ', ' lr=0.001 wdx=1 ')] + L[1:],
        'SKIP line': lambda L: L + ['SKIP(rc=1, no result) ds=ETTh2 pl=96 cond=rd_pop_lif_memd seed=42 out=x'],
        'two shas': lambda L: [L[0].replace('sha=abc1234', 'sha=def5678')] + L[1:],
        'Spikformer(DE) row before selection': lambda L: L + [edit(L[0], cond='spkall_lif')],
        'val mismatch with best_epoch': lambda L: [L[0].replace('best_epoch_val_epochs=1:', 'best_epoch_val_epochs=1:9')] + L[1:],
    }
    for nm, hook in stops.items():
        root = tree(SP, ag.real, {}, hook=hook)
        d6, e = run(SP, root, '--stage', 'select', '--queue', q)
        ok(f'stop: {nm}', d6 is None and e is not None and e.startswith('STOP'), str(e)[:110])
        shutil.rmtree(root)
    root = tree(SP, ag.real, {g: 0.98}, sf_points={'ETTm2': g, 'ETTh2': g})
    sel = dict(d['select']); sel = json.loads(json.dumps(sel)); sel['ETTh2']['chosen'] = [48, 24]
    json.dump(dict(select=sel, sf_needed=d['sf_needed'], shas=d['shas']), open(os.path.join(root, 'forecasting', 'results', SP.SUITE, 'select.json'), 'w'))
    d7, e = run(SP, root, '--stage', 'final')
    ok('stop: select.json tampered', d7 is None and e is not None and 'differs' in e, str(e)[:110])
    shutil.rmtree(root)
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
