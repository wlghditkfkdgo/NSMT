"""MODI 2026-11-29: planted tests of summarize_p32.py on a fake tree (copies of the real tuning / rd / r1 raw.txt plus a synthetic
flif-v1-ett-p32 raw.txt made from the tuned rows). Answers are planted; stop cases must stop. usage (forecasting folder): python test_p32.py
"""
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_p32 as SP  # noqa: E402

REAL = os.path.dirname(HERE)
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def tuned_rows():
    out = []
    for ln in open(os.path.join(REAL, 'forecasting', 'results', SP.TUNE, 'raw.txt')):
        if ln.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in ln and ' patch=32 ' in ln and ' emb=' not in ln and ' tl=' not in ln:
            out.append(ln.rstrip('\n'))
    assert len(out) == 12, len(out)
    return out


def kv(ln):
    return [t.split('=', 1) if '=' in t else [t, None] for t in ln.split()]


def make(ln, cond, f_mse=1., f_mae=1., d_mse=0., f_e=1., sha='abc1234', extra=None):
    out = []
    for k, v in kv(ln):
        if v is None:
            out.append(k); continue
        if k == 'cond':
            v = cond
        elif k == 'mse':
            v = f'{float(v) * f_mse + d_mse:.6f}'
        elif k == 'mae':
            v = f'{float(v) * f_mae + d_mse:.6f}'
        elif k == 'syn_energy_uJ':
            v = f'{float(v) * f_e:.6f}'
        elif k == 'sha':
            v = sha
        out.append(f'{k}={v}')
    if extra:
        out.insert(-1, extra)
    return ' '.join(out)


def tree(spec, order=True, lines_hook=None):
    """spec: {model: dict(f_mse, f_mae, d_mse, f_e)}; returns a fake root."""
    root = tempfile.mkdtemp(prefix='p32test_')
    for s in (SP.TUNE, 'flif-v1-ett-rd', 'flif-v1-ett-r1'):
        os.makedirs(os.path.join(root, 'forecasting', 'results', s))
        shutil.copy(os.path.join(REAL, 'forecasting', 'results', s, 'raw.txt'), os.path.join(root, 'forecasting', 'results', s, 'raw.txt'))
    lines = [make(ln, SP.NEW[m], **spec.get(m, {})) for m in SP.NEW for ln in tuned_rows()]
    if lines_hook:
        lines = lines_hook(lines)
    os.makedirs(os.path.join(root, 'forecasting', 'results', SP.SUITE))
    open(os.path.join(root, 'forecasting', 'results', SP.SUITE, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    if order:
        mods = {m: dict(body=[0.1] * 12, all=[20.] * 12, normal=[0.3] * 12, order_reading='barely relies') for m in ('tuned', 'untuned', 'aux32', 'sf32', 'nml32')}
        for m in ('tuned', 'untuned', 'aux32'):
            mods[m].update(neo=[0.1] * 12, memoff=[1.0] * 12, memory_reading='relies')
        json.dump(dict(models=mods, R=5, shas=['x']), open(os.path.join(root, 'forecasting', 'results', 'flif-v1-ett-p32-order.json'), 'w'))
    return root


def run(root, *extra):
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            return SP.main(['--root', root] + list(extra)), None
    except SystemExit as e:
        return None, str(e)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    d, e = run(tree({}))
    ok('t1 all equal: F1 no same-patch lead', d and d['F1_reading'] == 'no same-patch lead', str(e))
    ok('t1 G1 / G2 no gain shown, no F3 flag', d and d['G1_memory'] == 'no gain shown' and d['G2_order'] == 'no gain shown' and d['F3_flag'] is None)
    ok('t1 reliance copied', d and d['reliance']['tuned']['memory'] == 'relies' and d['reliance']['sf32']['memoff_mean'] is None)
    d, e = run(tree({'sf32': dict(f_mse=1.03, f_mae=1.03)}))
    c = d['comparisons']['F1'] if d else {}
    ok('t2 sf32 3 % worse: same-patch lead', d and d['F1_reading'] == 'same-patch lead' and c['verdict'] == 'better' and c['pos'] == 12, str(e))
    d, e = run(tree({'nml32': dict(f_mse=1.02, f_mae=1.02), 'nshuf32': dict(f_mse=0.98, f_mae=0.98)}))
    ok('t3 memoryless worse -> memory gain; shuffled better -> order loss', d and d['G1_memory'] == 'gain' and d['G2_order'] == 'loss', str(e))
    d, e = run(tree({'aux32': dict(d_mse=-0.002)}))
    ok('t4 aux32 lower by 0.002 -> F3 flag', d and d['F3_flag'] is not None and d['comparisons']['F3']['adoption'] == 'pass', str(e))
    d, e = run(tree({'sf32': dict(f_mse=1.03, f_mae=1.03, f_e=0.5)}))
    ok('t5 tuned 2x the energy of sf32 -> energy over -> no same-patch lead',
       d and d['comparisons']['F1']['adoption'] == 'energy over' and d['F1_reading'] == 'no same-patch lead', str(e))
    d, e = run(tree({}))
    ok('t6 SpikF threshold of tuned = the tuning decision (passed)', d and d['spikf']['tuned']['user_threshold'] is True, str(e))
    stops = {
        'missing row': lambda L: L[1:],
        'duplicate row': lambda L: L + [L[0]],
        'unexpected cond': lambda L: L + [L[0].replace('cond=spkall_lif', 'cond=spkall_flif')],
        'patch 16 row': lambda L: [L[0].replace(' patch=32 ', ' patch=16 ')] + L[1:],
        'SKIP line': lambda L: L + ['SKIP(rc=1, no result) ds=ETTh2 pl=96 cond=spkall_lif seed=42 out=x'],
        'two shas': lambda L: [L[0].replace('sha=abc1234', 'sha=def5678')] + L[1:],
        'NaN mse': lambda L: [L[0].replace(L[0].split(' mse=')[1].split()[0], 'nan', 1)] + L[1:],
        'lr override': lambda L: [L[0].replace(' wdx=1 ', ' lr=0.001 wdx=1 ')] + L[1:],
    }
    for nm, hook in stops.items():
        d, e = run(tree({}, lines_hook=hook))
        ok(f'stop: {nm}', d is None and e is not None and e.startswith('STOP'), str(e)[:120])
    d, e = run(tree({}, order=False))
    ok('stop: order json missing', d is None and e is not None and 'missing' in e, str(e)[:120])
    d, e = run(tree({}, order=False), '--no-order')
    ok('--no-order runs without the json', d is not None and 'reliance' not in d, str(e))
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
