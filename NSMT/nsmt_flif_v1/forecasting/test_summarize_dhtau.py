"""MODI 2026-12-02 (dhtau): planted-answer test of summarize_dhtau.py on a scratch root (the real stored suites copied; the new suites
built from the stored pop LIF (나) rows with planted MSE / MAE / firing). Checks the verdicts of F1 and the G count, and that every
pre-registered stop condition stops (no verdict file written).  usage (forecasting folder): python test_summarize_dhtau.py <scratch dir>
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STORED = [('forecasting', s) for s in ('flif-v1-ett-nswap', 'flif-v1-ett-nswap-repro', 'flif-v1-ett-m1')] + \
         [('classification', s) for s in ('flif-v1-mitbih-nswap', 'flif-v1-mitbih-nswap-repro', 'flif-v1-mitbih-rd', 'flif-v1-mitbih-r1')]
N_OK = [0]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'test failed: {name}')
    N_OK[0] += 1


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def line(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items())


def setup(T):
    shutil.rmtree(T, ignore_errors=True)
    for task, s in STORED:
        os.makedirs(os.path.join(T, task, 'results', s))
        shutil.copy(os.path.join(ROOT, task, 'results', s, 'raw.txt'), os.path.join(T, task, 'results', s, 'raw.txt'))
    pop = [kv(l) for l in open(os.path.join(ROOT, 'forecasting', 'results', 'flif-v1-ett-m1', 'raw.txt'))
           if l.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in l and ' patch=32 ' in l and 'head=' not in l]
    dh = [kv(l) for l in open(os.path.join(ROOT, 'forecasting', 'results', 'flif-v1-ett-nswap', 'raw.txt'))
          if l.startswith('RESULT') and ' cond=rd_dh_memd ' in l and ' ds=ETTh1 pl=96 ' in l and ' seed=42 ' in l]
    ok(f'stored rows: pop LIF (나) p32 {len(pop)} (12), DH ETTh1 H96 42 {len(dh)} (1)', len(pop) == 12 and len(dh) == 1)
    return pop, dh[0]


def write(T, pop, dh, f_mse=1.0, d_mae=0.0, carry=12, edit=None, extra_lines=(), sha='aaaa', repro_edit=None):
    """new suites from the pop rows: mse x f_mse, mae - d_mae; firing: the first `carry` runs fire in input + layer 0."""
    d1 = os.path.join(T, 'forecasting', 'results', 'flif-v1-ett-dhtau'); d2 = d1 + '-repro'
    for d in (d1, d2):
        shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for f in ('flif-v1-dhtau-summary.md', 'flif-v1-dhtau-decision.json'):
        p = os.path.join(T, 'forecasting', 'results', f)
        if os.path.exists(p):
            os.remove(p)
    L = []
    for i, p in enumerate(pop):
        d = dict(p)
        d['cond'] = 'rd_dh_memd'
        d['mse'] = f'{float(p["mse"]) * f_mse:.6f}'; d['mae'] = f'{float(p["mae"]) - d_mae:.6f}'
        d['sha'] = sha
        run = os.path.join(T, 'runs', f'r{i}'); os.makedirs(os.path.join(run, 'log'), exist_ok=True)
        r0, r1 = (0.05, 0.004) if i < carry else (0.0, 0.0)
        open(os.path.join(run, 'log', 'neuron_energy.csv'), 'w').write(
            'module,kind,path,T,neurons_per_sample,rho\nencoding.emb_lif.neuron,lif,hippo,4,1,0.1\n'
            f'encoding_neo.layer,dh,neo,6,1,{r0}\ntime_block.Mem.0,dh,neo,6,1,{r1}\ntime_block.Mem.1,dh,neo,6,1,0.0\n')
        d['dir'] = run
        keys = list(d)
        d = {k: d[k] for k in keys[:keys.index('pe')]} | {'dhtau': 'taum'} | {k: d[k] for k in keys[keys.index('pe'):]}
        if edit:
            d = edit(i, d)
        if d is not None:
            L.append(line(d))
    open(os.path.join(d1, 'raw.txt'), 'w').write('\n'.join(L + list(extra_lines)) + '\n')
    r = dict(dh); r['sha'] = sha; r['time_s'] = '1'; r['dir'] = '/x'
    if repro_edit:
        r = repro_edit(r)
    open(os.path.join(d2, 'raw.txt'), 'w').write(line(r) + '\n')


def run(T):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_dhtau.py'), '--root', T], capture_output=True, text=True)
    dj = os.path.join(T, 'forecasting', 'results', 'flif-v1-dhtau-decision.json')
    return p.returncode, p.stdout + p.stderr, (json.load(open(dj)) if os.path.exists(dj) else None)


def main():
    T = sys.argv[1]
    pop, dh = setup(T)
    os.makedirs(os.path.join(T, 'forecasting', 'results'), exist_ok=True)
    # verdicts
    for f, dm, want_v, want_a in ((0.98, 0.002, 'better', 'pass'), (1.0, 0.0, 'no clear difference', 'below'),
                                  (1.02, -0.002, 'worse', 'below'), (0.995, 0.0, 'no clear difference', 'below')):
        write(T, pop, dh, f_mse=f, d_mae=dm)
        rc, out, dec = run(T)
        ok(f'F1 planted x{f} mae -{dm}: rc 0, verdict {want_v}, adoption {want_a}',
           rc == 0 and dec and dec['F1']['verdict'] == want_v and dec['F1']['adoption'] == want_a)
        if f == 0.98:
            ok(f'F1 x0.98: R = -2.00 % ({dec["F1"]["R"]:.4f}), 12 / 12 lower, energy 1.00x', abs(dec['F1']['R'] + 2) < 1e-3
               and dec['F1']['better_pairs'] == 12 and abs(dec['F1']['energy_x'] - 1) < 1e-9)
    for c, holds in ((12, True), (10, True), (9, False), (0, False)):
        write(T, pop, dh, carry=c)
        rc, out, dec = run(T)
        ok(f'G planted {c} / 12 carry -> holds {holds}', rc == 0 and dec['G']['carry'] == c and dec['G']['holds'] == holds)
    ok('G of the stored official DH runs = 1 / 12 (read from their neuron_energy.csv on 12-02: only ETTm1 H96 seed 42 fires in input + layer 0)', dec['G']['official_carry'] == 1)
    # stops
    stops = [('SKIP line', dict(extra_lines=['SKIP(rc=1, no result) ds=ETTh1 pl=96 cond=rd_dh_memd seed=42 out=x'])),
             ('11 rows', dict(edit=lambda i, d: None if i == 0 else d)),
             ('duplicate', dict(extra_lines=None)),
             ('dhtau missing', dict(edit=lambda i, d: {k: v for k, v in d.items() if k != 'dhtau'} if i == 3 else d)),
             ('dhtau br4-32', dict(edit=lambda i, d: dict(d, dhtau='br4-32') if i == 3 else d)),
             ('dhlr present', dict(edit=lambda i, d: dict(d, dhlr='0.01') if i == 3 else d)),
             ('taulr present', dict(edit=lambda i, d: dict(d, taulr='0.02') if i == 3 else d)),
             ('other cond', dict(edit=lambda i, d: dict(d, cond='rd_pop_lif_memd') if i == 3 else d)),
             ('patch 16', dict(edit=lambda i, d: dict(d, patch='16') if i == 3 else d)),
             ('pe 1', dict(edit=lambda i, d: dict(d, pe='1') if i == 3 else d)),
             ('NaN mse', dict(edit=lambda i, d: dict(d, mse='nan') if i == 3 else d)),
             ('two shas', dict(edit=lambda i, d: dict(d, sha='bbbb') if i == 3 else d)),
             ('repro sha differs', dict(repro_edit=lambda r: dict(r, sha='cccc'))),
             ('repro mse differs', dict(repro_edit=lambda r: dict(r, mse='0.1'))),
             ('repro with dhtau', dict(repro_edit=lambda r: dict(r, dhtau='taum'))),
             ('repro other seed', dict(repro_edit=lambda r: dict(r, seed='7'))),
             ('firing file missing a layer', dict(edit=lambda i, d: (open(os.path.join(d['dir'], 'log', 'neuron_energy.csv'), 'w').write(
                 'module,kind,path,T,neurons_per_sample,rho\nencoding_neo.layer,dh,neo,6,1,0.1\n'), d)[1] if i == 5 else d))]
    for name, kw in stops:
        if name == 'duplicate':
            write(T, pop, dh)
            p = os.path.join(T, 'forecasting', 'results', 'flif-v1-ett-dhtau', 'raw.txt')
            ls = open(p).read().splitlines(); ls.append(ls[0]); open(p, 'w').write('\n'.join(ls) + '\n')
        else:
            write(T, pop, dh, **kw)
        rc, out, dec = run(T)
        ok(f'stop: {name} (rc {rc}, no decision file; "{out.strip().splitlines()[-1][:90] if out.strip() else ""}")',
           rc != 0 and dec is None and 'STOP' in out)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
