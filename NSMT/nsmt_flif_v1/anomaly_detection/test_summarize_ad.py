"""MODI 2026-12-02 (AD batch): planted-answer test of summarize_ad.py on a scratch root: synthetic RESULT rows with planted AUC-PR /
PA-F1 / variant values; checks the A1 / A2 verdicts and that every pre-registered stop condition stops without writing a decision file.
usage (anomaly_detection folder): python test_summarize_ad.py <scratch dir>
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_ad as S   # noqa: E402

N_OK = [0]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'test failed: {name}')
    N_OK[0] += 1


def row(ds, c, s, aucpr=0.3, pa=0.8, zero_drop=0.0, mem_drop=0.0, shuf_drop=0.0, fchg=0.5, energy=10.0, **over):
    d = dict(exp='nsmt_flif_v1_ad', ds=ds, cond=c, seed=s, ar=S.AR[ds], epochs='10', patience='3', reliance='1', tokens=S.TOKENS[ds],
             val_mse_best='0.1', best_epoch='3', epochs_run='7', aucpr=aucpr, aucroc=0.7, thr=1.0, raw_p=0.2, raw_r=0.2, raw_f1=0.2,
             pa_p=0.8, pa_r=0.8, pa_f1=pa, n_points=1000, anomaly_frac=0.1,
             memoff_aucpr=aucpr - mem_drop, memoff_aucroc=0.7, memoff_dmax=0.1, memoff_fchg=fchg,
             neoshuf_aucpr=aucpr - shuf_drop, neoshuf_aucroc=0.7, neoshuf_dmax=0.1, neoshuf_fchg=fchg,
             neozero_aucpr=aucpr - zero_drop, neozero_aucroc=0.7, neozero_dmax=0.1, neozero_fchg=fchg,
             syn_energy_uJ=energy, rho_neo=0.01, rho_hippo=0.01, check='ok', params=1000, time_s=100, pe='0', wdx='1', sha='aaaa', dir='/x')
    d.update(over)
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items())


def write(T, lines):
    d = os.path.join(T, 'anomaly_detection', 'results', S.SUITE)
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for f in ('flif-v1-ad-summary.md', 'flif-v1-ad-decision.json'):
        p = os.path.join(T, 'anomaly_detection', 'results', f)
        if os.path.exists(p):
            os.remove(p)
    open(os.path.join(d, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')


def run(T):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_ad.py'), '--root', T], capture_output=True, text=True)
    dj = os.path.join(T, 'anomaly_detection', 'results', 'flif-v1-ad-decision.json')
    return p.returncode, p.stdout + p.stderr, (json.load(open(dj)) if os.path.exists(dj) else None)


def suite(aux_d=0.0, aux_pa=0.0, n_pos=12, aux_energy=10.0, var=None, edit=None):
    """24 rows; aux = base + aux_d in the first n_pos pairs and base - 0.001 in the rest."""
    L = []
    i = 0
    for ds in S.DSS:
        for s in S.SEEDS:
            kw = var or {}
            L.append(row(ds, S.BASE, s, **kw))
            dd = aux_d if i < n_pos else -0.001
            L.append(row(ds, S.AUX, s, aucpr=0.3 + dd, pa=0.8 + aux_pa, energy=aux_energy, **kw))
            i += 1
    return [edit(j, l) for j, l in enumerate(L)] if edit else L


def main():
    T = sys.argv[1]
    shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
    cases = [(dict(aux_d=0.02), 'better', 'pass'), (dict(aux_d=-0.02), 'worse', 'below'), (dict(aux_d=0.002), 'no clear difference', 'pass'),
             (dict(aux_d=0.0005), 'no clear difference', 'below'), (dict(aux_d=0.02, n_pos=7), 'no clear difference', 'pass'),
             (dict(aux_d=0.002, aux_energy=16.0), 'no clear difference', 'below')]
    for kw, v, adopt in cases:
        write(T, suite(**kw))
        rc, out, dec = run(T)
        ok(f'A1 AUC-PR planted {kw}: rc 0, {v}, adoption {adopt}', rc == 0 and dec and dec['A1']['aucpr']['verdict'] == v
           and dec['A1']['aucpr']['adoption'] == adopt)
    write(T, suite(aux_d=0.0, aux_pa=-0.03))
    rc, out, dec = run(T)
    ok('A1 PA-F1 planted -3 %p: worse (AUC-PR no clear difference)', rc == 0 and dec['A1']['pa_f1']['verdict'] == 'worse'
       and dec['A1']['aucpr']['verdict'] == 'no clear difference')
    for var, want in ((dict(zero_drop=0.01), ('neozero', 'relies')), (dict(mem_drop=-0.01), ('memoff', 'reversed')),
                      (dict(shuf_drop=0.004), ('neoshuf', 'no clear reliance'))):
        write(T, suite(var=var))
        rc, out, dec = run(T)
        ok(f'A2 planted {var}: {want}', rc == 0 and all(dec['A2'][c][want[0]]['reading'] == want[1] for c in S.CONDS))
    write(T, suite(var=dict(fchg=0.0)))
    rc, out, dec = run(T)
    ok('A2 fchg 0 everywhere: changed runs 0 / 12', rc == 0 and dec['A2'][S.BASE]['neozero']['changed_runs'] == 0)
    base = suite()
    stops = [('SKIP line', base + ['SKIP(rc=1, no result) ds=SMD cond=rd_pop_lif_memd seed=42 out=x']),
             ('23 rows', base[1:]), ('duplicate', base + [base[0]]),
             ('two shas', [l.replace('sha=aaaa', 'sha=bbbb') if j == 5 else l for j, l in enumerate(base)]),
             ('epochs 1', [l.replace('epochs=10', 'epochs=1') if j == 3 else l for j, l in enumerate(base)]),
             ('reliance 0', [l.replace('reliance=1', 'reliance=0') if j == 3 else l for j, l in enumerate(base)]),
             ('tokens wrong', [l.replace('tokens=25', 'tokens=6') if j == 0 else l for j, l in enumerate(base)]),
             ('ar wrong', [l.replace('ar=0.5', 'ar=1') if j == 0 else l for j, l in enumerate(base)]),
             ('check FAIL', [l.replace('check=ok', 'check=FAIL') if j == 7 else l for j, l in enumerate(base)]),
             ('NaN aucpr', [l.replace(' aucpr=0.3 ', ' aucpr=nan ') if j == 9 else l for j, l in enumerate(base)]),
             ('missing neozero', [l.replace(' neozero_fchg=0.5', '') if j == 11 else l for j, l in enumerate(base)]),
             ('other cond', [l.replace('cond=rd_pop_lif_memd_acc', 'cond=rd_pop_lif_memd_nml') if j == 1 else l for j, l in enumerate(base)]),
             ('other dataset', [l.replace('ds=SMD', 'ds=SWaT') if j == 0 else l for j, l in enumerate(base)]),
             ('pe 1', [l.replace('pe=0', 'pe=1') if j == 2 else l for j, l in enumerate(base)])]
    for name, lines in stops:
        write(T, lines)
        rc, out, dec = run(T)
        last = out.strip().splitlines()[-1][:90] if out.strip() else ''
        ok(f'stop: {name} (rc {rc}, no decision file; "{last}")', rc != 0 and dec is None and 'STOP' in out)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
