"""MODI 2026-12-03 (AD, Spikformer(DE) PE off): planted-answer test of summarize_adsf.py on a scratch root. The stored suite flif-v1-ad
and the reference JSON files are copied; the Spikformer(DE) suite is built from the stored pop LIF (나) rows (cond spkall_lif, reliance 0,
no Neocortex variant fields) with planted AUC-PR / PA-F1 / energy; the reproduction suite is a copy of the stored SMD pop LIF (나) seed 42
row with a new sha / time / dir; the epoch-cap pilot suite = the SMD rows of the three models at cap 10 with epochs 100 and a planted
shift. Checks S1 / S2 verdicts, the bar, the gate, the pilot readings and every stop condition (no decision file written).
usage (anomaly_detection folder): python test_summarize_adsf.py <scratch dir> [--src <results folder>]
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_adsf as SS   # noqa: E402

N_OK = [0]
K1, K2 = 'S1 pop LIF (나) - Spikformer(DE)', 'S2 pop LIF (나) + aux - Spikformer(DE)'


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'test failed: {name}')
    N_OK[0] += 1


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def line(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items())


def stored(src):
    return {(d['ds'], d['cond'], d['seed']): (d, l) for d, l in ((kv(l), l) for l in open(os.path.join(src, 'flif-v1-ad', 'raw.txt'))
                                                                 if l.startswith('RESULT'))}


def write(T, src, dpr=0.0, dpa=0.0, ex=1.0, edit=None, extra=(), repro_edit=None, sha='aaaa', dpil=0.0, pil_edit=None):
    """Spikformer(DE) row = pop LIF (나) row with aucpr - dpr, pa_f1 - dpa, energy / ex (so d = pop - SF = +dpr / +dpa, energy x = ex)."""
    R = os.path.join(T, 'anomaly_detection', 'results')
    for f in ('flif-v1-adsf-summary.md', 'flif-v1-adsf-decision.json'):
        if os.path.exists(os.path.join(R, f)):
            os.remove(os.path.join(R, f))
    ST = stored(src)
    L = []
    for ds in SS.DSS:
        for s in SS.SEEDS:
            d = {k: v for k, v in ST[(ds, SS.BASE, s)][0].items() if not k.split('_')[0] in ('memoff', 'neoshuf', 'neozero')}
            d['cond'], d['reliance'], d['sha'] = SS.SF, '0', sha
            d['aucpr'] = f"{float(d['aucpr']) - dpr:.6f}"; d['pa_f1'] = f"{float(d['pa_f1']) - dpa:.6f}"
            d['syn_energy_uJ'] = f"{float(d['syn_energy_uJ']) / ex:.6f}"
            if edit:
                d = edit(ds, s, d)
            if d is not None:
                L.append(line(d))
    d1 = os.path.join(R, SS.SE); shutil.rmtree(d1, ignore_errors=True); os.makedirs(d1)
    open(os.path.join(d1, 'raw.txt'), 'w').write('\n'.join(L + list(extra)) + '\n')
    rp = []
    d = dict(ST[('SMD', SS.BASE, '42')][0]); d['sha'], d['time_s'], d['dir'] = sha, '1', '/x'
    if repro_edit:
        d = repro_edit(d)
    if d is not None:
        rp.append(line(d))
    d2 = os.path.join(R, SS.SER); shutil.rmtree(d2, ignore_errors=True); os.makedirs(d2)
    open(os.path.join(d2, 'raw.txt'), 'w').write('\n'.join(rp) + '\n')
    pl = []                                                            # pilot: cap-10 SMD rows + dpil on AUC-PR / PA-F1, epochs 100
    sf_smd = {kv(l)['seed']: kv(l) for l in L if ' ds=SMD ' in l}
    for c in (SS.BASE, SS.AUX, SS.SF):
        for s in SS.SEEDS:
            d = dict(sf_smd[s]) if c == SS.SF else dict(ST[('SMD', c, s)][0])
            d['epochs'], d['sha'] = '100', sha
            d['aucpr'] = f"{float(d['aucpr']) + dpil:.6f}"; d['pa_f1'] = f"{float(d['pa_f1']) + dpil:.6f}"
            if pil_edit:
                d = pil_edit(c, s, d)
            if d is not None:
                pl.append(line(d))
    d3 = os.path.join(R, SS.SEP); shutil.rmtree(d3, ignore_errors=True); os.makedirs(d3)
    open(os.path.join(d3, 'raw.txt'), 'w').write('\n'.join(pl) + '\n')


def run(T, *extra):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_adsf.py'), '--root', T] + list(extra), capture_output=True, text=True)
    dj = os.path.join(T, 'anomaly_detection', 'results', 'flif-v1-adsf-decision.json')
    return p.returncode, p.stdout + p.stderr, (json.load(open(dj)) if os.path.exists(dj) else None)


def main():
    T = os.path.abspath(sys.argv[1])
    src = sys.argv[sys.argv.index('--src') + 1] if '--src' in sys.argv else os.path.join(HERE, 'results')
    shutil.rmtree(T, ignore_errors=True)
    R = os.path.join(T, 'anomaly_detection', 'results'); os.makedirs(os.path.join(R, 'flif-v1-ad'))
    shutil.copy(os.path.join(src, 'flif-v1-ad', 'raw.txt'), os.path.join(R, 'flif-v1-ad', 'raw.txt'))
    for f in ('flif-v1-ad-random.json', 'flif-v1-ad-dnnref.json'):
        shutil.copy(os.path.join(src, f), os.path.join(R, f))
    write(T, src)
    rc, out, dec = run(T, '--repro-only')
    ok(f'repro-only on copies: rc 0, gate PASS, no decision file ({out.strip().splitlines()[-1][:70]})', rc == 0 and 'gate PASS' in out and dec is None)
    rc, out, dec = run(T)
    ok('d = 0: S1 AUC-PR / PA-F1 no clear difference, bar below, energy 1.0x',
       rc == 0 and all(dec['decisions'][K1][m]['verdict'] == 'no clear difference' and dec['decisions'][K1][m]['bar'] == 'below'
                       and abs(dec['decisions'][K1][m]['energy_x'] - 1) < 1e-9 and dec['decisions'][K1][m]['mean_d'] == 0 for m in ('aucpr', 'pa_f1')))
    for kw, want in ((dict(dpr=0.02, dpa=0.02), ('better', 'pass')), (dict(dpr=-0.02, dpa=-0.02), ('worse', 'below')),
                     (dict(dpr=0.002, dpa=0.002), ('no clear difference', 'pass')), (dict(dpr=0.02, dpa=0.02, ex=2.0), ('better', 'below'))):
        write(T, src, **kw)
        rc, out, dec = run(T)
        good = rc == 0 and all((dec['decisions'][K1][m]['verdict'], dec['decisions'][K1][m]['bar']) == want for m in ('aucpr', 'pa_f1'))
        ok(f'planted {kw}: S1 {want}', good)
    ok('energy x = 2.0 when Spikformer(DE) energy is halved', abs(dec['decisions'][K1]['aucpr']['energy_x'] - 2.0) < 1e-3)
    ok('S2 uses the aux rows (S2 mean d != S1 mean d on the stored data)', dec['decisions'][K2]['aucpr']['mean_d'] != dec['decisions'][K1]['aucpr']['mean_d'])
    ok('per-dataset d reported for 4 datasets', set(dec['decisions'][K1]['aucpr']['per_dataset']) == set(SS.DSS))
    for dpil, want in ((0.0, 'no clear change'), (0.02, 'up'), (-0.02, 'down'), (0.005, 'no clear change')):
        write(T, src, dpil=dpil)
        rc, out, dec = run(T)
        ok(f'pilot planted d {dpil:+}: every model AUC-PR / PA-F1 reading {want}', rc == 0 and all(
            dec['pilot'][c][m]['reading'] == want and abs(dec['pilot'][c][m]['mean_d'] - dpil) < 2e-6 for c in (SS.BASE, SS.AUX, SS.SF) for m in ('aucpr', 'pa_f1')))
    write(T, src, dpil=0.02, pil_edit=lambda c, s, d: dict(d, aucpr=f"{float(d['aucpr']) - 0.04:.6f}") if (c, s) == (SS.SF, '7') else d)
    rc, out, dec = run(T)
    ok('pilot: one seed against the others -> no clear change for that model only',
       rc == 0 and dec['pilot'][SS.SF]['aucpr']['reading'] == 'no clear change' and dec['pilot'][SS.BASE]['aucpr']['reading'] == 'up')
    stops = [('SKIP', dict(extra=['SKIP(rc=1, no result) ds=SMD cond=spkall_lif seed=42 out=x'])),
             ('11 rows', dict(edit=lambda ds, s, d: None if (ds, s) == ('PSM', '7') else d)),
             ('duplicate', None),
             ('reliance 1', dict(edit=lambda ds, s, d: dict(d, reliance='1') if (ds, s) == ('MSL', '7') else d)),
             ('epochs 50', dict(edit=lambda ds, s, d: dict(d, epochs='50') if (ds, s) == ('MSL', '7') else d)),
             ('pe 1', dict(edit=lambda ds, s, d: dict(d, pe='1') if (ds, s) == ('MSL', '7') else d)),
             ('tokens 6', dict(edit=lambda ds, s, d: dict(d, tokens='6') if (ds, s) == ('MSL', '7') else d)),
             ('other cond', dict(edit=lambda ds, s, d: dict(d, cond='spkall_flif') if (ds, s) == ('MSL', '7') else d)),
             ('two shas', dict(edit=lambda ds, s, d: dict(d, sha='bbbb') if (ds, s) == ('MSL', '7') else d)),
             ('NaN aucpr', dict(edit=lambda ds, s, d: dict(d, aucpr='nan') if (ds, s) == ('MSL', '7') else d)),
             ('missing pa_f1', dict(edit=lambda ds, s, d: {k: v for k, v in d.items() if k != 'pa_f1'} if (ds, s) == ('MSL', '7') else d)),
             ('check FAIL', dict(edit=lambda ds, s, d: dict(d, check='FAIL') if (ds, s) == ('MSL', '7') else d)),
             ('repro missing', dict(repro_edit=lambda d: None)),
             ('repro aucpr differs', dict(repro_edit=lambda d: dict(d, aucpr='0.1'))),
             ('repro extra field', dict(repro_edit=lambda d: dict(d, head='lowrank'))),
             ('repro sha differs', dict(repro_edit=lambda d: dict(d, sha='cccc'))),
             ('repro wrong cell', dict(repro_edit=lambda d: dict(d, seed='7'))),
             ('pilot 8 rows', dict(pil_edit=lambda c, s, d: None if (c, s) == (SS.AUX, '2026') else d)),
             ('pilot epochs 10', dict(pil_edit=lambda c, s, d: dict(d, epochs='10') if (c, s) == (SS.AUX, '7') else d)),
             ('pilot sha differs', dict(pil_edit=lambda c, s, d: dict(d, sha='dddd') if (c, s) == (SS.AUX, '7') else d)),
             ('pilot reliance 1 for Spikformer(DE)', dict(pil_edit=lambda c, s, d: dict(d, reliance='1') if (c, s) == (SS.SF, '7') else d)),
             ('pilot other dataset', dict(pil_edit=lambda c, s, d: dict(d, ds='MSL') if (c, s) == (SS.SF, '7') else d)),
             ('pilot NaN pa_f1', dict(pil_edit=lambda c, s, d: dict(d, pa_f1='nan') if (c, s) == (SS.BASE, '7') else d))]
    for name, kw in stops:
        if name == 'duplicate':
            write(T, src)
            p = os.path.join(R, SS.SE, 'raw.txt'); ls = open(p).read().splitlines(); ls.append(ls[0]); open(p, 'w').write('\n'.join(ls) + '\n')
        else:
            write(T, src, **kw)
        for extra in ((), ('--repro-only',)):
            rc, out, dec = run(T, *extra)
            last = out.strip().splitlines()[-1][:90] if out.strip() else ''
            ok(f'stop{" (repro-only)" if extra else ""}: {name} (rc {rc}, no decision file; "{last}")', rc != 0 and dec is None and 'STOP' in out)
    p = os.path.join(R, 'flif-v1-ad', 'raw.txt'); keep = open(p).read()
    write(T, src)
    open(p, 'w').write('\n'.join(l for l in keep.splitlines() if not (l.startswith('RESULT') and ' ds=PSM ' in l and ' seed=7 ' in l
                                                                    and ' cond=rd_pop_lif_memd_acc ' in l)) + '\n')
    rc, out, dec = run(T)
    ok(f'stop: stored suite missing a row (summarize_ad.load; rc {rc})', rc != 0 and dec is None and 'STOP' in out)
    open(p, 'w').write(keep)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
