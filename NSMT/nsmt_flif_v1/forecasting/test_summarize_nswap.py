"""MODI 2026-12-02: tests of summarize_nswap.py on planted raw.txt files (no training). Planted answers fix every pre-registered
verdict; every fail-closed case must stop.  usage (forecasting folder): python test_summarize_nswap.py"""
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_nswap as S  # noqa: E402

FAILS, N = [], [0]


def ok(name, cond, info=''):
    N[0] += 1
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


# planted ETT MSE factors relative to pop p32 (12 cells x seeds share the factor; MAE = 0.6 x MSE) and energies
ETT_F = {('dh', 'p32'): 0.98, ('tl', 'p32'): 1.002, ('pop', 'p32'): 1.0, ('sf', 'p32'): 0.995,
         ('sel', '8/4'): 0.97, ('q1', '8/4'): 1.0, ('pop', '8/4'): 0.99, ('sf', '8/4'): 0.96,
         ('sel', '16/8'): 1.02, ('q1', '16/8'): 1.0, ('pop', '16/8'): 1.0, ('sf', '16/8'): 1.0}
ETT_E = {('dh', 'p32'): 1.2, ('tl', 'p32'): 1.0, ('sel', '8/4'): 2.0}
# planted MIT-BIH macro-F1 (seeds 42, 7, 2026)
MIT_F = {('dh', 'p32'): (.926, .923, .920), ('tl', 'p32'): (.9201, .9170, .9150), ('pop', 'p32'): (.9196, .9167, .9151),
         ('sf', 'p32'): (.9145, .9126, .9089), ('sel', '8/4'): (.910, .912, .905), ('q1', '8/4'): (.918, .917, .916),
         ('pop', '8/4'): (.918, .917, .916), ('sf', '8/4'): (.912, .910, .911), ('sel', '16/8'): (.9195, .9180, .9170),
         ('q1', '16/8'): (.9170, .9170, .9170), ('pop', '16/8'): (.918, .9175, .917), ('sf', '16/8'): (.910, .910, .910)}
BASE = {('ETTh1', '96'): .40, ('ETTh1', '720'): .45, ('ETTm1', '96'): .30, ('ETTm1', '720'): .42}


def ett_row(m, p, ds, pl, s, sha='abc', extra=''):
    f = ETT_F[(m, p)] * (1 + (0.0001 * int(s) / 2026 if m == 'tl' else 0)); mse = BASE[(ds, pl)] * f
    pt = {'p32': ' patch=32', '8/4': '', '16/8': ' patch=16'}[p]
    tl = ' taulr=0.02' if m == 'tl' else ''
    return (f"RESULT exp=x ds={ds} pl={pl} cond={S.C[m]} seed={s} mse={mse:.6f} mae={0.6 * mse:.6f} syn_energy_uJ={ETT_E.get((m, p), 1.0):.4f} "
            f"rho_neo=0.05 best_epoch_val_epochs=3:0.1:10:0/4 params=1 time_s=1 seq_len=96 wdx=1 vpe=4{pt}{tl}{extra} pe=0 sha={sha} dir=/x/{m}{p}{ds}{pl}{s}\n")


def mit_row(m, p, s, sha='abc', extra='', f1=None):
    i = S.SEEDS.index(s); f = MIT_F[(m, p)][i] if f1 is None else f1
    pt = {'p32': '', '8/4': ' patch=8', '16/8': ' patch=16'}[p]
    tl = ' taulr=0.02' if m == 'tl' else ''
    al = '0.7' if m in ('sel', 'q1') else '0.5'
    e = {('dh', 'p32'): 7.0, ('sel', '8/4'): 12.0}.get((m, p), 8.0)
    return (f"RESULT exp=nsmt_flif_v1_cls cond={S.C[m]} dataset=MITBIH seed={s} lr=0.01 val=0 f1={f:.6f} rho_neo=0.08 syn_energy_uJ={e} "
            f"epochs=30 time_s=1 pe=0 wdx=1{pt}{tl}{extra} sha={sha} alpha={al} aux=0 dir=/y/{m}{p}{s}\n")


def write(root, mut=None):
    """mut(files) may change the dict {relative path: list of lines} before writing."""
    F = {}
    e = f'forecasting/results/{S.SUE}/raw.txt'; F[e] = []
    for (m, p) in ETT_F:
        if (m, p) in (('pop', 'p32'), ('sf', 'p32')):
            continue
        F[e] += [ett_row(m, p, ds, pl, s) for ds, pl in S.ETT_CELLS for s in S.SEEDS]
    F['forecasting/results/flif-v1-ett-m1/raw.txt'] = [ett_row(m, 'p32', ds, pl, s, sha='m1') for m in ('pop', 'sf') for ds, pl in S.ETT_CELLS for s in S.SEEDS] + \
        [ett_row('pop', 'p32', 'ETTm1', '96', s, sha='m1', extra=' head=mean') for s in S.SEEDS]
    F[f'forecasting/results/{S.SUER}/raw.txt'] = [ett_row('pop', 'p32', 'ETTh1', '96', '42')]
    mm = f'classification/results/{S.SUM}/raw.txt'; F[mm] = []
    for (m, p) in MIT_F:
        if p == 'p32' and m in ('pop', 'sf'):
            continue
        F[mm] += [mit_row(m, p, s) for s in S.SEEDS]
    F['classification/results/flif-v1-mitbih-rd/raw.txt'] = [mit_row('pop', 'p32', s, sha='rd') for s in S.SEEDS] + \
        [mit_row('pop', 'p32', '42', sha='rd', extra=' bs=256')]
    F['classification/results/flif-v1-mitbih-r1/raw.txt'] = [mit_row('sf', 'p32', s, sha='r1') for s in S.SEEDS]
    F[f'classification/results/{S.SUMR}/raw.txt'] = [mit_row('pop', 'p32', '42')]
    if mut:
        mut(F)
    for rel, ls in F.items():
        os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
        open(os.path.join(root, rel), 'w').writelines(ls)


def run(mut=None):
    td = tempfile.mkdtemp()
    try:
        write(td, mut)
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                S.main(['--root', td, '--out', os.path.join(td, 'out')])
        except SystemExit as e:
            return None, str(e)
        return json.load(open(os.path.join(td, 'out', 'flif-v1-nswap-decision.json'))), ''
    finally:
        shutil.rmtree(td)


def main():
    dec, err = run()
    ok('planted set runs', dec is not None, err)
    if dec is None:
        sys.exit(1)
    D = dec['decisions']
    want = {'ett D1': ('better', 'pass'), 'ett D2': ('better', 'pass'), 'ett D3': ('no clear difference', 'below'),
            'ett D4 dh': ('better', 'pass'), 'ett E1 8/4': ('better', 'energy over'), 'ett E2 8/4': ('better', 'energy over'),
            'ett E3 8/4': ('worse', 'below'), 'ett E1 16/8': ('worse', 'below'),
            'mit D1': ('better', 'pass'), 'mit D3': ('no clear difference', 'below'), 'mit D4 tl': ('better', 'pass'),
            'mit E1 8/4': ('worse', 'below'), 'mit E2 16/8': ('no clear difference', 'below'), 'mit E3 8/4': ('no clear difference', 'below'),
            'mit E1 16/8': ('no clear difference', 'pass')}
    for k, (v, adp) in want.items():
        ok(f'{k}: {v} / {adp}', D[k]['verdict'] == v and D[k]['adoption'] == adp, f"got {D[k]['verdict']} / {D[k]['adoption']}")
    ok('ett D1 numbers', abs(D['ett D1']['R'] + 2) < 1e-9 and D['ett D1']['better_pairs'] == 12 and abs(D['ett D1']['energy_x'] - 1.2) < 1e-9)
    ok('mit D3 d = +0.024 %p', abs(D['mit D3']['d_pp'] - 100 * ((.0005 + .0003 - .0001) / 3)) < 1e-9, f"{D['mit D3']['d_pp']:.4f}")
    ok('mit E1 8/4 energy 1.5x', abs(D['mit E1 8/4']['energy_x'] - 1.5) < 1e-9)
    ok('report-only E4 present', 'ett E4 8/4' in dec['report_only'] and 'mit E4 16/8' in dec['report_only'])
    # fail-closed cases
    raw_e, raw_m = f'forecasting/results/{S.SUE}/raw.txt', f'classification/results/{S.SUM}/raw.txt'
    cases = {
        'SKIP line': lambda F: F[raw_e].append('SKIP(rc=1) ds=ETTh1\n'),
        'missing ETT row': lambda F: F[raw_e].pop(),
        'duplicate MIT row': lambda F: F[raw_m].append(F[raw_m][0]),
        'NaN': lambda F: F.__setitem__(raw_e, [F[raw_e][0].replace('mse=', 'mse=nan ')] + F[raw_e][1:]),
        'unexpected condition': lambda F: F[raw_e].append(ett_row('pop', 'p32', 'ETTh1', '96', '42').replace('rd_pop_lif_memd', 'rd_lif_memd')),
        'two shas': lambda F: F.__setitem__(raw_m, [F[raw_m][0].replace('sha=abc', 'sha=def')] + F[raw_m][1:]),
        'ETT reproduction differs': lambda F: F.__setitem__(f'forecasting/results/{S.SUER}/raw.txt', [ett_row('pop', 'p32', 'ETTh1', '96', '42').replace('mse=0.400000', 'mse=0.400001')]),
        'MIT reproduction differs': lambda F: F.__setitem__(f'classification/results/{S.SUMR}/raw.txt', [mit_row('pop', 'p32', '42', f1=.9195)]),
        'wrong alpha (sel 0.5)': lambda F: F.__setitem__(raw_m, [l.replace('alpha=0.7', 'alpha=0.5') for l in F[raw_m]]),
        'ETT pe=1': lambda F: F.__setitem__(raw_e, [F[raw_e][0].replace(' pe=0', ' pe=1')] + F[raw_e][1:]),
        'ETT extra field': lambda F: F.__setitem__(raw_e, [F[raw_e][0].replace(' pe=0', ' bs=32 pe=0')] + F[raw_e][1:]),
        'tl row without taulr': lambda F: F.__setitem__(raw_e, [l.replace(' taulr=0.02', '') for l in F[raw_e]]),
        'comparator missing (m1)': lambda F: F['forecasting/results/flif-v1-ett-m1/raw.txt'].pop(0),
        'MIT comparator duplicate (r1)': lambda F: F['classification/results/flif-v1-mitbih-r1/raw.txt'].append(mit_row('sf', 'p32', '7', sha='r1')),
        'MIT stride field': lambda F: F.__setitem__(raw_m, [F[raw_m][0].replace(' sha=', ' stride=4 sha=')] + F[raw_m][1:]),
    }
    for name, mut in cases.items():
        d, err = run(mut)
        ok(f'stops: {name}', d is None and err.startswith('STOP'), err[:120])
    print(f'{N[0] - len(FAILS)} / {N[0]} passed' + ('' if not FAILS else f'; FAILED: {FAILS}'))
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
