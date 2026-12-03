"""MODI 2026-12-02 (S3 low-rank head): planted-answer test of summarize_lowrank.py on a scratch results root (the four stored reference
suites copied; the new suite built from the stored patch-8 flat rows with planted MSE / MAE / validation values; the reproduction suite =
copies of the stored ETTh2 H96 seed 42 rows). Checks the rank choice, L1-L3 verdicts and every stop condition (no decision file written).
usage (forecasting folder): python test_summarize_lowrank.py <scratch dir> [--src <results folder>]
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_lowrank as SL   # noqa: E402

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


def stored(src, suite, cond):
    return {(d['ds'], d['pl'], d['seed']): d for d in (kv(l) for l in open(os.path.join(src, suite, 'raw.txt')) if l.startswith('RESULT'))
            if d['cond'] == cond and 'patch' not in d and 'head' not in d}


def write(T, src, pop_f=1.0, pop_dmae=0.0, sf_f=1.0, val64=None, edit=None, extra=(), repro_edit=None, sha='aaaa'):
    for f in ('flif-v1-lowrank-summary.md', 'flif-v1-lowrank-decision.json'):
        if os.path.exists(os.path.join(T, f)):
            os.remove(os.path.join(T, f))
    P8, S8 = stored(src, 'flif-v1-ett-rd', SL.POP), stored(src, 'flif-v1-ett-r1', SL.SF)
    L = []
    for cond, base, f, dm in ((SL.POP, P8, pop_f, pop_dmae), (SL.SF, S8, sf_f, 0.0)):
        for r in SL.RANKS:
            for ds, pl in SL.CELLS:
                for s in SL.SEEDS:
                    d = dict(base[(ds, pl, s)])
                    d['mse'] = f"{float(d['mse']) * f:.6f}"; d['mae'] = f"{float(d['mae']) - dm:.6f}"
                    be = d['best_epoch_val_epochs'].split(':')
                    v = float(be[1]) + (val64(cond, ds) if (r == '64' and val64) else 0.0)
                    d['best_epoch_val_epochs'] = ':'.join([be[0], f'{v:.6f}'] + be[2:])
                    d['head'], d['hrank'], d['sha'] = 'lowrank', r, sha
                    if edit:
                        d = edit(cond, r, ds, pl, s, d)
                    if d is not None:
                        L.append(line(d))
    d1 = os.path.join(T, SL.SE); shutil.rmtree(d1, ignore_errors=True); os.makedirs(d1)
    open(os.path.join(d1, 'raw.txt'), 'w').write('\n'.join(L + list(extra)) + '\n')
    rp = []
    for base in (P8, S8):
        d = dict(base[('ETTh2', '96', '42')]); d['sha'], d['time_s'], d['dir'] = sha, '1', '/x'
        if repro_edit:
            d = repro_edit(d)
        if d is not None:
            rp.append(line(d))
    d2 = os.path.join(T, SL.SER); shutil.rmtree(d2, ignore_errors=True); os.makedirs(d2)
    open(os.path.join(d2, 'raw.txt'), 'w').write('\n'.join(rp) + '\n')


def run(T, *extra):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_lowrank.py'), '--root', T] + list(extra), capture_output=True, text=True)
    dj = os.path.join(T, 'flif-v1-lowrank-decision.json')
    return p.returncode, p.stdout + p.stderr, (json.load(open(dj)) if os.path.exists(dj) else None)


def main():
    T = sys.argv[1]
    src = sys.argv[sys.argv.index('--src') + 1] if '--src' in sys.argv else os.path.join(HERE, 'results')
    shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
    for suite in ('flif-v1-ett-rd', 'flif-v1-ett-r1', 'flif-v1-ett-memdtune', 'flif-v1-ett-p32'):
        os.makedirs(os.path.join(T, suite)); shutil.copy(os.path.join(src, suite, 'raw.txt'), os.path.join(T, suite, 'raw.txt'))
    write(T, src)
    rc, out, dec = run(T, '--repro-only')
    ok(f'repro-only on stored copies: rc 0, PASS, no decision file ({out.strip().splitlines()[-1][:60]})', rc == 0 and 'PASS' in out and dec is None)
    K1 = 'L1 pop LIF (나) P8 low-rank - Spikformer(DE) P8 low-rank'
    K2 = 'L2 pop LIF (나) P8 low-rank - pop LIF (나) P8 flat'
    K3 = 'L3 pop LIF (나) P8 low-rank - pop LIF (나) P32 flat (current base)'
    write(T, src, val64=lambda c, ds: -0.01 if (c == SL.POP and ds == 'ETTm2') else 0.01)
    rc, out, dec = run(T)
    ok('rank choice: pop LIF ETTh2 16 / ETTm2 64, Spikformer(DE) 16 / 16', rc == 0 and dec['choice'] == {SL.POP: {'ETTh2': '16', 'ETTm2': '64'}, SL.SF: {'ETTh2': '16', 'ETTm2': '16'}})
    write(T, src, val64=lambda c, ds: 0.0)
    rc, out, dec = run(T)
    ok('rank choice tie -> 16 everywhere', rc == 0 and all(r == '16' for v in dec['choice'].values() for r in v.values()))
    for kw, want in ((dict(pop_f=0.98, pop_dmae=0.002), {K1: ('better', 'pass'), K2: ('better', 'pass'), K3: (None, 'below')}),
                     (dict(pop_f=1.02), {K2: ('worse', 'below')}),
                     (dict(), {K2: ('no clear difference', 'below')}),
                     (dict(pop_f=0.995, pop_dmae=0.002), {K2: ('no clear difference', 'pass')})):
        write(T, src, **kw)
        rc, out, dec = run(T)
        good = rc == 0 and dec is not None and all((v is None or dec['decisions'][k]['verdict'] == v) and dec['decisions'][k]['adoption'] == a_
                                                   for k, (v, a_) in want.items())
        ok(f'planted {kw}: {want}', good)
    ok('L3 energy P8 / P32 > 1.5 (adoption below by energy)', dec['decisions'][K3]['energy_x'] > 1.5)
    stops = [('SKIP', dict(extra=['SKIP(rc=1, no result) ds=ETTh2 pl=96 cond=rd_pop_lif_memd seed=42 out=x'])),
             ('47 rows', dict(edit=lambda c, r, ds, pl, s, d: None if (c, r, ds, pl, s) == (SL.POP, '16', 'ETTh2', '96', '42') else d)),
             ('duplicate', dict(extra=None)),
             ('head missing', dict(edit=lambda c, r, ds, pl, s, d: {k: v for k, v in d.items() if k != 'head'} if s == '7' and r == '64' else d)),
             ('hrank 32', dict(edit=lambda c, r, ds, pl, s, d: dict(d, hrank='32') if (ds, s) == ('ETTm2', '7') else d)),
             ('patch key', dict(edit=lambda c, r, ds, pl, s, d: dict(d, patch='32') if (ds, s) == ('ETTm2', '7') else d)),
             ('pe 1', dict(edit=lambda c, r, ds, pl, s, d: dict(d, pe='1') if (ds, s) == ('ETTm2', '7') else d)),
             ('vpe 1', dict(edit=lambda c, r, ds, pl, s, d: dict(d, vpe='1') if (ds, s) == ('ETTm2', '7') else d)),
             ('two shas', dict(edit=lambda c, r, ds, pl, s, d: dict(d, sha='bbbb') if (ds, s) == ('ETTm2', '7') else d)),
             ('NaN mse', dict(edit=lambda c, r, ds, pl, s, d: dict(d, mse='nan') if (ds, s) == ('ETTm2', '7') else d)),
             ('bad validation field', dict(edit=lambda c, r, ds, pl, s, d: dict(d, best_epoch_val_epochs='3') if (ds, s) == ('ETTm2', '7') else d)),
             ('repro mse differs', dict(repro_edit=lambda d: dict(d, mse='0.1') if d['cond'] == SL.SF else d)),
             ('repro missing row', dict(repro_edit=lambda d: None if d['cond'] == SL.POP else d)),
             ('repro with head', dict(repro_edit=lambda d: dict(d, head='lowrank') if d['cond'] == SL.POP else d))]
    for name, kw in stops:
        if name == 'duplicate':
            write(T, src)
            p = os.path.join(T, SL.SE, 'raw.txt'); ls = open(p).read().splitlines(); ls.append(ls[0]); open(p, 'w').write('\n'.join(ls) + '\n')
        else:
            write(T, src, **kw)
        rc, out, dec = run(T)
        last = out.strip().splitlines()[-1][:90] if out.strip() else ''
        ok(f'stop: {name} (rc {rc}, no decision file; "{last}")', rc != 0 and dec is None and 'STOP' in out)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
