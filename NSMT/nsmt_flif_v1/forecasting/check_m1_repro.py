"""MODI 2026-12-01 (pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-01): reproduction gate of the m1 batch. Suite flif-v1-ett-m1-repro
must hold exactly three RESULT rows, rd_pop_lif_memd ETTh2 H96 seed 42 at patch / stride 8 / 4 (no PATCH), 32 / 8 (PATCH=32 STRIDE=8)
and 32 / 16 (PATCH=32), each string-identical to its stored run (flif-v1-ett-rd, flif-v1-ett-pgrid, flif-v1-ett-memdtune) in every
field except time_s / sha / dir. Any SKIP, missing / extra row or difference: exit 1.
usage (forecasting folder): python check_m1_repro.py [--suite flif-v1-ett-m1-repro]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXTRA = ('emb', 'tl', 'lr', 'pt', 'bs', 'wu', 'drop', 'auxs', 'head', 'wd')   # 12-01 audit 200: + wd
REF = {(None, None): 'flif-v1-ett-rd', ('32', '8'): 'flif-v1-ett-pgrid', ('32', None): 'flif-v1-ett-memdtune'}


def rows(suite):
    out = []
    for l in open(os.path.join(HERE, 'results', suite, 'raw.txt')):
        if l.startswith('SKIP'):
            sys.exit(f'FAIL: SKIP line in {suite}')
        if l.startswith('RESULT'):
            out.append(dict(t.split('=', 1) for t in l.split()[1:] if '=' in t))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--suite', default='flif-v1-ett-m1-repro'); a = ap.parse_args(argv)
    new = rows(a.suite)
    if len(new) != 3:
        sys.exit(f'FAIL: {len(new)} rows, expected 3')
    seen = set()
    for d in new:
        pt = (d.get('patch'), d.get('stride'))
        if d['cond'] != 'rd_pop_lif_memd' or (d['ds'], d['pl'], d['seed']) != ('ETTh2', '96', '42') or pt not in REF or pt in seen \
                or any(k in d for k in EXTRA):
            sys.exit(f'FAIL: unexpected row {d["cond"]} {d["ds"]} {d["pl"]} {d["seed"]} {pt}')
        seen.add(pt)
        ref = [s for s in rows(REF[pt]) if s['cond'] == 'rd_pop_lif_memd' and (s['ds'], s['pl'], s['seed']) == ('ETTh2', '96', '42')
               and (s.get('patch'), s.get('stride')) == pt and not any(k in s for k in EXTRA)]
        if len(ref) != 1:
            sys.exit(f'FAIL: {len(ref)} stored rows for {pt} in {REF[pt]}')
        s = ref[0]
        diff = sorted(k for k in set(d) | set(s) if k not in ('time_s', 'sha', 'dir') and d.get(k) != s.get(k))
        if diff:
            sys.exit(f'FAIL: {pt} differs in {diff}: ' + '; '.join(f'{k} {s.get(k)} -> {d.get(k)}' for k in diff[:8]))
        print(f'PASS reproduction patch / stride {pt}: {len(d)} fields identical except time_s / sha / dir (mse {d["mse"]})')
    print('ALL PASS')


if __name__ == '__main__':
    main()
