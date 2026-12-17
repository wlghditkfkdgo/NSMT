"""MODI 2026-12-17 (qa19): independent recomputation of the registered readings from the raw rows (own JSON reading, own pooling; does
not import qint_eval). Compares with readings.json and prints a table. usage: python -I recompute_qa19.py <results dir>"""
import glob
import json
import os
import sys

D = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(D, 'rows-shard*of4.jsonl'))):
    with open(f) as fh:
        for ln in fh:
            if ln.strip():
                rows.append(json.loads(ln))
assert len(rows) == 20, len(rows)
R = json.load(open(os.path.join(D, 'readings.json')))['readings']
SEEDS = [42, 7, 2026, 123, 1024]
RANDS = ['rand0', 'rand1', 'rand2']
fails = []


def close(a, b, tol=1e-12):
    if a is None or b is None:
        return a is b
    return abs(a - b) <= tol * max(1., abs(a), abs(b))


def check(name, mine, judge):
    if isinstance(mine, (int, float)) and not isinstance(mine, bool):
        ok = close(float(mine), float(judge))
    else:
        ok = mine == judge
    if not ok:
        fails.append((name, mine, judge))
    return ok


nval = 0
table = []
for pe in (0, 1):
    F = {r['key'][2]: r for r in rows if r['key'][0] == 'F' and r['key'][1] == pe}
    J = R[f'pe{pe}']
    q1n = q2n = q2rn = 0
    m3, dr, pm = [], [], []
    for i, sd in enumerate(SEEDS):
        r = F[sd]
        fam = r['fam']['bump0.3']
        sums = {}
        for cond in ['nc', 'rand'] + ['raw', 'other', 'nc_content']:
            cs = RANDS if cond == 'rand' else [cond]
            t = dict(cen_sum=0., cen_n=0, rev=0, pairs=0, top1_ch=0)
            for src in fam.values():
                for p in src['pos'].values():
                    for c in cs:
                        for k in t:
                            t[k] += p['s'][c][k]
            sums[cond] = t
        nc = sums['nc']
        cen = nc['cen_sum'] / nc['cen_n']
        q1 = cen >= 0.01 and nc['rev'] >= 1 and nc['top1_ch'] >= 1
        P = {c: dict(dz_rel=sum(s['P'][c]['dz_rel'] for s in fam.values()) / len(fam), n_flip=sum(s['P'][c]['n_flip'] for s in fam.values()),
                     dmargin=sum(s['P'][c]['dmargin'] for s in fam.values()) / len(fam)) for c in ('nc', 'nc_rel', 'raw')}
        q2 = P['nc']['dz_rel'] >= 0.01 and P['nc']['n_flip'] >= 1
        q2r = P['nc_rel']['dz_rel'] >= 0.01 and P['nc_rel']['n_flip'] >= 1
        rr_nc = nc['rev'] / nc['pairs']
        rr_rand = sums['rand']['rev'] / sums['rand']['pairs']
        d_rev = rr_nc - rr_rand
        pair = r['pair']['bump0.3']['mean']
        q1n += q1
        q2n += q2
        q2rn += q2r
        m3.append(P['nc']['dmargin'])
        dr.append(d_rev)
        pm.append(pair)
        js = J['per_seed'][i]
        assert js['seed'] == sd
        for nm, mine, jv in (('cen', cen, js['nc']['cen']), ('rev', nc['rev'], js['nc']['rev']), ('top1_ch', nc['top1_ch'], js['nc']['top1_ch']),
                             ('q1', q1, js['q1_pass']), ('dz_rel', P['nc']['dz_rel'], js['P']['nc']['dz_rel']),
                             ('n_flip', P['nc']['n_flip'], js['P']['nc']['n_flip']), ('q2', q2, js['q2_pass']),
                             ('dz_rel_rel', P['nc_rel']['dz_rel'], js['P']['nc_rel']['dz_rel']), ('q2r', q2r, js['q2r_pass']),
                             ('dmargin', P['nc']['dmargin'], js['P']['nc']['dmargin']), ('D_rev', d_rev, js['D_rev']), ('pair', pair, js['pair']['mean']),
                             ('rand_rev_rate', rr_rand, js['rand']['rev_rate'])):
            check(f'pe{pe} seed {sd} {nm}', mine, jv)
            nval += 1
        table.append((pe, sd, cen, nc['rev'], nc['pairs'], nc['top1_ch'], P['nc']['dz_rel'], P['nc']['n_flip'], P['nc_rel']['dz_rel'],
                      P['nc_rel']['n_flip'], P['nc']['dmargin'], rr_nc, rr_rand, pair, P['raw']['dz_rel']))

    def lab(n):
        return 'shown' if n == 5 else ('not shown' if n == 0 else 'mixed')
    neg = sum(x < 0 for x in m3)
    pos = sum(x > 0 for x in m3)
    zer = sum(x == 0 for x in m3)
    q3 = 'all zero' if zer == 5 else ('real history larger margin (size held)' if neg >= 4 else
                                      ('altered history larger margin (size held)' if pos >= 4 else 'mixed'))
    mdr = sum(dr) / 5
    q5 = ('more reversals than matched-angle random rotations' if sum(x > 0 for x in dr) >= 4 and mdr > 0 else
          'fewer reversals than matched-angle random rotations' if sum(x < 0 for x in dr) >= 4 and mdr < 0 else 'no consistent difference')
    npm = sum(x < 0 for x in pm)
    ppm = sum(x > 0 for x in pm)
    q3p = ('altered-history query lowers the margin more than a matched-angle random rotation' if npm >= 4 else
           'altered-history query lowers the margin less than a matched-angle random rotation' if ppm >= 4 else 'mixed')
    for nm, mine, jv in (('Q1', lab(q1n), J['Q1']['label']), ('Q2', lab(q2n), J['Q2']['label']), ('Q2r', lab(q2rn), J['Q2r']['label']),
                         ('Q3', q3, J['Q3']['label']), ('Q3 mean', sum(m3) / 5, J['Q3']['mean']), ('Q5aux', q5, J['Q5aux']['label']),
                         ('Q5aux mean', mdr, J['Q5aux']['mean']), ('Q3p', q3p, J['Q3p']['label']), ('Q3p mean', sum(pm) / 5, J['Q3p']['mean'])):
        check(f'pe{pe} {nm}', mine, jv)
        nval += 1
    print(f'pe{pe}: Q1 {lab(q1n)} ({q1n}/5)  Q2 {lab(q2n)} ({q2n}/5)  Q2r {lab(q2rn)} ({q2rn}/5)  Q3 {q3} (neg {neg} pos {pos} zero {zer}, '
          f'mean {sum(m3) / 5:+.5f})  Q5aux {q5} (mean {mdr:+.3e})  Q3p {q3p} (neg {npm}, mean {sum(pm) / 5:+.5f})')

# M rows: every later change exactly 0 except 'other'
mz = True
for r in rows:
    if r['key'][0] != 'M':
        continue
    for fam in r['fam'].values():
        for src in fam.values():
            for p in src['pos'].values():
                for c, sb in p['s'].items():
                    if c != 'other' and any(sb[k] != 0 for k in ('cen_sum', 'cang_sum', 'rev', 'rev_robust', 'newtie', 'top1_ch', 'zang_sum', 'zrel_sum')):
                        mz = False
            for c, v in src['P'].items():
                if any(v[k] != 0 for k in ('dz', 'n_flip', 'dmargin', 'dce', 'df1')):
                    mz = False
check('M later all zero', mz, R['M_gates']['later_all_zero'])
nval += 1
print('\npe seed | cen   rev/pairs   top1 | dz_rel(nc) flips | dz_rel(nc_rel) flips | dmargin(nc) | revrate nc / rand | pair | dz_rel(raw)')
for t in table:
    print(f'{t[0]} {t[1]:>4} | {t[2]:.4f} {t[3]}/{t[4]} {t[5]} | {t[6]:.4f} {t[7]} | {t[8]:.4f} {t[9]} | {t[10]:+.5f} | {t[11]:.3e} / {t[12]:.3e} | '
          f'{t[13]:+.5f} | {t[14]:.4f}')
print(f'\ncompared {nval} values; mismatches {len(fails)}')
for f in fails:
    print('MISMATCH', f)
