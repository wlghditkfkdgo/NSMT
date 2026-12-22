"""Independent recomputation of the qa25 / E28 readings from the per-source, per-position rows.

Written from the registered text (prereg sections 4-7) only: it pools the per-position score sums and the per-source
prediction records itself and does not use the row-level aggregates (P, pair, nc / raw / rand summaries) except to
compare. usage: python -I -B recompute_qa25.py <rows dir> <readings.json>
"""
import glob
import json
import os
import sys

RD = sys.argv[1]
J = json.load(open(sys.argv[2]))['readings']
rows = []
for f in sorted(glob.glob(os.path.join(RD, 'rows-shard*.jsonl'))):
    rows += [json.loads(l) for l in open(f) if l.strip()]
assert len(rows) == 24, len(rows)
keys = [tuple(r['key']) for r in rows]
assert len(set(keys)) == 24
FAM = 'bump0.3'
SRC = ['4', '8', '12', '16', '20']
CONDS = ['raw', 'nc', 'rand0', 'rand1', 'rand2', 'other']


def pooled(r, fam, conds):
    t = {}
    for k in SRC:
        assert int(r['fam'][fam][k]['r']) == int(k)
        for p, rec in r['fam'][fam][k]['pos'].items():
            assert int(p) > int(k)
            for c in conds:
                for f, v in rec['s'][c].items():
                    t[f] = t.get(f, 0) + v
    return dict(cen=t['cen_sum'] / t['cen_n'], rev=t['rev'], rev_robust=t['rev_robust'], pairs=t['pairs'],
                top1_ch=t['top1_ch'], top1_n=t['top1_n'], rev_rate=t['rev'] / t['pairs'], rows=t['rows'])


def pm(r, fam, cond):
    recs = [r['fam'][fam][k]['P'][cond] for k in SRC]
    return dict(dz_rel=sum(x['dz_rel'] for x in recs) / 5, flips=sum(x['n_dirflip_robust'] for x in recs),
                dmse_pct=sum(x['dmse_pct'] for x in recs) / 5, dmse=sum(x['dmse'] for x in recs) / 5)


def near(v):
    return 0.009 <= v <= 0.011


out, mism = {}, []
for r in rows:
    key = tuple(r['key'])
    if key[0] == 'M':
        continue
    nc = pooled(r, FAM, ['nc'])
    rnd = pooled(r, FAM, ['rand0', 'rand1', 'rand2'])
    raw_p, nc_p, ncr_p = pm(r, FAM, 'raw'), pm(r, FAM, 'nc'), pm(r, FAM, 'nc_rel')
    rand_dmse = sum(pm(r, FAM, c)['dmse'] for c in ['rand0', 'rand1', 'rand2']) / 3
    pair_src = sum(r['fam'][FAM][k]['pair']['mean'] for k in SRC) / 5
    q1 = nc['cen'] >= 0.01 and nc['rev'] >= 1 and nc['top1_ch'] >= 1
    q2 = nc_p['dz_rel'] >= 0.01 and nc_p['flips'] >= 1
    q2r = ncr_p['dz_rel'] >= 0.01 and ncr_p['flips'] >= 1
    nt = [n for n, v in [('Q1 cen', nc['cen']), ('Q2 dz_rel', nc_p['dz_rel']), ('Q2r dz_rel', ncr_p['dz_rel'])] if near(v)]
    hl = r['fam'][FAM]['4']['head_lag']
    mx = max(hl)
    argpos = [5 + i for i, v in enumerate(hl) if v == mx]
    o = dict(q1=q1, q2=q2, q2r=q2r, cen=nc['cen'], rev=nc['rev'], top1=nc['top1_ch'], rev_rate=nc['rev_rate'],
             dz=nc_p['dz_rel'], fl=nc_p['flips'], dzr=ncr_p['dz_rel'], flr=ncr_p['flips'], q3=nc_p['dmse_pct'],
             drev=nc['rev_rate'] - rnd['rev_rate'], q3p=pair_src, q3p_chk=nc_p['dmse'] - rand_dmse,
             q4=nc_p['dz_rel'] / raw_p['dz_rel'], near=nt, headmax=argpos, raw_dz=raw_p['dz_rel'])
    out[key] = o
    # compare with the judge per_ckpt
    pj = [p for p in J['per_ckpt'] if tuple(p['key']) == key]
    assert len(pj) == 1
    pj = pj[0]
    def cmp(name, a, b, tol=1e-9):
        if isinstance(a, bool) or isinstance(a, int) or isinstance(a, list):
            ok = a == b
        else:
            ok = abs(a - b) <= tol * max(1, abs(a), abs(b))
        if not ok:
            mism.append((key, name, a, b))
    cmp('q1', q1, pj['q1_pass']); cmp('q2', q2, pj['q2_pass']); cmp('q2r', q2r, pj['q2r_pass'])
    cmp('cen', nc['cen'], pj['nc']['cen']); cmp('rev', nc['rev'], pj['nc']['rev']); cmp('top1', nc['top1_ch'], pj['nc']['top1_ch'])
    cmp('dz', nc_p['dz_rel'], pj['P']['nc']['dz_rel']); cmp('dzr', ncr_p['dz_rel'], pj['P']['nc_rel']['dz_rel'])
    cmp('fl', nc_p['flips'], pj['flips']['nc']['robust']); cmp('flr', ncr_p['flips'], pj['flips']['nc_rel']['robust'])
    cmp('q3', nc_p['dmse_pct'], pj['P']['nc']['dmse_pct']); cmp('drev', o['drev'], pj['D_rev'])
    cmp('q3p', pair_src, pj['pair']['mean']); cmp('q3p_identity', pair_src, o['q3p_chk'], 1e-6)
    cmp('q4', o['q4'], pj['Q4_dz']['ratio']); cmp('near', sorted(nt), sorted(pj['near_threshold']))

# M gate: every later change exactly 0 (other excluded)
mz = True
for r in rows:
    if r['key'][0] != 'M':
        continue
    for fam in ['bump0.3', 'bump1']:
        for k in SRC:
            s = r['fam'][fam][k]
            for c in ['raw', 'nc', 'rand0', 'rand1', 'rand2', 'nc_rel', 'nc_com']:
                if s['P'][c]['dz'] != 0 or s['P'][c]['n_dirflip'] != 0:
                    mz = False
            for p, rec in s['pos'].items():
                for c in ['raw', 'nc', 'rand0', 'rand1', 'rand2']:
                    if rec['s'][c]['rev'] != 0 or rec['s'][c]['top1_ch'] != 0 or rec['s'][c]['cen_sum'] != 0:
                        mz = False
print('M later changes all exactly 0:', mz)


def lab_pass(vals, n):
    s = sum(vals)
    return 'shown' if s == n else ('not shown' if s == 0 else 'mixed')


def lab_dir(vals, need, pos, neg):
    if all(v == 0 for v in vals):
        return 'all zero'
    p, q = sum(v > 0 for v in vals), sum(v < 0 for v in vals)
    return pos if p >= need else (neg if q >= need else 'mixed')


Q3N = ('MSE higher with the perturbed-history nc queries than with the original queries',
       'MSE lower with the perturbed-history nc queries than with the original queries')
Q3PN = ('nc MSE higher than the mean of the three matched-angle random rotations',
        'nc MSE lower than the mean of the three matched-angle random rotations')
Q5N = ('more reversals than matched-angle random rotations', 'fewer reversals than matched-angle random rotations')


def group(ks, need):
    g = [out[k] for k in ks]
    n = len(g)
    d = dict(n=n, Q1=lab_pass([x['q1'] for x in g], n), Q1n=sum(x['q1'] for x in g),
             Q2=lab_pass([x['q2'] for x in g], n), Q2n=sum(x['q2'] for x in g),
             Q2r=lab_pass([x['q2r'] for x in g], n), Q2rn=sum(x['q2r'] for x in g),
             Q3=lab_dir([x['q3'] for x in g], need, *Q3N), Q3p=lab_dir([x['q3p'] for x in g], need, *Q3PN))
    dv = [x['drev'] for x in g]
    lab5 = lab_dir(dv, need, *Q5N)
    m = sum(dv) / n
    if lab5 == Q5N[0] and m <= 0 or lab5 == Q5N[1] and m >= 0:
        lab5 = 'mixed'
    d['Q5aux'] = lab5
    return d


F = [k for k in out]
res = {}
for ds in ['ETTh1', 'ETTm1']:
    res[ds] = group([k for k in F if k[1] == ds], 5)
res['both'] = group(F, 10)
for ds in ['ETTh1', 'ETTm1']:
    for h in [96, 720]:
        res[f'{ds} H{h}'] = group([k for k in F if k[1] == ds and k[2] == h], 3)
for g, v in res.items():
    print(g, json.dumps(v))
    jv = J.get(g) or J['cells_report'].get(g)
    for q in ['Q1', 'Q2', 'Q2r', 'Q3', 'Q5aux', 'Q3p']:
        if jv[q]['label'] != v[q]:
            mism.append((g, q, v[q], jv[q]['label']))
print()
print('per checkpoint (F, A = 0.3):')
print('key | cen | rev | top1 | Q1 | dz_rel nc | flips | Q2 | dz_rel nc_rel | flips | Q2r | Q3 dmse % | D_rev | Q3p | Q4 nc/raw | raw dz | near | head max pos (k=4)')
for k in F:
    o = out[k]
    print(f"{k[1]} H{k[2]} s{k[3]} | {o['cen']:.4f} | {o['rev']} | {o['top1']} | {o['q1']} | {o['dz']:.5f} | {o['fl']} | {o['q2']} | {o['dzr']:.5f} | {o['flr']} | {o['q2r']} | {o['q3']:+.5f} | {o['drev']:+.5f} | {o['q3p']:+.3e} | {o['q4']:.4f} | {o['raw_dz']:.5f} | {o['near']} | {o['headmax']}")

# predictions E8-E12
print()
for ds in ['ETTh1', 'ETTm1']:
    q4 = [out[k]['q4'] for k in F if k[1] == ds]
    print('E8', ds, 'Q4 in [0.80, 1.00]:', sum(0.8 <= v <= 1.0 for v in q4), '/ 6', [round(v, 4) for v in q4])
for nm, f in [('E9 cen', 'cen'), ('E10 rev_rate', 'rev_rate'), ('E11 dz_rel', 'dz')]:
    c = 0
    for h in [96, 720]:
        for s in [42, 7, 2026]:
            c += out[('F', 'ETTm1', h, s)][f] > out[('F', 'ETTh1', h, s)][f]
    print(nm, 'ETTm1 > ETTh1 pairs:', c, '/ 6')
print('E12 head max in 20-23 (k = 4):', sum(any(20 <= p <= 23 for p in out[k]['headmax']) for k in F), '/ 12')
print('E3 ETTh1 Q2 dz_rel near-threshold checkpoints:', sum('Q2 dz_rel' in out[k]['near'] for k in F if k[1] == 'ETTh1'))
print()
print('mismatches vs judge:', len(mism))
for m in mism:
    print('  ', m)
