"""Independent recomputation of the qa24 / E27 (fix1) readings from the per-source, per-position rows.

Written from the registered text (prereg 2026-12-23 01:46, sections 4-9) only. It pools the per-position score sums and
mask counts and the per-source prediction records itself and uses the judge's per_seed / verdicts only to compare.
usage: python -I -B recompute_qa24.py <rows dir> <readings.json>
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
assert len(rows) == 20 and len({tuple(r['key']) for r in rows}) == 20
FAM = 'bump0.3'
SRC = [str(k) for k in range(1, 8)]
SEEDS = [42, 7, 2026, 123, 1024]


def pooled(r, conds):
    t = {}
    for k in SRC:
        for p, rec in r['fam'][FAM][k]['pos'].items():
            assert int(p) > int(k)
            for c in conds:
                for f, v in rec['s'][c].items():
                    t[f] = t.get(f, 0) + v
    return dict(cen=t['cen_sum'] / t['cen_n'], rev=t['rev'], top1=t['top1_ch'], rev_rate=t['rev'] / t['pairs'])


def mask_tot(r):
    t = {}
    for k in SRC:
        for p, rec in r['fam'][FAM][k]['pos'].items():
            for f in ('head_rows', 'ch', 'nJ', 'nat'):
                t[f] = t.get(f, 0) + rec['mask'][f]
    return t


def pm(r, cond):
    recs = [r['fam'][FAM][k]['P'][cond] for k in SRC]
    return dict(dz=sum(x['dz_rel'] for x in recs) / 7, flips=sum(x['n_flip'] for x in recs))


def near(v):
    return 0.009 <= v <= 0.011


out, mism = {}, []
for r in rows:
    m, pe, seed = r['key']
    if m != 'F':
        continue
    o = {}
    for c in ('R', 'N', 'C', 'Hn', 'nc', 'raw'):
        o[c + '_s'] = pooled(r, [c])
        o[c + '_p'] = pm(r, c)
    o['N_rel_p'] = pm(r, 'N_rel')
    o['rI'] = pooled(r, ['rI0', 'rI1', 'rI2'])
    o['rIR'] = pooled(r, ['rIR0', 'rIR1', 'rIR2'])
    g1 = lambda s: s['cen'] >= 0.01 and s['rev'] >= 1 and s['top1'] >= 1
    g2 = lambda p: p['dz'] >= 0.01 and p['flips'] >= 1
    o['R_g1'], o['N_g1'], o['Hn_g1'] = g1(o['R_s']), g1(o['N_s']), g1(o['Hn_s'])
    o['R_g2'], o['N_g2'], o['Hn_g2'], o['N_g2r'] = g2(o['R_p']), g2(o['N_p']), g2(o['Hn_p']), g2(o['N_rel_p'])
    o['R_drev'] = o['R_s']['rev_rate'] - o['rIR']['rev_rate']
    o['N_drev'] = o['N_s']['rev_rate'] - o['rI']['rev_rate']
    o['R_pair'] = sum(r['fam'][FAM][k]['pair']['R']['mean'] for k in SRC) / 7
    o['N_pair'] = sum(r['fam'][FAM][k]['pair']['N']['mean'] for k in SRC) / 7
    mt = mask_tot(r)
    o['nat_frac'] = mt['nat'] / mt['head_rows']
    o['J_frac'] = mt['nJ'] / mt['ch']
    o['near'] = sorted(n for n, v in [('R G1 cen', o['R_s']['cen']), ('N G1 cen', o['N_s']['cen']), ('R G2 dz_rel', o['R_p']['dz']),
                                      ('N G2 dz_rel', o['N_p']['dz']), ('N_rel G2r dz_rel', o['N_rel_p']['dz']),
                                      ('Hn G1 cen', o['Hn_s']['cen']), ('Hn G2 dz_rel', o['Hn_p']['dz'])] if near(v))
    # beat x source co-occurrence of flips (N decomposition), summed over sources
    fr = fc = 0
    for k in SRC:
        fl = r['fam'][FAM][k]['flips']
        a, b, c = set(fl['N']), set(fl['N_rel']), set(fl['N_com'])
        fr += len(a & b)
        fc += len(a & c)
    o['N_full_rel'], o['N_full_com'] = fr, fc
    jt = r['joint'][FAM]
    o['sp_N_rev'] = jt['spearman']['N_rev_absdm']['rho']
    o['add_N'] = jt['additivity']['N']['ratio']
    o['dzNR'] = o['N_p']['dz'] / o['R_p']['dz']
    o['dzC_lt_halfR'] = o['C_p']['dz'] < 0.5 * o['R_p']['dz']
    out[(pe, seed)] = o
    # compare with the judge's per-seed record
    ps = [x for x in J[f'pe{pe}']['per_seed'] if x['seed'] == seed]
    assert len(ps) == 1, (pe, seed)
    ps = ps[0]

    def cmp(name, a, b, tol=1e-9):
        ok = (a == b) if isinstance(a, (bool, int, list, str)) else abs(a - b) <= tol * max(1, abs(a), abs(b))
        if not ok:
            mism.append(((pe, seed), name, a, b))
    cmp('R_g1', o['R_g1'], ps['R_g1_pass']); cmp('N_g1', o['N_g1'], ps['N_g1_pass']); cmp('Hn_g1', o['Hn_g1'], ps['Hn_g1_pass'])
    cmp('R_g2', o['R_g2'], ps['R_g2_pass']); cmp('N_g2', o['N_g2'], ps['N_g2_pass']); cmp('Hn_g2', o['Hn_g2'], ps['Hn_g2_pass'])
    cmp('N_g2r', o['N_g2r'], ps['N_rel_g2_pass'])
    cmp('N_cen', o['N_s']['cen'], ps['N_score']['cen']); cmp('R_cen', o['R_s']['cen'], ps['R_score']['cen'])
    cmp('N_dz', o['N_p']['dz'], ps['N_P']['dz_rel']); cmp('R_dz', o['R_p']['dz'], ps['R_P']['dz_rel'])
    cmp('N_drev', o['N_drev'], ps['N_D_rev']); cmp('R_drev', o['R_drev'], ps['R_D_rev'])
    cmp('N_pair', o['N_pair'], ps['N_pair']['mean']); cmp('R_pair', o['R_pair'], ps['R_pair']['mean'])
    cmp('N_pair_row', o['N_pair'], r['pair'][FAM]['N']['mean']); cmp('R_pair_row', o['R_pair'], r['pair'][FAM]['R']['mean'])
    cmp('nat_frac', o['nat_frac'], ps['nat_frac']); cmp('J_frac', o['J_frac'], ps['J_frac'])
    cmp('dzNR', o['dzNR'], ps['dz_ratio']['N/R']['ratio']); cmp('near', o['near'], sorted(ps['near_threshold']))
    cmp('venn full&rel', fr, ps['venn_N']['full&rel']); cmp('venn full&com', fc, ps['venn_N']['full&com'])


def lab_pass(v):
    s = sum(v)
    return 'shown' if s == len(v) else ('not shown' if s == 0 else 'mixed')


G3P, G3N = 'more reversals than matched-angle random rotations within I', 'fewer reversals than matched-angle random rotations within I'
G4H = 'mean correct-class margin higher than the reference (matched-angle random rotation within I)'
G4L = 'mean correct-class margin lower than the reference (matched-angle random rotation within I)'
res = {}
for pe in (0, 1):
    g = [out[(pe, s)] for s in SEEDS]
    v = {}
    for c in ('R', 'N'):
        v[c + '_G1'] = lab_pass([x[c + '_g1'] for x in g])
        v[c + '_G2'] = lab_pass([x[c + '_g2'] for x in g])
        d = [x[c + '_drev'] for x in g]
        mean = sum(d) / 5
        v[c + '_G3'] = G3P if sum(x > 0 for x in d) >= 4 and mean > 0 else (G3N if sum(x < 0 for x in d) >= 4 and mean < 0 else 'no consistent difference')
        p = [x[c + '_pair'] for x in g]
        v[c + '_G4'] = G4L if sum(x < 0 for x in p) >= 4 else (G4H if sum(x > 0 for x in p) >= 4 else 'mixed')
        v[c + '_G4_vals'] = [round(x, 6) for x in p]
    v['N_G2r'] = lab_pass([x['N_g2r'] for x in g])
    v['PRIMARY'] = 'shown' if all(v[k] == 'shown' for k in ('R_G1', 'R_G2', 'N_G1', 'N_G2')) else 'not shown'
    natok = all(x['nat_frac'] >= 0.01 for x in g)
    v['nat_ok'] = natok
    v['Hn_G1'] = lab_pass([x['Hn_g1'] for x in g]) if natok else 'insufficient'
    v['Hn_G2'] = lab_pass([x['Hn_g2'] for x in g]) if natok else 'insufficient'
    res[pe] = v
    jv = J[f'pe{pe}']['verdicts']
    for k in ('R_G1', 'R_G2', 'R_G3', 'R_G4', 'N_G1', 'N_G2', 'N_G3', 'N_G4', 'N_G2r', 'PRIMARY', 'Hn_G1', 'Hn_G2'):
        if jv[k]['label'] != v[k]:
            mism.append((f'pe{pe}', k, v[k], jv[k]['label']))
    print(f'== bias {"off" if pe == 0 else "on"} (pe{pe})')
    for k, x in v.items():
        print('  ', k, x)
    print('   per seed (42 / 7 / 2026 / 123 / 1024):')
    for nm, f in [('R cen', lambda x: x['R_s']['cen']), ('N cen', lambda x: x['N_s']['cen']), ('R dz_rel', lambda x: x['R_p']['dz']),
                  ('N dz_rel', lambda x: x['N_p']['dz']), ('N_rel dz_rel', lambda x: x['N_rel_p']['dz']), ('R flips', lambda x: x['R_p']['flips']),
                  ('N flips', lambda x: x['N_p']['flips']), ('Hn cen', lambda x: x['Hn_s']['cen']), ('Hn dz_rel', lambda x: x['Hn_p']['dz']),
                  ('R D_rev', lambda x: x['R_drev']), ('N D_rev', lambda x: x['N_drev']), ('nat frac', lambda x: x['nat_frac']),
                  ('J frac', lambda x: x['J_frac']), ('Spearman N rev,|dm|', lambda x: x['sp_N_rev']), ('additivity N', lambda x: x['add_N']),
                  ('N full&rel', lambda x: x['N_full_rel']), ('N full&com', lambda x: x['N_full_com']), ('dz N / R', lambda x: x['dzNR']),
                  ('dz C < 0.5 R', lambda x: x['dzC_lt_halfR']), ('near', lambda x: x['near'])]:
        vals = [f(x) for x in g]
        print('     ', nm, ' / '.join(f'{y:.5f}' if isinstance(y, float) else str(y) for y in vals))

# prediction scoring (section 8)
print()
print('predictions (one item per cell; the two ratio items pool both bias settings):')
sc = []
for pe in (0, 1):
    g = [out[(pe, s)] for s in SEEDS]
    v = res[pe]
    tag = 'off' if pe == 0 else 'on'
    items = [
        (f'R G1 / G2 shown / shown ({tag})', v['R_G1'] == 'shown' and v['R_G2'] == 'shown'),
        (f'N G1 / G2 shown / shown ({tag})', v['N_G1'] == 'shown' and v['N_G2'] == 'shown'),
        (f'primary shown ({tag})', v['PRIMARY'] == 'shown'),
        (f'N G2r shown ({tag})', v['N_G2r'] == 'shown'),
        (f'G3 more (R and N) ({tag})', v['R_G3'] == G3P and v['N_G3'] == G3P),
        (f'G4 higher (R and N) ({tag})', v['R_G4'] == G4H and v['N_G4'] == G4H),
        (f'natural rows 30-90 % all seeds ({tag})', all(0.30 <= x['nat_frac'] <= 0.90 for x in g)),
        (f'Hn G1 / G2 shown / shown ({tag})', v['Hn_G1'] == 'shown' and v['Hn_G2'] == 'shown'),
        (f'J channel 0.5-5 % ({tag})', all(0.005 <= x['J_frac'] <= 0.05 for x in g)),
        (f'Spearman (N rev, |dm_N|) > 0, 5 / 5 ({tag})', all(x['sp_N_rev'] > 0 for x in g)),
        (f'additivity residual N < 0.5, 5 / 5 ({tag})', all(x['add_N'] < 0.5 for x in g)),
        (f'full&rel >= full&com (N), >= 3 / 5 ({tag})', sum(x['N_full_rel'] >= x['N_full_com'] for x in g) >= 3),
    ]
    sc += items
allF = [out[k] for k in out]
sc.append(('dz N / R in [0.85, 1.00], >= 8 / 10', sum(0.85 <= x['dzNR'] <= 1.0 for x in allF) >= 8))
sc.append(('dz C < 0.5 dz R, >= 8 / 10', sum(x['dzC_lt_halfR'] for x in allF) >= 8))
print('   dz N / R in range:', sum(0.85 <= x['dzNR'] <= 1.0 for x in allF), '/ 10;  dz C < 0.5 R:', sum(x['dzC_lt_halfR'] for x in allF), '/ 10')
for nm, ok in sc:
    print('  ', 'HIT ' if ok else 'MISS', nm)
print('   total', sum(ok for _, ok in sc), '/', len(sc))

# M gate
mz = True
for r in rows:
    if r['key'][0] != 'M':
        continue
    for fam in ('bump0.3', 'bump1'):
        for k in SRC:
            s = r['fam'][fam][k]
            for c, rec in s['P'].items():
                if rec['dz'] != 0 or rec['n_flip'] != 0:
                    mz = False
print('M later changes all exactly 0 (all prediction conditions, both amplitudes):', mz)
print()
print('mismatches vs judge:', len(mism))
for m in mism:
    print('  ', m)
