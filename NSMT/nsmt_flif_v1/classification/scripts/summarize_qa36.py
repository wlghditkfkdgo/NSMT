"""MODI 2026-12-27 (qa36 / E38; pre-registered in docs/MODI_PROJECT_LOG.md): the registered judge of qa36 (both studies).

usage (from NSMT/): python -I -B nsmt_flif_v1/classification/scripts/summarize_qa36.py --manifest M --state S --out <folder>
  writes <out>/summary.txt and <out>/decision.json (refuses existing files). Only jobs with <state>/jobs/<id>/DONE whose attempt passes
  the completion checks again (qa36_driver.check_attempt on the raw files) are used; a comparison with a missing job is 'withheld'.

Rules (the stored ones):
  MIT-BIH, 3 paired seeds (42 / 7 / 2026), d_s = 100 (A - B) macro-F1 [%p]: better = mean >= 0.5 and >= 2 of 3 d_s > 0; worse = mean
    <= -0.5 and >= 2 of 3 d_s < 0; else no clear difference. Adoption bar: mean >= 0.1 and energy (syops, 3-run means) A / B <= 1.5.
    Rounding check: the logged F1 has 6 decimals; the verdict is recomputed with A and B moved by -+ 0.5e-6 (2 corners; energies are
    full precision); a flip -> 'withheld (rounding)'.
  ETT, 6 pairs (ETTh1 / ETTm1 x 3 seeds), validation MSE: R = mean(MSE_A / MSE_B - 1); better = R <= -1 % and >= 4 of 6 pairs lower;
    worse = R >= +1 % and >= 4 of 6 higher; else no clear difference. Per dataset (3 pairs, >= 2 of 3): report only.
  Events: kind A ('first contribution 0 -> active') and B ('weak candidate -> top candidate') separately; usefulness = the metric after
    the matched perturbation (mean of 3 draws) minus after the restore (MIT-BIH F1 %p: ctl - restore; ETT: R = mean(MSE_restore /
    MSE_ctl - 1)); 'useful' / 'not useful (restore better)' by the same rules; a seed (pair) with no event of the kind cannot be
    estimated; fewer than 2 seeds (MIT-BIH) / 4 pairs (ETT) with events -> 'estimation impossible' (추정 불가).
  Study 2 stride-8 labels (F, cells 8/8, 16/8, 24/8, 32/8): for each measure X (trained gaps F - S, F - M; fixed-weight dependency
    = base F1 - perturbed F1 [%p], mean of the 5 prefix permutations; relative score change; relative attention-current change):
    'largest at 8/8' = the 8/8 seed-mean is the strict maximum and larger than every other cell in >= 2 of 3 seeds; 'monotone' = the
    seed-means strictly decrease 8 > 16 > 24 > 32. M's fixed-weight dependency must be exactly 0 (sanity; else the judge stops).
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa36_driver as drv                                             # noqa: E402

SEEDS = (42, 7, 2026)
ETT_DS = ('ETTh1', 'ETTm1')
CELLS = ('c16s8', 'c24s12', 'c24s8', 'c8s8', 'c32s8')
S8 = ('c8s8', 'c16s8', 'c24s8', 'c32s8')
EPS6 = 0.5e-6


# ------------------------------------------------------------------------------------------------------------ rules
def rule3(d):
    """d: 3 per-seed differences in %p (A - B)."""
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= 0.5 and pos >= 2) else 'worse' if (m <= -0.5 and neg >= 2) else 'no clear difference'
    return m, pos, neg, v


def mit_cmp(fa, fb, ea=None, eb=None, labels=('better', 'worse')):
    """fa, fb: per-seed F1 (fractions, 6 decimals) of A and B; ea, eb: per-seed energies (or None)."""
    d = [100 * (a - b) for a, b in zip(fa, fb)]
    m, pos, neg, v = rule3(d)
    alt = set()
    for s in (1, -1):
        alt.add(rule3([100 * ((a + s * EPS6) - (b - s * EPS6)) for a, b in zip(fa, fb)])[3])
    ex = (st.mean(ea) / st.mean(eb)) if ea and eb else None
    bar = None if ex is None else ('pass' if (m >= 0.1 and ex <= 1.5) else 'below')
    bars = set() if ex is None else {('pass' if (rule3([100 * ((a + s * EPS6) - (b - s * EPS6)) for a, b in zip(fa, fb)])[0] >= 0.1
                                               and ex <= 1.5) else 'below') for s in (1, -1)}
    vv = v.replace('better', labels[0]).replace('worse', labels[1])
    if len(alt | {v}) > 1:
        vv = f'withheld (rounding: {sorted(alt | {v})})'
    if bar is not None and len(bars | {bar}) > 1:
        bar = 'withheld (rounding)'
    return dict(d=d, mean=m, pos=pos, neg=neg, verdict=vv, energy_x=ex, bar=bar)


def mit_cmp_exact(fa, fb, labels=('better', 'worse')):
    """the same rule on full-precision values (evaluation outputs): no rounding check."""
    d = [100 * (a - b) for a, b in zip(fa, fb)]
    m, pos, neg, v = rule3(d)
    return dict(d=d, mean=m, pos=pos, neg=neg, verdict=v.replace('better', labels[0]).replace('worse', labels[1]))


def ett_cmp(ma, mb, n_need=4, labels=('better', 'worse')):
    """ma, mb: paired MSE lists (A, B)."""
    r = [a / b - 1 for a, b in zip(ma, mb)]
    R = st.mean(r)
    lo, hi = sum(x < 0 for x in r), sum(x > 0 for x in r)
    v = 'better' if (R <= -0.01 and lo >= n_need) else 'worse' if (R >= 0.01 and hi >= n_need) else 'no clear difference'
    return dict(r=r, R=R, lower=lo, higher=hi, verdict=v.replace('better', labels[0]).replace('worse', labels[1]))


def labels_s8(vals):
    """vals: {cell: [3 per-seed values]} for the stride-8 cells -> ('largest at 8/8', 'monotone') as yes / no, with the means."""
    mean = {c: st.mean(vals[c]) for c in S8}
    others = [c for c in S8 if c != 'c8s8']
    largest = all(mean['c8s8'] > mean[c] for c in others) and \
        all(sum(vals['c8s8'][i] > vals[c][i] for i in range(3)) >= 2 for c in others)
    mono = all(mean[S8[i]] > mean[S8[i + 1]] for i in range(3))
    return dict(means=mean, largest_at_8=('yes' if largest else 'no'), monotone=('yes' if mono else 'no'))


# ------------------------------------------------------------------------------------------------------------ data
class Data:
    def __init__(self, manifest, state):
        self.man = json.load(open(manifest))
        self.state = state
        self.rec, self.missing, self.bad = {}, [], {}
        for j in self.man['jobs']:
            jd = os.path.join(state, 'jobs', j['id'])
            if not os.path.exists(os.path.join(jd, 'DONE')):
                self.missing.append(j['id'])
                continue
            att = os.path.join(jd, json.load(open(os.path.join(jd, 'DONE')))['attempt'])
            k = int(os.path.basename(att)[1:])
            log_root = os.path.join(drv.NSMT, drv.SUITE[j['task']], j['id'], f'a{k}')
            argv = [x.replace('{LOG}', log_root).replace('{MITDATA}', self.man['placeholders']['{MITDATA}'])
                    .replace('{ETTDATA}', self.man['placeholders']['{ETTDATA}']) for x in j['argv']]
            chk = drv.check_attempt(j, att, log_root, argv)
            if not chk['ok']:
                self.bad[j['id']] = chk['why']
                continue
            ev = json.load(open(os.path.join(att, 'eval.json')))
            r = dict(job=j, att=att, chk=chk, ev=ev)
            if j['task'] == 'mitbih':
                r['f1'] = chk['val_f1_csv']
            else:
                fp = json.load(open(os.path.join(chk['run'], 'log', 'last', 'full_precision.json')))
                fb = json.load(open(os.path.join(chk['run'], 'log', 'full_precision.json')))
                r['mse'], r['mae'], r['mse_best'] = float(fp['mse']), float(fp['mae']), float(fb['mse'])
            r['energy'] = float(ev['energy']['syn_energy_uJ']) if 'energy' in ev else None
            self.rec[j['id']] = r

    def get(self, jid):
        return self.rec.get(jid)

    def mit(self, cell, cond):
        ids = [f'mit-{cell}-{cond}-s{s}' for s in SEEDS]
        rs = [self.get(i) for i in ids]
        return None if any(r is None for r in rs) else rs

    def ett(self, cond):
        ids = [f'ett-{ds}-{cond}-s{s}' for ds in ETT_DS for s in SEEDS]
        rs = [self.get(i) for i in ids]
        return None if any(r is None for r in rs) else rs


def withheld(*ids):
    return dict(verdict='withheld (missing or failed runs)', missing=[i for i in ids])


# ------------------------------------------------------------------------------------------------------------ judge
def judge(D):
    out = dict(missing=D.missing, failed=D.bad, n_used=len(D.rec), n_jobs=len(D.man['jobs']))
    # reproduction checks
    same = {jid: r['chk'].get('stored_identical') for jid, r in D.rec.items() if 'stored_identical' in r['chk']}
    out['stored_identity'] = dict(checked=len(same), identical=sum(1 for v in same.values() if v),
                                  not_identical=sorted(k for k, v in same.items() if not v),
                                  gates={g: same.get(g) for g in D.man['gates']})
    # ---------------- study 1, MIT-BIH 16/8
    s1m = {}
    for a, b in (('fb', 'F'), ('fb', 'nou'), ('fb', 'inj'), ('inj', 'F'), ('nou', 'F')):
        A, B = D.mit('c16s8', a), D.mit('c16s8', b)
        s1m[f'{a}-{b}'] = withheld(a, b) if not (A and B) else mit_cmp([r['f1'] for r in A], [r['f1'] for r in B],
                                                                         [r['energy'] for r in A], [r['energy'] for r in B])
    for k in ('fb', 'nou'):
        A = D.mit('c16s8', k)
        if not A:
            s1m[f'{k}@r'] = withheld(k)
            continue
        sw = [r['ev']['rsweep'] for r in A]
        s1m[f'{k}@1-{k}@0'] = mit_cmp_exact([x['1']['f1'] for x in sw], [x['0']['f1'] for x in sw])
        s1m[f'{k}@r-{k}@1'] = {str(rr): mit_cmp_exact([x[str(rr)]['f1'] for x in sw], [x['1']['f1'] for x in sw]) for rr in (2, 3, 4, 5)}
        s1m[f'{k} energy r1 / r0'] = st.mean(r['energy'] for r in A) / st.mean(float(r['ev']['energy_r0']['syn_energy_uJ']) for r in A)
    F = D.mit('c16s8', 'F')
    if F:
        s1m['zeroshot F_fb@r - F@0 (report only)'] = {str(rr): mit_cmp_exact([r['ev']['zeroshot_fb'][str(rr)]['f1'] for r in F],
                                                                               [r['ev']['base']['f1'] for r in F]) for rr in (1, 2, 3, 4, 5)}
    s1m['events'] = {k: events(D.mit('c16s8', k), 'mitbih') for k in ('fb', 'nou')}
    out['study1_mitbih'] = s1m
    # ---------------- study 1, ETT
    s1e = {}
    for a, b in (('fb', 'F'), ('fb', 'nou'), ('fb', 'inj'), ('inj', 'F'), ('nou', 'F')):
        A, B = D.ett(a), D.ett(b)
        if not (A and B):
            s1e[f'{a}-{b}'] = withheld(a, b)
            continue
        c = ett_cmp([r['mse'] for r in A], [r['mse'] for r in B])
        c['per_dataset'] = {ds: ett_cmp([r['mse'] for r in A[i * 3:(i + 1) * 3]], [r['mse'] for r in B[i * 3:(i + 1) * 3]], n_need=2)
                            for i, ds in enumerate(ETT_DS)}
        c['mae'] = ett_cmp([r['mae'] for r in A], [r['mae'] for r in B])
        c['best_weights_mse'] = ett_cmp([r['mse_best'] for r in A], [r['mse_best'] for r in B])
        c['energy_x'] = st.mean(r['energy'] for r in A) / st.mean(r['energy'] for r in B)
        s1e[f'{a}-{b}'] = c
    for k in ('fb', 'nou'):
        A = D.ett(k)
        if not A:
            s1e[f'{k}@r'] = withheld(k)
            continue
        sw = [r['ev']['rsweep'] for r in A]
        s1e[f'{k}@1-{k}@0'] = ett_cmp([x['1']['mse'] for x in sw], [x['0']['mse'] for x in sw])
        s1e[f'{k}@r-{k}@1'] = {str(rr): ett_cmp([x[str(rr)]['mse'] for x in sw], [x['1']['mse'] for x in sw]) for rr in (2, 3, 4, 5)}
    F = D.ett('F')
    if F:
        s1e['zeroshot F_fb@r - F@0 (report only)'] = {str(rr): ett_cmp([r['ev']['zeroshot_fb'][str(rr)]['mse'] for r in F],
                                                                        [r['ev']['base']['mse'] for r in F]) for rr in (1, 2, 3, 4, 5)}
    s1e['events'] = {k: events(D.ett(k), 'ett') for k in ('fb', 'nou')}
    out['study1_ett'] = s1e
    # ---------------- study 2, MIT-BIH
    s2 = {}
    for c in CELLS:
        cc = {}
        for a, b in (('F', 'S'), ('F', 'M'), ('M', 'S'), ('F', 'D')):
            A, B = D.mit(c, a), D.mit(c, b)
            cc[f'{a}-{b}'] = withheld(a, b) if not (A and B) else mit_cmp([r['f1'] for r in A], [r['f1'] for r in B],
                                                                           [r['energy'] for r in A], [r['energy'] for r in B])
        for k in ('F', 'S', 'M'):
            A = D.mit(c, k)
            cc[f'dep {k}'] = withheld(k) if not A else dep_summary(A)
        A, B = D.mit(c, 'F'), D.mit(c, 'D')
        if A and B:
            cc['cost F vs D'] = dict(F_syn_uJ=st.mean(r['energy'] for r in A), D_syn_uJ=st.mean(r['energy'] for r in B),
                                     F_params=A[0]['ev']['params'], D_params=B[0]['ev']['params'],
                                     F_neuron=mean_neuron(A), D_neuron=mean_neuron(B))
        s2[c] = cc
    between = {}
    for a, b, what in (('c24s8', 'c16s8', 'patch length 24 vs 16 at the same 24 end points'),
                       ('c24s8', 'c24s12', 'end points 24 vs 16 at the same patch 24'),
                       ('c16s8', 'c24s12', 'the first pair (16/8 vs 24/12)')):
        A, B = D.mit(a, 'F'), D.mit(b, 'F')
        between[f'F {a} - F {b}'] = withheld(a, b) if not (A and B) else dict(what=what, **mit_cmp([r['f1'] for r in A], [r['f1'] for r in B],
                                                                                                    [r['energy'] for r in A], [r['energy'] for r in B]))
        for g in (('F', 'S'), ('F', 'M')):
            ga, gb = gap(D, a, *g), gap(D, b, *g)
            between[f'({g[0]}-{g[1]}) {a} - ({g[0]}-{g[1]}) {b} (report only)'] = withheld(a, b) if ga is None or gb is None else \
                dict(what=what, **mit_cmp_exact([x / 100 for x in ga], [x / 100 for x in gb], labels=('larger', 'smaller')))
    s2['between cells'] = between
    lab = {}
    for name, fn in (('F-S', lambda c: gap(D, c, 'F', 'S')), ('F-M', lambda c: gap(D, c, 'F', 'M')),
                     ('dep F (F1 drop %p)', lambda c: dep_vals(D, c, 'F', 'drop')), ('dep F score_rel', lambda c: dep_vals(D, c, 'F', 'score_rel')),
                     ('dep F attn_rel', lambda c: dep_vals(D, c, 'F', 'attn_rel')), ('dep F mem_rel', lambda c: dep_vals(D, c, 'F', 'mem_rel'))):
        v = {c: fn(c) for c in S8}
        lab[name] = withheld(*S8) if any(x is None for x in v.values()) else labels_s8(v)
    s2['stride-8 labels'] = lab
    out['study2_mitbih'] = s2
    return out


def gap(D, c, a, b):
    A, B = D.mit(c, a), D.mit(c, b)
    return None if not (A and B) else [100 * (x['f1'] - y['f1']) for x, y in zip(A, B)]


def dep_vals(D, c, k, what):
    A = D.mit(c, k)
    if not A:
        return None
    out = []
    for r in A:
        dp = r['ev']['dep']
        if what == 'drop':
            out.append(st.mean(100 * (dp['base']['f1'] - p['metric']['f1']) for p in dp['perms']))
        else:
            out.append(st.mean(p[what] for p in dp['perms']))
    return out


def dep_summary(A):
    rows = []
    for r in A:
        dp = r['ev']['dep']
        rows.append(dict(seed=r['job']['seed'], n_pre=dp['n_pre'], base_f1=dp['base']['f1'],
                         drop_pp=st.mean(100 * (dp['base']['f1'] - p['metric']['f1']) for p in dp['perms']),
                         drop_pp_each=[100 * (dp['base']['f1'] - p['metric']['f1']) for p in dp['perms']],
                         mem_rel=st.mean(p['mem_rel'] for p in dp['perms']), score_rel=st.mean(p['score_rel'] for p in dp['perms']),
                         attn_rel=st.mean(p['attn_rel'] for p in dp['perms']), flip=st.mean(p['flip'] for p in dp['perms'])))
    if A[0]['job']['cond'] == 'M':
        nz = [x for x in rows if x['drop_pp'] != 0 or x['mem_rel'] != 0 or x['score_rel'] != 0 or x['attn_rel'] != 0 or x['flip'] != 0]
        if nz:
            raise SystemExit(f'sanity: the memoryless model M changed under a prefix permutation: {nz}')
    return dict(rows=rows, drop_pp_mean=st.mean(x['drop_pp'] for x in rows), score_rel_mean=st.mean(x['score_rel'] for x in rows),
                attn_rel_mean=st.mean(x['attn_rel'] for x in rows), mem_rel_mean=st.mean(x['mem_rel'] for x in rows))


def mean_neuron(A):
    keys = [k for k in A[0]['ev']['energy']['neuron'] if isinstance(A[0]['ev']['energy']['neuron'][k], float)]
    return {k: st.mean(r['ev']['energy']['neuron'][k] for r in A) for k in keys}


def events(A, task):
    if not A:
        return withheld('events')
    res = {}
    for kind in ('A', 'B'):
        per = []
        for r in A:
            e = r['ev']['events']
            n = int(e['counts'][kind])
            ctl = [e[f'ctl_{kind}'][str(g)] for g in (0, 1, 2)]
            mass = [e['ctl_mass'][f'{kind}{g}'] for g in (0, 1, 2)]
            row = dict(id=r['job']['id'], events=n, rows_with=int(e['counts'][f'rows_with_{kind}']), eligible=int(e['counts']['eligible']),
                       rows=int(e['counts']['rows']), ctl_matched_abs_frac=[(m['applied_abs'] / m['total_abs']) if m['total_abs'] else None for m in mass])
            if task == 'mitbih':
                row.update(base=e['base']['f1'], restore=e[f'restore_{kind}']['f1'], ctl=st.mean(c['f1'] for c in ctl))
            else:
                row.update(base=e['base']['mse'], restore=e[f'restore_{kind}']['mse'], ctl=st.mean(c['mse'] for c in ctl))
            per.append(row)
        ok = [p for p in per if p['events'] > 0]
        need = 2 if task == 'mitbih' else 4
        if len(ok) < need:
            res[kind] = dict(per=per, verdict='estimation impossible (추정 불가)', with_events=len(ok))
            continue
        if task == 'mitbih':
            c = mit_cmp_exact([p['ctl'] for p in ok], [p['restore'] for p in ok], labels=('useful', 'not useful (restore better)')) \
                if len(ok) == 3 else dict(d=[100 * (p['ctl'] - p['restore']) for p in ok], verdict='estimation impossible (추정 불가: < 3 seeds)')
            c['restore-base'] = [100 * (p['restore'] - p['base']) for p in ok]
            c['ctl-base'] = [100 * (p['ctl'] - p['base']) for p in ok]
        else:
            c = ett_cmp([p['restore'] for p in ok], [p['ctl'] for p in ok], n_need=4, labels=('not useful (restore better)', 'useful')) \
                if len(ok) == 6 else dict(r=[p['restore'] / p['ctl'] - 1 for p in ok], verdict='estimation impossible (추정 불가: < 6 pairs)')
            c['restore/base-1'] = [p['restore'] / p['base'] - 1 for p in ok]
            c['ctl/base-1'] = [p['ctl'] / p['base'] - 1 for p in ok]
        res[kind] = dict(per=per, with_events=len(ok), **c)
    return res


# ------------------------------------------------------------------------------------------------------------ text
def fmt(x, nd=3):
    return 'NA' if x is None else (f'{x:+.{nd}f}' if isinstance(x, float) else str(x))


def text(o):
    L = [f"qa36 judge: {o['n_used']} / {o['n_jobs']} jobs used; missing {len(o['missing'])}, failed {len(o['failed'])}"]
    if o['failed']:
        L += [f'  FAILED {k}: {v}' for k, v in o['failed'].items()]
    si = o['stored_identity']
    L.append(f"stored-history identity (QA15 val stage / QA21 rule (b) lines): {si['identical']} / {si['checked']} identical; gates {si['gates']}; "
             f"not identical {si['not_identical']}")

    def cmpline(name, c):
        if 'R' in c:
            return f"  {name:28s} R {100 * c['R']:+.2f} %  lower {c['lower']} / higher {c['higher']}  -> {c['verdict']}" + \
                (f"  energy x {c['energy_x']:.3f}" if c.get('energy_x') else '')
        if 'mean' in c:
            return (f"  {name:28s} {' '.join(f'{x:+.3f}' for x in c['d'])}  mean {c['mean']:+.3f} %p  -> {c['verdict']}" +
                    (f"  energy x {c['energy_x']:.3f}  bar {c['bar']}" if c.get('energy_x') else ''))
        return f"  {name:28s} {c.get('verdict')}"
    for sec, title in (('study1_mitbih', 'Study 1 MIT-BIH 16/8 (A - B, %p; seeds 42 / 7 / 2026)'), ('study1_ett', 'Study 1 ETT 96 -> 96 (6 pairs)')):
        L.append(title)
        for k, c in o[sec].items():
            if k == 'events':
                for m, ev in c.items():
                    for kind in ('A', 'B'):
                        e = ev.get(kind, ev)
                        L.append(f"  events {m} kind {kind}: " + (', '.join(f"{p['id']} n={p['events']}" for p in e.get('per', []))) +
                                 f"  -> {e.get('verdict')}" + (f"  (mean {e['mean']:+.3f} %p)" if 'mean' in e else '') +
                                 (f"  (R {100 * e['R']:+.2f} %)" if 'R' in e else ''))
            elif isinstance(c, dict) and all(isinstance(v, dict) for v in c.values()) and 'verdict' not in c and 'R' not in c:
                for kk, cc in c.items():
                    L.append(cmpline(f'{k} r={kk}', cc))
            elif isinstance(c, dict):
                L.append(cmpline(k, c))
            else:
                L.append(f'  {k:28s} {c:.4f}')
    L.append('Study 2 MIT-BIH (A - B, %p)')
    for c, cc in o['study2_mitbih'].items():
        if c in ('between cells', 'stride-8 labels'):
            continue
        L.append(f' cell {c}')
        for k, v in cc.items():
            if k.startswith('dep '):
                L.append(f"  {k:28s} " + (f"drop {v['drop_pp_mean']:+.3f} %p  score_rel {v['score_rel_mean']:.4f}  attn_rel {v['attn_rel_mean']:.4f}  "
                                          f"mem_rel {v['mem_rel_mean']:.4f}" if 'rows' in v else v['verdict']))
            elif k == 'cost F vs D':
                L.append(f"  {k:28s} syops uJ F {v['F_syn_uJ']:.4f} D {v['D_syn_uJ']:.4f} (x {v['F_syn_uJ'] / v['D_syn_uJ']:.3f}); params F {v['F_params']} D {v['D_params']}")
            else:
                L.append(cmpline(k, v))
    L.append(' between cells')
    for k, v in o['study2_mitbih']['between cells'].items():
        L.append(cmpline(k, v))
    L.append(' stride-8 labels (8/8, 16/8, 24/8, 32/8 seed means)')
    for k, v in o['study2_mitbih']['stride-8 labels'].items():
        L.append(f"  {k:28s} " + (' '.join(f"{c} {v['means'][c]:+.4f}" for c in S8) + f"  largest at 8/8: {v['largest_at_8']}  monotone: {v['monotone']}"
                                   if 'means' in v else v['verdict']))
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--state', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in ('summary.txt', 'decision.json'):
        if os.path.exists(os.path.join(a.out, f)):
            raise SystemExit(f'{a.out}/{f} exists')
    D = Data(a.manifest, a.state)
    o = judge(D)
    with open(os.path.join(a.out, 'decision.json'), 'w') as f:
        json.dump(o, f, indent=1, allow_nan=False, default=str)
    t = text(o)
    with open(os.path.join(a.out, 'summary.txt'), 'w') as f:
        f.write(t)
    print(t)


if __name__ == '__main__':
    main()
