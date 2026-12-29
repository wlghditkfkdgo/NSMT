"""MODI 2026-12-29 (qa40 / E42): my own recomputation, from other files than the judge and without its code.

usage (classification folder): <env python> -I -B scripts/recompute_qa40.py --state <qa40 state> --manifest <json> --decision <decision_qa40.json> [--ref_root <folder>]

The judge reads the RESULT rows. Here: MIT-BIH macro-F1 from the confusion matrices in the run folders (new and stored runs), ETT errors of the new runs from
full_precision.json and of the stored runs from final+result.csv in their run folders (best-validation and last-epoch weights), the lowest validation L1 from
val_inner.csv, energies from the operation counts. Differences, relative changes, means, signs, t intervals and p values (Student t distribution integrated
numerically here, no scipy), Holm, the exact sign-flip test (integer bit masks), all verdicts, sentences, adoption, cost table; every number of the decision
file is compared. The 0.9 / 4.6 pJ energy of the projection is recomputed from D and r.
"""
import argparse
import csv
import json
import math
import os

ap = argparse.ArgumentParser()
for k in ('state', 'manifest', 'decision'):
    ap.add_argument('--' + k, required=True)
a = ap.parse_args()
dec, man = json.load(open(a.decision)), json.load(open(a.manifest))
bad, n, used = [], 0, set()
R, S3, S5 = (16, 32, 64), (42, 7, 2026), (42, 7, 2026, 123, 1024)
WID = dict(ETTh1=32, ETTh2=64, ETTm1=64, ETTm2=64)
HOR = (96, 192, 336, 720)
avg = lambda v: math.fsum(v) / len(v)


def leaf(path):
    x = dec
    for p in path:
        x = x[p]
    return x


def same(path, mine, tol=1e-9):
    """compare one leaf (number, list of numbers, text or bool) of the decision file"""
    global n
    used.add(tuple(path))
    his = leaf(path)
    if isinstance(mine, (list, tuple)):
        if len(his) != len(mine):
            bad.append(f'{path}: {len(his)} values against {len(mine)}')
        for x, y in zip(his, mine):
            n += 1
            if not abs(x - y) <= tol:
                bad.append(f'{path}: {x} against {y}')
        return
    n += 1
    if isinstance(mine, (str, bool)) or isinstance(his, (str, bool)):
        if type(his) is not type(mine) or his != mine:
            bad.append(f'{path}: {his!r} against {mine!r}')
    elif not abs(his - mine) <= tol:
        bad.append(f'{path}: {his} against {mine}')


def folder(jid):
    d = os.path.join(a.state, 'jobs', jid)
    return open(os.path.join(d, json.load(open(os.path.join(d, 'DONE')))['attempt'], 'run_dir.txt')).read().strip()


def table(p, sep=','):
    L = [l.rstrip('\n').split(sep) for l in open(p) if l.strip()]
    return dict(zip(L[-2], L[-1]))


def f1(run):
    """macro-F1 and class F1 in % from the confusion matrix (rows = labels)"""
    c = [[int(x) for x in l.split(',')[1:]] for l in open(os.path.join(run, 'log', 'confusion_matrix.csv')).read().split()[1:]]
    if [len(x) for x in c] != [5] * 5 or sum(map(sum, c)) != 32833:
        bad.append(f'{run}: confusion matrix')
    k = [200. * c[i][i] / (sum(c[i]) + sum(c[t][i] for t in range(5))) for i in range(5)]
    return avg(k), k


def energy(run, mit, part=None):
    """synaptic energy in uJ from the operation counts; -> (value, tolerance)"""
    if mit:
        t = table(os.path.join(run, 'log', 'final+result.csv'), ', ')
        ops = [float(t[k].split()[0]) for k in ('ACop', 'MACop')]
        val = float(t['total_fft_uJ']) - float(t['neuron_model_fft_uJ'])
        if abs(.9 * ops[0] + 4.6 * ops[1] - val) > .005 * 5.5 + 1e-6 or not (t['ACop'] + t['MACop']).count(' M Ops') == 2:
            bad.append(f'{run}: energy {val} against operations {ops}')
        return val
    t = table(os.path.join(run, 'log', 'final+result.csv'))
    val = .9 * float(t['AC_op_M']) + 4.6 * float(t['MAC_op_M'])
    if abs(val - float(t['syn_energy_uJ'])) > 5e-5 * 5.5 + 1e-6:
        bad.append(f'{run}: energy')
    return float(t['syn_energy_uJ'])


def cdf(t, v):
    """Student t distribution function: Simpson integration of the density from 0"""
    c = math.exp(math.lgamma((v + 1) / 2) - math.lgamma(v / 2)) / math.sqrt(v * math.pi)
    m, x = 4000, abs(t)
    # substitution t = sqrt(v) tan(u): the density becomes c sqrt(v) cos(u)^(v - 1)
    top = math.atan(x / math.sqrt(v))
    h = top / m
    s = math.fsum((1 if i in (0, m) else 4 if i % 2 else 2) * math.cos(i * h) ** (v - 1) for i in range(m + 1))
    half = c * math.sqrt(v) * s * h / 3
    return .5 + half if t >= 0 else .5 - half


def quantile(q, v):
    lo, hi = 0., 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid, v) < q else (lo, mid)
    return (lo + hi) / 2


Q = {v: quantile(.975, v) for v in (2, 3, 4, 15)}


def tstat(d):
    m, k = avg(d), len(d)
    s = math.sqrt(math.fsum((x - m) ** 2 for x in d) / (k - 1))
    se = s / math.sqrt(k)
    tot = abs(math.fsum(d))
    cnt = 0
    for b in range(1 << k):
        cnt += abs(math.fsum(x if b >> i & 1 else -x for i, x in enumerate(d))) >= tot - 1e-12 * math.fsum(map(abs, d))
    return dict(n=k, mean=m, sd=s, lo=m - Q[k - 1] * se, hi=m + Q[k - 1] * se, p=2 * (1 - cdf(abs(m) / se, k - 1)), p_flip=cnt / (1 << k), pos=sum(x > 0 for x in d), neg=sum(x < 0 for x in d))


def holm(p):
    q = {}
    left, top = sorted(p, key=p.get), 0.
    m = len(left)
    for i, k in enumerate(left):
        top = max(top, min(1., p[k] * (m - i)))
        q[k] = top
    return q


def words(stat, rule, good):
    side = {good: '좋다'}
    f = lambda v: 'NSMT보다 ' + side.get(v, '나쁘다')
    none = 'no clear difference'
    if stat == none and rule == none:
        return '통계 판단과 기존 기준 모두 차이를 보이지 않았다 (같다는 뜻은 아니다)'
    if stat == none:
        return f'기존 기준에서만 {f(rule)}; 통계 판단은 차이를 확인하지 못했다'
    if rule == none:
        return f'통계 판단에서만 {f(stat)}; 크기는 기존 기준에 못 미친다'
    return f'통계 판단과 기존 기준 모두에서 {f(stat)}' if stat == rule else '통계 판단과 기존 기준의 방향이 다르다'


none = 'no clear difference'
jobs = {(j['dataset'], j['pred_len'], j['rank'], j['seed']): j for j in man['jobs']}
if len(jobs) != 159:
    bad.append(f'{len(jobs)} jobs')
run = {k: folder(j['id']) for k, j in jobs.items()}
old = {k: v['row']['dir'] for k, v in man['stored'].items()}
QN = 'data_block.0.ssa.q_lif.neuron'
rq = {k: [float(x['rho']) for x in csv.DictReader(open(os.path.join(d, 'log', 'neuron_energy.csv'))) if x['module'] == QN][0] for k, d in run.items()}

# ---------------------------------------------------------------- MIT-BIH: values recomputed from integers against 6 decimals in the rows (1e-4 %p)
TOL = 1.01e-4
F = [f1(old[f'F|MIT|None|{s}']) for s in S5]
G = [f1(old[f'mem|MIT|None|{s}'])[0] for s in S3]
D = [f1(old[f'D|MIT|None|{s}'])[0] for s in S5]
eF = [energy(old[f'F|MIT|None|{s}'], True) for s in S5]
same(['mit', 'F'], [x for x, _ in F], TOL), same(['mit', 'mem'], G, TOL), same(['mit', 'D'], D, TOL), same(['mit', 'energy_F'], eF, 1e-9)
same(['mit', 'class_F'], [avg([k[i] for _, k in F]) for i in range(5)], TOL)
V, keep = {}, {}
for r in R:
    p = ['mit', f'r{r}']
    v = [f1(run['MIT', None, r, s]) for s in S5]
    V[r] = [x for x, _ in v]
    d = [x - y for x, (y, _) in zip(V[r], F)]
    e = [energy(run['MIT', None, r, s], True) for s in S5]
    m = avg(d)
    same(p + ['values'], V[r], TOL), same(p + ['diff'], d, 2 * TOL), same(p + ['energy'], e, 1e-9)
    same(p + ['class_f1'], [avg([k[i] for _, k in v]) for i in range(5)], TOL)
    t = tstat(d)
    for k in ('n', 'pos', 'neg', 'p_flip'):
        same(p + [k], t[k])
    same(p + ['mean'], m, 2 * TOL), same(p + ['lo'], t['lo'], 6 * TOL), same(p + ['hi'], t['hi'], 6 * TOL), same(p + ['p'], t['p'], 2e-3)
    same(p + ['sd'], t['sd'], 2 * TOL), same(p + ['sd_values'], tstat(V[r])['sd'], 2 * TOL)
    ratio = avg([x / y for x, y in zip(e, eF)])
    same(p + ['energy_ratio'], ratio, 1e-9)
    rule = 'higher' if m >= .5 and t['pos'] >= 4 else 'lower' if m <= -.5 and t['neg'] >= 4 else none
    same(p + ['rule'], rule), same(p + ['observed'], abs(m) >= .1), same(p + ['adopt'], m >= .1 and ratio <= 1.5)
    keep[r] = (t['p'], m, rule)
    for nm, ref, k in (('vs_mem', G, 3), ('vs_D', D, 5)):
        q = [x - y for x, y in zip(V[r], ref)]
        same(p + [nm, 'diff'], q, 2 * TOL), same(p + [nm, 'mean'], avg(q), 2 * TOL), same(p + [nm, 'pos'], sum(x > 0 for x in q)), same(p + [nm, 'n'], k)
        if len(q) != k:
            bad.append(f'{nm}: {len(q)} seeds')
d = [x - y for x, (y, _) in zip(G, F)]
same(['mit', 'mem-F', 'diff'], d, 2 * TOL), same(['mit', 'mem-F', 'mean'], avg(d), 2 * TOL), same(['mit', 'mem-F', 'pos'], sum(x > 0 for x in d)), same(['mit', 'mem-F', 'n'], 3)
for r, q in holm({r: k[0] for r, k in keep.items()}).items():
    st = ('higher' if keep[r][1] > 0 else 'lower') if q < .05 else none
    same(['mit', f'r{r}', 'p_holm'], q, 6e-3), same(['mit', f'r{r}', 'stat'], st), same(['mit', f'r{r}', 'reading'], words(st, keep[r][2], 'higher'))

# ---------------------------------------------------------------- ETT: errors in full precision against 6 decimals in the rows
C = [(c, h) for c in WID for h in HOR]


def ett(d, new):
    o = {}
    for nm, sub in (('', ''), ('last_', 'last')):
        if new:
            z = json.load(open(os.path.join(d, 'log', sub, 'full_precision.json')))
            o[nm + 'mse'], o[nm + 'mae'] = z['mse'], z['mae']
        else:
            z = table(os.path.join(d, 'log', sub, 'final+result.csv'))
            o[nm + 'mse'], o[nm + 'mae'] = float(z['mse']), float(z['mae'])
    o['val'] = min(float(x['val_loss']) for x in csv.DictReader(open(os.path.join(d, 'log', 'val_inner.csv'))))
    o['e'] = energy(d, False)
    return o


base = {(c, h, s): ett(old[f'F|{c}|{h}|{s}'], False) for c, h in C for s in S3}
spk = {(c, h, s): ett(old[f'D|{c}|{h}|{s}'], False) for c in WID for h in (96, 720) for s in S3}
new = {(c, h, r, s): ett(run[c, h, r, s], True) for c, h in C for r in R for s in S3}
TP = 4e-4                                                               # relative changes in %: rounding of two values near 0.3 at 5e-7
ptol = lambda t: 1e-9 + min(.05, TP / (t['sd'] / math.sqrt(t['n'])))    # what that rounding can move in a p value (the density of t is below 0.4, two sides)
keep = {}
for r in R:
    p = ['ett', f'r{r}']
    rel = lambda k, c, h, s, ref=base: 100 * (new[c, h, r, s][k] - ref[c, h, s][k]) / ref[c, h, s][k]
    A = {k: {(c, h): [rel(k, c, h, s) for s in S3] for c, h in C} for k in ('mse', 'mae', 'last_mse', 'last_mae', 'val', 'e')}
    flat = lambda k: [x for v in A[k].values() for x in v]
    t = tstat([avg(v) for v in A['mse'].values()])
    for k in ('n', 'pos', 'neg'):
        same(p + [k], t[k])
    same(p + ['p_flip'], t['p_flip'], ptol(t) + 1e-3)
    for k in ('mean', 'sd', 'lo', 'hi'):
        same(p + [k], t[k], TP)
    same(p + ['p'], t['p'], ptol(t))
    m, low, high = avg(flat('mse')), sum(x < 0 for x in flat('mse')), sum(x > 0 for x in flat('mse'))
    rule = 'lower' if m <= -1 and low >= 32 else 'higher' if m >= 1 and high >= 32 else none
    same(p + ['pairs_lower'], low), same(p + ['pairs_higher'], high), same(p + ['rule'], rule)
    dd = {k: avg([new[c, h, r, s][k] - base[c, h, s][k] for c, h in C for s in S3]) for k in ('mse', 'mae', 'last_mse')}
    er = avg([new[c, h, r, s]['e'] / base[c, h, s]['e'] for c, h in C for s in S3])
    same(p + ['d_mse'], dd['mse'], 1.1e-6), same(p + ['d_mae'], dd['mae'], 1.1e-6), same(p + ['observed'], abs(dd['mse']) >= .001), same(p + ['energy_ratio'], er, 1e-9)
    same(p + ['adopt'], dd['mse'] <= -.001 and dd['mae'] <= -.001 and er <= 1.5)
    u = tstat([avg(v) for v in A['mae'].values()])
    for k in ('n', 'pos', 'neg'):
        same(p + ['mae', k], u[k])
    for k in ('mean', 'sd', 'lo', 'hi'):
        same(p + ['mae', k], u[k], TP)
    same(p + ['mae', 'p'], u['p'], ptol(u)), same(p + ['mae', 'p_flip'], u['p_flip'], ptol(u) + 1e-3)
    same(p + ['mae', 'pairs_lower'], sum(x < 0 for x in flat('mae'))), same(p + ['mae', 'pairs_higher'], sum(x > 0 for x in flat('mae')))
    same(p + ['last', 'mse'], avg(flat('last_mse')), TP), same(p + ['last', 'mae'], avg(flat('last_mae')), TP), same(p + ['last', 'pairs_lower'], sum(x < 0 for x in flat('last_mse')))
    same(p + ['last', 'd_mse'], dd['last_mse'], 1.1e-6)
    same(p + ['val_l1', 'mean'], avg(flat('val')), TP), same(p + ['val_l1', 'pairs_lower'], sum(x < 0 for x in flat('val')))
    if set(leaf(p + ['cells'])) != {f'{c}-{h}' for c, h in C}:
        bad.append('cells')
    for c, h in C:
        q = p + ['cells', f'{c}-{h}']
        same(q + ['mse'], avg(A['mse'][c, h]), TP), same(q + ['mae'], avg(A['mae'][c, h]), TP), same(q + ['energy_ratio'], avg([new[c, h, r, s]['e'] / base[c, h, s]['e'] for s in S3]), 1e-9)
        for k in ('mse', 'mae'):
            same(q + [f'{k}_new'], avg([new[c, h, r, s][k] for s in S3]), 6e-7), same(q + [f'{k}_F'], avg([base[c, h, s][k] for s in S3]), 6e-7)
        same(q + ['seeds_lower'], sum(x < 0 for x in A['mse'][c, h]))
    for c in WID:
        x, q = [z for h in HOR for z in A['mse'][c, h]], p + ['dataset', c]
        same(q + ['mse'], avg(x), TP), same(q + ['mae'], avg([z for h in HOR for z in A['mae'][c, h]]), TP), same(q + ['pairs_lower'], sum(z < 0 for z in x))
        same(q + ['rule'], 'lower' if avg(x) <= -1 and sum(z < 0 for z in x) >= 8 else 'higher' if avg(x) >= 1 and sum(z > 0 for z in x) >= 8 else none)
    for h in HOR:
        x = [z for c in WID for z in A['mse'][c, h]]
        same(p + ['horizon', str(h), 'mse'], avg(x), TP), same(p + ['horizon', str(h), 'pairs_lower'], sum(z < 0 for z in x))
    for i, s in enumerate(S3):
        same(p + ['seed', str(s)], avg([A['mse'][c, h][i] for c, h in C]), TP)
    for nm, x in (('by_dataset', [avg([z for h in HOR for z in A['mse'][c, h]]) for c in WID]), ('by_seed', [avg([A['mse'][c, h][i] for c, h in C]) for i in range(3)])):
        u = tstat(x)
        for k in ('n', 'pos', 'neg'):
            same(p + [nm, k], u[k])
        for k in ('mean', 'sd', 'lo', 'hi'):
            same(p + [nm, k], u[k], 10 * TP)
        same(p + [nm, 'p'], u['p'], ptol(u)), same(p + [nm, 'p_flip'], u['p_flip'])
    x = {(c, h): [rel('mse', c, h, s, spk) for s in S3] for c in WID for h in (96, 720)}
    z = [v for w in x.values() for v in w]
    same(p + ['vs_D', 'mean'], avg(z), TP), same(p + ['vs_D', 'pairs_lower'], sum(v < 0 for v in z)), same(p + ['vs_D', 'n'], 24)
    for (c, h), v in x.items():
        same(p + ['vs_D', 'cells', f'{c}-{h}'], avg(v), TP)
    keep[r] = (t['p'], m, rule, ptol(t))
for r, q in holm({r: k[0] for r, k in keep.items()}).items():
    st = ('higher' if keep[r][1] > 0 else 'lower') if q < .05 else none
    same(['ett', f'r{r}', 'p_holm'], q, 3 * max(k[3] for k in keep.values())), same(['ett', f'r{r}', 'stat'], st), same(['ett', f'r{r}', 'reading'], words(st, keep[r][2], 'lower'))

for x, y in ((32, 16), (64, 32), (64, 16)):
    p = ['between_ranks', f'r{x}-r{y}']
    d = [u - v for u, v in zip(V[x], V[y])]
    e = [100 * (new[c, h, x, s]['mse'] - new[c, h, y, s]['mse']) / new[c, h, y, s]['mse'] for c, h in C for s in S3]
    same(p + ['mit_mean'], avg(d), 2 * TOL), same(p + ['mit_pos'], sum(z > 0 for z in d)), same(p + ['ett_mean'], avg(e), TP), same(p + ['ett_lower'], sum(z < 0 for z in e))

# ---------------------------------------------------------------- costs
for c, h, D_, rows in [('MIT', None, 384, 11)] + [(c, h, WID[c], 168) for c, h in C]:
    p, ss = ['costs', c if h is None else f'{c}-{h}'], S5 if h is None else S3
    E = lambda d: energy(d, h is None)
    fo = [old[f'F|{c}|{h}|{s}'] for s in ss]
    rho = lambda d, k: float(table(os.path.join(d, 'log', 'final+result.csv'), ', ' if h is None else ',')[k])
    pf = int(man['stored'][f'F|{c}|{h}|{ss[0]}']['row']['params'])
    same(p + ['D'], D_), same(p + ['params_F'], pf), same(p + ['energy_F'], avg([E(d) for d in fo]), 1e-9), same(p + ['rho_hippo_F'], avg([rho(d, 'rho_hippo') for d in fo]), 1e-9), same(p + ['rho_neo_F'], avg([rho(d, 'rho_neo') for d in fo]), 1e-9)
    for r in R:
        q, ds = p + [f'r{r}'], [run[c, h, r, s] for s in ss]
        same(q + ['weights'], 2 * D_ * r), same(q + ['of_full'], 2 * D_ * r / D_ ** 2, 1e-12), same(q + ['params'], pf + 2 * D_ * r), same(q + ['mult'], 2 * D_ * r * rows)
        same(q + ['energy'], avg([E(d) for d in ds]), 1e-9), same(q + ['ratio'], avg([E(d) / E(o) for d, o in zip(ds, fo)]), 1e-9), same(q + ['rho_q'], avg([rq[c, h, r, s] for s in ss]), 1e-9)
        same(q + ['rho_hippo'], avg([rho(d, 'rho_hippo') for d in ds]), 1e-9), same(q + ['rho_neo'], avg([rho(d, 'rho_neo') for d in ds]), 1e-9)


def leaves(x, p=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, p + (k,))
    else:
        yield p


miss = [p for p in leaves(dec) if p not in used and p not in (('exp',), ('near',))]
bad += [f'not compared: {p}' for p in miss]
print('MIT-BIH, paired mean difference from F (%p):', {r: round(avg([x - y for x, (y, _) in zip(V[r], F)]), 3) for r in R})
print('ETT, mean relative MSE change (%):', {r: round(avg([100 * (new[c, h, r, s]['mse'] / base[c, h, s]['mse'] - 1) for c, h in C for s in S3]), 3) for r in R})
print(f'{n} values compared with the judge, {len(bad)} differ', *bad[:60], sep='\n')
raise SystemExit(bool(bad))
