"""My independent recompute of the qa21 / E23 registered readings (own parser, exact fractions; rules from the 2026-12-21 17:38
pre-registration section 5, not from summarize_qa21.py). Covers C1 (registered), C3 (registered), C4 (report), T1 rule (b) 16-cell
means, the SpikF 'line' and the energy rule. Not covered: rule (a) row selection (C2), the 4-corner rounding withholding, the
recent-mean collapse check, row / artifact checks (the judge does those).

usage: python -I -B recompute_qa21.py <run worktree nsmt_flif_v1> <repo dir for git show>
"""
import json
import subprocess
import sys
from fractions import Fraction as Fr

ROOT, REPO = sys.argv[1], sys.argv[2]
PIN = '2f82e2a2d4615865b2300ebf48603fb4fc24448e'
SEEDS = ('42', '7', '2026')
DSS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
PLS = ('96', '192', '336', '720')
OLD = {(d, p) for d in ('ETTh2', 'ETTm2') for p in ('96', '720')}
F, D = 'rd_pop_lif_memd', 'spkall_lif'


def parse(path):
    out = []
    for line in open(path):
        t = line.split()
        assert t[0] == 'RESULT', line[:40]
        d = {}
        for x in t[1:]:
            k, v = x.split('=', 1)
            assert k not in d, k
            d[k] = v
        out.append(d)
    return out


def pick(rows, keyf, want):
    out = {}
    for r in rows:
        k = keyf(r)
        if k in want:
            assert k not in out, ('twice', k)
            out[k] = r
    assert set(out) == set(want), (len(out), len(want))
    return out


def mean(xs):
    xs = list(xs)
    return sum(xs, Fr(0)) / len(xs)


# ---------------- ETT ----------------
new = parse(f'{ROOT}/forecasting/results/flif-v1-ett-qa21orig/raw.txt')
q20 = parse(f'{ROOT}/forecasting/results/flif-v1-ett-qa20orig/raw.txt')
want_new = {(c, d, p, s) for c in (F, D) for d in DSS for p in PLS if (d, p) not in OLD for s in SEEDS}
want_old = {(c, d, p, s) for c in (F, D) for (d, p) in OLD for s in SEEDS}
kf = lambda r: (r['cond'], r['ds'], r['pl'], r['seed'])  # noqa: E731
E = pick(new, kf, want_new)
assert len(new) == len(want_new) == 72
E.update(pick([r for r in q20 if 'sync' not in r], kf, want_old))   # step-loss rows carry a sync field (qa20 S1 / S2)
assert len(E) == 96
keys = [(d, p, s) for d in DSS for p in PLS for s in SEEDS]


def label(rs, lower, higher, n, need, thr):
    R = mean(rs)
    if R <= -thr and lower >= need:
        return 'better'
    if R >= thr and higher >= need:
        return 'worse'
    return 'no clear difference'


rs = [Fr(E[(F, *k)]['last_mse']) / Fr(E[(D, *k)]['last_mse']) - 1 for k in keys]
lo, hi = sum(r < 0 for r in rs), sum(r > 0 for r in rs)
mF = mean(Fr(E[(F, *k)]['last_mse']) for k in keys); mD = mean(Fr(E[(D, *k)]['last_mse']) for k in keys)
aF = mean(Fr(E[(F, *k)]['last_mae']) for k in keys); aD = mean(Fr(E[(D, *k)]['last_mae']) for k in keys)
eF = mean(Fr(E[(F, *k)]['last_syn_energy_uJ']) for k in keys); eD = mean(Fr(E[(D, *k)]['last_syn_energy_uJ']) for k in keys)
lab = label(rs, lo, hi, 48, 32, Fr(1, 100))
mm, ma, ex = mD - mF, aD - aF, eF / eD
bar = 'pass' if (mm >= Fr(1, 1000) and ma >= Fr(1, 1000) and ex <= Fr(3, 2)) else ('energy over' if (mm >= Fr(1, 1000) and ma >= Fr(1, 1000)) else 'below')
print(f'C1 F8 vs D8 (rule b, 48 pairs): R {float(100 * mean(rs)):+.4f} %, lower {lo} / higher {hi} (need 32) -> {lab}; '
      f'margin D8 - F8 MSE {float(mm):+.6f} MAE {float(ma):+.6f}; energy x {float(ex):.4f} -> bar {bar}')
for part, sel in [(d, lambda k, d=d: k[0] == d) for d in DSS] + [(f'H{p}', lambda k, p=p: k[1] == p) for p in PLS]:
    ks = [k for k in keys if sel(k)]
    r2 = [Fr(E[(F, *k)]['last_mse']) / Fr(E[(D, *k)]['last_mse']) - 1 for k in ks]
    print(f'   {part}: R {float(100 * mean(r2)):+.3f} %, lower {sum(x < 0 for x in r2)} / higher {sum(x > 0 for x in r2)} -> '
          f'{label(r2, sum(x < 0 for x in r2), sum(x > 0 for x in r2), 12, 8, Fr(1, 100))}')

# T1 rule (b): cell = mean of 3 seeds of F8 last values; 16-cell mean; SpikF margin / line / cells lower; energy rule
refs = json.loads(subprocess.check_output(['git', 'show', f'{PIN}:NSMT/cinc_mixer_v1/results/ett-full16-20261124/refs16.json'], cwd=REPO))['models']
cellF = {(d, p): (mean(Fr(E[(F, d, p, s)]['last_mse']) for s in SEEDS), mean(Fr(E[(F, d, p, s)]['last_mae']) for s in SEEDS),
                  mean(Fr(E[(F, d, p, s)]['last_syn_energy_uJ']) for s in SEEDS)) for d in DSS for p in PLS}
m16 = (mean(v[0] for v in cellF.values()), mean(v[1] for v in cellF.values()))
print(f'T1 rule (b) 16-cell mean MSE {float(m16[0]):.6f} MAE {float(m16[1]):.6f}; mean energy {float(mean(v[2] for v in cellF.values())):.4f} uJ')
for m in ('SpikF', 'SpikeRNN', 'iSpikformer', 'PatchTST'):
    rr = {k: tuple(Fr(str(x)) for x in refs[m]['rows'][f'{k[0]} {k[1]}']) for k in cellF}
    s16 = (mean(v[0] for v in rr.values()), mean(v[1] for v in rr.values()))
    g = (s16[0] - m16[0], s16[1] - m16[1])
    low = (sum(cellF[k][0] < rr[k][0] for k in cellF), sum(cellF[k][1] < rr[k][1] for k in cellF))
    line = 'pass' if g[0] >= Fr(1, 1000) and g[1] >= Fr(1, 1000) else 'fail'
    print(f'   {m}: 16-cell {float(s16[0]):.4f} / {float(s16[1]):.4f}, margin row - ours {float(g[0]):+.5f} / {float(g[1]):+.5f}, '
          f'line {line}, cells ours lower (strict) {low[0]} / {low[1]}')
import csv, io  # noqa: E401,E402
sE = {}
for d in DSS:
    for r in csv.DictReader(io.StringIO(subprocess.check_output(['git', 'show', f'{PIN}:NSMT/cinc_mixer_v1/results/ett-full16-20261124/spikf16/spikf_syops_{d}.csv'], cwd=REPO).decode())):
        sE[(r['ds'], r['pl'])] = Fr(r['energy_uJ'])
print(f'   energy rule (ours below SpikF in every cell): {all(cellF[k][2] < sE[k] for k in cellF)}; '
      f'16-cell energy ours / SpikF = {float(mean(v[2] for v in cellF.values()) / mean(sE.values())):.4f}')

# ---------------- AD ----------------
ad = parse(f'{ROOT}/anomaly_detection/results/flif-v1-ad-qa21orig/raw.txt')
ADS = ('SMD', 'MSL', 'SMAP', 'PSM')
A = pick(ad, lambda r: (r['cond'], r['ds'], r['seed']), {(c, d, s) for c in (F, D) for d in ADS for s in SEEDS})
assert len(ad) == 24
ak = [(d, s) for d in ADS for s in SEEDS]


def ad_cmp(name, xa, xb, ea, eb):
    dd = [xa(k) - xb(k) for k in ak]
    m = mean(dd); pos, neg = sum(x > 0 for x in dd), sum(x < 0 for x in dd)
    lab = 'better' if (m >= Fr(1, 100) and pos >= 8) else ('worse' if (m <= -Fr(1, 100) and neg >= 8) else 'no clear difference')
    ex = mean(ea(k) for k in ak) / mean(eb(k) for k in ak)
    bar = 'pass' if (m >= Fr(1, 1000) and ex <= Fr(3, 2)) else ('energy over' if m >= Fr(1, 1000) else 'below')
    per = ' '.join(f'{d} {float(100 * mean(dd[i] for i, k in enumerate(ak) if k[0] == d)):+.2f}' for d in ADS)
    print(f'{name}: mean d {float(100 * m):+.3f} %p, + {pos} / - {neg} (need 8) -> {lab}; energy x {float(ex):.4f}; bar {bar}; {per}')


g = lambda c, f: (lambda k: Fr(A[(c, *k)][f]))  # noqa: E731
for met in ('aucpr', 'pa_f1'):
    ad_cmp(f'C3 pop LIF - SF(DE) rule (b) {met}', g(F, 'last_' + met), g(D, 'last_' + met), g(F, 'last_syn_energy_uJ'), g(D, 'last_syn_energy_uJ'))
    ad_cmp(f'   same, best weights {met}', g(F, met), g(D, met), g(F, 'syn_energy_uJ'), g(D, 'syn_energy_uJ'))
for c in (F, D):
    for met in ('aucpr', 'pa_f1'):
        ad_cmp(f'C4 {c} last - best {met}', g(c, 'last_' + met), g(c, met), g(c, 'last_syn_energy_uJ'), g(c, 'syn_energy_uJ'))
for c in (F, D):
    for w in ('last_', ''):
        print(f'T2 {c} {w or "best_"}: PA-F1 mean {float(100 * mean(g(c, w + "pa_f1")(k) for k in ak)):.2f}, '
              f'AUC-PR mean {float(100 * mean(g(c, w + "aucpr")(k) for k in ak)):.2f}')
