"""MODI 2026-12-28 (qa36 / E38): my own check of the extra numbers of the Codex audit CG (class-wise drops, permutation 2002, control / restore current
ratio, F / D energy per seed, all energy formulas). usage: python -I -B check_cg.py <scripts> <manifest> <sources.json>"""
import json, os, sys
from fractions import Fraction as Q
sys.path.insert(0, sys.argv[1]); import recompute_qa36 as RC           # noqa: E402
R, _, exc = RC.load(json.load(open(sys.argv[2])), json.load(open(sys.argv[3])))
SEEDS, CELLS = (42, 7, 2026), ('c8s8', 'c16s8', 'c24s8', 'c32s8', 'c24s12')
def f1c(conf):
    n = len(conf); out = []
    for k in range(n):
        tp = conf[k][k]; fn = sum(conf[k]) - tp; fp = sum(conf[i][k] for i in range(n)) - tp
        out.append(Q(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn else Q(0))
    return out
d0 = R['mit-c8s8-F-s42']['ev']['dep']
print('perm keys', list(d0['perms'][0]), 'metric', list(d0['perms'][0]['metric']), 'base', list(d0['base']))
for c in CELLS:
    dr = [Q(0)] * 5; fl = Q(0); m = 0; per = {}
    for s in SEEDS:
        dep = R[f'mit-{c}-F-s{s}']['ev']['dep']; b = f1c(dep['base']['conf'])
        for p in dep['perms']:
            v = f1c(p['metric']['conf']); d = [x - y for x, y in zip(b, v)]
            dr = [x + y for x, y in zip(dr, d)]; m += 1; fl += Q(str(p['flip']))
            per.setdefault(tuple(p['perm']), []).append(float(100 * sum(d) / 5))
    dr = [100 * x / m for x in dr]; tot = sum(dr)
    print(c, m, 'class drops N S V F Q', [round(float(x), 2) for x in dr], 'macro', round(float(tot / 5), 3), 'S+F share %', round(float(100 * (dr[1] + dr[3]) / tot), 2), 'flip %', round(float(100 * fl / m), 3))
    if len(per) != 5 or any(len(v) != 3 for v in per.values()): raise SystemExit(f'{c}: expected 5 permutations x 3 training seeds')
    if c == 'c24s12': print('   per permutation', {k: [round(x, 3) for x in v] + [round(sum(v) / 3, 3)] for k, v in per.items()})
for c in CELLS:
    print(c, 'F / D synaptic per seed', [round(float(R[f'mit-{c}-F-s{s}']['energy'] / R[f'mit-{c}-D-s{s}']['energy']), 4) for s in SEEDS])
n = 0
for i, r in R.items():
    for k in ('energy', 'energy_r0'):
        e = r['ev'].get(k)
        if e:
            assert abs(0.9e-6 * e['ac_op'] + 4.6e-6 * e['mac_op'] - e['syn_energy_uJ']) <= 1e-6 * e['syn_energy_uJ'], (i, k); n += 1
print('energy formula checked', n)
for nm, ids in (('MIT', 'mit-c16s8-fb-s{}'), ('ETTh1', 'ett-ETTh1-fb-s{}'), ('ETTm1', 'ett-ETTm1-fb-s{}')):
    out = []
    for s in SEEDS:
        cu = json.load(open(os.path.join(R[ids.format(s)]['eval_dir'], 'eval.json')))['events']['current']['B']
        ctl = cu['ctl_rel']; ctl = sum(ctl) / len(ctl) if isinstance(ctl, list) else (sum(ctl.values()) / len(ctl) if isinstance(ctl, dict) else ctl)
        out.append(round(ctl / cu['restore_rel'], 3))
    print(nm, 'control / restore current change', out)
for k, a, b in (('fb/F ETT', 'fb', 'F'),):
    A = [R[f'ett-{d}-{a}-s{s}']['energy'] for d in ('ETTh1', 'ETTm1') for s in SEEDS]; B = [R[f'ett-{d}-{b}-s{s}']['energy'] for d in ('ETTh1', 'ETTm1') for s in SEEDS]
    print(k, float(sum(A) / sum(B)))
x = [Q(R[f'mit-c32s8-F-s{s}']['f1']) for s in SEEDS]; print('32/8 F mean exact', float(100 * sum(x) / 3), [str(v) for v in x])
