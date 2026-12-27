"""own check of the statements that the entry draft makes on top of decision.json (ranges, counts, shares). usage: python -I -B check_claims.py <scripts> <manifest> <sources> <decision.json>"""
import json, sys
from fractions import Fraction as Q
sys.path.insert(0, sys.argv[1]); import recompute_qa36 as RC           # noqa: E402
R, _, exc = RC.load(json.load(open(sys.argv[2])), json.load(open(sys.argv[3])))
J = json.load(open(sys.argv[4])); SE = (42, 7, 2026); C5 = ('c8s8', 'c16s8', 'c24s8', 'c32s8', 'c24s12')
def f1(conf):
    o = []
    for k in range(5):
        den = sum(conf[k]) + sum(r[k] for r in conf); o.append(Q(2 * conf[k][k], den) if den else Q(0))
    return sum(o) / 5
m = J['study1_mitbih']; e = J['study1_ett']
print('MIT fb@r-fb@1', [round(x['mean'], 4) for x in m['fb@r-fb@1'].values()] if isinstance(m['fb@r-fb@1'], dict) else [round(x['mean'], 4) for x in m['fb@r-fb@1']])
print('ETT fb@r-fb@1 %', [round(100 * x['R'], 4) for x in (e['fb@r-fb@1'].values() if isinstance(e['fb@r-fb@1'], dict) else e['fb@r-fb@1'])])
print('ETT fb-F pairs %', [round(100 * x, 2) for x in e['fb-F']['r']])
ev = {}
for t, js in (('MIT', [f'mit-c16s8-fb-s{s}' for s in SE]), ('ETT', [k for k in R if k.startswith('ett-') and '-fb-' in k])):
    for j in js:
        c = R[j]['ev']['events']['counts']; ev.setdefault(t, []).append((c['A'], c['B'], c.get('rows') or c.get('rows_total')))
print('event keys', list(R['mit-c16s8-fb-s42']['ev']['events']['counts']))
pos = tot = run = 0
for c in C5:
    dr = []
    for s in SE:
        d = R[f'mit-{c}-F-s{s}']['ev']['dep']; b = f1(d['base']['conf']); x = [b - f1(p['metric']['conf']) for p in d['perms']]
        pos += sum(z > 0 for z in x); tot += len(x); run += sum(x) > 0; dr += x
    sd = [f1(R[f'mit-{c}-S-s{s}']['ev']['dep']['base']['conf']) - sum(f1(p['metric']['conf']) for p in R[f'mit-{c}-S-s{s}']['ev']['dep']['perms']) / 5 for s in SE]
    print(c, 'F drop', round(float(100 * sum(dr) / 15), 3), 'S', round(float(100 * sum(sd) / 3), 3), 'rho', [round(float(100 * sum(Q(repr(R[f"mit-{c}-{a}-s{s}"]["ev"]["energy"]["neuron"]["rho_neo"])) for s in SE) / 3), 2) for a in 'FSM'])
print('perm positive', pos, '/', tot, 'runs', run)
F = {c: sum(f1(R[f'mit-{c}-F-s{s}']['ev']['base']['conf']) for s in SE) / 3 for c in C5}
print('lowest F cell', min(F, key=F.get), 'highest', max(F, key=F.get))
for c in C5:
    v = J['study2_mitbih'][c] if c in J['study2_mitbih'] else None
    if v: print(c, {k: v[k]['verdict'] for k in ('F-S', 'F-M', 'M-S', 'F-D')})
