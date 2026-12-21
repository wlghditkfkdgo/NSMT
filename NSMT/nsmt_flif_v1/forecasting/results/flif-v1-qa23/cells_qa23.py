"""Per-cell ETT report (no verdict) and MIT-BIH per-seed arm differences for the qa23 results entry (my own parser)."""
import sys
from fractions import Fraction as Fr
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recompute_qa23 as Rq
mit = Rq.pick(Rq.parse(sys.argv[1]), 'mit'); ett = Rq.pick(Rq.parse(sys.argv[2]), 'ett')
for c in (Rq.F, Rq.SF):
    for ds, pl in Rq.CELLS:
        rs = [ett[(c, ds, pl, s)] for s in Rq.SEEDS]
        r = [Fr(x['vmae_SWA']) / Fr(x['vmae_A0']) - 1 for x in rs]
        ks = [x['K'] for x in rs]
        print(f'{c} {ds} H{pl}: mean {float(100 * sum(r) / 3):+.3f} %, lower {sum(v < 0 for v in r)} / 3, K {"/".join(ks)}')
    for s in Rq.SEEDS:
        x = mit[(c, s)]
        print(f'{c} MIT seed {s}: ' + ', '.join(f'{a} {float(100 * (Fr(x["vf1_" + a]) - Fr(x["vf1_A0"]))):+.3f}' for a in ('A0BN', 'LAST', 'LASTBN', 'SWA')) + ' (%p vs A0)')
# K = 1 runs vs K >= 2 (post hoc, report)
for c in (Rq.F, Rq.SF):
    g = {}
    for (cc, ds, pl, s), x in ett.items():
        if cc != c: continue
        g.setdefault(int(x['K']), []).append(Fr(x['vmae_SWA']) / Fr(x['vmae_A0']) - 1)
    print(c, {k: (len(v), round(float(100 * sum(v) / len(v)), 3)) for k, v in sorted(g.items())})
