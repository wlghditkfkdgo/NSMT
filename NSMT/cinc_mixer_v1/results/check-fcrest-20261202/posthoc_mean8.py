"""posthoc_mean8.py (2026-12-04, exp/f-lif-pop-v3; POST HOC, not in the 12-02 23:37 pre-registration). Plain mean of the dataset Avg
rows over the 8 forecasting datasets (and over the 4 new ones): ours (summary_fcrest.json cells 'Ours <ds> Avg', head wd 3) vs each
published reference row (refs_rest.json Avg rows); margin = row - ours. usage (from cinc_mixer_v1/results/check-fcrest-20261202/):
python -B -I posthoc_mean8.py <this folder>
"""
import json, os, sys
D = sys.argv[1]
S = json.load(open(os.path.join(D, 'summary_fcrest.json')))['cells']
R = json.load(open(os.path.join(D, 'refs_rest.json')))['models']
ds = ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Electricity', 'Traffic', 'Exchange']
m = lambda x: sum(x) / len(x)
for grp, name in ((ds, '8 datasets'), (ds[4:], '4 new datasets')):
    oo = [S['Ours %s Avg' % d] for d in grp]
    om, oa = m([x[0] for x in oo]), m([x[1] for x in oo])
    print(f'{name}: ours {om:.4f} / {oa:.4f}')
    for k, v in R.items():
        rm = m([v['rows'][d + ' Avg'][0] for d in grp]); ra = m([v['rows'][d + ' Avg'][1] for d in grp])
        print(f'  {k:10s} {rm:.4f} / {ra:.4f}  margin {rm - om:+.4f} / {ra - oa:+.4f}')
# per dataset, the K1 margin rule of the 12-02 23:37 pre-registration applied to all 8 Avg rows (post hoc for the 4 ETT rows)
print('per dataset vs SpikF (margin = SpikF - ours; both >= +0.001 ours better, both <= -0.001 SpikF better, else within / mixed)')
for d in ds:
    o = S['Ours %s Avg' % d]; s = R['SpikF']['rows'][d + ' Avg']
    mm, ma = s[0] - o[0], s[1] - o[1]
    v = 'ours better' if mm >= 0.001 and ma >= 0.001 else ('SpikF better' if mm <= -0.001 and ma <= -0.001 else 'within 0.001 / mixed')
    print(f'  {d:12s} ours {o[0]:.4f} / {o[1]:.4f}  SpikF {s[0]:.3f} / {s[1]:.3f}  margin {mm:+.4f} / {ma:+.4f}  {v}')
