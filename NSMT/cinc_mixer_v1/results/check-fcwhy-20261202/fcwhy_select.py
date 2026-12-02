"""fcwhy_select.py (2026-12-02, exp/f-lif-pop-v3; PROJECT_LOG 12-02 forecasting analysis; ANALYSIS ONLY, no training): how well the
validation loss ranks settings by test MSE, and how much a test-chosen setting would gain, on the stored tuning suites:
  flif-v1-ett-spkmux-retune (11-25, ETTh1 / ETTm1, 444 runs) and flif-v1-ett-spkmux-ettune (11-20, ETTh2 / ETTm2 and ETTh1 / ETTm1)
Per suite x (dataset, H): the settings (tags) with all 3 seeds (42 / 7 / 2026); seed means of val_loss_best and test MSE; Spearman rank
correlation over settings; test MSE of the validation-best setting, of the test-best setting (oracle, not a valid selection) and the
spread (best / median / worst) of the seed-mean test MSE over settings; seed standard deviation of test MSE (median over settings).
usage (from cinc_mixer_v1/): python -B results/check-fcwhy-20261202/fcwhy_select.py > results/check-fcwhy-20261202/fcwhy_select.txt
"""
import collections
import os
import statistics as st

C = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(C, 'results')


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.] * len(v)
    for k, i in enumerate(o):
        r[i] = k
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float('nan')


print('| suite | cell | settings | Spearman(val, test) | test MSE: val-chosen | test-chosen (oracle) | best / median / worst setting | seed sd (median) |')
print('|---|---|--:|--:|--:|--:|---|--:|')
for s in ('flif-v1-ett-spkmux-ettune', 'flif-v1-ett-spkmux-retune'):
    g = collections.defaultdict(list)
    for l in open(os.path.join(R, s, 'raw.txt')):
        if l.startswith('RESULT'):
            r = dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
            g[(r['ds'], int(r['pl']), r['tag'])].append(r)
    cells = sorted(set((k[0], k[1]) for k in g))
    for ds, pl in cells:
        tags = [k[2] for k in g if k[:2] == (ds, pl) and sorted(x['seed'] for x in g[k]) == ['2026', '42', '7']]
        if len(tags) < 3:
            continue
        v = [st.mean(float(x['val_loss_best']) for x in g[(ds, pl, t)]) for t in tags]
        m = [st.mean(float(x['mse']) for x in g[(ds, pl, t)]) for t in tags]
        sd = [st.stdev([float(x['mse']) for x in g[(ds, pl, t)]]) for t in tags]
        iv = min(range(len(tags)), key=lambda i: v[i])
        sm = sorted(m)
        print(f'| {s.replace("flif-v1-ett-spkmux-", "")} | {ds} H{pl} | {len(tags)} | {spearman(v, m):+.2f} | {m[iv]:.4f} | {sm[0]:.4f} | '
              f'{sm[0]:.4f} / {st.median(sm):.4f} / {sm[-1]:.4f} | {st.median(sd):.4f} |')
