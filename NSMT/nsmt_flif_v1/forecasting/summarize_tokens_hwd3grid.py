"""MODI 2026-12-04 (answer to the user's remark 12-04 "token 길이가 길어질 수록 성능이 올라가야, 시간 축적의 이점을 설명할 수 있기 때문이지"):
post hoc, no training. Orders the 19 stored pop LIF (나) patch x stride combinations of flif-v1-ett-hwd3grid (input 96, ETTh2 / ETTm2 x
H96 / H720 x seeds 42 / 7 / 2026) by the token count N (= feat_dim / 64) and reports the 4-cell mean test MSE / MAE of the trained head
and of the wd3 refit, the energy, and the Spearman rank correlation of N with MSE (+1 = more tokens, higher MSE everywhere) and energy.
usage (forecasting folder): python summarize_tokens_hwd3grid.py   -> results/flif-v1-ett-hwd3grid-tokens.md
"""
import collections
import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))


def rank(v):
    s = sorted(range(len(v)), key=lambda i: v[i])
    rk = [0.] * len(v)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and v[s[j + 1]] == v[s[i]]:
            j += 1
        for q in range(i, j + 1):
            rk[s[q]] = (i + j) / 2
        i = j + 1
    return rk


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ma, mb = st.mean(ra), st.mean(rb)
    return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


def main():
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in glob.glob(os.path.join(HERE, 'results', 'flif-v1-ett-hwd3grid', 'run_*.json')):
        r = json.load(open(f))
        b3 = [x for x in r['l1_rows'] if x['beta'] == 3.0][0]
        g = agg[r['group']]
        g['N'].append(r['feat_dim'] // 64)
        for k, v in (('head', r['head']['test']), ('wd3', b3['test'])):
            g[k + '_mse'].append(v[0]); g[k + '_mae'].append(v[1])
        g['e'].append(r['syn_energy_uJ'])
    rows = []
    for name, g in agg.items():
        if len(set(g['N'])) != 1:
            raise SystemExit(f'STOP: {name}: token counts {set(g["N"])}')
        rows.append((g['N'][0], name, len(g['e'])) + tuple(st.mean(g[k]) for k in ('head_mse', 'head_mae', 'wd3_mse', 'wd3_mae', 'e')))
    pop = sorted(r for r in rows if r[1].startswith('pop'))
    if len(pop) != 19 or any(r[2] != 12 for r in pop):
        raise SystemExit(f'STOP: {len(pop)} pop groups, runs {[r[2] for r in pop]}')
    N = [r[0] for r in pop]
    L = ['# pop LIF (나), input 96: token count vs accuracy over the 19 stored patch x stride combinations (flif-v1-ett-hwd3grid)', '',
         'ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026, 4-cell means; post hoc, report only.', '',
         '| tokens | combination | trained head MSE / MAE | wd3 MSE / MAE | energy uJ |', '|---|---|---|---|---|']
    for r in pop:
        p, s = r[1].split('_')[1:]
        L.append(f'| {r[0]} | {p.upper()} / {s.upper()} | {r[3]:.5f} / {r[4]:.5f} | {r[5]:.5f} / {r[6]:.5f} | {r[7]:.2f} |')
    L += ['', f'Spearman(tokens, MSE): trained head {spearman(N, [r[3] for r in pop]):+.3f}, wd3 {spearman(N, [r[5] for r in pop]):+.3f}; '
          f'Spearman(tokens, energy) {spearman(N, [r[7] for r in pop]):+.3f}', '',
          'Spikformer(DE) groups (same file): ' + '; '.join(f'{r[1]} tokens {r[0]} trained {r[3]:.5f} / {r[4]:.5f} wd3 {r[5]:.5f} / {r[6]:.5f} '
                                                          f'({r[2]} runs)' for r in sorted(x for x in rows if x[1].startswith('sf')))]
    out = os.path.join(HERE, 'results', 'flif-v1-ett-hwd3grid-tokens.md')
    open(out, 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
