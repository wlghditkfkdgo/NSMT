"""MODI 2026-12-29 (after the results of qa38 part 2): every stored comparison of NSMT with the same model retrained with its Neocortex state reset at
every patch, on the three tasks of the paper, split by one property of the setting: does the model get explicit position information, or an output
layer with separate weights per patch position?

  neither   no position information is given and the output layer averages the patches (heartbeat classification; forecasting with head 'mean')
  one       relative position bias or a learned position vector, or an output layer with separate weights per patch position ('flat' head of the
            forecasting and reconstruction models)

"neither" means that the reset model cannot tell the order of the cut patches (check_qa39_order.py, check_patch_order_routes.py). It can still find
clues to the position inside the patches: samples shared by overlapping patches, the zeros after a beat, the repeated last value that fills the end.
Post hoc: the split was made after all results were known. Not registered, not for claims. The settings share data, seeds and some runs, so the counts
are not independent observations, and they depend on how datasets are pooled (the cells per dataset and horizon are printed too). Criteria = those used
for the task: heartbeat 0.5 %p and 2 / 3 (4 / 5) seeds, forecasting 1 % of the MSE and 2 / 3 of the pairs, anomaly detection 1 %p and 8 / 12 pairs.
Changed after the Codex audit CJ (group names, cells, last epoch, change of the gap, commits); the values and verdicts of the 25 settings did not change.

Reads tracked text results only. A stored reset run without an NSMT partner, or in neither list, stops the script. A reset run that was never stored
cannot be noticed.
usage (classification folder): python3 -I -B scripts/explore_state_reset_pairs.py --ad <decision_ad.json>
"""
import argparse
import collections
import glob
import json
import os
import re
import statistics as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
KEY = ('exp', 'ds', 'pl', 'seq_len', 'patch', 'stride', 'lpad', 'val', 'epochs', 'hwd', 'drop', 'vpe', 'pt', 'head', 'hd', 'kdw', 'fold', 'pe',
       'emb', 'tl', 'sync', 'prefix', 'puse', 'pmode')
# heartbeat: (patch / stride, validation fold, bias); forecasting: (dataset, input length, patch, head weight decay, head, bias, prefix) -> (group, label)
NO, YES = 'neither (no position information, averaging output layer)', 'one (position information or an output layer per position)'
SEEDS = ('42', '7', '2026', '123', '1024')
MIT = {(None, '1', '0'): (NO, 'heartbeat, validation, length 32, 11 patches'), (None, '0', '0'): (NO, 'heartbeat, test, length 32, 11 patches'),
       ('32/4', '1', '0'): (NO, 'heartbeat, validation, length 32, 46 patches'), ('32/4', '0', '0'): (NO, 'heartbeat, test, length 32, 46 patches'),
       ('32/8', '1', '0'): None, ('8/8', '1', '0'): None,              # the same training rows as qa36, taken from its decision below
       (None, '0', '1'): (YES, 'heartbeat, test, length 32, 11 patches, position bias'),
       ('32/8', '1', '1'): (YES, 'heartbeat, validation, length 32, 24 patches, position bias'),
       ('8/8', '1', '1'): (YES, 'heartbeat, validation, length 8, 24 patches, position bias, T = 4')}
OLD, FIN = 'patch 32 / stride 16', 'final recipe'
ETT = {('ETTm1', '96', '32', None, 'mean', '0', None): (NO, f'forecasting ETTm1, averaging output layer, {OLD}'),
       ('ETTm2', '96', '32', None, 'mean', '0', None): (NO, f'forecasting ETTm2, averaging output layer, {OLD}'),
       ('ETTh2', '336', None, '10', None, '1', '240'): (YES, 'forecasting ETTh2 H96, output layer per position + position bias, last 96 of 336 rows (qa17)')}
for d, g in (('ETTh1', 'ETTh1 + ETTm1'), ('ETTm1', 'ETTh1 + ETTm1'), ('ETTh2', 'ETTh2 + ETTm2'), ('ETTm2', 'ETTh2 + ETTm2')):
    ETT[d, '96', '32', None, None, '0', None] = (YES, f'forecasting {g}, output layer per position, {OLD}')
    ETT[d, '96', None, '10', None, '0', None] = (YES, f'forecasting {g}, output layer per position, {FIN}')
    ETT[d, '96', None, '10', None, '1', None] = (YES, f'forecasting 4 datasets H720, output layer per position + position bias, {FIN}')
    ETT[d, '336', None, '10', None, '0', None] = (YES, f'forecasting 4 datasets H720, input 336, output layer per position, {FIN}')


def g_mit(v):
    return all(k in SEEDS for k in v)


def rows():
    for t in ('classification', 'forecasting'):
        for f in sorted(glob.glob(os.path.join(ROOT, t, 'results', '*', 'raw.txt'))):
            s = os.path.basename(os.path.dirname(f))
            if 'smoke' in s or 'repro' in s:
                continue
            for line in open(f, errors='replace'):
                if line.startswith('RESULT'):
                    d = dict(re.findall(r'(\S+?)=(\S*)', line))
                    d['suite'], d['task'] = s, t
                    yield d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ad', required=True)
    a = ap.parse_args()
    name = lambda d: re.sub(r'^.*?(seed\d+_)', r'\1', os.path.basename(d.get('dir', '')))
    ident = lambda d, n: (d['task'],) + tuple(d.get(k) for k in KEY) + (d['seed'], n)
    F, M, skipped = collections.defaultdict(list), [], collections.Counter()
    for d in rows():
        c = d.get('cond') or ''
        if c == 'rd_pop_lif_memd':
            F[ident(d, name(d))].append(d)
        elif c == 'rd_pop_lif_memd_nml' and not d.get('pt'):
            M.append(d)
        elif 'nml' in c:                                               # other models: late fusion, auxiliary loss, changed time constants, causal sleep models
            skipped[d['suite'], c] += 1
    S, L, C = collections.defaultdict(dict), collections.defaultdict(dict), collections.defaultdict(set)
    for d in M:
        c = F.get(ident(d, name(d).replace('_nomem', '')), [])
        if not c:
            raise SystemExit(f"STOP: no NSMT run for {d['suite']} {name(d)}")
        if d['task'] == 'classification':
            k = 'val_f1' if d['val'] == '1' else 'f1'
            v = {float(x[k]) for x in c}
            assert len(v) == 1, (name(d), v)
            g = MIT[f"{d['patch']}/{d['stride']}" if 'patch' in d else None, d['val'], d['pe']]
            x = v.pop() - float(d[k])
            u = 100. if float(d[k]) <= 1 else 1.
            x, key = u * x, d['seed']
        else:
            v = sorted({float(x['mse']) for x in c})
            assert len(v) == 1, (d['suite'], name(d), v)
            g = ETT[d['ds'], d['seq_len'], d.get('patch'), d.get('hwd'), d.get('head'), d['pe'], d.get('prefix')]
            x, key = 100 * (v[0] / float(d['mse']) - 1), (d['ds'], d['pl'], d['seed'])
        if g:
            assert key not in S[g]
            S[g][key] = x
            C[g].add(f"{(c[0].get('sha') or '')[:9]} / {(d.get('sha') or '')[:9]}" + (f" ({d['pl']}: {d['params']})" if d.get('pl') else ''))
            if d['task'] == 'forecasting':
                L[g][key] = 100 * (float(c[0]['last_mse']) / float(d['last_mse']) - 1)
    T = [(g, n, [v[k] for k in sorted(v, key=lambda k: SEEDS.index(k) if k in SEEDS else k)] if g_mit(v) else list(v.values())) for (g, n), v in S.items()]
    q = json.load(open(os.path.join(ROOT, 'classification/results/flif-v1-qa36/decision.json')))['study2_mitbih']
    for c, n in (('c8s8', 'length 8, 24 patches, T = 4'), ('c16s8', 'length 16, 24 patches'), ('c24s8', 'length 24, 24 patches'), ('c32s8', 'length 32, 24 patches'), ('c24s12', 'length 24, 16 patches')):
        T.append((NO, 'heartbeat, validation, ' + n, q[c]['F-M']['d']))
    q = json.load(open(os.path.join(ROOT, 'classification/results/flif-v1-qa39/decision_qa39.json')))['pairs']
    for c, g, n in (('F0-M0', NO, 'T = 1'), ('Fb-Mb', YES, 'position bias, T = 1'), ('Fv-Mv', YES, 'position vector, T = 1')):
        T.append((g, 'heartbeat, validation, length 8, 24 patches, ' + n, q[c]['diff']))
    q = json.load(open(a.ad))['F-R:ap']
    T.append((YES, 'anomaly detection 4 datasets, output layer per position', [100 * x for d in ('SMD', 'MSL', 'SMAP', 'PSM') for x in q['datasets'][d]['d']]))
    for g in (NO, YES):
        t, good, met = sorted((x for x in T if x[0] == g), key=lambda x: (x[1].split()[0] != 'heartbeat', x[1])), 0, 0
        print(f'\n{g}: {len(t)} settings')
        for _, n, v in t:
            ett = n.startswith('forecasting')
            s, m = (-1 if ett else 1), st.fmean(v)
            k = sum(s * x > 0 for x in v)
            w = next((-(-len(v) * p // r) for p, r, z in ((4, 5, 5),) if len(v) == z), -(-2 * len(v) // 3))
            o = s * m >= (.5 if n.startswith('heartbeat') else 1.) and k >= w
            good, met = good + (s * m > 0), met + o
            print(f"  {n}: {'MSE' if ett else 'AP' if n.startswith('anomaly') else 'macro-F1'} {m:+.3f} {'%' if ett else '%p'}, NSMT better in {k} / {len(v)}: {'criterion met' if o else 'no clear difference' if not (-s * m >= (.5 if n.startswith('heartbeat') else 1.)) else 'large in the other direction'}")
        print(f'  mean in favour of NSMT in {good} / {len(t)}, criterion met in {met} / {len(t)}')
    better = lambda n, v: ('forecasting' in n) and (st.fmean(v) <= -1 and sum(x < 0 for x in v) >= -(-2 * len(v) // 3))
    worse = lambda n, v: ('forecasting' in n) and (st.fmean(v) >= 1 and sum(x > 0 for x in v) >= -(-2 * len(v) // 3))
    print('\nforecasting, every dataset and horizon on its own (3 seeds; the same arithmetic criterion, not a registered reading):')
    for g in (NO, YES):
        cell = collections.defaultdict(list)
        for (h, n), v in S.items():
            if h == g and n.startswith('forecasting'):
                for k, x in v.items():
                    cell[n, k[0], k[1]].append(x)
        q = [(k, 'NSMT better' if better(k[0], v) else 'NSMT worse' if worse(k[0], v) else '') for k, v in cell.items()]
        print(f"  {g}: {len(cell)} cells, NSMT better in {sum(x == 'NSMT better' for _, x in q)}, worse in {sum(x == 'NSMT worse' for _, x in q)}")
        for k, x in sorted(q):
            if x or g == NO:
                print(f'    {k[1]} H{k[2]}, {k[0]}: {st.fmean(cell[k]):+.3f} % ({sum(y < 0 for y in cell[k])} / {len(cell[k])}) {x}')
    print('\nforecasting, the weights of the last epoch instead of the lowest validation MSE:')
    for (g, n), v in sorted(L.items()):
        print(f'  {n}: {st.fmean(v.values()):+.3f} % ({sum(x < 0 for x in v.values())} / {len(v)})')
    print('\ncorresponding settings: the same data, patches, T and training options, without and with position information or an output layer per position')
    print('(gap = in favour of NSMT; * = criterion met; change = gap with - gap without, per seed or per horizon and seed)')
    by = {n: dict(zip(SEEDS, v)) for _, n, v in T if n.startswith('heartbeat')}
    old = {k[0]: {q: x for q, x in S[g].items() if q[0] == k[0]} for k, g in ETT.items() if k[2] == '32' and k[4] is None}
    H, X = 'heartbeat, validation, length ', 'heartbeat, test, length 32, 11 patches'
    for n, z, ys in ((H + '8, 24 patches, T = 4', by[H + '8, 24 patches, T = 4'], [('bias', by[H + '8, 24 patches, position bias, T = 4'])]),
                     (H + '8, 24 patches, T = 1', by[H + '8, 24 patches, T = 1'], [('bias', by[H + '8, 24 patches, position bias, T = 1']), ('vector', by[H + '8, 24 patches, position vector, T = 1'])]),
                     (H + '32, 24 patches', by[H + '32, 24 patches'], [('bias', by[H + '32, 24 patches, position bias'])]),
                     (X, by[X], [('bias', by[X + ', position bias'])]),
                     ('forecasting ETTm1, test, MSE', S[NO, f'forecasting ETTm1, averaging output layer, {OLD}'], [('output layer per position', old['ETTm1'])]),
                     ('forecasting ETTm2, test, MSE', S[NO, f'forecasting ETTm2, averaging output layer, {OLD}'], [('output layer per position', old['ETTm2'])])):
        e = n.startswith('forecasting')
        sg, u, lim = (-1, '% lower MSE', 1.) if e else (1, '%p', .5)

        def f(v):
            v = [sg * x for x in v.values()]
            return f"{st.fmean(v):+.3f} {u}{'*' if st.fmean(v) >= lim and sum(x > 0 for x in v) >= (4 if len(v) == 5 else -(-2 * len(v) // 3)) else ''} ({sum(x > 0 for x in v)} / {len(v)})"
        print(f'  {n}: without {f(z)}')
        for k, v in ys:
            assert set(v) == set(z), (n, k, set(v) ^ set(z))
            c = [sg * (v[q] - z[q]) for q in z]
            print(f"      with {k}: {f(v)}; change {st.fmean(c):+.3f}, the gap is smaller in {sum(x < 0 for x in c)} / {len(c)}")
    print('\ncommits (NSMT / reset) and, for forecasting, trainable parameters per horizon of the runs behind the raw.txt settings:')
    for (g, n), v in sorted(C.items(), key=lambda x: x[0][1]):
        print(f"  {n}: {', '.join(sorted(v))}")
    print('\nnot in the lists (other models):', ', '.join(f'{s} {c} x {n}' for (s, c), n in sorted(skipped.items())))


if __name__ == '__main__':
    main()
