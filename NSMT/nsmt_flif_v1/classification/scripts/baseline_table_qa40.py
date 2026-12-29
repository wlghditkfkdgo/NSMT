"""MODI 2026-12-29 (qa40 / E42): the finished runs beside stored and published baselines (report only, no new training, no verdict).

usage (from classification/): python3 -I -B scripts/baseline_table_qa40.py --pairs <pairs_qa40.csv> --manifest <json> --out <new md>
  new runs and stored NSMT from pairs_qa40.csv (the judge's output), other stored runs from their tracked raw.txt, published ETT values (3 decimals) from
  ../forecasting/results/flif-v1-ett-hd01-summary.md (sources: SpikF Table 12, TimesNet Table 13).
"""
import argparse
import csv
import json
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.abspath(os.path.join(HERE, '..', '..'))
ap = argparse.ArgumentParser()
for k in ('pairs', 'manifest', 'out'):
    ap.add_argument('--' + k, required=True)
a = ap.parse_args()
S3, S5 = (42, 7, 2026), (42, 7, 2026, 123, 1024)
DS, PL, R = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'), (96, 192, 336, 720), (16, 32, 64)
P = list(csv.DictReader(open(a.pairs)))
man = json.load(open(a.manifest))
assert len(P) == 159
syn = lambda r: float(r['total_fft_uJ']) - float(r['neuron_model_fft_uJ'])


def rows(p):
    return [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(os.path.join(V1, p)) if l.startswith('RESULT ')]


def mit(cond, suites, pe='0', seeds=S5):
    """(F1 %, energy, parameters) of a stored 11-patch condition, one row per seed"""
    out = {}
    for su in suites:
        for d in rows(f'classification/results/flif-v1-mitbih-{su}/raw.txt'):
            if (d['cond'], d['pe'], d.get('val'), d.get('epochs'), d.get('wdx'), d.get('lr')) == (cond, pe, '0', '30', '1', '0.01') and not {'patch', 'stride', 'ht', 'pt', 'hwd', 'hdrop', 'bs', 'lpad'} & set(d):
                out.setdefault(int(d['seed']), (100 * float(d['f1']), syn(d), int(d['params'])))
    assert set(seeds) <= set(out), (cond, sorted(out))
    return [out[s] for s in seeds]


L = ['## MIT-BIH (11패치, 마지막 epoch, test; 표시가 없으면 위치 편향 없음)\n',
     '| 모델 | Query | seed | macro-F1 (%) 평균 ± SD | NSMT와의 차이 (같은 seed, %p) | 추정 synaptic energy (uJ) | parameter |', '|---|---|---|---|---|---|---|']
F = mit('rd_pop_lif_memd', ('rd', 'qa15t'))


def line(name, q, v, ref, seeds):
    d = [x[0] - y[0] for x, y in zip(v, ref)]
    L.append(f"| {name} | {q} | {len(seeds)} | {st.mean(x[0] for x in v):.3f} ± {st.stdev(x[0] for x in v):.3f} | " + ('기준' if v is ref else f'{st.mean(d):+.3f} ({sum(z > 0 for z in d)}/{len(d)} 양수)')
             + f" | {st.mean(x[1] for x in v):.2f} | {v[0][2]:,} |")


line('**NSMT**', '막전위, BN (실수)', F, F, S5)
par = {(j['dataset'], j['rank']): j['params'] for j in man['jobs'] if j['part'] == 'mit'}
for r in R:
    q = {int(x['seed']): (100 * float(x['f1']), float(x['syn_uJ']), par['MIT', r]) for x in P if x['data'] == 'MIT' and int(x['rank']) == r}
    line(f'**r = {r}**', f'막전위, Linear 384-{r}-384, BN, LIF (binary)', [q[s] for s in S5], F, S5)
line('full-rank 투영', '막전위, Linear 384-384, BN, LIF (binary)', mit('rd_pop_lif_mem', ('rd',), seeds=S3), F[:3], S3)
line('full-rank 투영, LIF 없음 (qa31)', '막전위, Linear 384-384, BN (실수)', mit('rd_pop_lif_memd_q0', ('qa31t',)), F, S5)
line('Neocortex 발화 Query (qa29)', '발화, Linear 384-384, BN, LIF (binary)', mit('rd_pop_lif_spk', ('qa29t',)), F, S5)
line('Spikformer(DE)', 'Neocortex 없음', mit('spkall_lif', ('r1', 'qa15t')), F, S5)
bias = {}
for su in sorted(os.listdir(os.path.join(V1, 'classification/results'))):
    p = f'classification/results/{su}/raw.txt'
    if su.startswith('flif-v1-mitbih') and os.path.exists(os.path.join(V1, p)) and not re.search('smoke|repro|gate', su):
        for d in rows(p):
            if d.get('cond') in ('rd_pop_lif_memd', 'spkall_lif') and (d.get('pe'), d.get('val'), d.get('epochs'), d.get('wdx'), d.get('lr')) == ('1', '0', '30', '1', '0.01') and not {'patch', 'stride', 'ht', 'pt', 'hwd', 'hdrop', 'bs', 'lpad'} & set(d):
                bias.setdefault((d['cond'], int(d['seed'])), (100 * float(d['f1']), syn(d), int(d['params'])))
line('NSMT, 위치 편향 켬', '막전위, BN (실수)', [bias['rd_pop_lif_memd', s] for s in S5], F, S5)
line('Spikformer(DE), 위치 편향 켬', 'Neocortex 없음', [bias['spkall_lif', s] for s in S5], F, S5)

# ETT
E = {}
for x in P:
    if x['data'] != 'MIT':
        for n, m, e in ((f"r{x['rank']}", ('mse', 'mae'), 'syn_uJ'), ('F', ('mse_F', 'mae_F'), 'syn_uJ_F')):
            E.setdefault((n, x['data'], int(x['horizon'])), {})[int(x['seed'])] = (float(x[m[0]]), float(x[m[1]]), float(x[e]))
cell = {k: tuple(st.mean(v[s][i] for s in S3) for i in range(3)) for k, v in E.items()}
assert len(cell) == 4 * 16
for k, v in man['stored'].items():
    n, d, h, s = k.split('|')
    if n == 'D' and d != 'MIT':
        E.setdefault(('D', d, int(h)), {})[int(s)] = tuple(float(v['row'][c]) for c in ('mse', 'mae', 'syn_energy_uJ'))
cell.update({k: tuple(st.mean(v[s][i] for s in S3) for i in range(3)) for k, v in E.items() if k[0] == 'D'})
head, pub = None, {}
for l in open(os.path.join(V1, 'forecasting/results/flif-v1-ett-hd01-summary.md')):
    c = [x.strip() for x in l.strip().strip('|').split('|')]
    if c[0] == 'cell' and head is None:
        head = c
    m = re.fullmatch(r'(ETT[hm][12]) (\d+)', c[0])
    if m and head and len(c) == len(head):
        for n, x in zip(head[2:10], c[2:10]):
            pub[n, m[1], int(m[2])] = tuple(float(y) for y in x.split(' / '))
assert len(pub) == 8 * 16
C16 = [(d, h) for d in DS for h in PL]
C8 = [(d, h) for d, h in C16 if h in (96, 720)]
get = lambda n, c: cell.get((n,) + c) or pub[(n,) + c]
L += ['\n## ETT (입력 96, 예측 96 / 192 / 336 / 720 평균; 낮을수록 좋음)\n',
      '| 모델 | 출처 | 16칸 MSE / MAE | NSMT보다 MSE가 낮은 칸 | NSMT보다 MAE가 낮은 칸 | 추정 synaptic energy (uJ) |', '|---|---|---|---|---|---|']
for n, name, src in [('F', '**NSMT**', '저장 값, 3 seed')] + [(f'r{r}', f'**r = {r}**', '이번 실험, 3 seed') for r in R] + [(n, n, '논문 값(소수 셋째 자리)') for n in head[2:10]]:
    v = [get(n, c) for c in C16]
    lo = [sum(get(n, c)[i] < cell[('F',) + c][i] for c in C16) for i in (0, 1)]
    L.append(f"| {name} | {src} | {st.mean(x[0] for x in v):.4f} / {st.mean(x[1] for x in v):.4f} | " + ('기준 | 기준' if n == 'F' else f'{lo[0]}/16 | {lo[1]}/16') + ' | ' + (f'{st.mean(x[2] for x in v):.2f}' if len(v[0]) == 3 else '') + ' |')
L += ['\nSpikformer(DE)의 저장 실행이 있는 예측 96 · 720만 (8칸):\n', '| 모델 | 8칸 MSE / MAE | Spikformer(DE)보다 MSE가 낮은 칸 | 추정 synaptic energy (uJ) |', '|---|---|---|---|']
for n, name in [('D', 'Spikformer(DE)'), ('F', '**NSMT**')] + [(f'r{r}', f'**r = {r}**') for r in R]:
    v = [cell[(n,) + c] for c in C8]
    L.append(f"| {name} | {st.mean(x[0] for x in v):.4f} / {st.mean(x[1] for x in v):.4f} | " + ('기준' if n == 'D' else f"{sum(cell[(n,) + c][0] < cell[('D',) + c][0] for c in C8)}/8") + f' | {st.mean(x[2] for x in v):.2f} |')
L += ['\n논문 값은 다른 code와 학습 설정에서 나온 것이고 seed 구성도 다르다. 차이를 판정하지 않는다.']
if os.path.exists(a.out):
    raise SystemExit(f'{a.out} exists')
open(a.out, 'w').write('\n'.join(x for x in L if x) + '\n')
print(open(a.out).read())
