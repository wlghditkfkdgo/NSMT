"""MODI 2026-12-29 (qa40 / E42; pre-registered in docs/MODI_PROJECT_LOG.md): the judge.

usage (from classification/): <env python> -I -B scripts/summarize_qa40.py --state <state dir> --manifest <json> --out <new folder>
  needs every one of the 159 jobs DONE; otherwise no judgement.

Question: how do MIT-BIH macro-F1 and ETT MSE / MAE change when the Neocortex membrane goes through D -> r -> D (r = 16 / 32 / 64), BatchNorm and a query LIF
(binary query) instead of BatchNorm alone (F, the stored NSMT)? Paired by data, horizon and seed. The change contains the projection, the query LIF and the
binary query together. No rank is chosen: all three are reported.
Three readings per rank, kept apart:
  observation  |mean difference| >= the size of the existing adoption bar: MIT-BIH 0.1 %p, ETT 0.001 in mean MSE (16 cells). A size, not evidence.
  statistics   two-sided paired t, Holm over the three ranks, 0.05: MIT-BIH on the 5 seed differences; ETT on the 16 dataset x horizon means of the relative
               MSE change (cells of one dataset are not independent: dataset means, seed means and an exact sign-flip test are printed beside it)
  rule         the rule of the earlier experiments: MIT-BIH |mean| >= 0.5 %p and the same sign in >= 4 of 5 seeds; ETT mean relative MSE change <= -1 %
               (>= +1 %) with >= 32 of 48 pairs lower (higher)
Not passing is never a sign of equality. Adoption bar (existing): MIT-BIH mean >= +0.1 %p, ETT mean MSE and MAE both lower by >= 0.001, estimated energy
<= 1.5 x F. Secondary, without a verdict: MAE, single datasets and horizons, last-epoch weights (ETT), validation L1 (ETT), full-rank mem (MIT-BIH, 3 seeds),
Spikformer(DE) (MIT-BIH; ETT 96 and 720), differences between ranks. Energy = the syops estimate (0.9 pJ per AC, 4.6 pJ per MAC; attention products, residual
additions, memory access and neuron updates are not in it), not a measurement.
"""
import argparse
import csv
import itertools
import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qa38_checks import result_row, sha256                              # noqa: E402

V1 = os.path.abspath(os.path.join(HERE, '..', '..'))
RANKS, S3, S5 = (16, 32, 64), (42, 7, 2026), (42, 7, 2026, 123, 1024)
DS, PL = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'), (96, 192, 336, 720)
CELLS = [(d, h) for d in DS for h in PL]
WIDTH = {'MIT': 384, 'ETTh1': 32, 'ETTh2': 64, 'ETTm1': 64, 'ETTm2': 64}
QLIF = 'data_block.0.ssa.q_lif.neuron'
UP, DN, NO = 'higher', 'lower', 'no clear difference'
KO = {UP: '더 높음', DN: '더 낮음', NO: '뚜렷한 차이 없음'}


def attempt(state, jid):
    d = os.path.join(state, 'jobs', jid)
    if os.path.exists(os.path.join(d, 'FAILED')) or not os.path.exists(os.path.join(d, 'DONE')):
        raise SystemExit(f'{jid} is not DONE: no judgement')
    return os.path.join(d, json.load(open(os.path.join(d, 'DONE')))['attempt'])


def tline(d):
    """mean, SD, two-sided 95 % t interval and p, exact sign-flip p of paired differences"""
    d = np.asarray(d, float)
    n, m, s = len(d), d.mean(), d.std(ddof=1)
    se = s / n ** .5
    q = stats.t.ppf(.975, n - 1) * se
    flips = np.array(list(itertools.product((1., -1.), repeat=n)))
    p_flip = float(np.mean(np.abs(flips @ d) >= abs(d.sum()) - 1e-12 * np.abs(d).sum()))
    return dict(n=n, mean=float(m), sd=float(s), lo=float(m - q), hi=float(m + q), p=float(2 * stats.t.sf(abs(m) / se, n - 1)) if s > 0 else (1. if m == 0 else 0.),
                p_flip=p_flip, pos=int((d > 0).sum()), neg=int((d < 0).sum()))


def holm(ps):
    o, out, top = sorted(range(len(ps)), key=lambda i: ps[i]), [0.] * len(ps), 0.
    for k, i in enumerate(o):
        top = max(top, min(1., (len(ps) - k) * ps[i]))
        out[i] = top
    return out


def stat_verdict(m, p):
    return (UP if m > 0 else DN) if p < .05 else NO


def rule_mit(d, need):
    m = float(np.mean(d))
    return UP if m >= .5 and sum(x > 0 for x in d) >= need else DN if m <= -.5 and sum(x < 0 for x in d) >= need else NO


def rule_ett(d, need):                                                  # d: relative changes in %, negative = lower error
    m = float(np.mean(d))
    return DN if m <= -1. and sum(x < 0 for x in d) >= need else UP if m >= 1. and sum(x > 0 for x in d) >= need else NO


def reading(st, ru, better):
    """the registered sentence for one rank; better = the direction that is an improvement"""
    if st == ru == NO:
        return '통계 판단과 기존 기준 모두 차이를 보이지 않았다 (같다는 뜻은 아니다)'
    w = lambda v: 'NSMT보다 좋다' if v == better else 'NSMT보다 나쁘다'
    if st == ru:
        return f'통계 판단과 기존 기준 모두에서 {w(st)}'
    if ru == NO:
        return f'통계 판단에서만 {w(st)}; 크기는 기존 기준에 못 미친다'
    if st == NO:
        return f'기존 기준에서만 {w(ru)}; 통계 판단은 차이를 확인하지 못했다'
    return '통계 판단과 기존 기준의 방향이 다르다'


def judge(new, F, mem, D):
    """new {(dataset, horizon, rank, seed): row}, F / mem / D {(dataset, horizon, seed): row} -> the decision"""
    f1 = lambda r: 100 * float(r['f1'])
    syn = lambda r: float(r['total_fft_uJ']) - float(r['neuron_model_fft_uJ'])   # the unrounded synaptic energy of the MIT-BIH rows
    dec = dict(exp='qa40', mit={}, ett={}, near=[])
    M = dec['mit']
    M['F'] = [f1(F['MIT', None, s]) for s in S5]
    M['mem'] = [f1(mem['MIT', None, s]) for s in S3]
    M['D'] = [f1(D['MIT', None, s]) for s in S5]
    M['energy_F'] = [syn(F['MIT', None, s]) for s in S5]
    M['class_F'] = [float(np.mean([100 * float(F['MIT', None, s][f'f1_{i}']) for s in S5])) for i in range(5)]
    for r in RANKS:
        v = [f1(new['MIT', None, r, s]) for s in S5]
        d = [a - b for a, b in zip(v, M['F'])]
        e = [syn(new['MIT', None, r, s]) for s in S5]
        k = M[f'r{r}'] = dict(values=v, sd_values=float(np.std(v, ddof=1)), diff=d, **tline(d), rule=rule_mit(d, 4), observed=abs(np.mean(d)) >= .1, energy=e,
                              energy_ratio=float(np.mean([a / b for a, b in zip(e, M['energy_F'])])),
                              class_f1=[float(np.mean([100 * float(new['MIT', None, r, s][f'f1_{i}']) for s in S5])) for i in range(5)],
                              vs_mem=dict(diff=[a - b for a, b in zip(v, M['mem'])]), vs_D=dict(diff=[a - b for a, b in zip(v, M['D'])]))
        for t, n in (('vs_mem', 3), ('vs_D', 5)):
            k[t].update(mean=float(np.mean(k[t]['diff'])), pos=sum(x > 0 for x in k[t]['diff']), n=n)
        k['adopt'] = bool(np.mean(d) >= .1 and k['energy_ratio'] <= 1.5)
        dec['near'] += [f'MIT-BIH r{r}: {what}' for what, x in [('0.5 %p', abs(abs(np.mean(d)) - .5)), ('0.1 %p', abs(abs(np.mean(d)) - .1))] + [('sign', abs(x)) for x in d] if x <= 1.01e-4]
    d = [a - b for a, b in zip(M['mem'], M['F'])]
    M['mem-F'] = dict(diff=d, mean=float(np.mean(d)), pos=sum(x > 0 for x in d), n=3)
    for r, p in zip(RANKS, holm([M[f'r{r}']['p'] for r in RANKS])):
        k = M[f'r{r}']
        k.update(p_holm=p, stat=stat_verdict(k['mean'], p))
        k['reading'] = reading(k['stat'], k['rule'], UP)
    E = dec['ett']
    g = lambda T, k, c, h, s, *r: float(T[(c, h) + r + (s,)][k])
    for r in RANKS:
        x = {}
        for name, col in (('mse', 'mse'), ('mae', 'mae'), ('last_mse', 'last_mse'), ('last_mae', 'last_mae'), ('val_l1', 'val_loss_best'), ('energy', 'syn_energy_uJ')):
            x[name] = {(c, h, s): (g(new, col, c, h, s, r), g(F, col, c, h, s)) for c, h in CELLS for s in S3}
        rel = {n: {k: 100 * (a / b - 1) for k, (a, b) in t.items()} for n, t in x.items()}
        cell = {n: [float(np.mean([t[c, h, s] for s in S3])) for c, h in CELLS] for n, t in rel.items()}
        allp = {n: [t[c, h, s] for c, h in CELLS for s in S3] for n, t in rel.items()}
        diff = {n: float(np.mean([a - b for a, b in x[n].values()])) for n in ('mse', 'mae', 'last_mse', 'last_mae')}
        k = E[f'r{r}'] = dict(tline(cell['mse']), pairs_lower=sum(v < 0 for v in allp['mse']), pairs_higher=sum(v > 0 for v in allp['mse']), rule=rule_ett(allp['mse'], 32),
                              d_mse=diff['mse'], d_mae=diff['mae'], observed=abs(diff['mse']) >= .001, energy_ratio=float(np.mean([v / 100 + 1 for v in allp['energy']])),
                              mae=dict(tline(cell['mae']), pairs_lower=sum(v < 0 for v in allp['mae']), pairs_higher=sum(v > 0 for v in allp['mae'])),
                              last=dict(mse=float(np.mean(allp['last_mse'])), mae=float(np.mean(allp['last_mae'])), pairs_lower=sum(v < 0 for v in allp['last_mse']), d_mse=diff['last_mse']),
                              val_l1=dict(mean=float(np.mean(allp['val_l1'])), pairs_lower=sum(v < 0 for v in allp['val_l1'])),
                              cells={f'{c}-{h}': dict(mse=cell['mse'][i], mae=cell['mae'][i], energy_ratio=cell['energy'][i] / 100 + 1, mse_new=float(np.mean([x['mse'][c, h, s][0] for s in S3])),
                                                      mse_F=float(np.mean([x['mse'][c, h, s][1] for s in S3])), mae_new=float(np.mean([x['mae'][c, h, s][0] for s in S3])),
                                                      mae_F=float(np.mean([x['mae'][c, h, s][1] for s in S3])), seeds_lower=sum(rel['mse'][c, h, s] < 0 for s in S3)) for i, (c, h) in enumerate(CELLS)},
                              dataset={c: dict(mse=float(np.mean([rel['mse'][c, h, s] for h in PL for s in S3])), mae=float(np.mean([rel['mae'][c, h, s] for h in PL for s in S3])),
                                               pairs_lower=sum(rel['mse'][c, h, s] < 0 for h in PL for s in S3), rule=rule_ett([rel['mse'][c, h, s] for h in PL for s in S3], 8)) for c in DS},
                              horizon={str(h): dict(mse=float(np.mean([rel['mse'][c, h, s] for c in DS for s in S3])), pairs_lower=sum(rel['mse'][c, h, s] < 0 for c in DS for s in S3)) for h in PL},
                              seed={str(s): float(np.mean([rel['mse'][c, h, s] for c, h in CELLS])) for s in S3})
        k['by_dataset'] = tline([k['dataset'][c]['mse'] for c in DS])
        k['by_seed'] = tline([k['seed'][str(s)] for s in S3])
        k['adopt'] = bool(diff['mse'] <= -.001 and diff['mae'] <= -.001 and k['energy_ratio'] <= 1.5)
        q = {(c, h, s): 100 * (g(new, 'mse', c, h, s, r) / g(D, 'mse', c, h, s) - 1) for c in DS for h in (96, 720) for s in S3}
        k['vs_D'] = dict(mean=float(np.mean(list(q.values()))), pairs_lower=sum(v < 0 for v in q.values()), n=len(q), cells={f'{c}-{h}': float(np.mean([q[c, h, s] for s in S3])) for c in DS for h in (96, 720)})
        dec['near'] += [f'ETT r{r}: {what}' for what, v in [('1 %', abs(abs(np.mean(allp['mse'])) - 1)), ('0.001', abs(abs(diff['mse']) - .001) * 1e3)] + [('sign', abs(v)) for v in allp['mse']] if v <= 1e-3]
    for r, p in zip(RANKS, holm([E[f'r{r}']['p'] for r in RANKS])):
        k = E[f'r{r}']
        k.update(p_holm=p, stat=stat_verdict(k['mean'], p))
        k['reading'] = reading(k['stat'], k['rule'], DN)
    dec['near'] += [f'{n} r{r}: p 0.05' for n, T in (('MIT-BIH', M), ('ETT', E)) for r in RANKS if abs(T[f'r{r}']['p_holm'] - .05) <= .002]
    dec['between_ranks'] = {}
    for a, b in ((32, 16), (64, 32), (64, 16)):
        m = [x - y for x, y in zip(M[f'r{a}']['values'], M[f'r{b}']['values'])]
        q = [100 * (g(new, 'mse', c, h, s, a) / g(new, 'mse', c, h, s, b) - 1) for c, h in CELLS for s in S3]
        dec['between_ranks'][f'r{a}-r{b}'] = dict(mit_mean=float(np.mean(m)), mit_pos=sum(x > 0 for x in m), ett_mean=float(np.mean(q)), ett_lower=sum(x < 0 for x in q))
    return dec


def costs(new, F, rho):
    out = {}
    for d in ('MIT',) + DS:
        hs, ss, W, tok = ((None,), S5, WIDTH[d], 11) if d == 'MIT' else (PL, S3, WIDTH[d], 168)
        for h in hs:
            f = [F[d, h, s] for s in ss]
            e = lambda r: float(r['total_fft_uJ']) - float(r['neuron_model_fft_uJ']) if d == 'MIT' else float(r['syn_energy_uJ'])
            row = dict(D=W, params_F=int(f[0]['params']), energy_F=float(np.mean([e(x) for x in f])), rho_hippo_F=float(np.mean([float(x['rho_hippo']) for x in f])), rho_neo_F=float(np.mean([float(x['rho_neo']) for x in f])))
            for r in RANKS:
                n = [new[d, h, r, s] for s in ss]
                row[f'r{r}'] = dict(weights=2 * W * r, of_full=2 * r / W, params=int(n[0]['params']), mult=2 * W * r * tok, energy=float(np.mean([e(x) for x in n])),
                                    ratio=float(np.mean([e(x) / e(y) for x, y in zip(n, f)])), rho_q=float(np.mean([rho[d, h, r, s] for s in ss])),
                                    rho_hippo=float(np.mean([float(x['rho_hippo']) for x in n])), rho_neo=float(np.mean([float(x['rho_neo']) for x in n])))
            out[f'{d}-{h}' if h else d] = row
    return out


def tables(dec, cost, F, new, D):
    L = []
    w = L.append
    j = lambda v, n=3: ' / '.join(f'{x:+.{n}f}' for x in v)
    yes = lambda b: '예' if b else '아니오'
    pv = lambda p: '< 0.001' if p < .001 else f'{p:.3f}'
    M, E = dec['mit'], dec['ett']
    w('## 1. MIT-BIH, 11패치, 위치 편향 없음, 마지막 epoch, macro-F1 (%)\n')
    w('| 조건 | seed 42 / 7 / 2026 / 123 / 1024 | 평균 ± SD | N / S / V / F / Q | 추정 synaptic energy (uJ) |')
    w('|---|---|---|---|---|')
    fm = lambda v: ' / '.join(f'{x:.3f}' for x in v)
    w(f"| NSMT 직접 막전위 Query (저장 값) | {fm(M['F'])} | **{np.mean(M['F']):.3f}** ± {np.std(M['F'], ddof=1):.3f} | {' / '.join(f'{x:.2f}' for x in M['class_F'])} | {np.mean(M['energy_F']):.2f} |")
    for r in RANKS:
        k = M[f'r{r}']
        w(f"| r = {r} | {fm(k['values'])} | **{np.mean(k['values']):.3f}** ± {k['sd_values']:.3f} | {' / '.join(f'{x:.2f}' for x in k['class_f1'])} | {np.mean(k['energy']):.2f} |")
    w(f"| full-rank 투영 (저장 값, 3 seed) | {fm(M['mem'])} | {np.mean(M['mem']):.3f} | | |")
    w(f"| Spikformer(DE) (저장 값) | {fm(M['D'])} | {np.mean(M['D']):.3f} ± {np.std(M['D'], ddof=1):.3f} | | |")
    w('\n## 2. MIT-BIH, NSMT와의 차이 (%p)\n')
    w('| r | seed 42 / 7 / 2026 / 123 / 1024 | 평균 | 95 % 신뢰구간 | 양수 seed | 0.1 %p 이상 관찰 | p (Holm 보정) | 통계 판단 | 기존 기준 (0.5 %p, 4/5) | 에너지 비 | 채택 기준 |')
    w('|---|---|---|---|---|---|---|---|---|---|---|')
    for r in RANKS:
        k = M[f'r{r}']
        w(f"| {r} | {j(k['diff'])} | **{k['mean']:+.3f}** | [{k['lo']:+.3f}, {k['hi']:+.3f}] | {k['pos']}/5 | {yes(k['observed'])} | {pv(k['p_holm'])} | {KO[k['stat']]} | {KO[k['rule']]} | {k['energy_ratio']:.3f} | {yes(k['adopt'])} |")
    for r in RANKS:
        w(f"- r = {r}: {M[f'r{r}']['reading']}")
    w('\n| 참고 비교 (%p) | seed별 차이 | 평균 | 양수 seed |')
    w('|---|---|---|---|')
    for r in RANKS:
        k = M[f'r{r}']
        w(f"| r = {r} - full-rank 투영 | {j(k['vs_mem']['diff'])} | {k['vs_mem']['mean']:+.3f} | {k['vs_mem']['pos']}/3 |")
    w(f"| full-rank 투영 - NSMT (저장 값끼리) | {j(M['mem-F']['diff'])} | {M['mem-F']['mean']:+.3f} | {M['mem-F']['pos']}/3 |")
    for r in RANKS:
        k = M[f'r{r}']
        w(f"| r = {r} - Spikformer(DE) | {j(k['vs_D']['diff'])} | {k['vs_D']['mean']:+.3f} | {k['vs_D']['pos']}/5 |")
    w('\n## 3. ETT, 입력 96, 검증 L1이 가장 낮은 시점의 가중치, NSMT 대비 오차의 상대 변화 (낮을수록 좋음, "더 높음"은 오차가 더 크다는 뜻)\n')
    w('| r | MSE 변화 (%), 48쌍 평균 | 95 % 신뢰구간 (16칸) | 낮아진 쌍 | MAE 변화 (%) | MAE 낮아진 쌍 | 평균 MSE / MAE 차이 | 0.001 이상 관찰 (MSE) | p (Holm 보정) | 통계 판단 | 기존 기준 (1 %, 32/48) | 에너지 비 | 채택 기준 |')
    w('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for r in RANKS:
        k = E[f'r{r}']
        w(f"| {r} | **{k['mean']:+.3f}** | [{k['lo']:+.3f}, {k['hi']:+.3f}] | {k['pairs_lower']}/48 | {k['mae']['mean']:+.3f} [{k['mae']['lo']:+.3f}, {k['mae']['hi']:+.3f}] | {k['mae']['pairs_lower']}/48 | "
          f"{k['d_mse']:+.5f} / {k['d_mae']:+.5f} | {yes(k['observed'])} | {pv(k['p_holm'])} | {KO[k['stat']]} | {KO[k['rule']]} | {k['energy_ratio']:.3f} | {yes(k['adopt'])} |")
    for r in RANKS:
        w(f"- r = {r}: {E[f'r{r}']['reading']}")
    w('\n| 민감도 (MSE 변화, %) | r = 16 | r = 32 | r = 64 |')
    w('|---|---|---|---|')
    row = lambda name, f: w(f'| {name} | ' + ' | '.join(f(E[f'r{r}']) for r in RANKS) + ' |')
    row('자료 4개의 평균으로 본 95 % 신뢰구간', lambda k: f"[{k['by_dataset']['lo']:+.3f}, {k['by_dataset']['hi']:+.3f}]")
    row('seed 3개의 평균으로 본 95 % 신뢰구간', lambda k: f"[{k['by_seed']['lo']:+.3f}, {k['by_seed']['hi']:+.3f}]")
    row('16칸 부호 뒤집기 검정 p (보정 전)', lambda k: pv(k['p_flip']))
    row('마지막 epoch 가중치', lambda k: f"{k['last']['mse']:+.3f} ({k['last']['pairs_lower']}/48)")
    row('검증 L1', lambda k: f"{k['val_l1']['mean']:+.3f} ({k['val_l1']['pairs_lower']}/48)")
    for c in DS:
        row(f'{c} (12쌍)', lambda k, c=c: f"{k['dataset'][c]['mse']:+.3f} ({k['dataset'][c]['pairs_lower']}/12, {KO[k['dataset'][c]['rule']]})")
    for h in PL:
        row(f'예측 {h} (12쌍)', lambda k, h=h: f"{k['horizon'][str(h)]['mse']:+.3f} ({k['horizon'][str(h)]['pairs_lower']}/12)")
    row('Spikformer(DE) 대비 (예측 96·720, 24쌍)', lambda k: f"{k['vs_D']['mean']:+.3f} ({k['vs_D']['pairs_lower']}/24)")
    for met, n in (('mse', 'MSE'), ('mae', 'MAE')):
        w(f'\n## {4 if met == "mse" else 5}. ETT {n} (3 seed 평균 ± SD)\n')
        w('| 자료 | 예측 | NSMT (저장 값) | r = 16 | r = 32 | r = 64 | Spikformer(DE) (저장 값) |')
        w('|---|---|---|---|---|---|---|')
        ms = lambda v: f'{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}'
        for c, h in CELLS:
            w(f"| {c} | {h} | {ms([float(F[c, h, s][met]) for s in S3])} | " + ' | '.join(ms([float(new[c, h, r, s][met]) for s in S3]) for r in RANKS)
              + ' | ' + (ms([float(D[c, h, s][met]) for s in S3]) if h in (96, 720) else '저장 실행 없음') + ' |')
    w('\n## 6. 비용 (추정 synaptic energy는 syops 추정값이고 실측이 아니다)\n')
    w('| 자료 | D | r | 가중치 2Dr (D×D 대비) | parameter (NSMT에서) | 투영의 실수 곱셈/window | 추정 에너지 uJ (NSMT에서) | 비 | 발화율 % Query / Hippocampus / Neocortex (NSMT: Hippocampus / Neocortex) |')
    w('|---|---|---|---|---|---|---|---|---|')
    for key, c in cost.items():
        for r in RANKS:
            k = c[f'r{r}']
            lim = '' if r < c['D'] else ', rank 제약 없음'
            sav = '' if 2 * r < c['D'] else ', 가중치 절감 없음'
            w(f"| {key} | {c['D']} | {r}{lim} | {k['weights']:,} ({100 * k['of_full']:.1f} %{sav}) | {k['params']:,} ({c['params_F']:,}) | {k['mult']:,} | {k['energy']:.2f} ({c['energy_F']:.2f}) | {k['ratio']:.3f} | "
              f"{100 * k['rho_q']:.2f} / {100 * k['rho_hippo']:.2f} / {100 * k['rho_neo']:.2f} ({100 * c['rho_hippo_F']:.2f} / {100 * c['rho_neo_F']:.2f}) |")
    w('\n## 7. rank 사이의 차이 (판정 없음)\n')
    w('| 비교 | MIT-BIH 평균 (%p), 양수 seed | ETT MSE 평균 (%), 낮아진 쌍 |')
    w('|---|---|---|')
    for k, v in dec['between_ranks'].items():
        w(f"| {k} | {v['mit_mean']:+.3f}, {v['mit_pos']}/5 | {v['ett_mean']:+.3f}, {v['ett_lower']}/48 |")
    if dec['near']:
        w('\n판정 경계에 가까워 반올림을 확인해야 하는 곳: ' + '; '.join(dec['near']))
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    if len(man['jobs']) != 159:
        raise SystemExit('the manifest is not the registered one')
    for f, h in man['stored_files'].items():
        if sha256(os.path.join(V1, f)) != h:
            raise SystemExit(f'{f}: not the stored rows of the registration')
    key = lambda j: (j['dataset'], j['pred_len'], j['rank'], j['seed'])
    att = {key(j): attempt(a.state, j['id']) for j in man['jobs']}
    new = {k: result_row(os.path.join(p, 'res', 'raw.txt')) for k, p in att.items()}
    if set(new) != {('MIT', None, r, s) for r in RANKS for s in S5} | {(c, h, r, s) for c, h in CELLS for r in RANKS for s in S3}:
        raise SystemExit('the set of runs')
    for j in man['jobs']:
        x = new[key(j)]
        if (x['cond'], x['seed'], x['params']) != (j['cond'], str(j['seed']), str(j['params'])) or (j['part'] == 'ett' and (x['ds'], x['pl']) != (j['dataset'], str(j['pred_len']))):
            raise SystemExit(f"{j['id']}: the row of another run")
    rho = {}
    for k, x in new.items():
        with open(os.path.join(x['dir'], 'log', 'neuron_energy.csv')) as f:
            rho[k] = [float(z['rho']) for z in csv.DictReader(f) if z['module'] == QLIF][0]
    pick = lambda n: {(k.split('|')[1], None if k.split('|')[2] == 'None' else int(k.split('|')[2]), int(k.split('|')[3])): v['row'] for k, v in man['stored'].items() if k.split('|')[0] == n}
    F, mem, D = pick('F'), pick('mem'), pick('D')
    dec = judge(new, F, mem, D)
    dec['costs'] = costs(new, F, rho)
    os.makedirs(a.out)
    with open(os.path.join(a.out, 'pairs_qa40.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['data', 'horizon', 'rank', 'seed', 'f1', 'f1_F', 'mse', 'mse_F', 'mae', 'mae_F', 'last_mse', 'last_mse_F', 'last_mae', 'last_mae_F', 'val_l1', 'val_l1_F', 'syn_uJ', 'syn_uJ_F', 'rho_q', 'epochs', 'epochs_F'])
        for (c, h, r, s), x in sorted(new.items(), key=lambda t: (t[0][0] != 'MIT', str(t[0][0]), t[0][1] or 0, t[0][2], t[0][3])):
            y = F[c, h, s]
            e = lambda t: f"{float(t['total_fft_uJ']) - float(t['neuron_model_fft_uJ']):.6f}" if c == 'MIT' else t['syn_energy_uJ']
            ep = lambda t: t['epochs_run'] if c == 'MIT' else t['best_epoch_val_epochs'].split(':')[2]
            w.writerow([c, h or '', r, s, x.get('f1', ''), y.get('f1', '')] + [t.get(k, '') for k in ('mse', 'mae', 'last_mse', 'last_mae', 'val_loss_best') for t in (x, y)] + [e(x), e(y), f'{rho[c, h, r, s]:.6f}', ep(x), ep(y)])
    open(os.path.join(a.out, 'tables_qa40.md'), 'w').write(tables(dec, dec['costs'], F, new, D))
    with open(os.path.join(a.out, 'decision_qa40.json'), 'w') as f:
        json.dump(dec, f, indent=1, allow_nan=False, ensure_ascii=False, default=lambda x: x.item())
    for t in ('mit', 'ett'):
        for r in RANKS:
            print(t, f'r{r}', dec[t][f'r{r}']['reading'])
    if dec['near']:
        print('near a limit:', dec['near'])


if __name__ == '__main__':
    main()
