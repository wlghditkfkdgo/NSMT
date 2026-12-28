"""MODI 2026-12-29 (qa39 / E41; pre-registered in docs/MODI_PROJECT_LOG.md): the judge.

usage (from classification/): python3 -I -B scripts/summarize_qa39.py --state <state dir> --manifest <json> --out <new folder>
  needs every job DONE (the gate included); otherwise no judgement.

One hippocampus step (T_h = 1), patch 8 / stride 8 (24 patches), validation fold 0 of the training file, last epoch, seeds 42 / 7 / 2026.
  F0 / Fv / Fb  Neocortex state carried across the patches: no position information / a learned vector per patch added to the query source / the
                relative position bias of the attention scores
  M0 / Mv / Mb  the same three with the state reset at every patch (trained so)
  D0 / Db       Spikformer(DE) without / with the relative position bias
Measure: macro-F1 (%), the mean of the five class F1 values, unrounded. Registered pairs: state carried - state reset, inside each position setting
(F0 - M0, Fv - Mv, Fb - Mb); sub-question: the position bias itself (Fb - F0, Mb - M0). Rule for every pair: 'better' when the mean of the paired
differences is >= 0.5 %p and at least 2 of 3 seeds are positive; 'worse' the mirror image; else 'no clear difference' (which is not a sign of
equality). label: which of the three registered pairs is 'better' (fixed text per case). The same models at T_h = 4 come from the stored records (Fv was
not run there); T_h = 1 - T_h = 4 by the same rule; differences of differences are reported without a verdict. F1 from integer confusion matrices.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from summarize_qa38_mit import VK, attempt, exact_f1, fmt, mean, sd   # noqa: E402
from summarize_qa38_mit import rule as rule_                            # noqa: E402

CLS = os.path.abspath(os.path.join(HERE, '..'))
S3 = (42, 7, 2026)
C8 = ('F0', 'Fv', 'Fb', 'M0', 'Mv', 'Mb', 'D0', 'Db')
NAME = {'F0': 'NSMT (상태 유지)', 'Fv': '상태 유지 + 위치 벡터', 'Fb': '상태 유지 + 위치 편향', 'M0': '매 패치 초기화', 'Mv': '매 패치 초기화 + 위치 벡터',
        'Mb': '매 패치 초기화 + 위치 편향', 'D0': 'Spikformer(DE)', 'Db': 'Spikformer(DE) + 위치 편향'}
REG = (('F0', 'M0'), ('Fv', 'Mv'), ('Fb', 'Mb'))
PAIRS = REG + (('Fv', 'F0'), ('Fb', 'F0'), ('Mv', 'M0'), ('Mb', 'M0'), ('Db', 'D0'), ('F0', 'Mv'), ('F0', 'Mb'), ('F0', 'D0'), ('Fb', 'Db'), ('Mb', 'Db'), ('Fv', 'Db'))
SUB = (('Fb', 'F0'), ('Mb', 'M0'))                                    # registered sub-question: the position bias itself
LABEL = {(1, 1): '위치 벡터가 있을 때와 위치 편향이 있을 때 각각 상태 유지의 추가 이득이 기준을 충족했다',
         (1, 0): '위치 벡터가 있을 때만 상태 유지의 추가 이득이 기준을 충족했다 (두 조건의 효과 크기가 다르다는 판정은 아니다)',
         (0, 1): '위치 편향이 있을 때만 상태 유지의 추가 이득이 기준을 충족했다 (두 조건의 효과 크기가 다르다는 판정은 아니다)',
         (0, 0): '위치 정보가 있는 두 조건 모두 상태 유지가 더 높다는 기준을 충족하지 못했다 (같다는 뜻은 아니다)'}


def stored4(c, s):
    """the record of the same model at T_h = 4 -> (confusion matrix, cross-entropy, energy record)"""
    if c == 'Mv':
        d = json.load(open(os.path.join(CLS, 'results', 'flif-v1-qa38', 'runs', f'p-s{s}', 'p1.json')))
    else:
        d = json.load(open(os.path.join(CLS, 'results', 'flif-v1-qa37', 'runs', f"st-pe{int(c[1] == 'b')}-{c[0]}-s{s}", 'p1.json')))
    want = dict(cond='rd_pop_lif_memd_npos' if c == 'Mv' else c[0], seed=s, pe=int(c[1] == 'b'), n_tokens=24,
                params={'F0': 1055616, 'M0': 1055616, 'Mv': 1064832, 'D0': 895104, 'Fb': 1055992, 'Mb': 1055992, 'Db': 895480}[c])
    bad = {k: d.get(k) for k, v in want.items() if d.get(k) != v}
    if bad:
        raise SystemExit(f'stored record {c} seed {s}: {bad}')
    e = d['energy'] if 'energy' in d else json.load(open(os.path.join(CLS, 'results', 'flif-v1-qa36', 'runs', f'mit-c8s8-{c[0]}-s{s}', 'eval.json')))['energy']
    return d['orders']['own']['conf'], d['orders']['own']['ce'], e


def judge(conf, conf4):
    """conf: {condition: [3 confusion matrices]} at T_h = 1, conf4: the same at T_h = 4 without Fv"""
    f, f4 = ({c: [mean(exact_f1(m)) for m in ms] for c, ms in x.items()} for x in (conf, conf4))
    df = lambda x, a, b: [p - q for p, q in zip(x[a], x[b])]
    rule = lambda d, need: dict(rule_(d, need), median=float(sorted(d)[1]))   # three seeds
    pairs = {f'{a}-{b}': rule(df(f, a, b), 2) for a, b in PAIRS}
    pairs4 = {f'{a}-{b}': rule(df(f4, a, b), 2) for a, b in PAIRS if 'Fv' not in (a, b)}
    t14 = {c: rule([p - q for p, q in zip(f[c], f4[c])], 2) for c in f4}
    dd = {}
    for nm, x, y in (('F0-M0 minus Fv-Mv', df(f, 'F0', 'M0'), df(f, 'Fv', 'Mv')), ('F0-M0 minus Fb-Mb', df(f, 'F0', 'M0'), df(f, 'Fb', 'Mb')),
                     ('T_h 1 minus 4: F0-M0', df(f, 'F0', 'M0'), df(f4, 'F0', 'M0')), ('T_h 1 minus 4: Fb-Mb', df(f, 'Fb', 'Mb'), df(f4, 'Fb', 'Mb')),
                     ('T_h 1 minus 4: F0-D0', df(f, 'F0', 'D0'), df(f4, 'F0', 'D0')), ('T_h 1 minus 4: Fb-Db', df(f, 'Fb', 'Db'), df(f4, 'Fb', 'Db'))):
        d = [p - q for p, q in zip(x, y)]
        dd[nm] = dict(diff=[float(v) for v in d], mean=float(mean(d)))
    b = {k: pairs[k]['verdict'] == 'better' for k in ('F0-M0', 'Fv-Mv', 'Fb-Mb')}
    lab = LABEL[(int(b['Fv-Mv']), int(b['Fb-Mb']))] + ('; 위치 정보가 없을 때는 기준을 충족했다' if b['F0-M0'] else '; 위치 정보가 없을 때는 기준을 충족하지 못했다')
    worse = [k for k in b if pairs[k]['verdict'] == 'worse']
    if worse:
        lab += '; 상태 유지가 더 낮다고 판정된 비교: ' + ', '.join(worse)
    return f, f4, pairs, pairs4, t14, dd, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    for j in man['jobs']:
        attempt(a.state, j['id'])
    rec = {(c, s): json.load(open(os.path.join(attempt(a.state, f'{c}-s{s}'), 'out', 'p1.json'))) for c in C8 for s in S3}
    jobs = {j['id']: j for j in man['jobs']}
    for (c, s), d in rec.items():
        j = jobs[f'{c}-s{s}']
        if (d['cond'], d['seed'], d['pe'], d['n_tokens'], d['params']) != (j['cond'], s, int(c[1] == 'b'), 24, j['params']) or j['hippo_T'] != 1 or sum(map(sum, d['orders']['own']['conf'])) != 15323:
            raise SystemExit(f'record {c} seed {s}')
    own = lambda c, s: rec[(c, s)]['orders']['own']
    st = {(c, s): stored4(c, s) for c in C8 if c != 'Fv' for s in S3}
    f, f4, pairs, pairs4, t14, dd, lab = judge({c: [own(c, s)['conf'] for s in S3] for c in C8}, {c: [st[(c, s)][0] for s in S3] for c in C8 if c != 'Fv'})
    num = lambda e, k: None if e['neuron'][k] == 'None' else float(e['neuron'][k])
    en = {c: [rec[(c, s)]['energy'] for s in S3] for c in C8}
    en4 = {c: [st[(c, s)][2] for s in S3] for c in C8 if c != 'Fv'}
    uj = lambda v: [x['syn_energy_uJ'] for x in v]
    avg = lambda v: None if any(x is None for x in v) else sum(v) / len(v)
    dec = dict(exp='qa39-mit', label=lab, registered=[f'{x}-{y}' for x, y in REG], registered_sub=[f'{x}-{y}' for x, y in SUB], pairs=pairs, pairs_T4=pairs4, T1_minus_T4=t14, difference_of_differences=dd,
               values={c: [float(x) for x in v] for c, v in f.items()}, values_T4={c: [float(x) for x in v] for c, v in f4.items()}, sd={c: sd(v) for c, v in f.items()},
               class_f1={c: [float(mean([exact_f1(own(c, s)['conf'])[i] for s in S3])) for i in range(5)] for c in C8},
               ce={c: [own(c, s)['ce'] for s in S3] for c in C8}, ce_T4={c: [st[(c, s)][1] for s in S3] for c in f4}, energy={c: uj(v) for c, v in en.items()}, energy_T4={c: uj(v) for c, v in en4.items()},
               rho_neo={c: [num(e, 'rho_neo') for e in v] for c, v in en.items()}, rho_hippo={c: [num(e, 'rho_hippo') for e in v] for c, v in en.items()},
               params={c: rec[(c, 42)]['params'] for c in C8}, time_s={c: [rec[(c, s)]['time_s'] for s in S3] for c in C8})
    os.makedirs(a.out)
    L = []
    w = L.append
    pc = lambda v: '-' if avg(v) is None else f'{100 * avg(v):.2f}'
    w(f'판정: {lab}\n')
    w('## 1. Hippocampus T = 1, 24패치 (길이 8, 보폭 8), validation fold 0, 마지막 epoch, macro-F1 (%)\n')
    w('| 조건 | seed 42 / 7 / 2026 | 평균 ± SD | N / S / V / F / Q | cross-entropy | 추정 synaptic energy (uJ) | 발화율 % (Hippocampus / Neocortex) | parameter |')
    w('|---|---|---|---|---|---|---|---|')
    for c in C8:
        w(f"| {NAME[c]} | {fmt(f[c])} | **{float(mean(f[c])):.3f}** ± {dec['sd'][c]:.3f} | {fmt(dec['class_f1'][c], 2)} | {avg(dec['ce'][c]):.4f} | {avg(dec['energy'][c]):.2f} | "
          f"{pc(dec['rho_hippo'][c])} / {pc(dec['rho_neo'][c])} | {dec['params'][c]:,} |")
    w('\n## 2. 비교 (%p, T = 1)\n')
    w('| 비교 | seed 42 / 7 / 2026 | 평균 | 중앙값 | 양수 seed | 판정 | T = 4 저장 값: 평균, 양수 seed, 판정 |')
    w('|---|---|---|---|---|---|---|')
    for x, y in PAIRS:
        r, q = pairs[f'{x}-{y}'], pairs4.get(f'{x}-{y}')
        w(f"| {NAME[x]} - {NAME[y]}{' (**등록**)' if (x, y) in REG else ' (등록, 부질문)' if (x, y) in SUB else ''} | {fmt(r['diff'], 3, True)} | **{r['mean']:+.3f}** | {r['median']:+.3f} | {r['pos']}/3 | {VK[r['verdict']]} | "
          + (f"{q['mean']:+.3f}, {q['pos']}/3, {VK[q['verdict']]} |" if q else '학습하지 않음 |'))
    w('\n## 3. T = 1과 T = 4 (macro-F1 %, 추정 synaptic energy uJ)\n')
    w('| 조건 | T = 1 | T = 4 (저장 값) | 차이 (seed 42 / 7 / 2026) | 차이 평균 | 판정 | 에너지 T = 1 / T = 4 | 비 |')
    w('|---|---|---|---|---|---|---|---|')
    for c in f4:
        e1, e4 = avg(dec['energy'][c]), avg(dec['energy_T4'][c])
        w(f"| {NAME[c]} | {float(mean(f[c])):.3f} | {float(mean(f4[c])):.3f} | {fmt(t14[c]['diff'], 3, True)} | {t14[c]['mean']:+.3f} | {VK[t14[c]['verdict']]} | {e1:.2f} / {e4:.2f} | {e1 / e4:.3f} |")
    w('\n## 4. 차이의 차이 (판정 없음, %p)\n')
    w('| 항목 | seed 42 / 7 / 2026 | 평균 |')
    w('|---|---|---|')
    for k, r in dd.items():
        w(f"| {k} | {fmt(r['diff'], 3, True)} | {r['mean']:+.3f} |")
    open(os.path.join(a.out, 'tables_qa39.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dec, open(os.path.join(a.out, 'decision_qa39.json'), 'w'), indent=1, allow_nan=False, ensure_ascii=False)
    print(lab, '|', {k: (round(pairs[k]['mean'], 3), pairs[k]['pos'], pairs[k]['verdict']) for k in dec['registered']})


if __name__ == '__main__':
    main()
