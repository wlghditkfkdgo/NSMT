"""MODI 2026-12-28 (qa38 / E40, MIT-BIH part; pre-registered in docs/MODI_PROJECT_LOG.md): the judge.

usage (from classification/): python3 -I -B scripts/summarize_qa38_mit.py --state <state dir> --manifest <json> --out <new folder>
  needs every job DONE (all 6 gates included); otherwise no judgement.

A  patch 8 / stride 8 (24 patches), no position bias, validation fold 0, seeds 42 / 7 / 2026: P (state reset at every patch + learned absolute
   position table) with the stored F (state carried), M (reset), X (one fixed patch order per seed), S (random order), U (no Neocortex), D (Spikformer(DE)).
   Registered: F - P passes when the mean is >= 0.5 %p and F > P in >= 2 of 3 seeds. Every other pair: 'better' / 'worse' by the same two
   conditions (either sign), else 'no clear difference'. Not passing is not a sign of equality.
B  patch 32 / stride 16 (11 patches), no position bias, full training file, last epoch, test file, seeds 42 / 7 / 2026 / 123 / 1024. Rule: mean
   >= 0.5 %p and the same sign in >= 4 of 5 seeds. Registered pairs:
     Qs - KVs   placement alone: the same Neocortex spikes and projections, read as queries or as keys and values   (primary)
     F - KVs    the model against the K / V placement: placement + signal form + projection + parameter count   (reported separately)
     F - memr, F - spkd, F - lif   the query signal (after the reset / the spikes) and one LIF against the population neuron
   The other pairs are context. F1 = the RESULT rows (6 decimals); a value next to a limit (rounding could change it) stops the judgement.
"""
import argparse
import csv
import json
import os
from decimal import Decimal as Dc

HERE = os.path.dirname(os.path.abspath(__file__))
CLS = os.path.abspath(os.path.join(HERE, '..'))
S3, S5 = (42, 7, 2026), (42, 7, 2026, 123, 1024)
TH = Dc('0.5')
# stored 11-patch rows: condition -> {seed: suite}
R3 = lambda a, b: {**{s: a for s in S3}, 123: b, 1024: b}
STORED = {'F': ('rd_pop_lif_memd', R3('rd', 'qa15t')), 'Qs': ('rd_pop_lif_spk', {s: 'qa29t' for s in S5}), 'QKs': ('rd_pop_lif_spk_nqk', {s: 'qa29t' for s in S5}),
          'M': ('rd_pop_lif_memd_nml', R3('ctl', 'qa15t')), 'U': ('rd_pop_lif_memd_nqu', R3('nqu', 'qa15t')), 'D': ('spkall_lif', R3('r1', 'qa15t')),
          'memr': ('rd_pop_lif_memr', {s: 'rdo' for s in S3}), 'spkd': ('rd_pop_lif_spkd', {s: 'rdo' for s in S3}), 'lif': ('rd_lif_memd', {s: 'rd' for s in S3})}
NEW = {'KVs': ('kv', S5), 'memr': ('memr', (123, 1024)), 'spkd': ('spkd', (123, 1024)), 'lif': ('lif', (123, 1024))}
NAME = {'F': 'NSMT (reset 전 막전위 질의)', 'Qs': '발화 질의 (상태 = Q)', 'QKs': '상태 = Q와 K', 'KVs': '상태 = K와 V', 'memr': 'reset 후 막전위 질의', 'spkd': '발화 직접 질의',
        'lif': '단일 LIF', 'M': '매 패치 상태 초기화', 'U': 'Neocortex 제거', 'D': 'Spikformer(DE)', 'P': '매 패치 초기화 + 학습 위치표', 'X': '고정 순열', 'S': '무작위 순서'}
EXTRA = {'patch', 'stride', 'ht', 'pt', 'hwd', 'hdrop', 'asm', 'bs', 'wu', 'lpad', 'kdw', 'taulr', 'auxs'}
PAIRS_B = (('Qs', 'KVs'), ('F', 'KVs'), ('F', 'memr'), ('F', 'spkd'), ('F', 'lif'), ('F', 'Qs'), ('QKs', 'KVs'), ('KVs', 'M'), ('KVs', 'U'), ('KVs', 'D'))
PAIRS_A = (('F', 'P'), ('P', 'M'), ('P', 'X'), ('P', 'S'), ('P', 'U'), ('P', 'D'), ('F', 'M'), ('F', 'X'), ('F', 'S'), ('F', 'D'))


def exact_f1(c):
    """per-class F1 in % as fractions of integers -> Decimal (28 digits)"""
    f = []
    for i in range(len(c)):
        s = sum(c[i]) + sum(r[i] for r in c)
        f.append(Dc(200 * c[i][i]) / Dc(s) if s else Dc(0))
    return f


def mean(v):
    return sum(v) / Dc(len(v))


def rule(d, need):
    """d: paired differences (Decimal, %p); need: seeds that must agree"""
    m, up, dn = mean(d), sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if m >= TH and up >= need else 'worse' if m <= -TH and dn >= need else 'no clear difference'
    return dict(diff=[float(x) for x in d], mean=float(m), pos=up, neg=dn, verdict=v)


def near(d, eps):
    """could a rounding error of eps per difference change the rule?"""
    return abs(abs(mean(d)) - TH) <= eps or any(abs(x) <= eps for x in d)


def stored_row(short, seed):
    cond, suites = STORED[short]
    f = os.path.join(CLS, 'results', f'flif-v1-mitbih-{suites[seed]}', 'raw.txt')
    out = []
    for l in open(f):
        if l.startswith('RESULT ') and f' cond={cond} ' in l and f' seed={seed} ' in l and ' dataset=MITBIH ' in l:
            d = dict(kv.split('=', 1) for kv in l.split()[1:])
            if (d['pe'], d['val'], d['epochs'], d['wdx'], d['lr']) == ('0', '0', '30', '1', '0.01') and not EXTRA & set(d):
                out.append(d)
    if len(out) != 1:
        raise SystemExit(f'{short} seed {seed}: {len(out)} stored rows in {f}')
    return out[0]


def attempt(state, jid):
    d = os.path.join(state, 'jobs', jid)
    if os.path.exists(os.path.join(d, 'FAILED')) or not os.path.exists(os.path.join(d, 'DONE')):
        raise SystemExit(f'{jid} is not DONE: no judgement')
    return os.path.join(d, json.load(open(os.path.join(d, 'DONE')))['attempt'])


def new_row(state, jid):
    rows = [dict(kv.split('=', 1) for kv in l.split()[1:]) for l in open(os.path.join(attempt(state, jid), 'res', 'raw.txt')) if l.startswith('RESULT ')]
    if len(rows) != 1:
        raise SystemExit(f'{jid}: {len(rows)} rows')
    return rows[0]


def table_b(rows):
    """rows: {short: {seed: RESULT dict}} -> values, comparisons"""
    v = {c: [Dc(rows[c][s]['f1']) * 100 for s in S5] for c in rows}
    eps = Dc('0.0001')                                                 # two values rounded at 1e-6 -> 1e-6 = 0.0001 %p
    cmp_ = {}
    for a, b in PAIRS_B:
        d = [x - y for x, y in zip(v[a], v[b])]
        if near(d, eps):
            raise SystemExit(f'{a} - {b}: next to a limit of the rule ({[str(x) for x in d]}); use the confusion matrices')
        cmp_[f'{a}-{b}'] = dict(rule(d, 4), old3=rule(d[:3], 2), new2=float(mean(d[3:])))
    return v, cmp_


def table_a(conf):
    """conf: {cond: [3 confusion matrices]}"""
    f = {c: [mean(exact_f1(m)) for m in ms] for c, ms in conf.items()}
    return f, {f'{a}-{b}': rule([x - y for x, y in zip(f[a], f[b])], 2) for a, b in PAIRS_A}


def sd(v):
    m = mean(v)
    return float((sum((x - m) ** 2 for x in v) / Dc(len(v) - 1)).sqrt())


def fmt(v, n=3, sign=False):
    return ' / '.join(f'{float(x):{"+" if sign else ""}.{n}f}' for x in v)


VK = {'better': '더 높음', 'worse': '더 낮음', 'no clear difference': '뚜렷한 차이 없음'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    man = json.load(open(a.manifest))
    for j in man['jobs']:
        attempt(a.state, j['id'])
    os.makedirs(a.out)
    L, dec = [], dict(exp='qa38-mit', gates=[j['id'] for j in man['jobs'] if j['gate']])
    w = L.append
    # A
    q37 = os.path.join(CLS, 'results', 'flif-v1-qa37', 'runs')
    get = lambda p: json.load(open(p))
    pa = {('P', s): get(os.path.join(attempt(a.state, f'p-s{s}'), 'out', 'p1.json')) for s in S3}
    for s in S3:
        pa.update({(c, s): get(os.path.join(q37, f'st-pe0-{c}-s{s}', 'p1.json')) for c in 'FMSUD'})
        pa[('X', s)] = get(os.path.join(q37, f'x-pe0-s{s}', 'p1.json'))
    conf = {c: [pa[(c, s)]['orders']['own']['conf'] for s in S3] for c in 'FPXSMUD'}
    for k, d in pa.items():
        if d['seed'] != k[1] or d['pe'] != 0 or d['n_tokens'] != 24 or sum(map(sum, d['orders']['own']['conf'])) != 15323:
            raise SystemExit(f'record {k}')
    fa, ca = table_a(conf)
    en = {'P': [pa[('P', s)]['energy']['syn_energy_uJ'] for s in S3], 'X': [pa[('X', s)]['energy']['syn_energy_uJ'] for s in S3]}
    en.update({c: [get(os.path.join(CLS, 'results', 'flif-v1-qa36', 'runs', f'mit-c8s8-{c}-s{s}', 'eval.json'))['energy']['syn_energy_uJ'] for s in S3] for c in 'FSMD'})
    ca['F-P']['pass'] = ca['F-P']['mean'] >= 0.5 and ca['F-P']['pos'] >= 2
    dec['A'] = dict(values={c: [float(x) for x in v] for c, v in fa.items()}, pairs=ca, class_f1={c: [float(mean([exact_f1(m)[i] for m in conf[c]])) for i in range(5)] for c in conf},
                    ce={c: sum(pa[(c, s)]['orders']['own']['ce'] for s in S3) / 3 for c in conf}, energy=en, params={c: pa[(c, 42)]['params'] for c in conf})
    w('## A. 24패치 (길이 8, 보폭 8), 위치 편향 끔, validation fold 0, macro-F1 (%)\n')
    w('| 조건 | seed 42 / 7 / 2026 | 평균 | N / S / V / F / Q | cross-entropy | 추정 synaptic energy (uJ) | parameter |')
    w('|---|---|---|---|---|---|---|')
    for c in 'FPXSMUD':
        w(f"| {NAME[c]} | {fmt(fa[c])} | **{float(mean(fa[c])):.3f}** | {fmt(dec['A']['class_f1'][c], 2)} | {dec['A']['ce'][c]:.4f} | "
          f"{sum(en[c]) / 3:.2f} | {dec['A']['params'][c]:,} |" if c in en else
          f"| {NAME[c]} | {fmt(fa[c])} | **{float(mean(fa[c])):.3f}** | {fmt(dec['A']['class_f1'][c], 2)} | {dec['A']['ce'][c]:.4f} | - | {dec['A']['params'][c]:,} |")
    w('\n| 비교 (%p) | seed 42 / 7 / 2026 | 평균 | 양수 seed | 판정 |')
    w('|---|---|---|---|---|')
    for k, r in ca.items():
        x, y = k.split('-')
        w(f"| {NAME[x]} - {NAME[y]}{' (**등록한 주 비교**)' if k == 'F-P' else ''} | {fmt(r['diff'], 3, True)} | **{r['mean']:+.3f}** | {r['pos']}/3 | "
          f"{('통과' if r['pass'] else '미통과') if k == 'F-P' else VK[r['verdict']]} |")
    # B
    rows = {c: {s: stored_row(c, s) for s in STORED[c][1]} for c in STORED}
    for c, (n, seeds) in NEW.items():
        rows.setdefault(c, {}).update({s: new_row(a.state, f'{n}-s{s}') for s in seeds})
    for c, r in rows.items():
        if sorted(r) != sorted(S5) or len({r[s]['params'] for s in S5}) != 1 or {r[s]['n_test'] for s in S5} != {'32833'} or any(int(r[s]['seed']) != s for s in S5):
            raise SystemExit(f'{c}: rows {sorted(r)}')
    vb, cb = table_b(rows)
    col = lambda c, k: [None if rows[c][s][k] == 'None' else float(rows[c][s][k]) for s in S5]   # 'None': no Neocortex neuron runs
    dec['B'] = dict(values={c: [float(x) for x in v] for c, v in vb.items()}, sd={c: sd(v) for c, v in vb.items()}, pairs=cb, energy={c: col(c, 'syn_energy_uJ') for c in rows},
                    params={c: int(rows[c][42]['params']) for c in rows}, class_f1={c: [100 * sum(col(c, f'f1_{i}')) / 5 for i in range(5)] for c in rows},
                    rho_neo={c: col(c, 'rho_neo') for c in rows}, rho_hippo={c: col(c, 'rho_hippo') for c in rows}, acc={c: [100 * x for x in col(c, 'overall_acc')] for c in rows})
    w('\n## B. 11패치 (길이 32, 보폭 16), 위치 편향 끔, 전체 학습 파일, 마지막 epoch, test macro-F1 (%)\n')
    w('| 조건 | seed 42 / 7 / 2026 / 123 / 1024 | 평균 ± SD | N / S / V / F / Q | 추정 synaptic energy (uJ) | Neocortex 발화율 % | parameter |')
    w('|---|---|---|---|---|---|---|')
    for c in ('F', 'Qs', 'QKs', 'KVs', 'memr', 'spkd', 'lif', 'M', 'U', 'D'):
        rn = [x for x in dec['B']['rho_neo'][c] if x is not None]
        w(f"| {NAME[c]} | {fmt(vb[c])} | **{float(mean(vb[c])):.3f}** ± {dec['B']['sd'][c]:.3f} | {fmt(dec['B']['class_f1'][c], 2)} | {sum(dec['B']['energy'][c]) / 5:.2f} | "
          f"{f'{100 * sum(rn) / 5:.2f}' if len(rn) == 5 else '-'} | {dec['B']['params'][c]:,} |")
    w('\n| 비교 (%p) | seed 42 / 7 / 2026 / 123 / 1024 | 평균 | 양수 seed | 판정 (5 seed) | 앞 3 seed 판정 (평균) | 새 2 seed 평균 |')
    w('|---|---|---|---|---|---|---|')
    reg = {'Qs-KVs': ' (**등록한 주 비교**)', 'F-KVs': ' (등록, 구조 간)', 'F-memr': ' (등록)', 'F-spkd': ' (등록)', 'F-lif': ' (등록)'}
    for k, r in cb.items():
        x, y = k.split('-')
        w(f"| {NAME[x]} - {NAME[y]}{reg.get(k, '')} | {fmt(r['diff'], 3, True)} | **{r['mean']:+.3f}** | {r['pos']}/5 | {VK[r['verdict']]} | "
          f"{VK[r['old3']['verdict']]} ({r['old3']['mean']:+.3f}) | {r['new2']:+.3f} |")
    open(os.path.join(a.out, 'tables_qa38_mit.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dec, open(os.path.join(a.out, 'decision_mit.json'), 'w'), indent=1, allow_nan=False)
    print('gates', len(dec['gates']), 'ok | F - P', ca['F-P']['mean'], 'pass' if ca['F-P']['pass'] else 'not passed', '|', {k: (round(r['mean'], 3), r['verdict']) for k, r in cb.items() if k in reg})


if __name__ == '__main__':
    main()
