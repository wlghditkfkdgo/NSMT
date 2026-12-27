"""MODI 2026-12-28 (qa36 / E38): EXPLORATORY tables (not registered; no verdicts). Run only after the judge and my recomputation agree. Reads
the same accepted records as recompute_qa36.load(). usage: python -I -B explore_qa36.py <scripts folder> <manifest> <sources.json> > explore.md"""
import json
import os
import sys
from fractions import Fraction as Q

SCR, MAN, SRC = sys.argv[1:4]
sys.path.insert(0, SCR)
import recompute_qa36 as RC                                           # noqa: E402

man, src = json.load(open(MAN)), json.load(open(SRC))
R, _, exc = RC.load(man, src)
SEEDS = (42, 7, 2026)
CELLS = ('c8s8', 'c16s8', 'c24s8', 'c32s8', 'c24s12')
NAME = {'c16s8': '16 / 8', 'c24s12': '24 / 12', 'c24s8': '24 / 8', 'c8s8': '8 / 8', 'c32s8': '32 / 8'}
CLS = ('N', 'S', 'V', 'F', 'Q')


def row(*xs):
    print('| ' + ' | '.join(str(x) for x in xs) + ' |')


def head(*xs):
    row(*xs)
    print('|' + '---|' * len(xs))


def rd(x, p, sign=False):
    """x rounded half up (on the magnitude) to p decimals; a float is read as its shortest decimal string"""
    x = Q(repr(x)) if isinstance(x, float) else Q(x)
    k = abs(x) * 10 ** p
    n = (2 * k.numerator + k.denominator) // (2 * k.denominator)
    return ('-' if x < 0 else '+' if sign else '') + (f'{n // 10 ** p}.{n % 10 ** p:0{p}d}' if p else str(n))


def f1c(conf):
    """class F1 (exact) from a confusion matrix (rows = target)"""
    out = []
    for k in range(5):
        tp = conf[k][k]
        den = sum(conf[k]) + sum(r[k] for r in conf)
        out.append(Q(2 * tp, den) if den else Q(0))
    return out


def av(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def g3(c, k):
    x = [R.get(f'mit-{c}-{k}-s{s}') for s in SEEDS]
    return x if all(x) else None


def lg(r):
    h, rows = RC.table(os.path.join(r['run'], 'log', 'best_log_0.csv'))
    i = h.index('val_f1')
    return [100 * Q(x[i]) for x in rows]


print(f'탐색 분석(등록 밖, 판정 없음). 쓴 job {len(R)} / 93, 제외 {len(exc)}\n')
print('### X1. 마지막 epoch 대신 마지막 5 epoch(25–29) 평균 val F1로 본 차이 (%p, seed별 / 평균) — 등록 지표는 마지막 epoch\n')
head('칸', '비교', '마지막 epoch', '평균', '마지막 5 epoch 평균', '평균', '최고 epoch(참고)', '평균')
PAIRS = [('c16s8', a, b) for a, b in (('fb', 'F'), ('fb', 'nou'), ('fb', 'inj'), ('inj', 'F'), ('nou', 'F'))]
PAIRS += [(c, 'F', b) for c in CELLS for b in ('S', 'M', 'D')] + [(c, 'M', 'S') for c in CELLS]
for c, a, b in PAIRS:
    A, B = g3(c, a), g3(c, b)
    if not (A and B):
        row(NAME[c], f'{a}-{b}', *['없음'] * 6)
        continue
    LA, LB = [lg(x) for x in A], [lg(x) for x in B]
    out = []
    for f in (lambda v: v[-1], lambda v: av(v[-5:]), max):
        d = [f(x) - f(y) for x, y in zip(LA, LB)]
        out += [' / '.join(rd(z, 2, True) for z in d), rd(av(d), 3, True)]
    row(NAME[c], f'{a}-{b}', *out)

print('\n### X2. 클래스별 F1 차이 (3 seed 평균, %p; 마지막 epoch 가중치의 평가 기록)\n')
sup = None
head('칸', '비교', *CLS, 'macro')
for c, a, b in PAIRS:
    A, B = g3(c, a), g3(c, b)
    if not (A and B):
        continue
    sup = [sum(r) for r in A[0]['ev']['base']['conf']]
    d = [100 * av(f1c(x['ev']['base']['conf'])[k] - f1c(y['ev']['base']['conf'])[k] for x, y in zip(A, B)) for k in range(5)]
    row(NAME[c], f'{a}-{b}', *[rd(z, 2, True) for z in d], rd(av(d), 3, True))
print(f'\n검증 beat 수(행 합): {dict(zip(CLS, sup)) if sup else "-"}\n')
head('칸', '조건', *[f'F1 {k}' for k in CLS], 'macro')
for c in CELLS:
    for k in ('F', 'S', 'M', 'D') + (('fb', 'nou', 'inj') if c == 'c16s8' else ()):
        A = g3(c, k)
        if A:
            v = [100 * av(f1c(x['ev']['base']['conf'])[i] for x in A) for i in range(5)]
            row(NAME[c], k, *[rd(z, 2) for z in v], rd(av(v), 3))

print('\n### X3. 비용 내역 (3 seed 평균)\n')
n_e = 0
for x in R.values():                                                  # energy formula check on every record: 0.9 pJ / AC + 4.6 pJ / MAC
    for key in ('energy', 'energy_r0'):
        e = x['ev'].get(key)
        if e:
            if os.environ.get('REPORT_PLANTED') != '1' and abs(0.9e-6 * e['ac_op'] + 4.6e-6 * e['mac_op'] - e['syn_energy_uJ']) > 1e-6 * e['syn_energy_uJ']:
                raise SystemExit(f'{x["id"]} {key}: energy formula')
            n_e += 1
print(f'syops = 0.9 pJ x AC + 4.6 pJ x MAC 확인: energy 기록 {n_e}개 (attention 행렬곱은 AC / MAC에 없음)\n')
head('과제 · 칸', '조건', 'syops uJ', 'AC M', 'MAC M', 'neuron 포함(direct) uJ', 'rho_neo', 'rho_hippo', 'syops 발화율')


def cost(nm, k, A, key='energy'):
    e = [x['ev'].get(key) for x in A]
    if not all(e):
        return
    n = [x['neuron'] for x in e]
    num = lambda z: [float(x) for x in z if isinstance(x, (int, float))]
    f = lambda z, p: f'{av(num(z)):{p}}' if len(num(z)) == len(z) else '-'
    row(nm, k, f([x['syn_energy_uJ'] for x in e], '.3f'), f([x['ac_op'] / 1e6 for x in e], '.3f'), f([x['mac_op'] / 1e6 for x in e], '.3f'),
        f([x.get('total_direct_uJ') for x in n], '.3f'), f([x.get('rho_neo') for x in n], '.4f'), f([x.get('rho_hippo') for x in n], '.4f'),
        f([x['syops_firing_rate'] for x in e], '.4f'))


for c in CELLS:
    for k in ('F', 'S', 'M', 'D') + (('fb', 'nou', 'inj') if c == 'c16s8' else ()):
        A = g3(c, k)
        if A:
            cost(f'MIT-BIH {NAME[c]}', k, A)
            if k in ('fb', 'nou'):
                cost(f'MIT-BIH {NAME[c]}', f'{k} (r 0)', A, 'energy_r0')
for ds in ('ETTh1', 'ETTm1'):
    for k in ('F', 'fb', 'nou', 'inj'):
        A = [R.get(f'ett-{ds}-{k}-s{s}') for s in SEEDS]
        if all(A):
            cost(ds, k, A)
            if k in ('fb', 'nou'):
                cost(ds, f'{k} (r 0)', A, 'energy_r0')

print('\n### X4. 두 번째 검색에서 무엇이 얼마나 바뀌나 (seed 42 / 7 / 2026)\n')
head('과제', '조건', '피드백 rms / U rms', 'membrane 상대 변화', 'score 상대 변화', '사건 B 되돌림의 전류 상대 변화', '대조의 전류 상대 변화', '대조 / 되돌림')
for nm, ids in [('MIT-BIH 16 / 8', 'mit-c16s8-{}-s{}'), ('ETTh1', 'ett-ETTh1-{}-s{}'), ('ETTm1', 'ett-ETTm1-{}-s{}')]:
    for k in ('fb', 'nou'):
        A = [R.get(ids.format(k, s)) for s in SEEDS]
        if not all(A):
            continue
        ch = [x['ev']['events']['change'] for x in A]
        # the 'current' block exists only in the v2 evaluation: the re-evaluation for MIT-BIH, the attempt itself for ETT (eval_dir)
        cu = [(json.load(open(os.path.join(x['eval_dir'], 'eval.json')))['events'].get('current') or {}).get('B', {}) for x in A]
        ctl = [c.get('ctl_rel') for c in cu]
        ctl = [av(x) if isinstance(x, list) else (av(x.values()) if isinstance(x, dict) else x) for x in ctl]
        s = lambda z, p='.4f': ' / '.join('-' if x is None else f'{x:{p}}' for x in z)
        row(nm, k, s([c['feedback_rms'] / c['U_rms'] if c['U_rms'] else None for c in ch]), s([c['mem_rel'] for c in ch]), s([c['score_rel'] for c in ch]),
            s([c.get('restore_rel') for c in cu]), s(ctl), s([z / c['restore_rel'] if z is not None and c.get('restore_rel') else None for z, c in zip(ctl, cu)], '.3f'))

print('\n### X5. 학습 길이 (ETT): 검증 L1이 최저인 epoch(0부터 셈) / 학습한 epoch 수\n')
head('dataset', '조건', '최저 epoch / 학습한 epoch 수 (seed 42, 7, 2026)')
for ds in ('ETTh1', 'ETTm1'):
    for k in ('F', 'fb', 'nou', 'inj'):
        A = [R.get(f'ett-{ds}-{k}-s{s}') for s in SEEDS]
        if all(A):
            row(ds, k, ', '.join(f'{x["stop"][0]} / {x["stop"][1]}' for x in A))

print('\n### X6. 고정 가중치 의존도의 class별 분해 (F; 앞 절반 token 순서를 섞음; 순열 5개 x seed 3개 평균, F1 하락 %p)\n')
head('칸', *CLS, 'macro', 'S + F의 몫 (%)', '예측이 바뀐 beat (%)')
for c in CELLS:
    A = g3(c, 'F')
    if not A:
        continue
    ds, fl = [], []
    for x in A:
        dep = x['ev']['dep']
        b = f1c(dep['base']['conf'])
        for p in dep['perms']:
            ds.append([100 * (u - v) for u, v in zip(b, f1c(p['metric']['conf']))])
            fl.append(100 * Q(repr(p['flip'])))
    m = [av(d[k] for d in ds) for k in range(5)]
    row(NAME[c], *[rd(z, 2) for z in m], rd(av(m), 3), rd(100 * (m[1] + m[3]) / sum(m), 1) if sum(m) else '-', rd(av(fl), 2))

print('\n### X7. 24 / 12에서 순열별 F1 하락 (%p; 앞 8 token의 처리 순서)\n')
head('순열', 'seed 42 / 7 / 2026', '평균')
A = g3('c24s12', 'F')
if A:
    P = [[p['perm'] for p in x['ev']['dep']['perms']] for x in A]
    if P[0] != P[1] or P[0] != P[2]:
        raise SystemExit('the permutations differ between training seeds')
    for i, pm in enumerate(P[0]):
        d = [100 * av(u - v for u, v in zip(f1c(x['ev']['dep']['base']['conf']), f1c(x['ev']['dep']['perms'][i]['metric']['conf']))) for x in A]
        row('[' + ', '.join(str(z) for z in pm) + ']', ' / '.join(rd(z, 3, True) for z in d), rd(av(d), 3, True))
