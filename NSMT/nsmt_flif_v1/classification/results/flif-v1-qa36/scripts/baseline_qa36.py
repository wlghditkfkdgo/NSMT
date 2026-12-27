"""MODI 2026-12-28 (qa36 / E38): the baseline comparison table for the user, on the validation data only. Verdicts are copied from the judge's
decision.json; absolute values come from the raw records read by recompute_qa36.load(). Rows without a registered verdict are marked.
Stored rows: QA21 Spikformer(DE) ETT runs (validation history best_log_0.csv only), QA15 decision json (val_f1 of A:b11 / A:n11) and
QA23 raw.txt (val_f1). The last two files also hold test columns: they are parsed as a whole, only val_f1 is used and printed.
Printed numbers are rounded half up on the exact decimal value.
usage: python -I -B baseline_qa36.py <scripts> <manifest> <sources.json> <decision.json> <QA21 log root> <qa15 decision json> <qa23sf raw.txt> > out.md"""
import json
import os
import re
import sys
from fractions import Fraction as Q

SCR, MAN, SRC, DEC, QA21, QA15, QA23 = sys.argv[1:8]
sys.path.insert(0, SCR)
import recompute_qa36 as RC                                           # noqa: E402

SEEDS = (42, 7, 2026)
D = json.load(open(DEC))
R, _, exc = RC.load(json.load(open(MAN)), json.load(open(SRC)))
if exc or len(R) != 93:
    raise SystemExit('not all 93 jobs are usable')
s1, e1, s2 = D['study1_mitbih'], D['study1_ett'], D['study2_mitbih']
CELLS = (('c8s8', '8 / 8', 24), ('c16s8', '16 / 8', 24), ('c24s8', '24 / 8', 24), ('c32s8', '32 / 8', 24), ('c24s12', '24 / 12', 16))
NM = {'F': 'F: 우리 model (membrane query, 한 번 검색)', 'D': 'D: Spikformer(DE)', 'S': 'S: 순서 섞어 학습', 'M': 'M: 기억 없음', 'fb': 'fb: 반복 검색 (U + 피드백)',
      'nou': 'nou: 반복 검색 (피드백만)', 'inj': 'inj: 현재 입력 직접 주입 (한 번 검색)'}
RERUN = {(c, k) for c in ('c8s8', 'c32s8') for k in 'FSMD'} | {('c16s8', 'F')}     # same training line as QA15; the history is identical


def rd(x, p, sign=False):
    """x rounded half up (on the magnitude) to p decimals; a float is read as its shortest decimal string"""
    x = Q(repr(x)) if isinstance(x, float) else Q(x)
    k = abs(x) * 10 ** p
    n = (2 * k.numerator + k.denominator) // (2 * k.denominator)
    return ('−' if x < 0 else '+' if sign else '') + (f'{n // 10 ** p}.{n % 10 ** p:0{p}d}' if p else str(n))


def av(xs):
    xs = [Q(x) for x in xs]
    return sum(xs) / len(xs)


def sd(xs):
    m = av(xs)
    return (float(sum((Q(x) - m) ** 2 for x in xs) / (len(xs) - 1))) ** .5


def row(*xs):
    print('| ' + ' | '.join(str(x) for x in xs) + ' |')


def head(*xs):
    row(*xs)
    print('|' + '---|' * len(xs))


def mit(c, k):
    return [R[f'mit-{c}-{k}-s{s}'] for s in SEEDS]


def neu(x):
    return av([Q(str(r['ev']['energy']['neuron']['total_direct_uJ'])) for r in x])


def sg(x, p=2):
    return rd(x, p, True)


def cmp_mit(c, k):
    if k == 'F':
        return '—', '—', '—'
    if k in 'SMD':
        v, flip, nm = s2[c][f'F-{k}'], 1, f'F − {k}'
    else:
        v, flip, nm = s1[f'{k}-F'], -1, f'{k} − F'
    up = sum(flip * x > 0 for x in v['d'])
    return f'{nm} = {sg(v["mean"], 3)} ({" / ".join(sg(x) for x in v["d"])})', f'{up} / 3', v['verdict']


print('# qa36 baseline 비교 표 (검증 자료, 보고용)\n')
print('- 모든 값은 **검증** 값이다. qa36의 공식 학습 · 재평가 · 판정은 검증 자료만 썼다. test로 잰 공식 비교 표([baseline_table_qa35.md](../flif-v1-qa35/baseline_table_qa35.md))와 숫자를 직접 비교하지 않는다.')
print('- 저장 32 / 16 행은 QA15 · QA23 기록에서 검증 F1만 꺼냈다. 그 두 file에는 과거 test 값도 들어 있다. 쓰거나 출력하지 않았다.')
print('- 판정은 등록 규칙의 판정기 출력이다. "—"는 등록된 판정이 없다는 뜻이다.')
print('- seed 42 / 7 / 2026. relative position bias는 모두 껐다.\n')
print('## 표 1. MIT-BIH: 같은 token 설정 안의 비교 (macro-F1, 학습 file의 20 % 검증 fold)\n')
head('patch / stride (token)', '모델', 'macro-F1 % (평균 ± SD)', 'accuracy %', 'syops µJ', '+ neuron update µJ', 'params', 'F와 비교 (%p; seed별)', 'F가 높은 seed', '판정', '자료')
for c, n, t in CELLS:
    for k in ('F', 'D', 'M', 'S') + (('fb', 'nou', 'inj') if c == 'c16s8' else ()):
        x = mit(c, k)
        f = [100 * Q(r['f1']) for r in x]
        row(f'{n} ({t})', NM[k], f'{rd(av(f), 3)} ± {sd(f):.2f}', rd(100 * av([Q(str(r['ev']['base']['tot_acc'])) for r in x]), 2), rd(av([r['energy'] for r in x]), 2),
            rd(neu(x), 2), f'{x[0]["ev"]["params"]:,}', *cmp_mit(c, k), 'QA15와 같은 학습 줄' if (c, k) in RERUN else '새 학습')

print('\n## 표 2. F − Spikformer(DE): 설정마다 한 줄\n')
head('과제', 'patch / stride (token)', 'F', 'D', '차이 (seed별)', 'F가 나은 쌍', 'syops F / D', '+ neuron update F / D', '판정')
for c, n, t in CELLS:
    a, b, v = mit(c, 'F'), mit(c, 'D'), s2[c]['F-D']
    row('MIT-BIH F1 %', f'{n} ({t})', rd(100 * av([r['f1'] for r in a]), 3), rd(100 * av([r['f1'] for r in b]), 3),
        f'{sg(v["mean"], 3)} %p ({" / ".join(sg(x) for x in v["d"])})', f'{sum(x > 0 for x in v["d"])} / 3', rd(v['energy_x'], 3), rd(neu(a) / neu(b), 3), v['verdict'])
q15 = json.load(open(QA15))['cells']
dF, dM = [[Q(str(q15[k][str(s)]['val_f1'])) for s in SEEDS] for k in ('A:b11', 'A:n11')]
q23 = {}
for ln in open(QA23):
    x = dict(re.findall(r'([A-Za-z_0-9]+)=(\S+)', ln))
    if x.get('cond') == 'spkall_lif' and x.get('val') == '1' and x.get('pe') == '0':
        if x['seed'] in q23:
            raise SystemExit('QA23 row twice')
        q23[x['seed']] = Q(x['val_f1'])
dD = [q23[str(s)] for s in SEEDS]
d = [100 * (a - b) for a, b in zip(dF, dD)]
row('MIT-BIH F1 %', '32 / 16 (11), 현재 기본', rd(100 * av(dF), 3), rd(100 * av(dD), 3), f'{sg(av(d), 3)} %p ({" / ".join(sg(x) for x in d)})', f'{sum(x > 0 for x in d)} / 3', '-', '-',
    '— (저장 행)')


def hist(ds, s):
    hits = [dp for dp, _, _ in os.walk(os.path.join(QA21, ds, 'p96'))
            if os.path.basename(dp).startswith(f'seed{s}_') and f'+spkall_lif_hwd10_pat3+seed{s}+' in os.path.basename(os.path.dirname(dp))]
    if len(hits) != 1:
        raise SystemExit(f'QA21 Spikformer(DE) {ds} s{s}: {len(hits)} runs')
    h, rows = RC.table(os.path.join(hits[0], 'log', 'best_log_0.csv'))
    return Q(rows[-1][h.index('val_mse')]), Q(rows[-1][h.index('val_mae')])


def ett(ds, k):
    return [R[f'ett-{ds}-{k}-s{s}'] for s in SEEDS]


H = {ds: [hist(ds, s) for s in SEEDS] for ds in ('ETTh1', 'ETTm1')}
for ds in ('ETTh1', 'ETTm1'):
    a, b = [r['mse'] for r in ett(ds, 'F')], [h[0] for h in H[ds]]
    r = [x / y - 1 for x, y in zip(a, b)]
    row(f'{ds} MSE', '8 / 4 (24), 96 → 96', rd(av(a), 4), rd(av(b), 4), f'{sg(100 * av(r))} % ({" / ".join(sg(100 * x) for x in r)})', f'{sum(x < 0 for x in r)} / 3', '-', '-', '— (등록 밖)')

print('\n- 32 / 16과 ETT 줄은 등록 비교가 아니다. ETT의 D는 QA21 공식 run의 검증 이력이고, 조기 종료에 쓴 검증 창에서 잰 값이다. 등록된 ETT test 비교(qa21 C1, 48쌍)는 no clear difference였다.')
print(f'- 현재 기본 32 / 16의 기억 없음 대조(저장 행): {rd(100 * av(dM), 3)} %, F − M {sg(100 * (av(dF) - av(dM)), 3)} %p.')
cd = {c: 100 * (av([r['f1'] for r in mit(c, 'F')]) - av(dF)) for c, _, _ in CELLS}
print('- 현재 기본 32 / 16의 F와 비교한 qa36의 F(탐색): ' + ', '.join(f'{n} {sg(cd[c], 3)}' for c, n, _ in CELLS) + ' %p. 32 / 16의 비용은 qa36과 같은 검증 입력에서 재지 않았다. 그래서 채택 기준은 판정하지 않는다.')
es = [(c, s, R[f'mit-{c}-F-s{s}']['energy'] / R[f'mit-{c}-D-s{s}']['energy']) for c, _, _ in CELLS for s in SEEDS]
lo = [f'{dict((a, b) for a, b, _ in CELLS)[c]} seed {s} {rd(x, 3)}배' for c, s, x in es if x < 1]
print(f'- syops F / D는 다섯 설정의 평균에서 모두 1보다 크다. seed별로는 {len(es)}쌍 중 {sum(x > 1 for _, _, x in es)}쌍에서 F가 더 크다(예외: {", ".join(lo)}).')
print('\n## 표 3. ETT 96 → 96: 반복 검색 (patch 8 / stride 4, 24 token, 검증 MSE, 멈춘 epoch 가중치)\n')
head('모델', 'ETTh1 MSE / MAE', 'ETTm1 MSE / MAE', 'syops µJ (ETTh1 / ETTm1)', 'F와 비교 R % (6쌍)', 'syops / F', 'F보다 낮은 쌍', '판정', '자료')
for k in ('F', 'fb', 'nou', 'inj'):
    x = {ds: ett(ds, k) for ds in H}
    v = None if k == 'F' else e1[f'{k}-F']
    row(NM[k], *[f'{rd(av([r["mse"] for r in x[ds]]), 4)} / {rd(av([r["mae"] for r in x[ds]]), 4)}' for ds in H], ' / '.join(rd(av([r['energy'] for r in x[ds]]), 2) for ds in H),
        '—' if v is None else f'{k} − F = {sg(100 * Q(repr(v["R"])))} ({" / ".join(sg(100 * Q(repr(z))) for z in v["r"])})',
        '—' if v is None else rd(v['energy_x (separately trained models)'], 3) + '배', '—' if v is None else f'{v["lower"]} / 6', '—' if v is None else v['verdict'],
        'QA21과 같은 학습 줄' if k == 'F' else '새 학습')
row(NM['D'], *[f'{rd(av([h[0] for h in H[ds]]), 4)} / {rd(av([h[1] for h in H[ds]]), 4)}' for ds in H], '-', '표 2', '-', '—', '— (등록 밖)', 'QA21 공식 run의 검증 이력')
print('\n## 읽을 때 주의\n')
print('- MIT-BIH 검증은 beat 단위 분할이다. 같은 환자의 beat가 학습과 검증에 함께 있다. 절대값을 일반화 성능으로 읽지 않는다.')
print('- "QA15 / QA21과 같은 학습 줄"은 같은 seed를 다시 돌린 것이다. 검증 이력이 글자 그대로 같다. 독립 반복이 아니다.')
print('- syops 추정에는 attention 행렬곱, 피드백의 평균 · 합, 일부 population 구현 비용이 없다. 두 번째 검색이 더하는 attention 계산도 빠져 있다. 전체 연산량이나 실제 energy의 비율은 이 표로 정할 수 없다.')
print('- "no clear difference"는 같다는 뜻이 아니다. 등록 문턱(MIT-BIH ±0.5 %p와 2 / 3 seed, ETT ±1 %와 4 / 6쌍)을 넘지 못했다는 뜻이다.')
