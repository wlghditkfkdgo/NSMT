"""MODI 2026-12-28 (qa36 / E38): markdown tables for the results entry and the baseline comparison, from the judge's decision.json (every
verdict is copied, never recomputed) and the raw validation records read by recompute_qa36.load(). To be run only after the judge and
the recomputation agree. Post hoc rows (baseline Spikformer(DE) of the official QA21 ETT runs) read only their validation history
(best_log_0.csv, last row = the stopped epoch), never final+result.csv.
Registered verdicts are copied; the QA21 Spikformer(DE) rows of T4 are exploratory and carry no verdict. Printed numbers are rounded half up on the exact decimal value.
usage: python -I -B report_qa36.py <scripts folder> <manifest> <sources.json> <decision.json> [<QA21 log root>] > tables.md"""
import json
import os
import sys
from fractions import Fraction as Q

SCR, MAN, SRC, DEC = sys.argv[1:5]
QA21 = sys.argv[5] if len(sys.argv) > 5 else None
sys.path.insert(0, SCR)
import recompute_qa36 as RC                                           # noqa: E402

SEEDS = (42, 7, 2026)
D = json.load(open(DEC))
R, _, exc = RC.load(json.load(open(MAN)), json.load(open(SRC)))
CELL = {'c16s8': '16 / 8', 'c24s12': '24 / 12', 'c24s8': '24 / 8', 'c8s8': '8 / 8', 'c32s8': '32 / 8'}
TOK = {}
for j in json.load(open(MAN))['jobs']:
    if j['task'] == 'mitbih':
        TOK[f'c{j["patch"]}s{j["stride"]}'] = j['n_tokens']
KO = {'better': '높음', 'worse': '낮음', 'no clear difference': '뚜렷한 차이 없음', 'pass': '통과', 'below': '미달', 'useful': '유용',
      'not useful (restore better)': '유용하지 않음(되돌린 쪽이 나음)', 'larger': '더 큼', 'smaller': '더 작음'}
KOE = dict(KO, better='낮음(좋음)', worse='높음(나쁨)')                # ETT: MSE


def rd(x, p, sign=False):
    """x rounded half up (on the magnitude) to p decimals; a float is read as its shortest decimal string"""
    x = Q(repr(x)) if isinstance(x, float) else Q(x)
    k = abs(x) * 10 ** p
    n = (2 * k.numerator + k.denominator) // (2 * k.denominator)
    return ('-' if x < 0 else '+' if sign else '') + (f'{n // 10 ** p}.{n % 10 ** p:0{p}d}' if p else str(n))


def sg(x, p):
    return rd(x, p, True)


def ko(v, d=KO):
    v = str(v)
    if v.startswith('withheld'):
        return '보류' + v[len('withheld'):]
    if v.startswith('estimation impossible'):
        return '추정 불가'
    return d.get(v, v)


def row(*xs):
    print('| ' + ' | '.join(str(x) for x in xs) + ' |')


def head(*xs):
    row(*xs)
    print('|' + '---|' * len(xs))


def avg(xs):
    xs = [Q(x) if isinstance(x, str) else Q(x) for x in xs]
    return sum(xs) / len(xs)


def sd(xs):
    m = avg(xs)
    return (float(sum((Q(x) - m) ** 2 for x in xs) / (len(xs) - 1))) ** .5


def cell_rows(c, conds):
    dd = [R.get(f'mit-{c}-D-s{s}') for s in SEEDS]
    ed = avg([x['energy'] for x in dd]) if all(dd) else None
    for k in conds:
        x = [R.get(f'mit-{c}-{k}-s{s}') for s in SEEDS]
        if not all(x):
            row(CELL[c], TOK[c], k, *['없음'] * 6)
            continue
        f = [100 * Q(r['f1']) for r in x]
        e = avg([r['energy'] for r in x])
        row(CELL[c], TOK[c], k, ' / '.join(rd(v, 2) for v in f), rd(avg(f), 3), f'{sd(f):.2f}', rd(e, 3),
            rd(e / ed, 3) if ed else '-', f'{x[0]["ev"]["params"]:,}')


print(f'쓴 job {len(R)} / 93, 제외 {len(exc)}; 판정기 {D["n_used"]} / {D["n_jobs"]}\n')
print('### T1. MIT-BIH 검증 macro-F1 (%, 마지막 epoch, seed 42 / 7 / 2026)\n')
head('patch / stride', 'token', '조건', 'seed별 F1', '평균', 'sd', 'syops uJ', 'D 대비 syops', 'params')
cell_rows('c16s8', ('F', 'fb', 'nou', 'inj', 'S', 'M', 'D'))
for c in ('c24s12', 'c24s8', 'c8s8', 'c32s8'):
    cell_rows(c, ('F', 'S', 'M', 'D'))


def mline(name, v):
    if 'd' not in v:
        row(name, '-', '-', ko(v.get('verdict')), '-', '-')
        return
    row(name, ' / '.join(sg(x, 2) for x in v['d']), sg(v['mean'], 3), ko(v['verdict']), rd(v['energy_x'], 3) if 'energy_x' in v else '-',
        ko(v['bar']) if 'bar' in v else '-')


s1, e1, s2 = D['study1_mitbih'], D['study1_ett'], D['study2_mitbih']
print('\n### T2. 연구 1, MIT-BIH 16 / 8 (A − B, %p)\n')
head('비교', 'seed별', '평균', '판정', 'energy 배율', '채택 기준')
for k in ('fb-F', 'fb-nou', 'fb-inj', 'inj-F', 'nou-F', 'fb@1-fb@0', 'nou@1-nou@0'):
    mline(k, s1.get(k, {'verdict': 'withheld (missing)'}))
for m in ('fb', 'nou'):
    for r, v in sorted((s1.get(f'{m}@r-{m}@1') or {}).items()):
        mline(f'{m}@{r} − {m}@1', v)
for r, v in sorted((s1.get('zeroshot F_fb@r - F@0 (report only)') or {}).items()):
    mline(f'F에 피드백만 켬 @{r} − F@0 (보고만)', v)


def eline(name, v, lab=KOE, verdict=True):
    if 'R' not in v:
        row(name, '-', '-', ko(v.get('verdict'), lab), '-', '-')
        return
    en = v.get('energy_x (separately trained models)')
    if isinstance(en, dict):
        en = en['all']
    row(name, sg(100 * Q(repr(v['R'])), 2), f'{v["lower"]} / {v["higher"]}', '-' if verdict is None else ko(v['verdict'], lab),
        rd(en, 3) if en is not None else '-', ' / '.join(sg(100 * Q(repr(x)), 2) for x in v['r']))


print('\n### T3. 연구 1, ETT 96 → 96 검증 MSE (R = 쌍별 비율 − 1의 평균, %)\n')
head('비교', 'R %', '낮음 / 높음', '판정', 'energy 배율', '쌍별 %')
for k in ('fb-F', 'fb-nou', 'fb-inj', 'inj-F', 'nou-F'):
    v = e1.get(k, {'verdict': 'withheld (missing)'})
    eline(k, v)
    for ds in ('ETTh1', 'ETTm1'):
        if 'per_dataset' in v:
            eline(f'&nbsp;&nbsp;{ds} (보고만)', v['per_dataset'][ds])
    for x, nm in (('mae', 'MAE (부지표)'), ('best_weights_mse', '검증 L1이 최저인 가중치의 MSE (부지표)')):
        if x in v:
            eline(f'&nbsp;&nbsp;{nm}', v[x])
for k in ('fb@1-fb@0', 'nou@1-nou@0'):
    eline(k, e1.get(k, {'verdict': 'withheld (missing)'}))
for m in ('fb', 'nou'):
    for r, v in sorted((e1.get(f'{m}@r-{m}@1') or {}).items()):
        eline(f'{m}@{r} − {m}@1', v)
for r, v in sorted((e1.get('zeroshot F_fb@r - F@0 (report only)') or {}).items()):
    eline(f'F에 피드백만 켬 @{r} − F@0 (보고만)', v)

print('\n### T4. ETT 검증 절대값 (멈춘 epoch의 가중치; seed 42 / 7 / 2026)\n')
head('dataset', '조건', 'MSE seed별', 'MSE 평균', 'MAE 평균', 'syops uJ', '출처')
base = {}
for ds in ('ETTh1', 'ETTm1'):
    for k in ('F', 'fb', 'nou', 'inj'):
        x = [R.get(f'ett-{ds}-{k}-s{s}') for s in SEEDS]
        for r in filter(None, x):                                     # the 6-decimal history value used for the QA21 rows is the same metric
            h, rows = RC.table(os.path.join(r['run'], 'log', 'best_log_0.csv'))
            if abs(Q(rows[-1][h.index('val_mse')]) - r['mse']) > Q(1, 10 ** 6):
                if os.environ.get('REPORT_PLANTED') != '1':             # planted test data draws the two independently
                    raise SystemExit(f'{r["id"]}: last val_mse row differs from full_precision mse')
        if all(x):
            row(ds, k, ' / '.join(rd(r['mse'], 4) for r in x), rd(avg([r['mse'] for r in x]), 4), rd(avg([r['mae'] for r in x]), 4),
                rd(avg([r['energy'] for r in x]), 3), 'qa36')
    if QA21:
        got = []
        for s in SEEDS:
            hits = [os.path.join(dp) for dp, dn, _ in os.walk(os.path.join(QA21, ds, 'p96'))
                    if os.path.basename(dp).startswith(f'seed{s}_') and f'+spkall_lif_hwd10_pat3+seed{s}+' in os.path.basename(os.path.dirname(dp))]
            if len(hits) != 1:
                raise SystemExit(f'QA21 Spikformer(DE) {ds} s{s}: {len(hits)} runs')
            h, rows = RC.table(os.path.join(hits[0], 'log', 'best_log_0.csv'))
            got.append((rows[-1][h.index('val_mse')], rows[-1][h.index('val_mae')]))
        base[ds] = [Q(g[0]) for g in got]
        row(ds, 'D = Spikformer(DE)', ' / '.join(rd(Q(g[0]), 4) for g in got), rd(avg([g[0] for g in got]), 4),
            rd(avg([g[1] for g in got]), 4), '-', 'QA21 공식 run의 검증 이력')
if base:
    print('\n등록 밖(탐색, 판정 없음): qa36 조건 − 공식 QA21 Spikformer(DE)의 검증 이력\n')
    head('비교', 'R %', '낮음 / 높음', '쌍별 %')
    for k in ('F', 'fb', 'nou', 'inj'):
        a = [R.get(f'ett-{ds}-{k}-s{s}') for ds in ('ETTh1', 'ETTm1') for s in SEEDS]
        if all(a):
            v = [x['mse'] / b - 1 for x, b in zip(a, base['ETTh1'] + base['ETTm1'])]
            row(f'{k} − D', sg(100 * avg(v), 2), f'{sum(z < 0 for z in v)} / {sum(z > 0 for z in v)}', ' / '.join(sg(100 * z, 2) for z in v))

print('\n### T5. 사건 (A = 첫 검색에서 기여 0 → 두 번째 검색에서 활성; B = 첫 검색에서 하위 절반 → 두 번째 검색에서 상위 1/4)\n')
head('과제', '조건', '종류', '판정', '평균 (MIT %p: 대조 − 되돌림 / ETT %: 되돌림 / 대조 − 1)', 'run별 사건 수', '점수가 바뀐 사건 수', '사건 / eligible key (%)', '사건 있는 행 / 전체 행 (%)',
     '되돌림의 변화 (MIT-BIH: F1 차 %p / ETT: 원래 MSE 대비 상대 변화 %)', '대조의 변화 (같은 단위)')
for t, s in (('MIT-BIH', s1), ('ETT', e1)):
    for m in ('fb', 'nou'):
        for kd in 'AB':
            v = (s.get('events') or {}).get(m, {}).get(kd, {})
            per = v.get('per', [])
            if t == 'ETT':
                per = [dict(p, **{f'{x}_over_base_pct': None if p.get(f'{x}_over_base_m1') is None else 100 * p[f'{x}_over_base_m1'] for x in ('restore', 'ctl')}) for p in per]
            mean = sg(v['mean'], 3) if 'mean' in v else (sg(100 * Q(repr(v['R'])), 3) if 'R' in v else '-')
            row(t, m, kd, ko(v.get('verdict')), mean, ' / '.join(f'{p["events"]:,}' for p in per), ' / '.join(f'{p["events_score_changed"]:,}' for p in per),
                ' / '.join(f'{100 * p["events"] / p["eligible"]:.3f}' if p['eligible'] else '-' for p in per),
                ' / '.join(f'{100 * p["rows_with"] / p["rows"]:.4f}' if p['rows'] else '-' for p in per),
                *[' / '.join('-' if p.get(q) is None else f'{p[q]:+.3f}' for p in per) for q in (('restore_minus_base', 'ctl_minus_base') if t == 'MIT-BIH' else ('restore_over_base_pct', 'ctl_over_base_pct'))])

print('\n### T6. 연구 2, MIT-BIH 5칸 (A − B, %p)\n')
head('칸', '비교', 'seed별', '평균', '판정', 'energy 배율', '채택 기준')
for c in ('c8s8', 'c16s8', 'c24s8', 'c32s8', 'c24s12'):
    for k in ('F-S', 'F-M', 'M-S', 'F-D'):
        v = s2[c].get(k, {'verdict': 'withheld (missing)'})
        if 'd' in v:
            row(CELL[c], k, ' / '.join(sg(x, 2) for x in v['d']), sg(v['mean'], 3), ko(v['verdict']), rd(v['energy_x'], 3), ko(v.get('bar', '-')))
        else:
            row(CELL[c], k, '-', '-', ko(v.get('verdict')), '-', '-')
print('\n### T7. 고정 가중치 의존도 (앞 절반 token 순서를 섞음; 순열 5개, seed 3개 평균)\n')
head('칸', '모델', 'F1 하락 %p', 'membrane 상대 변화', 'score 상대 변화', 'attention 전류 상대 변화')
for c in ('c8s8', 'c16s8', 'c24s8', 'c32s8', 'c24s12'):
    for k in ('F', 'S', 'M'):
        v = s2[c].get(f'dep {k}', {})
        if 'drop_pp_mean' in v:
            row(CELL[c], k, sg(v['drop_pp_mean'], 3), rd(v['mem_rel_mean'], 4), rd(v['score_rel_mean'], 4), rd(v['attn_rel_mean'], 4))
        else:
            row(CELL[c], k, ko(v.get('verdict', '없음')), '-', '-', '-')
print('\n### T8. 칸 사이 비교와 stride 8 label\n')
head('비교', 'seed별', '평균', '판정', 'energy 배율')
for k, v in s2['between cells'].items():
    row(k.replace('(report only)', '(보고만)'), ' / '.join(sg(x, 2) for x in v['d']) if 'd' in v else '-', sg(v['mean'], 3) if 'mean' in v else '-', ko(v.get('verdict')),
        rd(v['energy_x'], 3) if 'energy_x' in v else '-')
print()
head('label (stride 8)', '8 / 8', '16 / 8', '24 / 8', '32 / 8', '8/8에서 가장 큼', '단조 감소', '8/8 평균 > 0')
for k, v in s2['stride-8 labels'].items():
    if 'means' in v:
        row(k, *[sg(v['means'][c], 4) for c in ('c8s8', 'c16s8', 'c24s8', 'c32s8')], *[{'yes': '예', 'no': '아니오'}.get(v[x], '보류') for x in ('largest_at_8', 'monotone', 'mean_8_positive')])
    else:
        row(k, *['-'] * 4, *[ko(v.get('verdict'))] * 3)
