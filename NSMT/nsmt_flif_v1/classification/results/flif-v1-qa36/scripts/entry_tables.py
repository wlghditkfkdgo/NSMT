"""MODI 2026-12-28 (qa36 / E38): the two summary tables of the results entry, copied from decision.json. usage: python3 entry_tables.py <decision.json>"""
import json, sys
from fractions import Fraction as Q
D = json.load(open(sys.argv[1])); s1, e1, s2 = D['study1_mitbih'], D['study1_ett'], D['study2_mitbih']
def rd(x, p, sign=True):
    """rounded half up on the shortest decimal string of the stored float"""
    x = Q(repr(x)) if isinstance(x, float) else Q(x)
    k = abs(x) * 10 ** p; n = (2 * k.numerator + k.denominator) // (2 * k.denominator)
    return ('−' if x < 0 else '+' if sign else '') + f'{n // 10 ** p}.{n % 10 ** p:0{p}d}'
def pc(x, p): return rd(100 * Q(repr(x)), p)
V = {'no clear difference': 'no clear difference', 'better': '**better**', 'worse': '**worse**'}
def m(v, e=True):
    pos = sum(x > 0 for x in v['d'])
    t = f'{rd(v["mean"], 3)} ({" / ".join(rd(x, 2) for x in v["d"])}) {V[v["verdict"]]}'
    if 'bar' in v: t += f', bar {v["bar"]}'
    if e and 'energy_x' in v: t += f', energy {rd(v["energy_x"], 3, False)}배'
    return t
def r(v, e=True):
    t = f'{pc(v["R"], 2)} ({v["lower"]} / 6 낮음) {V[v["verdict"]]}'
    k = 'energy_x (separately trained models)'
    if e and k in v: t += f', energy {rd(v[k], 3, False)}배'
    return t
print('| 비교 | MIT-BIH 16 / 8 (%p; seed 42 / 7 / 2026) | ETT 96 → 96 (R %; 6쌍) |\n|---|---|---|')
for k, n in (('fb-F', '**S1-1 fb − F (주)**'), ('fb-nou', 'S1-2 fb − nou'), ('fb-inj', 'S1-3 fb − inj'), ('inj-F', 'S1-4 inj − F'), ('nou-F', 'S1-5 nou − F'), ('fb@1-fb@0', '같은 가중치 fb@1 − fb@0'), ('nou@1-nou@0', '같은 가중치 nou@1 − nou@0')):
    print(f'| {n} | {m(s1[k])} | {r(e1[k])} |')
for q in ('fb', 'nou'):
    a = [s1[f'{q}@r-{q}@1'][x] for x in '2345']; b = [e1[f'{q}@r-{q}@1'][x] for x in '2345']
    assert all(x['verdict'] == 'no clear difference' for x in a + b)
    print(f'| {q}@r − {q}@1, r = 2 / 3 / 4 / 5 | {" / ".join(rd(x["mean"], 3) for x in a)} 모두 no clear difference | {" / ".join(pc(x["R"], 3) for x in b)} 모두 no clear difference |')
a = [s1['zeroshot F_fb@r - F@0 (report only)'][x] for x in '12345']; b = [e1['zeroshot F_fb@r - F@0 (report only)'][x] for x in '12345']
print(f'| (보고만) F에 피드백만 켬 @r − F@0, r = 1 … 5 | {" / ".join(rd(x["mean"], 3) for x in a)} | {" / ".join(pc(x["R"], 2) for x in b)} |')
for q in ('fb', 'nou'):
    A, B = s1['events'][q], e1['events'][q]
    assert all(x['A']['verdict'].startswith('estimation impossible') for x in (A, B))
    print(f'| 사건 A, {q} (사건 수) | 추정 불가 ({" / ".join(str(p["events"]) for p in A["A"]["per"])}) | 추정 불가 ({" / ".join(str(p["events"]) for p in B["A"]["per"])}) |')
    print(f'| 사건 B, {q}: 대조 − 되돌림 (MIT-BIH), 되돌림 / 대조 − 1 (ETT) | {rd(A["B"]["mean"], 3)} %p {V[A["B"]["verdict"]]} | {pc(B["B"]["R"], 2)} % {V[B["B"]["verdict"]]} |')
print(); N = {'c8s8': '8 / 8 (24)', 'c16s8': '16 / 8 (24)', 'c24s8': '24 / 8 (24)', 'c32s8': '32 / 8 (24)', 'c24s12': '24 / 12 (16)'}
print('| patch / stride (token) | F − S | F − M | M − S | F − D | syops F / D | 고정 가중치 F1 하락 F / S (%p) |\n|---|---|---|---|---|---|---|')
for c, n in N.items():
    v = s2[c]
    print(f'| {n} | {m(v["F-S"], 0)} | {m(v["F-M"], 0)} | {m(v["M-S"], 0)} | {m(v["F-D"], 0)} | {rd(v["F-D"]["energy_x"], 3, False)} | {rd(v["dep F"]["drop_pp_mean"], 2)} / {rd(v["dep S"]["drop_pp_mean"], 2)} |')
