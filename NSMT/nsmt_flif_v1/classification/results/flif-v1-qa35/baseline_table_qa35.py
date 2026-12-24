# Baseline comparison table after qa35 (user request 12-24 item 3, repeated for each finished experiment). Report only: stored RESULT rows, no new training, no new verdicts.
# = baseline_table_qa33.py + the qa35 rows (soma-free Neocortex S2 / S2q, MIT-BIH and SHD), a table of the qa35 registered comparisons
# with their registered readings quoted, and the official time + memory measurement (results/flif-v1-qa35-eff-a1).
# baseline_table_qa33.py = baseline_table_qa32.py + the qa33 rows (T_h 1 / 2 for F and D, MIT-BIH K_m / K_ms, SHD relative position bias and causal mask) and a
# per-T_h F - D table. F - X columns give the mean gap and the seed count. The last column quotes the registered reading of that comparison
# from its own judge summary (Codex BO P2-3: no new verdicts on comparisons that were not registered); '보고만' = not a registered comparison.
# Row selection: a qa33 row must carry exactly the listed variant keys (ht / hippo_T / causal) and no other variant key (ABSENT).
# usage: python baseline_table_qa35.py <classification dir> <out.md>
import os, statistics as st, sys
from decimal import Decimal, ROUND_HALF_UP, getcontext
getcontext().prec = 50
from fractions import Fraction as Fr

C, OUT = sys.argv[1], sys.argv[2]
R = os.path.join(C, 'results')
S3, N2 = ['42', '7', '2026'], ['123', '1024']
S5 = S3 + N2
POP = 'rd_pop_lif_memd'


def rows(path):
    out = []
    for ln in open(path):
        if ln.startswith('RESULT '):
            kv = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
            out.append(kv)
    return out


ABSENT = ('ht', 'hippo_T', 'causal')


def pick(suite, cond, seeds, sha, **want):
    got = {}
    for r in rows(f'{R}/{suite}/raw.txt'):
        if any(k in r and k not in want for k in ABSENT):
            continue
        if r.get('cond') == cond and r.get('seed') in seeds and r.get('sha', '').startswith(sha) and all(r.get(k) == v for k, v in want.items()):
            assert r['seed'] not in got, (suite, cond, r['seed'])
            got[r['seed']] = r
    assert sorted(got) == sorted(seeds), (suite, cond, sha, sorted(got))
    return got


def mb(parts, pe):
    out = {}
    for part in parts:
        suite, cond, sha, seeds = part[:4]
        extra = part[4] if len(part) > 4 else {}
        out.update(pick(suite, cond, seeds, sha, pe=pe, val='0', dataset='MITBIH', **extra))
    assert sorted(out) == sorted(S5)
    return out


MIT0 = [  # (key, label, parts)
    ('F', 'F: pop LIF (나), q = BN(soma membrane) [기준]', [('flif-v1-mitbih-rd', POP, 'ebcf18399', S3), ('flif-v1-mitbih-qa15t', POP, '6de61f99b', N2)]),
    ('Q0', 'Q0: q = BN(W0 · soma membrane) (qa31)', [('flif-v1-mitbih-qa31t', POP + '_q0', 'a35181d8b', S5)]),
    ('Q1', 'Q1: q = BN(W1 · branch 4개 state) (qa31)', [('flif-v1-mitbih-qa31t', POP + '_q1', 'a35181d8b', S5)]),
    ('Q2', 'Q2: Q1 + query LIF (qa31)', [('flif-v1-mitbih-qa31t', POP + '_q2', 'a35181d8b', S5)]),
    ('L', 'L: late additive fusion (qa16)', [('flif-v1-mitbih-qa16t', POP + '_lf', 'f96bcf639', S5)]),
    ('Qs', 'Qs: spike-projected query (qa29)', [('flif-v1-mitbih-qa29t', 'rd_pop_lif_spk', 'f3b081f37', S5)]),
    ('QKs', 'QKs: Qs + key도 Neocortex spike (qa29)', [('flif-v1-mitbih-qa29t', 'rd_pop_lif_spk_nqk', 'f3b081f37', S5)]),
    ('M', 'M: 기억 없음 (memoryless)', [('flif-v1-mitbih-ctl', POP + '_nml', 'c75bce3a9', S3), ('flif-v1-mitbih-qa15t', POP + '_nml', '6de61f99b', N2)]),
    ('LM', 'LM: late fusion + 기억 없음 (qa16)', [('flif-v1-mitbih-qa16t', POP + '_lfnml', 'f96bcf639', S5)]),
    ('S', 'S: 순서 섞어 학습 (order-shuffled)', [('flif-v1-mitbih-ctl', POP + '_nshuf', 'c75bce3a9', S3), ('flif-v1-mitbih-qa15t', POP + '_nshuf', '6de61f99b', N2)]),
    ('R', 'R: token별 독립 4회 반복', [('flif-v1-mitbih-kdabl', POP + '_ntrep', '6ea4f79c1', S3), ('flif-v1-mitbih-qa15t', POP + '_ntrep', '6de61f99b', N2)]),
    ('U', 'U: Neocortex 제거 (query = 현재 token 입력)', [('flif-v1-mitbih-nqu', POP + '_nqu', '486de068d', S3), ('flif-v1-mitbih-qa15t', POP + '_nqu', '6de61f99b', N2)]),
    ('P', 'P: 기억 없음 + 학습 위치표 (qa16)', [('flif-v1-mitbih-qa16t', POP + '_npos', 'f96bcf639', S5)]),
    ('D', 'D: Spikformer(DE)', [('flif-v1-mitbih-r1', 'spkall_lif', '546d16ba5', S3), ('flif-v1-mitbih-qa15t', 'spkall_lif', '6de61f99b', N2)]),
    ('F2', 'F2: F, Hippocampus 반복 T_h 2 (qa33)', [('flif-v1-mitbih-qa33t', POP, 'f543121da', S5, {'ht': '2'})]),
    ('F1', 'F1: F, Hippocampus 반복 T_h 1 (qa33)', [('flif-v1-mitbih-qa33t', POP, 'f543121da', S5, {'ht': '1'})]),
    ('D2', 'D2: Spikformer(DE), T_h 2 (qa33)', [('flif-v1-mitbih-qa33t', 'spkall_lif', 'f543121da', S5, {'ht': '2'})]),
    ('D1', 'D1: Spikformer(DE), T_h 1 (qa33)', [('flif-v1-mitbih-qa33t', 'spkall_lif', 'f543121da', S5, {'ht': '1'})]),
    ('Km', 'K_m: key = BN(W_k · Neocortex membrane), graded (qa33)', [('flif-v1-mitbih-qa33t', POP + '_nkm', 'f543121da', S5)]),
    ('Kms', 'K_ms: K_m 전류 + key LIF, spike (qa33)', [('flif-v1-mitbih-qa33t', POP + '_nkms', 'f543121da', S5)]),
    ('S2', 'S2: soma 없는 Neocortex, q = BN(W_q · branch 4개 pre-reset membrane), graded (qa35)', [('flif-v1-mitbih-qa35t', POP + '_dend', '81f03ddc9', S5)]),
    ('S2q', 'S2q: S2 + query LIF, spike (qa35)', [('flif-v1-mitbih-qa35t', POP + '_dendq', '81f03ddc9', S5)]),
]
MIT1 = [
    ('F', 'F (bias 켬)', [('flif-v1-mitbih-pe1', POP, '6ea4f79c1', S3), ('flif-v1-mitbih-qa15tb', POP, '6de61f99b', N2)]),
    ('L', 'L (bias 켬)', [('flif-v1-mitbih-qa16tb', POP + '_lf', 'f96bcf639', S5)]),
    ('M', 'M (bias 켬)', [('flif-v1-mitbih-pe1', POP + '_nml', '6ea4f79c1', S3), ('flif-v1-mitbih-qa15tb', POP + '_nml', '6de61f99b', N2)]),
    ('LM', 'LM (bias 켬)', [('flif-v1-mitbih-qa16tb', POP + '_lfnml', 'f96bcf639', S5)]),
    ('S', 'S (bias 켬)', [('flif-v1-mitbih-qa15tb', POP + '_nshuf', '6de61f99b', S5)]),
    ('R', 'R (bias 켬)', [('flif-v1-mitbih-qa15tb', POP + '_ntrep', '6de61f99b', S5)]),
    ('U', 'U (bias 켬)', [('flif-v1-mitbih-pe1', POP + '_nqu', '6ea4f79c1', S3), ('flif-v1-mitbih-qa15tb', POP + '_nqu', '6de61f99b', N2)]),
    ('P', 'P (bias 켬)', [('flif-v1-mitbih-qa16tb', POP + '_npos', 'f96bcf639', S5)]),
    ('D', 'D: Spikformer(DE) (bias 켬)', [('flif-v1-mitbih-pe1sf', 'spkall_lif', '6ea4f79c1', S3), ('flif-v1-mitbih-qa15tb', 'spkall_lif', '6de61f99b', N2)]),
]


REG = {  # (task, pe, key) -> registered reading (source judge)
    ('M', '0', 'Q0'): 'reverse bar only (G4 Q0 − F; qa31)', ('M', '0', 'Q1'): 'reverse bar only (G3 Q1 − F; qa31)',
    ('M', '0', 'L'): 'not shown (qa16 G1)', ('M', '0', 'Qs'): 'bar only (qa29 C1)', ('M', '0', 'QKs'): 'not shown (qa29 C3)',
    ('M', '0', 'M'): 'bar only (qa15 / qa16 G2)', ('M', '0', 'S'): 'bar only (qa15)', ('M', '0', 'R'): 'shown (qa15)',
    ('M', '0', 'U'): 'shown (qa15 / qa16 G4)', ('M', '0', 'P'): 'not shown (qa16 P1)', ('M', '0', 'D'): 'shown (qa15 / qa16)',
    ('M', '1', 'L'): 'not shown (qa16 G1)', ('M', '1', 'M'): 'not shown (qa15 / qa16)', ('M', '1', 'S'): 'not shown (qa15)',
    ('M', '1', 'R'): 'not shown (qa15)', ('M', '1', 'U'): 'not shown (qa15 / qa16)', ('M', '1', 'P'): 'not shown (qa16 P1)',
    ('M', '1', 'D'): 'not shown (qa15 / qa16)',
    ('S', '0', 'Q0'): 'bar only (G4 Q0 − F; qa31)', ('S', '0', 'Q1'): 'bar only (G3 Q1 − F; qa31)', ('S', '0', 'L'): 'reversed (qa30; L가 높음)',
    ('S', '0', 'M'): '수치 비교만 (qa30; M 활성 fail)', ('S', '0', 'S'): 'shown (qa30)', ('S', '0', 'P'): 'better 수치만 (qa30; P 활성 fail)',
    ('S', '0', 'D'): 'shown (qa30)', ('S', '0', 'Km'): 'reverse bar only (H1 F − K_m; qa32; K_m가 bar B 통과)', ('S', '0', 'Kms'): 'reverse bar only (H3 F − K_ms; qa32; K_ms가 bar B 통과)',
    # qa33 (results/flif-v1-qa33-mitbih/summary.md, results/flif-v1-shd-qa33/summary.md)
    ('M', '0', 'F1'): 'shown (A1 F4 − F1; qa33; F4가 높음)', ('M', '0', 'F2'): 'shown (A2 F4 − F2; qa33; F4가 높음)',
    ('M', '0', 'Km'): 'not shown (H1 F4 − K_m; qa33; cost_label supported)', ('M', '0', 'Kms'): 'not shown (H3 F4 − K_ms; qa33)',
    ('S', '0', 'F1'): 'not shown (A1 F4 − F1; qa33; th1_cost_label supported)', ('S', '0', 'F2'): 'reverse bar only (A2 F4 − F2; qa33; F2가 bar B 통과)',
    ('S', '0', 'Db'): 'bar only (B2 F4 − Db; qa33)', ('S', '0', 'Dc'): 'bar only (C1 F4 − Dc; qa33; causal_label not shown)',
    ('S', '0', 'Fb'): '반대 방향 shown (B4 Fb − F4; qa33; Fb가 높음)', ('S', '0', 'Fc'): 'bar only 반대 방향 (C3 Fc − F4; qa33; Fc의 bar A)',
    # qa35 (results/flif-v1-qa35-mitbih/flif-v1-qa35-mitbih-summary.md, results/flif-v1-shd-qa35/summary.md); G2 = S2 − F, here F − S2
    ('M', '0', 'S2'): 'not shown (G2 S2 − F; qa35)', ('M', '0', 'S2q'): '보고만 (S2q − F; qa35)',
    ('S', '0', 'S2'): 'reverse bar only (G2 S2 − F; qa35; F의 평균이 높고 F의 energy가 S2의 1.5배 이하)', ('S', '0', 'S2q'): '보고만 (S2q − F; qa35)',
}


def rule(d):
    m = sum(d, Fr(0)) / len(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return m, pos, neg, ('better' if m >= Fr(1, 2) and pos >= 4 else 'worse' if m <= -Fr(1, 2) and neg >= 4 else 'no clear difference')


def f(x, n=2):   # exact decimal rounding, half up (Codex CA-18: binary float printing gave 91.549 for 91.5495)
    x = Fr(x)
    q = Decimal(1).scaleb(-n)
    return str((Decimal(x.numerator) / Decimal(x.denominator)).quantize(q, rounding=ROUND_HALF_UP))


def g(x, n=3):   # signed
    v = f(x, n)
    return v if v.startswith('-') else '+' + v


def mit_table(spec, pe, title):
    data = {k: mb(parts, pe) for k, _, parts in spec}
    F = data['F']
    L = [f'### {title}', '',
         '| 모델 | macro-F1 % (5 seed 평균 ± SD) | accuracy % | energy µJ (syops) | params | F − 모델 (%p) | F가 높은 seed | 등록 판독 (출처) |',
         '|---|---|---|---|---|---|---|---|']
    for k, lab, _ in spec:
        r = data[k]
        f1 = [Fr(r[s]['f1']) * 100 for s in S5]
        acc = [Fr(r[s]['overall_acc']) * 100 for s in S5]
        e = [Fr(r[s]['syn_energy_uJ']) for s in S5]
        par = sorted({r[s]['params'] for s in S5})
        if k == 'F':
            gap = cnt = ru = '—'
        else:
            d = [Fr(F[s]['f1']) * 100 - Fr(r[s]['f1']) * 100 for s in S5]
            m, pos, neg, v = rule(d)
            nz = sum(x == 0 for x in d)
            gap, cnt, ru = g(m), f'{pos} / 5' + (f' (동률 {nz})' if nz else ''), REG.get(('M', pe, k), '보고만')
        L.append(f'| {lab} | {f(sum(f1) / 5, 3)} ± {st.stdev([float(x) for x in f1]):.2f} | {f(sum(acc) / 5, 2)} | {f(sum(e) / 5, 2)} | '
                 f'{",".join(par)} | {gap} | {cnt} | {ru} |')
    return L


def shd_rows(suite, cond, sha, pe='0', **extra):
    return pick(suite, cond, S5, sha, pe=pe, dataset='SHD', n='2264', **extra)


SHD = [
    ('F', 'F: pop LIF (나), q = BN(soma membrane) [기준]', ('flif-v1-shd-qa30', 'F', '72a795f44')),
    ('Q0', 'Q0: q = BN(W0 · soma membrane) (qa31)', ('flif-v1-shd-qa31', 'Q0', 'a35181d8b')),
    ('Q1', 'Q1: q = BN(W1 · branch 4개 state) (qa31)', ('flif-v1-shd-qa31', 'Q1', 'a35181d8b')),
    ('Q2', 'Q2: Q1 + query LIF (qa31)', ('flif-v1-shd-qa31', 'Q2', 'a35181d8b')),
    ('Km', 'K_m: key = BN(W_k · soma membrane), graded (qa32)', ('flif-v1-shd-qa32', 'Km', '396486b8c')),
    ('Kms', 'K_ms: K_m 전류 + key LIF, spike (qa32)', ('flif-v1-shd-qa32', 'Kms', '396486b8c')),
    ('L', 'L: late additive fusion (qa30)', ('flif-v1-shd-qa30', 'L', '72a795f44')),
    ('M', 'M: 기억 없음 (qa30; 활성 fail)', ('flif-v1-shd-qa30', 'M', '72a795f44')),
    ('S', 'S: 순서 섞어 학습 (qa30)', ('flif-v1-shd-qa30', 'S', '72a795f44')),
    ('P', 'P: 기억 없음 + 위치표 (qa30; 활성 fail)', ('flif-v1-shd-qa30', 'P', '72a795f44')),
    ('D', 'D: Spikformer(DE) (qa30)', ('flif-v1-shd-qa30', 'D', '72a795f44')),
    ('F2', 'F2: F, T_h 2 (qa33)', ('flif-v1-shd-qa33', 'F', 'f543121da', '0', {'hippo_T': '2'})),
    ('F1', 'F1: F, T_h 1 (qa33)', ('flif-v1-shd-qa33', 'F', 'f543121da', '0', {'hippo_T': '1'})),
    ('D2', 'D2: Spikformer(DE), T_h 2 (qa33)', ('flif-v1-shd-qa33', 'D', 'f543121da', '0', {'hippo_T': '2'})),
    ('D1', 'D1: Spikformer(DE), T_h 1 (qa33)', ('flif-v1-shd-qa33', 'D', 'f543121da', '0', {'hippo_T': '1'})),
    ('Fb', 'Fb: F + 상대 위치 bias (qa33)', ('flif-v1-shd-qa33', 'F', 'f543121da', '1', {})),
    ('Db', 'Db: Spikformer(DE) + 상대 위치 bias (qa33)', ('flif-v1-shd-qa33', 'D', 'f543121da', '1', {})),
    ('Fc', 'Fc: F + causal mask (qa33)', ('flif-v1-shd-qa33', 'F', 'f543121da', '0', {'causal': '1'})),
    ('Dc', 'Dc: Spikformer(DE) + causal mask (qa33)', ('flif-v1-shd-qa33', 'D', 'f543121da', '0', {'causal': '1'})),
    ('S2', 'S2: soma 없는 Neocortex, graded query (qa35)', ('flif-v1-shd-qa35', 'S2', '81f03ddc9')),
    ('S2q', 'S2q: S2 + query LIF, spike (qa35)', ('flif-v1-shd-qa35', 'S2q', '81f03ddc9')),
]


def shd_table():
    data = {k: shd_rows(*a[:4], **(a[4] if len(a) > 4 else {})) for k, _, a in SHD}
    F = data['F']
    cnt = lambda r: round(float(r['acc']) * 2264)
    L = ['### SHD (10 ms bin 100개 = 처음 1 s, 5 seed, 화자 9 validation으로 checkpoint 선택, 공식 test 2,264개; 상대 위치 bias 끔 — Fb / Db 행만 켬, Fc / Dc 행은 causal mask)', '',
         '| 모델 | test accuracy % (평균 ± SD) | seed별 | macro-F1 % | energy µJ (syn / total) | params (used) | F − 모델 (%p) | F가 높은 seed | 등록 판독 (출처) |',
         '|---|---|---|---|---|---|---|---|---|']
    for k, lab, _ in SHD:
        r = data[k]
        acc = [Fr(100 * cnt(r[s]), 2264) for s in S5]
        mf = [Fr(r[s]['macro_f1']) * 100 for s in S5]
        e = [Fr(r[s]['syn_energy_uJ']) for s in S5]
        et = [Fr(r[s]['total_fft_uJ']) for s in S5]
        par = sorted({(r[s]['params'], r[s].get('params_used', '?')) for s in S5})
        if k == 'F':
            gap = c = ru = '—'
        else:
            d = [Fr(100 * (cnt(F[s]) - cnt(r[s])), 2264) for s in S5]
            m, pos, neg, v = rule(d)
            nz = sum(x == 0 for x in d)
            gap, c, ru = g(m), f'{pos} / 5' + (f' (동률 {nz})' if nz else ''), REG.get(('S', '0', k), '보고만')
        L.append(f'| {lab} | {f(sum(acc) / 5)} ± {st.stdev([float(x) for x in acc]):.2f} | {" / ".join(f(x) for x in acc)} | '
                 f'{f(sum(mf) / 5)} | {f(sum(e) / 5, 1)} / {f(sum(et) / 5, 1)} | {par[0][0]} ({par[0][1]}) | {gap} | {c} | {ru} |')
    return L


FD = [  # (task, setting, F key, D key, registered reading of F - D)
    ('MIT-BIH', 'T_h 4 (저장 행)', 'F', 'D', 'shown (qa15 / qa16)'),
    ('MIT-BIH', 'T_h 2', 'F2', 'D2', 'bar only (A6; qa33)'),
    ('MIT-BIH', 'T_h 1', 'F1', 'D1', 'bar only (A5; qa33)'),
    ('SHD', 'T_h 4 (저장 행)', 'F', 'D', 'shown (qa30)'),
    ('SHD', 'T_h 2', 'F2', 'D2', 'shown (A6; qa33)'),
    ('SHD', 'T_h 1', 'F1', 'D1', 'shown (A5; qa33)'),
    ('SHD', '상대 위치 bias 켬', 'Fb', 'Db', 'shown (B1; qa33; bias_label shown)'),
    ('SHD', 'causal mask (둘 다)', 'Fc', 'Dc', 'shown (C4; qa33)'),
]
FD_ASYM = [  # Codex CA-16: not same-setting comparisons, a separate table
    ('SHD', 'F는 mask 없음, D만 causal mask', 'F', 'Dc', 'bar only (C1; qa33; causal_label not shown)'),
    ('SHD', 'F는 bias 없음, D만 bias 켬', 'F', 'Db', 'bar only (B2; qa33)'),
]


def fd_table(spec=None, title='### 설정별 F − Spikformer(DE) (같은 설정끼리; MIT-BIH = test macro-F1, SHD = test accuracy)'):
    spec = FD if spec is None else spec
    mit = {k: mb(parts, '0') for k, _, parts in MIT0}
    shd = {k: shd_rows(*a[:4], **(a[4] if len(a) > 4 else {})) for k, _, a in SHD}
    cnt = lambda r: round(float(r['acc']) * 2264)
    L = [title, '',
         '| 과제 | 설정 | F % | D % | F − D (%p) | F가 높은 seed | energy F / D | 등록 판독 (출처) |', '|---|---|---|---|---|---|---|---|']
    for task, setting, a, b, reg in spec:
        if task == 'MIT-BIH':
            A, B = mit[a], mit[b]
            va = [Fr(A[s]['f1']) * 100 for s in S5]
            vb = [Fr(B[s]['f1']) * 100 for s in S5]
        else:
            A, B = shd[a], shd[b]
            va = [Fr(100 * cnt(A[s]), 2264) for s in S5]
            vb = [Fr(100 * cnt(B[s]), 2264) for s in S5]
        m, pos, neg, v = rule([x - y for x, y in zip(va, vb)])
        ea = sum(Fr(A[s]['syn_energy_uJ']) for s in S5) / 5
        eb = sum(Fr(B[s]['syn_energy_uJ']) for s in S5) / 5
        L.append(f'| {task} | {setting} | {f(sum(va) / 5, 3)} | {f(sum(vb) / 5, 3)} | {g(m)} | {pos} / 5 | {f(ea / eb, 3)}x | {reg} |')
    return L


QA35 = [  # (task, A, B, id, registered reading quoted from the qa35 judges; report-only rows have none)
    ('MIT-BIH', 'S2', 'Q1', 'G1 (주)', 'bar only — soma_label not shown'),
    ('MIT-BIH', 'S2', 'F', 'G2', 'not shown — reference_label not shown'),
    ('MIT-BIH', 'S2', 'S2q', 'G3', 'not shown — spike_label not shown'),
    ('MIT-BIH', 'S2', 'Q0', '보고만', '—'), ('MIT-BIH', 'S2q', 'Q2', '보고만', '—'), ('MIT-BIH', 'S2q', 'F', '보고만', '—'),
    ('MIT-BIH', 'S2q', 'Q1', '보고만', '—'), ('MIT-BIH', 'Q1', 'F', '보고만', '—'), ('MIT-BIH', 'INT', None, '보고만', '—'),
    ('SHD', 'S2', 'Q1', 'G1 (주)', 'reversed — soma_label reversed → 공동 label not supported'),
    ('SHD', 'S2', 'F', 'G2', 'reverse bar only — reference_label not shown'),
    ('SHD', 'S2', 'S2q', 'G3', 'shown — spike_label shown (graded가 높음)'),
    ('SHD', 'S2', 'Q0', '보고만', '—'), ('SHD', 'S2q', 'Q2', '보고만', '—'), ('SHD', 'S2q', 'F', '보고만', '—'), ('SHD', 'S2q', 'Q1', '보고만', '—'),
    ('SHD', 'Q1', 'F', '보고만', '—'), ('SHD', 'S2', 'D', '보고만', '—'), ('SHD', 'S2', 'L', '보고만', '—'), ('SHD', 'INT', None, '보고만', '—'),
]


def qa35_table():
    mit = {k: mb(parts, '0') for k, _, parts in MIT0}
    shd = {k: shd_rows(*a[:4], **(a[4] if len(a) > 4 else {})) for k, _, a in SHD}
    cnt = lambda r: round(float(r['acc']) * 2264)
    L = ['### qa35 등록 비교 (A − B; MIT-BIH = test macro-F1, SHD = test accuracy; 5 seed; 판독은 qa35 judge 출력을 옮김, 보고만 행은 판정 없음)', '',
         '| 과제 | 비교 | A % | B % | A − B (%p) | A가 높은 seed (동률) | energy A / B | 등록 판독 |', '|---|---|---|---|---|---|---|---|']
    def vals(task, k):
        if task == 'MIT-BIH':
            return [Fr(mit[k][s]['f1']) * 100 for s in S5]
        return [Fr(100 * cnt(shd[k][s]), 2264) for s in S5]
    for task, a, b, i, reg in QA35:
        if a == 'INT':
            d = [(w - x) - (y - z) for w, x, y, z in zip(vals(task, 'S2'), vals(task, 'S2q'), vals(task, 'Q1'), vals(task, 'Q2'))]
            m, pos, neg, v = rule(d)
            L.append(f'| {task} | {i} interaction (S2 − S2q) − (Q1 − Q2) | — | — | {g(m)} | {pos} / 5 | — | {reg} (판정 없음) |')
            continue
        if task == 'MIT-BIH':
            A, B = mit[a], mit[b]
            va = [Fr(A[s]['f1']) * 100 for s in S5]
            vb = [Fr(B[s]['f1']) * 100 for s in S5]
        else:
            A, B = shd[a], shd[b]
            va = [Fr(100 * cnt(A[s]), 2264) for s in S5]
            vb = [Fr(100 * cnt(B[s]), 2264) for s in S5]
        m, pos, neg, v = rule([x - y for x, y in zip(va, vb)])
        ea = sum(Fr(A[s]['syn_energy_uJ']) for s in S5) / 5
        eb = sum(Fr(B[s]['syn_energy_uJ']) for s in S5) / 5
        tie = sum(x == y for x, y in zip(va, vb))
        L.append(f'| {task} | {i} {a} − {b} | {f(sum(va) / 5, 3)} | {f(sum(vb) / 5, 3)} | {g(m)} | {pos} / 5{f" (동률 {tie})" if tie else ""} | {f(ea / eb, 3)}x | {reg} |')
    return L


def eff_table():
    import json
    A = os.path.join(R, 'flif-v1-qa35-eff-a1')
    assert open(os.path.join(A, 'OFFICIAL')).read().split('\n')[:2] == ['sha 81f03ddc9', 'attempt 1']
    J = json.load(open(os.path.join(A, 'qa35-efficiency.json')))
    assert J['registered'] is True
    rows_ = [json.loads(ln) for ln in open(os.path.join(A, 'measurements.jsonl'))]
    met = ['train_step_s', 'train_peak_bytes', 'infer_s', 'infer_peak_bytes']
    V = {}
    for r in rows_:
        V.setdefault((r['task'], r['model']), []).append(r['result'])
    L = ['### 시간 + 메모리 (공식 EFF attempt 1, RTX A6000 1장, 초기화 직후 모델, 고정 batch(MIT-BIH 512, SHD 32), warm-up 10 + 50 step, 3 반복 평균; '
         '정확도 label과 별개, 구현 비용 측정)', '',
         '| 과제 | 모델 | 학습 step ms | 학습 peak MiB | 추론 ms | 추론 peak MiB |', '|---|---|---|---|---|---|']
    for t, tn in (('mitbih', 'MIT-BIH'), ('shd', 'SHD')):
        for m in ('F', 'Q1', 'S2', 'S2q'):
            rr = V[(t, m)]
            assert len(rr) == 3
            mm = {k: sum(Fr(x[k]) for x in rr) / 3 for k in met}
            L.append(f'| {tn} | {m} | {f(mm["train_step_s"] * 1000, 2)} | {f(mm["train_peak_bytes"] / 2**20, 1)} | '
                     f'{f(mm["infer_s"] * 1000, 2)} | {f(mm["infer_peak_bytes"] / 2**20, 1)} |')
    L += ['', '| 비교 (S2 / B) | 과제 | 학습 시간 | 학습 peak | 추론 시간 | 추론 peak |', '|---|---|---|---|---|---|']
    for e, b in (('E1 (주)', 'S2q'), ('E2', 'F'), ('E3', 'Q1')):
        k = e.split()[0]
        for t, tn in (('mitbih', 'MIT-BIH'), ('shd', 'SHD')):
            cells = []
            for x in met:
                rs = J['ratios'][k][t][x]
                cells.append(f"{J['labels'][k][t][x]} ({' / '.join(f'{v:.4f}' for v in rs)})")
            L.append(f'| {e} S2 / {b} | {tn} | ' + ' | '.join(cells) + ' |')
    L += ['', 'label: 세 반복 모두 비 ≤ 0.95 = lower, 모두 ≥ 1.05 = higher, 그 밖 = similar(일관된 5 % 차이를 관찰하지 못함). '
          'E2 / E3에는 구현 차이가 들어 있다(SHD F / Q1은 linear recurrence, MIT-BIH F / Q1은 과거 증분을 다시 더하는 history 경로, S2 / S2q는 순차 Euler loop).']
    return L


REF = '''### 참고: 발표 수치 (다른 protocol · 다른 논문의 보고값; 우리 행과 판정하지 않음)

**MIT-BIH** (NSMT preprint Table 5에 실린 값; preprint는 "taken from the corresponding papers"라고 적음. class 수 5, 분할 · 전처리 · energy 계산 방식이 논문마다 다를 수 있음. NSMT 행은 seed 한 번)

| 모델 | accuracy % | F1 % | energy |
|---|---|---|---|
| Y. Xing et al. [44] | 98.26 | 89.09 | 346.33 µJ |
| A. Rana and K. Kim [30] | 93.8 | 86.4 | 278 mW |
| M. Scrugli et al. [33] | 98.4 | – | 50.98 µJ |
| K. Buettner and A. George [5] | 97.8 | 87.9 | 34.5 µJ |
| B. Reddy et al. [32] | 85.94 | – | – |
| NSMT (preprint) | 98.45 | 91.91 | 19.05 µJ |

**SHD** (SpikeWeave 원문 Table 1의 값; 우리 protocol(처음 1 s, 10 ms bin 100개, 화자 9 validation, 50 epoch, augmentation 없음)과 다름. SpikeWeave 원문은 SHD의 시간 표현을 "must be specified separately"라고만 쓰고 자세한 binning을 밝히지 않음)

| 모델 (Table 1 표기) | neuron · 구조 | param | T × N | accuracy % |
|---|---|---|---|---|
| Zenke & Vogels, 2021 | LIF, recurrent | 249.0K | 250 × 1 | 84.00 |
| Yin et al., 2021 | ALIF, recurrent | 141.3K | 250 × 1 | 84.40 |
| Fang et al., 2023 (PSN) | PSN, FF | 232.5K | 250 × 1 | 89.75 |
| Wang et al., 2026 (SpikCommander) | LIF | 0.19M | 100 × 1 | 96.41 |
| SpikeWeave | multi-dendrite, attention | 0.27M | 100 × 1 | 96.43 |
'''

out = ['# qa35 뒤 baseline 비교 표 (보고용; 저장 행만, 새 학습 없음)', '']
out += mit_table(MIT0, '0', 'MIT-BIH (11 token, 상대 위치 bias 끔, test, 5 seed 42 / 7 / 2026 / 123 / 1024)') + ['']
out += mit_table(MIT1, '1', 'MIT-BIH (같은 protocol, 상대 위치 bias 켬)') + ['']
out += shd_table() + ['']
out += fd_table() + ['']
out += fd_table(FD_ASYM, '### 추가 비교 — D에만 bias / causal mask 적용 (같은 설정 비교가 아님; F는 bias · mask 없음)') + ['']
out += qa35_table() + ['']
out += eff_table() + ['']
out += [REF.rstrip('\n')]
open(OUT, 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
