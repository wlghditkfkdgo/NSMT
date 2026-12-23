# Baseline comparison table after qa32 (user request 12-24 item 3, repeated for each finished experiment). Report only: stored RESULT rows, no new training, no new verdicts.
# F - X columns give the mean gap and the seed count. The last column quotes the registered reading of that comparison from its own
# judge summary (Codex BO P2-3: no new verdicts on comparisons that were not registered); '보고만' = not a registered comparison.
# usage: python baseline_table_qa31.py <classification dir> <out.md>
import os, statistics as st, sys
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


def pick(suite, cond, seeds, sha, **want):
    got = {}
    for r in rows(f'{R}/{suite}/raw.txt'):
        if r.get('cond') == cond and r.get('seed') in seeds and r.get('sha', '').startswith(sha) and all(r.get(k) == v for k, v in want.items()):
            assert r['seed'] not in got, (suite, cond, r['seed'])
            got[r['seed']] = r
    assert sorted(got) == sorted(seeds), (suite, cond, sha, sorted(got))
    return got


def mb(parts, pe):
    out = {}
    for suite, cond, sha, seeds in parts:
        out.update(pick(suite, cond, seeds, sha, pe=pe, val='0', dataset='MITBIH'))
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
}


def rule(d):
    m = sum(d, Fr(0)) / len(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return m, pos, neg, ('better' if m >= Fr(1, 2) and pos >= 4 else 'worse' if m <= -Fr(1, 2) and neg >= 4 else 'no clear difference')


def f(x, n=2):
    return f'{float(x):.{n}f}'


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
            gap, cnt, ru = f'{float(m):+.3f}', f'{pos} / 5', REG.get(('M', pe, k), '보고만')
        L.append(f'| {lab} | {f(sum(f1) / 5, 3)} ± {st.stdev([float(x) for x in f1]):.2f} | {f(sum(acc) / 5, 2)} | {f(sum(e) / 5, 2)} | '
                 f'{",".join(par)} | {gap} | {cnt} | {ru} |')
    return L


def shd_rows(suite, cond, sha):
    return pick(suite, cond, S5, sha, pe='0', dataset='SHD', n='2264')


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
]


def shd_table():
    data = {k: shd_rows(*a) for k, _, a in SHD}
    F = data['F']
    cnt = lambda r: round(float(r['acc']) * 2264)
    L = ['### SHD (10 ms bin 100개 = 처음 1 s, 상대 위치 bias 끔, 5 seed, 화자 9 validation으로 checkpoint 선택, 공식 test 2,264개)', '',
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
            gap, c, ru = f'{float(m):+.3f}', f'{pos} / 5', REG.get(('S', '0', k), '보고만')
        L.append(f'| {lab} | {f(sum(acc) / 5)} ± {st.stdev([float(x) for x in acc]):.2f} | {" / ".join(f(x) for x in acc)} | '
                 f'{f(sum(mf) / 5)} | {f(sum(e) / 5, 1)} / {f(sum(et) / 5, 1)} | {par[0][0]} ({par[0][1]}) | {gap} | {c} | {ru} |')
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

out = ['# qa32 뒤 baseline 비교 표 (보고용; 저장 행만, 새 학습 없음)', '']
out += mit_table(MIT0, '0', 'MIT-BIH (11 token, 상대 위치 bias 끔, test, 5 seed 42 / 7 / 2026 / 123 / 1024)') + ['']
out += mit_table(MIT1, '1', 'MIT-BIH (같은 protocol, 상대 위치 bias 켬)') + ['']
out += shd_table() + ['']
out += [REF.rstrip('\n')]
open(OUT, 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
