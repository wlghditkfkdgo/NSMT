"""MODI 2026-12-28 (qa37 / E39): report-only tables (written after the registration; nothing here changes a registered label).

usage (snn_recall python, from classification/): python -I -B scripts/explore_qa37.py --state <state> --decision <decision.json> --out <new .md>
  A baseline table (8/8 validation macro-F1, class F1, accuracy, estimated synaptic energy on the validation split; bias off energy of
    F / S / M / D from the stored qa36 evaluations)     B scores of the registered predictions
  C paired bootstrap over beats (within class, 2,000 resamples; beats of one patient are not separated, so not a patient interval)
  D beats that become wrong / right, by class            E effect by the number of later tokens that hold waveform (accuracy and cross-entropy)
  F the trained differences (normal - control, 8/8) on beats grouped by where the waveform ends (tokens as in the 8/8 cell)
  G what the waveform (blank) positions add when the blank (waveform) positions are replaced already: drop(all) - drop(blank), drop(all) - drop(wave)
  H which confusions the whole replacement adds             I how much the length before the zero filling alone says about the class (--csv; training file only)
  J the trained differences (8/8) computed again inside two groups of beats: the waveform ends in the first half / reaches the second half
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--state', required=True)
ap.add_argument('--decision', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--parts', default='A,B,C,D,E,F,J,G,H,I')
ap.add_argument('--csv', default=None, help='the training csv (part I)')
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
R36 = os.path.join(HERE, '..', 'results', 'flif-v1-qa36', 'runs')
SEEDS, CELLS = (42, 7, 2026), ('c8s8', 'c16s8', 'c24s8', 'c32s8')
NAME = {'c8s8': '8/8', 'c16s8': '16/8', 'c24s8': '24/8', 'c32s8': '32/8'}
SH = (96, 192, 288)
D = json.load(open(a.decision))
L = []
w = L.append


def folder(jid):
    d = os.path.join(a.state, 'jobs', jid)
    return os.path.join(d, json.load(open(os.path.join(d, 'DONE')))['attempt'], 'out')


def f1(conf):
    c = conf.reshape(*conf.shape[:-1], 5, 5).astype(float)
    tp = np.einsum('...ii->...i', c)
    return 200 * tp / np.maximum(c.sum(-1) + c.sum(-2), 1e-9)


def m3(v, f='{:.3f}'):
    return ' / '.join(f.format(x) for x in v) + f' (**{f.format(np.mean(v))}**)'


parts = a.parts.split(',')
if 'A' in parts:
    w('## A. 8/8 비교표 (MIT-BIH validation, 30번째 epoch, seed 42 / 7 / 2026 (**평균**))\n')
    w('| 위치 편향 | model | macro-F1 % | 정확도 % | N / S / V / F / Q F1 % | 추정 synaptic energy µJ (syops, validation) | energy 배율 (정상 = 1) | parameter |')
    w('|---|---|---|---|---|---|---|---|')
    nm = [('F', '기본 model (정상 순서)'), ('X', '고정 순열 (새 학습)'), ('S', '무작위 순서'), ('M', '상태 초기화'), ('U', 'Neocortex 제거'), ('D', 'Spikformer(DE)')]
    for pe in (0, 1):
        en = {}
        rows = []
        for c, t in nm:
            r = [json.load(open(os.path.join(folder(f'x-pe{pe}-s{s}' if c == 'X' else f'st-pe{pe}-{c}-s{s}'), 'p1.json'))) for s in SEEDS]
            o = [q['orders']['own'] for q in r]
            e = [q['energy']['syn_energy_uJ'] for q in r] if 'energy' in r[0] else None
            if e is None and c in 'FSMD':
                e = [json.load(open(os.path.join(R36, f'mit-c8s8-{c}-s{s}', 'eval.json')))['energy']['syn_energy_uJ'] for s in SEEDS]
            en[c] = e
            rows.append((c, t, o, e, r[0]['params']))
        for c, t, o, e, par in rows:
            w(f"| {'켬' if pe else '끔'} | {t} | {m3([100 * q['f1'] for q in o])} | {np.mean([100 * q['tot_acc'] for q in o]):.3f} | "
              + ' / '.join(f'{v:.2f}' for v in np.mean([[100 * x for x in q['f1_c']] for q in o], 0)) + ' | '
              + (f"{np.mean(e):.3f} | {np.mean(e) / np.mean(en['F']):.3f}" if e else 'not run | –') + f' | {par:,} |')
if 'B' in parts:
    p0, p1 = D['p0'], D['p1']
    mean = lambda v: float(np.mean(v))
    W = p0['F|c8s8|wave']
    e = [('e1', '8/8 전체 교체는 빈 구간 우세', D['blank_dominant']['c8s8']['yes'], f"blank - wave {mean(D['blank_dominant']['c8s8']['diff']):+.3f}"),
         ('e2', '8/8 wave 방향 통과', W['passes']['dir']['ok'], f"초과 {mean(W['excess']['dir']):+.3f}, 회복 {mean(W['gain']['dir']):+.3f}, {W['passes']['dir']['seeds']}/3"),
         ('e3', '8/8 wave 평균 미통과', not W['passes']['mean']['ok'], f"초과 {mean(W['excess']['mean']):+.3f}, 회복 {mean(W['gain']['mean']):+.3f}, {W['passes']['mean']['seeds']}/3"),
         ('e4', '8/8 wave 크기 미통과', not W['passes']['mag']['ok'], f"초과 {mean(W['excess']['mag']):+.3f}, 회복 {mean(W['gain']['mag']):+.3f}, {W['passes']['mag']['seeds']}/3"),
         ('e5', '8/8 wave full 하락 +0.5 – +4', .5 <= mean(W['drop']['full']) <= 4, f"{mean(W['drop']['full']):+.3f}"),
         ('e6', '8/8 all: dev 하락 > mean 하락', mean(p0['F|c8s8|all']['drop']['dev']) > mean(p0['F|c8s8|all']['drop']['mean']),
          f"{mean(p0['F|c8s8|all']['drop']['dev']):+.3f} 대 {mean(p0['F|c8s8|all']['drop']['mean']):+.3f}"),
         ('e7', '32/8 wave full 하락 < 8/8 wave', mean(p0['F|c32s8|wave']['drop']['full']) < mean(W['drop']['full']), f"{mean(p0['F|c32s8|wave']['drop']['full']):+.3f} 대 {mean(W['drop']['full']):+.3f}"),
         ('e8', '편향 끔 F - X 통과', p1['0']['F-X']['ok'], f"{p1['0']['F-X']['mean']:+.3f}, {p1['0']['F-X']['seeds']}/3"),
         ('e9', '편향 켬 F - X 미통과', not p1['1']['F-X']['ok'], f"{p1['1']['F-X']['mean']:+.3f}, {p1['1']['F-X']['seeds']}/3"),
         ('e10', '편향 끔 X - S > 0', p1['0']['X-S']['mean'] > 0, f"{p1['0']['X-S']['mean']:+.3f}"),
         ('e11', '편향 끔: X를 원래 순서로 평가하면 5 %p 이상 하락', mean(p1['0']['x_orders']['own']) - mean(p1['0']['x_orders']['id']) >= 5,
          f"{mean(p1['0']['x_orders']['own']) - mean(p1['0']['x_orders']['id']):+.3f}")]
    w('\n## B. 사전 예상 채점\n\n| # | 예상 | 결과 | 값 |\n|---|---|---|---|')
    for k, t, ok, v in e:
        w(f"| {k} | {t} | {'맞음' if ok else '틀림'} | {v} |")
    w(f'\n맞음 {sum(bool(x[2]) for x in e)} / {len(e)}')
P0 = {}


def load(cell, s, c='F'):
    k = (cell, s, c)
    if k not in P0:
        f = folder(f'p0-{cell}-{c}-s{s}')
        z = np.load(os.path.join(f, 'p0_raw.npz'))
        keys = json.load(open(os.path.join(f, 'p0.json')))['keys']
        P0[k] = {q: z[q] for q in z.files if q != 'ce'}
        P0[k]['k'] = {q: i for i, q in enumerate(keys)}
    return P0[k]


if 'C' in parts:
    rng = np.random.default_rng(20261228)
    y = load('c8s8', 42)['label']
    R = 2000
    W_ = np.zeros((R, len(y)), np.float32)
    for c in range(5):
        i = np.flatnonzero(y == c)
        W_[:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=R)
    w('\n## C. beat 단위 짝지은 bootstrap 95 % 구간 (class 안에서 2,000회 재추출; 순열 5개와 seed 3개 평균; 환자 단위 구간이 아님)\n')
    w('| 길이 | 위치 | 전체 하락 | 방향 하락 | 방향 초과 (대조 대비) | 방향 회복 | 평균 하락 | 평균 초과 | 평균 회복 |\n|---|---|---|---|---|---|---|---|---|')
    for cell in ('c8s8', 'c32s8'):
        for zz in ('wave', 'blank', 'all'):
            acc = {}
            for s in SEEDS:
                z = load(cell, s)

                def bf(names):
                    out = 0.
                    for n in names:
                        for j in range(5):
                            oh = np.zeros((len(y), 25), np.float32)
                            oh[np.arange(len(y)), y * 5 + z['pred'][z['k'][n], j]] = 1
                            out = out + f1(W_ @ oh).mean(-1)
                    return out / (5 * len(names))
                oh = np.zeros((len(y), 25), np.float32)
                oh[np.arange(len(y)), y * 5 + z['pred0']] = 1
                f0 = f1(W_ @ oh).mean(-1)
                g = {x: bf([f'{zz}|{x}']) for x in ('full', 'dir', 'mean', 'rdir', 'dev')}
                g['c_dir'], g['c_mean'] = bf([f'{zz}|c_dir#{q}' for q in SH]), bf([f'{zz}|c_mean#{q}' for q in SH])
                for n, v in dict(full=f0 - g['full'], dir=f0 - g['dir'], xdir=g['c_dir'] - g['dir'], gdir=g['rdir'] - g['full'], mean=f0 - g['mean'],
                                 xmean=g['c_mean'] - g['mean'], gmean=g['dev'] - g['full']).items():
                    acc[n] = acc.get(n, 0) + v / 3
            w(f'| {NAME[cell]} | {zz} | ' + ' | '.join('{:+.2f} [{:+.2f}, {:+.2f}]'.format(acc[n].mean(), *np.percentile(acc[n], [2.5, 97.5])) for n in ('full', 'dir', 'xdir', 'gdir', 'mean', 'xmean', 'gmean')) + ' |')
if 'D' in parts:
    w('\n## D. 예측이 달라진 beat 수 (조건 F, 순열 5개와 seed 3개 평균; 맞음에서 틀림 / 틀림에서 맞음)\n')
    w('| 길이 | 위치 | 교체 | N | S | V | F | Q |\n|---|---|---|---|---|---|---|---|')
    for cell in CELLS:
        for zz in ('wave', 'blank'):
            for x in ('full', 'dir', 'mean'):
                t = np.zeros((2, 5))
                for s in SEEDS:
                    z = load(cell, s)
                    ok0 = z['pred0'] == z['label']
                    for j in range(5):
                        ok1 = z['pred'][z['k'][f'{zz}|{x}'], j] == z['label']
                        for c in range(5):
                            g = z['label'] == c
                            t[0, c] += (ok0 & ~ok1 & g).sum() / 15
                            t[1, c] += (~ok0 & ok1 & g).sum() / 15
                w(f'| {NAME[cell]} | {zz} | {x} | ' + ' | '.join(f'{t[0, c]:.1f} / {t[1, c]:.1f}' for c in range(5)) + ' |')
if 'E' in parts:
    w('\n## E. 뒤쪽 파형 위치 수별 전체 교체의 효과 (조건 F; 정답률 변화 %p와 cross-entropy 변화, 순열 5개와 seed 3개 평균)\n')
    w('같은 beat 안에서 파형 위치만 바꾼 값과 빈 위치만 바꾼 값을 나란히 본다. 위치 하나당 값은 묶음의 CE 변화 합을 바꾼 위치 수로 나눈 것이다.\n')
    w('| 길이 | 뒤쪽 파형 위치 수 | beat (N / S / V / F / Q) | 정답률 변화: all · wave · blank | CE 변화: all · wave · blank | 바꾼 위치 하나당 CE 변화: wave · blank |\n|---|---|---|---|---|---|')
    for cell in ('c8s8', 'c32s8'):
        z = load(cell, 42)
        dc = {zz: np.zeros(len(z['label'])) for zz in ('all', 'wave', 'blank')}
        da = {zz: np.zeros(len(z['label'])) for zz in ('all', 'wave', 'blank')}
        for s in SEEDS:
            q = load(cell, s)
            ce = np.load(os.path.join(folder(f'p0-{cell}-F-s{s}'), 'p0_raw.npz'))['ce']
            for zz in dc:
                i = q['k'][f'{zz}|full']
                dc[zz] += (ce[i].astype(np.float64).mean(0) - q['ce0']) / 3
                da[zz] += 100 * ((q['pred'][i] == q['label']).mean(0) - (q['pred0'] == q['label'])) / 3
        for lo, hi in ((0, 0), (1, 2), (3, 5), (6, 9), (10, 11), (12, 12), (1, 11), (6, 6)):
            g = (z['n_wave'] >= lo) & (z['n_wave'] <= hi)
            if not g.any():
                continue
            per = [dc[k][g].sum() / max(z[n][g].sum(), 1) if z[n][g].sum() else float('nan') for k, n in (('wave', 'n_wave'), ('blank', 'n_blank'))]
            w(f"| {NAME[cell]} | {lo}–{hi}{' (둘 다 있는 beat 전체)' if (lo, hi) == (1, 11) else ' (두 위치 수가 같은 beat)' if (lo, hi) == (6, 6) else ''} | {' / '.join(str(int(((z['label'] == c) & g).sum())) for c in range(5))} | "
              + ' · '.join(f'{da[k][g].mean():+.3f}' for k in ('all', 'wave', 'blank')) + ' | ' + ' · '.join(f'{dc[k][g].mean():+.4f}' for k in ('all', 'wave', 'blank')) + ' | '
              + ' · '.join('–' if v != v else f'{v:+.5f}' for v in per) + ' |')
if 'F' in parts:
    z = load('c8s8', 42)
    grp = [('끝이 앞 절반 안 (뒤쪽 12개 모두 빈 구간)', z['n_wave'] == 0), ('뒤쪽 파형 1–4개', (z['n_wave'] >= 1) & (z['n_wave'] <= 4)), ('뒤쪽 파형 5–11개', (z['n_wave'] >= 5) & (z['n_wave'] <= 11)),
           ('빈 구간 없음 (12개)', z['n_wave'] == 12)]
    w('\n## F. 학습된 차이는 어느 beat에서 나는가 (8/8 저장 run과 고정 순열 run; 틀린 beat 수, seed 평균)\n')
    w('| 위치 편향 | 묶음 | beat (N / S / V / F / Q) | 정상 | 고정 순열 | 무작위 순서 | 상태 초기화 | Neocortex 제거 | Spikformer(DE) | S class 재현율 %: 정상 / 고정 / 무작위 / 초기화 | F class 재현율 %: 정상 / 고정 / 무작위 / 초기화 |')
    w('|---|---|---|---|---|---|---|---|---|---|---|')
    for pe in (0, 1):
        pr = {}
        for c in 'FXSMUD':
            pr[c] = []
            for s in SEEDS:
                q = np.load(os.path.join(folder(f'x-pe{pe}-s{s}' if c == 'X' else f'st-pe{pe}-{c}-s{s}'), 'p1_raw.npz'))
                if not np.array_equal(q['label'], z['label']):
                    raise SystemExit('labels differ')
                pr[c].append(q['pred_own'])
        y = z['label']
        for t, g in grp + [('전체', np.ones(len(y), bool))]:
            er = {c: np.mean([(p != y)[g].sum() for p in pr[c]]) for c in pr}
            rc = lambda k: ' / '.join(f"{100 * np.mean([(p == y)[g & (y == k)].mean() for p in pr[c]]):.1f}" if (g & (y == k)).any() else '–' for c in 'FXSM')
            w(f"| {'켬' if pe else '끔'} | {t} | {' / '.join(str(int((g & (y == k)).sum())) for k in range(5))} | " + ' | '.join(f'{er[c]:.1f}' for c in 'FXSMUD') + f' | {rc(1)} | {rc(3)} |')
if 'J' in parts:
    z = load('c8s8', 42)
    y = z['label']
    w('\n## J. 재학습 격차를 beat 묶음별로 다시 계산 (8/8, 묶음 안의 혼동행렬로 낸 F1, seed 42 / 7 / 2026 (**평균**), %p; 탐색)\n')
    w('신호가 앞 절반에서 끝난 beat에는 뒤쪽 파형 위치가 없다. 뒤까지 남은 묶음에는 F class가 5건뿐이라 네 class(N / S / V / Q) 평균을 쓴다.\n')
    w('| 위치 편향 | 묶음 (beat) | 평균한 class | 정상의 F1 % | 정상 - 고정 순열 | 정상 - 무작위 순서 | 정상 - 상태 초기화 | 정상 - Neocortex 제거 | 정상 - Spikformer(DE) |\n|---|---|---|---|---|---|---|---|---|')
    for pe in (0, 1):
        pr = {c: [np.load(os.path.join(folder(f'x-pe{pe}-s{s}' if c == 'X' else f'st-pe{pe}-{c}-s{s}'), 'p1_raw.npz'))['pred_own'] for s in SEEDS] for c in 'FXSMUD'}

        def gf(p, g, cl):
            c = np.zeros((5, 5))
            np.add.at(c, (y[g], p[g]), 1)
            return f1(c.reshape(1, 25))[0][cl].mean()
        for t_, g, cl in (('앞 절반에서 끝남', z['n_wave'] == 0, [0, 1, 2, 3, 4]), ('뒤까지 남음', z['n_wave'] > 0, [0, 1, 2, 4]), ('전체', np.ones(len(y), bool), [0, 1, 2, 3, 4]), ('전체', np.ones(len(y), bool), [0, 1, 2, 4])):
            v = {c: np.array([gf(p, g, cl) for p in pr[c]]) for c in pr}
            w(f"| {'켬' if pe else '끔'} | {t_} ({int(g.sum()):,}) | {' / '.join('NSVFQ'[i] for i in cl)} | {m3(v['F'], '{:.2f}')} | " + ' | '.join(m3(v['F'] - v[c], '{:+.2f}') for c in 'XSMUD') + ' |')
if 'G' in parts:
    w('\n## G. 두 위치를 함께 바꿨을 때의 추가 하락 (조건 F, macro-F1 %p, seed 42 / 7 / 2026 (**평균**); 보고용)\n')
    w('| 길이 | 교체 | 파형 위치만 | 빈 위치만 | 둘 다 | 빈 위치를 바꾼 뒤 파형 위치를 더한 몫 (둘 다 - 빈 위치만) | 파형 위치를 바꾼 뒤 빈 위치를 더한 몫 (둘 다 - 파형 위치만) |\n|---|---|---|---|---|---|---|')
    for cell in CELLS:
        for x in ('full', 'dev', 'mean', 'dir', 'mag'):
            q = {zz: np.array(D['p0'][f'F|{cell}|{zz}']['drop'][x]) for zz in ('all', 'wave', 'blank')}
            w(f'| {NAME[cell]} | {x} | ' + ' | '.join(m3(v, '{:+.3f}') for v in (q['wave'], q['blank'], q['all'], q['all'] - q['blank'], q['all'] - q['wave'])) + ' |')
if 'H' in parts:
    w('\n## H. 전체 교체로 늘어난 혼동 (조건 F, beat 수, seed 3개와 순열 5개 평균; 원본 대비 변화, 0.5 이상만)\n')
    w('| 길이 | 바꾼 위치 | 줄어든 정답 (N / S / V / F / Q) | 늘거나 줄어든 오분류 (정답 → 예측) |\n|---|---|---|---|')
    for cell in ('c8s8', 'c32s8'):
        for zz in ('wave', 'blank'):
            q = [json.load(open(os.path.join(folder(f'p0-{cell}-F-s{s}'), 'p0.json'))) for s in SEEDS]
            c = np.mean([np.array(d['conf'][f'{zz}|full'], float).mean(0) - np.array(d['conf_orig'], float) for d in q], 0)
            off = sorted(((c[i, j], 'NSVFQ'[i], 'NSVFQ'[j]) for i in range(5) for j in range(5) if i != j and abs(c[i, j]) >= .5), key=lambda v: -abs(v[0]))
            w(f"| {NAME[cell]} | {zz} | {' / '.join(f'{c[i, i]:+.1f}' for i in range(5))} | {', '.join(f'{i} → {j} {v:+.1f}' for v, i, j in off) or '없음'} |")
    w('\n맞던 N beat가 빈 위치 교체 뒤 F로 넘어간 경우:')
    for cell in ('c8s8', 'c32s8'):
        n, ln, nw = [], [], []
        for s in SEEDS:
            z = load(cell, s)
            g = (z['label'] == 0) & (z['pred0'] == 0) & (z['pred'][z['k']['blank|full']] == 3)          # [perm, beat]
            n.append(g.sum() / 5)
            for j in range(5):
                ln += z['length'][g[j]].tolist()
                nw += z['n_wave'][g[j]].tolist()
        z = load(cell, 42)
        w(f"- {NAME[cell]}: 순열당 {m3(n, '{:.1f}')}건, 그 beat의 신호 길이 사분위 {' / '.join(f'{v:.0f}' for v in np.percentile(ln, [25, 50, 75]))}, 뒤쪽에 파형이 없는 비율 {100 * np.mean(np.array(nw) == 0):.1f} % "
          f"(N 전체의 길이 사분위 {' / '.join(f'{v:.0f}' for v in np.percentile(z['length'][z['label'] == 0], [25, 50, 75]))}, F 전체 {' / '.join(f'{v:.0f}' for v in np.percentile(z['length'][z['label'] == 3], [25, 50, 75]))})")
if 'I' in parts and a.csv:
    if 'test' in os.path.basename(a.csv):
        raise SystemExit('the training csv only')
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    df = pd.read_csv(a.csv, header=None).to_numpy()
    X, y = df[:, :-1].astype(np.float32), df[:, -1].astype(int)
    ln = np.array([(np.flatnonzero(r)[-1] + 1) if r.any() else 0 for r in X])
    tr, va = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)))
    w('\n## I. 0 채움 앞의 신호 길이만으로 class를 얼마나 알 수 있는가 (학습 file; 탐색)\n')
    w('| 분할 | 값 | N | S | V | F | Q |\n|---|---|---|---|---|---|---|')
    for n, i in (('학습', tr), ('검증', va)):
        w(f'| {n} | 길이 사분위 (25 / 50 / 75 %) | ' + ' | '.join(' / '.join(f'{v:.0f}' for v in np.percentile(ln[i][y[i] == c], [25, 50, 75])) for c in range(5)) + ' |')
        au = [roc_auc_score(y[i] == c, ln[i]) for c in range(5)]
        w(f'| {n} | 길이의 class 대 나머지 AUC (0.5보다 작으면 짧을수록 그 class) | ' + ' | '.join(f'{v:.3f}' for v in au) + ' |')
    k = np.exp(-.5 * ((np.arange(189)[:, None] - np.arange(189)[None]) / 2.) ** 2)
    h = np.zeros((189, 5))
    np.add.at(h, (ln[tr], y[tr]), 1)
    pb = ((k @ h) / h.sum(0)).argmax(1)[ln[va]]
    w('| 검증 | 길이 하나로 class를 고를 때의 재현율 % (class 빈도를 맞춤, 폭 2 sample로 평활) | ' + ' | '.join(f'{100 * (pb[y[va] == c] == c).mean():.1f}' for c in range(5)) + ' |')
if os.path.exists(a.out):
    raise SystemExit(f'{a.out} exists')
open(a.out, 'w').write('\n'.join(L) + '\n')
print('written', a.out)
