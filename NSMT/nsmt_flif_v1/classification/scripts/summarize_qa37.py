"""MODI 2026-12-28 (qa37 / E39; pre-registered in docs/MODI_PROJECT_LOG.md): the judge of qa37.

usage (from classification/): python -I -B scripts/summarize_qa37.py --state <state dir> --manifest <json> --out <new folder>
  reads <state>/jobs/<id>/DONE -> a<k>/out/{p0,p1}.json (and p0_raw.npz for the cross-entropies); validation split only.

P0 (per run: F1 in %, averaged over the 5 stored prefix permutations; a control also over its 3 channel shifts); set z in all / wave / blank / com:
  drop(X)   = F1(orig) - F1(X)                       X = full, dev, mean, dir, mag          (> 0: the replacement lowers F1)
  excess(X) = F1(control of X) - F1(X)               the same-size channel shift of X's current change (> 0: X lowers F1 more)
  gain(P)   = F1(full with P restored) - F1(full)    P = dir, dev, mean, mag                (> 0: the restoration helps)
  pass(P)   = excess(P) > 0 and gain(P) > 0 in the same seed for at least 2 of 3 seeds, and both seed means > 0
  label of a cell and set: rel = pass(dir), common = pass(mean), size = pass(mag)
    R1 rel, not common, not size    the relative reading is supported as the route (exploratory)
    R2 rel and (common or size)     supported as a route, not as the main cause
    R3 not rel, common or size      the common shift / size, not the relative reading
    R4 none, but the whole replacement has an effect (drop and excess of full > 0 in >= 2 seeds and in the mean)    combined effect
    R5 none                         no support
  primary: 8/8, set wave. blank_dominant: drop_full(blank) > drop_full(wave) in >= 2 of 3 seeds and in the mean.
P1: per bias setting F - X (X = one fixed order per seed): pass = mean >= 0.5 %p and F > X in >= 2 of 3 seeds. Both fail -> no claim of a
  benefit specific to the temporal order. Other pairs by the project rule: mean >= +0.5 %p with >= 2 of 3 seeds > 0 'better', the mirror
  image 'worse', else 'no clear difference'.
"""
import argparse
import json
import os

import numpy as np

SEEDS = (42, 7, 2026)
CELLS = ('c8s8', 'c16s8', 'c24s8', 'c32s8')
NAME = {'c8s8': '8/8', 'c16s8': '16/8', 'c24s8': '24/8', 'c32s8': '32/8'}
FWD = ('full', 'dev', 'mean', 'dir', 'mag')
REV = {'mean': 'dev', 'dev': 'mean', 'dir': 'rdir', 'mag': 'rmag'}
SHIFTS = (96, 192, 288)
CLS = 'NSVFQ'
TH = 0.5


def f1s(conf):
    c = np.asarray(conf, float)
    tp, s = np.diag(c), c.sum(0) + c.sum(1)
    return np.where(s > 0, 2 * tp / np.maximum(s, 1), 0.) * 100


def out_of(state, jid):
    d = os.path.join(state, 'jobs', jid)
    if not os.path.exists(os.path.join(d, 'DONE')):
        return None
    return os.path.join(d, json.load(open(os.path.join(d, 'DONE')))['attempt'], 'out')


class P0Run:
    def __init__(self, folder):
        self.d = json.load(open(os.path.join(folder, 'p0.json')))
        self.z = np.load(os.path.join(folder, 'p0_raw.npz'))
        self.k = {k: i for i, k in enumerate(self.d['keys'])}
        self.c = {k: np.stack([f1s(x) for x in v]) for k, v in self.d['conf'].items()}      # [perm, class]
        self.c0 = f1s(self.d['conf_orig'])
        self.y = self.z['label']
        self.ce, self.ce0 = self.z['ce'], self.z['ce0']

    def names(self, z, x):
        """x = a state, or 'c_X' / 'cr_P' = the three shifts of a control"""
        return [f'{z}|{x}#{s}' for s in SHIFTS] if x.startswith(('c_', 'cr_')) else [f'{z}|{x}']

    def fc(self, z, x):
        return np.mean([self.c[k].mean(0) for k in self.names(z, x)], 0)                    # class F1, mean over permutations (and shifts)

    def f(self, z, x):
        return float(self.fc(z, x).mean())

    def f0(self):
        return float(self.c0.mean())

    def dce(self, z, x):
        """mean cross-entropy change against the original: overall, and per class"""
        d = np.mean([self.ce[self.k[k]].astype(np.float64).mean(0) for k in self.names(z, x)], 0) - self.ce0
        return float(d.mean()), [float(d[self.y == c].mean()) for c in range(5)]

    def drop(self, z, x):
        return self.f0() - self.f(z, x)

    def excess(self, z, x):
        return self.f(z, 'c_' + x) - self.f(z, x)

    def gain(self, z, p):
        return self.f(z, REV[p]) - self.f(z, 'full')

    def cgain(self, z, p):
        return self.f(z, 'cr_' + p) - self.f(z, 'full')

    def size(self, z, num, den):
        a = self.d['sizes'][z]
        n, m = sum(p.get(num, 0.) for p in a), sum(p.get(den, 0.) for p in a)
        return n / m if m > 0 else float('nan')


def passes(ex, ga):
    ex, ga = np.asarray(ex), np.asarray(ga)
    n = int(((ex > 0) & (ga > 0)).sum())
    return dict(seeds=n, ok=bool(n >= 2 and ex.mean() > 0 and ga.mean() > 0))


def label(runs, z):
    """runs: the three seeds' P0Run of one cell"""
    r = {p: passes([q.excess(z, p) for q in runs], [q.gain(z, p) for q in runs]) for p in ('dir', 'dev', 'mean', 'mag')}
    dr, ex = np.array([q.drop(z, 'full') for q in runs]), np.array([q.excess(z, 'full') for q in runs])
    full = bool(((dr > 0) & (ex > 0)).sum() >= 2 and dr.mean() > 0 and ex.mean() > 0)
    rel, com, siz = r['dir']['ok'], r['mean']['ok'], r['mag']['ok']
    lab = ('R2' if com or siz else 'R1') if rel else ('R3' if com or siz else ('R4' if full else 'R5'))
    return dict(label=lab, passes=r, full_effect=full)


def verdict(d):
    d = np.asarray(d)
    if d.mean() >= TH and (d > 0).sum() >= 2:
        return 'better'
    if d.mean() <= -TH and (d < 0).sum() >= 2:
        return 'worse'
    return 'no clear difference'


def row(v, fmt='{:+.3f}'):
    v = [float(x) for x in v]
    return ' / '.join(fmt.format(x) for x in v) + f' (**{fmt.format(np.mean(v))}**)'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--state', required=True)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default='p0,p1', help='p0 / p1: the parts to judge (a part needs all of its jobs DONE)')
    a = ap.parse_args()
    os.makedirs(a.out)
    man = json.load(open(a.manifest))
    J = {j['id']: j for j in man['jobs']}
    L, dec = [], dict(exp='qa37', parts=a.only.split(','))
    w = L.append
    if 'p0' in a.only:
        P = {}
        for j in man['jobs']:
            if j['kind'] == 'p0':
                o = out_of(a.state, j['id'])
                if o is None:
                    raise SystemExit(f'{j["id"]} is not DONE')
                P[(j['cond'], j['cell'], j['seed'])] = P0Run(o)
        R = {(c, cell): [P[(c, cell, s)] for s in SEEDS] for c in 'FSM' for cell in CELLS}
        w('## P0-1. 재현과 대조')
        w('| 조건 | 길이 | 원본·전체 교체 재현 (seed 3 x 순열 5) | 항등 순열의 logit 변화 최대 | 점수 변화 최대 | 방향 비교 제외 행 % (전체 뒤쪽) |')
        w('|---|---|---|---|---|---|')
        for c in 'FSM':
            for cell in CELLS:
                q = R[(c, cell)]
                rep = sum(r.d['reproduces_qa36']['orig'] for r in q), sum(sum(r.d['reproduces_qa36']['full']) for r in q)
                w(f"| {c} | {NAME[cell]} | {rep[0]}/3 · {rep[1]}/15 | {max(max(r.d['checks']['id_logit_max'].values()) for r in q):.1e} | "
                  f"{max(r.d['checks']['score_max'] for r in q):.4f} | {100 * (1 - np.mean([r.size('all', 'rows_ok', 'rows') for r in q])):.3f} |")
        w('\n## P0-2. beat 길이와 빈 구간 (validation 15,323 beat)')
        w('| 길이 | class | beat | 비영 길이 중앙값 (사분위) | 뒤쪽 파형 위치 평균 | 뒤쪽 빈 위치 평균 | 파형 위치가 있는 beat % | 앞쪽 빈 위치 평균 | 신호 끝 앞의 전부 0 token |')
        w('|---|---|---|---|---|---|---|---|---|')
        dec['beats'] = {}
        for cell in CELLS:
            r = R[('F', cell)][0]
            for q in R[('F', cell)][1:] + R[('S', cell)] + R[('M', cell)]:
                for k in ('label', 'length', 'n_wave', 'n_blank', 'n_com'):
                    if not np.array_equal(q.z[k], r.z[k]):
                        raise SystemExit(f'{cell}: beats differ between runs')
            for cl in ('all',) + tuple(range(5)):
                g = np.ones(len(r.y), bool) if cl == 'all' else r.y == cl
                ln, nw, nb = r.z['length'][g], r.z['n_wave'][g], r.z['n_blank'][g]
                q = np.percentile(ln, [25, 50, 75])
                dec['beats'][f'{cell}|{cl}'] = dict(n=int(g.sum()), median=float(q[1]), n_wave=int(nw.sum()), n_blank=int(nb.sum()),
                                                    beats_wave=int((nw > 0).sum()), beats_blank=int((nb > 0).sum()))
                w(f"| {NAME[cell]} | {'전체' if cl == 'all' else CLS[cl]} | {g.sum()} | {q[1]:.0f} ({q[0]:.0f}–{q[2]:.0f}) | {nw.mean():.2f} | {nb.mean():.2f} | "
                  f"{100 * (nw > 0).mean():.1f} | {r.z['pre_blank'][g].mean():.2f} | {int(r.z['n_zero_before_end'][g].sum())} |")
        dec['p0'] = {}
        for c in 'FS':
            w(f"\n## P0-3{'' if c == 'F' else 'S'}. 원본에서 바꿨을 때 macro-F1 하락 (%p, 조건 {c}, seed 42 / 7 / 2026 (**평균**); 괄호 대조 = 같은 크기 채널 이동의 하락)")
            w('| 길이 | 바꾼 위치 | ' + ' | '.join({'full': '전체', 'dev': '편차만', 'mean': '평균만', 'dir': '방향만', 'mag': '크기만'}[x] for x in FWD) + ' |')
            w('|---|---|' + '---|' * 5)
            for cell in CELLS:
                q = R[(c, cell)]
                for z in ('all', 'wave', 'blank') + (() if cell == 'c8s8' else ('com',)):
                    w(f'| {NAME[cell]} | {z} | ' + ' | '.join(row([r.drop(z, x) for r in q]) + f"<br>대조 {np.mean([r.f0() - r.f(z, 'c_' + x) for r in q]):+.3f}" for x in FWD) + ' |')
            w(f"\n## P0-4{'' if c == 'F' else 'S'}. 전체 교체에서 되돌렸을 때 macro-F1 회복 (%p, 조건 {c}; 대조 = 같은 크기 채널 이동)")
            w('| 길이 | 바꾼 위치 | 방향 | 편차 전체 | 평균 | 크기 |')
            w('|---|---|---|---|---|---|')
            for cell in CELLS:
                q = R[(c, cell)]
                for z in ('all', 'wave', 'blank') + (() if cell == 'c8s8' else ('com',)):
                    w(f'| {NAME[cell]} | {z} | ' + ' | '.join(row([r.gain(z, p) for r in q]) + f'<br>대조 {np.mean([r.cgain(z, p) for r in q]):+.3f}' for p in ('dir', 'dev', 'mean', 'mag')) + ' |')
            w(f"\n## P0-5{'' if c == 'F' else 'S'}. 등록 판정 (조건 {c}; 초과 = 대조 F1 - 교체 F1, 회복 = 되돌린 F1 - 전체 교체 F1)")
            w('| 길이 | 바꾼 위치 | 판정 | 방향 초과 | 방향 회복 | 방향 seed | 평균 통과 (seed) | 크기 통과 (seed) | 편차 통과 (seed) | 전체 효과 |')
            w('|---|---|---|---|---|---|---|---|---|---|')
            for cell in CELLS:
                q = R[(c, cell)]
                for z in ('all', 'wave', 'blank') + (() if cell == 'c8s8' else ('com',)):
                    t = label(q, z)
                    dec['p0'][f'{c}|{cell}|{z}'] = dict(t, f0=[r.f0() for r in q], drop={x: [r.drop(z, x) for r in q] for x in FWD},
                                                        excess={x: [r.excess(z, x) for r in q] for x in FWD},
                                                        gain={p: [r.gain(z, p) for r in q] for p in REV}, cgain={p: [r.cgain(z, p) for r in q] for p in REV})
                    pp = lambda k: f"{'예' if t['passes'][k]['ok'] else '아니오'} ({t['passes'][k]['seeds']}/3)"
                    w(f"| {NAME[cell]} | {z} | {t['label']} | {row([r.excess(z, 'dir') for r in q])} | {row([r.gain(z, 'dir') for r in q])} | {t['passes']['dir']['seeds']}/3 | "
                      f"{pp('mean')} | {pp('mag')} | {pp('dev')} | {'예' if t['full_effect'] else '아니오'} |")
        dec['blank_dominant'] = {}
        for cell in CELLS:
            q = R[('F', cell)]
            d = np.array([r.drop('blank', 'full') - r.drop('wave', 'full') for r in q])
            dec['blank_dominant'][cell] = dict(diff=d.tolist(), yes=bool((d > 0).sum() >= 2 and d.mean() > 0))
        w('\n빈 구간 우세 (전체 교체, blank 하락 - wave 하락, %p): ' + '; '.join(f"{NAME[c]} {row(dec['blank_dominant'][c]['diff'])} {'예' if dec['blank_dominant'][c]['yes'] else '아니오'}" for c in CELLS))
        w('\n## P0-6. class별 F1 하락과 cross-entropy 변화 (조건 F, seed 평균)')
        w('| 길이 | 위치 | 교체 | N | S | V | F | Q | 전체 CE 변화 | class별 CE 변화 N/S/V/F/Q | 대조의 전체 CE 변화 |')
        w('|---|---|---|---|---|---|---|---|---|---|---|')
        dec['p0_class'] = {}
        for cell in CELLS:
            q = R[('F', cell)]
            for z in ('all', 'wave', 'blank'):
                for x in ('full', 'dev', 'mean', 'dir', 'mag'):
                    cd = np.mean([r.c0 - r.fc(z, x) for r in q], 0)
                    ce = [r.dce(z, x) for r in q]
                    cc = np.mean([r.dce(z, 'c_' + x)[0] for r in q])
                    pc = np.mean([e[1] for e in ce], 0)
                    dec['p0_class'][f'{cell}|{z}|{x}'] = dict(f1_drop=cd.tolist(), ce=[e[0] for e in ce], ce_class=pc.tolist(), ce_control=float(cc))
                    w(f'| {NAME[cell]} | {z} | {x} | ' + ' | '.join(f'{v:+.2f}' for v in cd) + f" | {np.mean([e[0] for e in ce]):+.4f} | " + ' / '.join(f'{v:+.3f}' for v in pc) + f' | {cc:+.4f} |')
        w('\n## P0-7. 신호량 (조건 F와 S, seed 3 평균; 점수 변화의 제곱합을 후보 평균과 편차로 나눈 몫)')
        w('| 조건 | 길이 | 위치 | 점수 변화 / 점수 (노름) | 그중 평균의 몫 % | 그중 편차의 몫 % | 원본 점수에서 평균의 몫 % | 편차 방향 cos | 편차 크기 비 (기하평균) | 전류 변화 / 전류: 전체 · 편차 · 평균 · 방향 · 크기 | attention spike 변화 %: 전체 · 편차 · 평균 · 방향 · 크기 | 대조(방향)의 spike 변화 % |')
        w('|---|---|---|---|---|---|---|---|---|---|---|---|')
        dec['p0_size'] = {}
        for c in 'FS':
            for cell in CELLS:
                q = R[(c, cell)]
                D = 384 * 4
                for z in ('all', 'wave', 'blank'):
                    m = lambda n, d: float(np.mean([r.size(z, n, d) for r in q]))
                    sc = float(np.mean([np.sqrt(r.size(z, 'd_mean', 's_all') + r.size(z, 'd_dev', 's_all')) for r in q]))
                    sh = float(np.mean([r.size(z, 'd_mean', 's_all') / (r.size(z, 'd_mean', 's_all') + r.size(z, 'd_dev', 's_all')) for r in q]))
                    cur = [float(np.mean([np.sqrt(r.size(z, f'a_num_{x}', 'a_den')) for r in q])) for x in FWD]
                    spk = [100 * m(f'spk_chg_{x}', 'tok') / D for x in FWD]
                    ctl = 100 * float(np.mean([m(f'spk_chg_c_dir#{s}', 'tok') for s in SHIFTS])) / D
                    e = dict(score_rel=sc, share_mean=sh, orig_share_mean=m('s_mean', 's_all'), cos=m('cos_sum', 'rows_ok'), norm_ratio=float(np.exp(m('logratio_sum', 'rows_ok'))),
                             current_rel=dict(zip(FWD, cur)), spike_change=dict(zip(FWD, spk)), spike_change_ctl_dir=ctl, excluded=1 - m('rows_ok', 'rows'))
                    dec['p0_size'][f'{c}|{cell}|{z}'] = e
                    w(f"| {c} | {NAME[cell]} | {z} | {sc:.4f} | {100 * sh:.1f} | {100 * (1 - sh):.1f} | {100 * e['orig_share_mean']:.1f} | {e['cos']:.4f} | {e['norm_ratio']:.4f} | "
                      + ' · '.join(f'{v:.4f}' for v in cur) + ' | ' + ' · '.join(f'{v:.2f}' for v in spk) + f' | {ctl:.2f} |')
        w('\n## P0-8. 현재 spike가 같은 자리 (조건 F; 먼저 수와 변화량, 그다음 macro-F1 하락 %p)')
        w('| 길이 | 위치 | 같은 head (48 channel) % | 그런 head가 있는 beat % | 384 channel 모두 같은 token % | 그런 token이 있는 beat % | 점수 변화 제곱합 중 같은 head의 몫 % | 같은 head: 전체 · 편차 · 방향 | 다른 head: 전체 · 편차 · 방향 | 384 일치 token: 전체 · 편차 · 방향 | 같은 head 대조(방향) |')
        w('|---|---|---|---|---|---|---|---|---|---|---|')
        dec['p0_spike'] = {}
        for cell in CELLS:
            q = R[('F', cell)]
            for z, arr, npos in (('all', 'eq_all', None), ('wave', 'eq_wave', 'n_wave')):
                tot = [12 * len(r.y) if npos is None else int(r.z[npos].sum()) for r in q]
                h = np.mean([r.z[arr][0].sum(1).mean() / (8 * t) for r, t in zip(q, tot)])
                hb = np.mean([(r.z[arr][0] > 0).mean() for r in q])
                t3 = np.mean([r.z[arr][1].sum(1).mean() / t for r, t in zip(q, tot)])
                tb = np.mean([(r.z[arr][1] > 0).mean() for r in q])
                en = lambda r, zz: sum(p['d_mean'] + p['d_dev'] for p in r.d['sizes'][zz])
                sh = np.mean([en(r, z + '.same48') / max(en(r, z), 1e-30) for r in q])
                dr = {wm: {x: [r.drop(f'{z}.{wm}', x) for r in q] for x in ('full', 'dev', 'dir')} for wm in ('same48', 'diff48', 'same384')}
                cdr = float(np.mean([r.f0() - r.f(f'{z}.same48', 'c_dir') for r in q]))
                dec['p0_spike'][f'{cell}|{z}'] = dict(same_head=float(h), beats_head=float(hb), same_token=float(t3), beats_token=float(tb), change_share=float(sh), drop=dr, ctl_dir_same48=cdr)
                w(f"| {NAME[cell]} | {z} | {100 * h:.2f} | {100 * hb:.1f} | {100 * t3:.3f} | {100 * tb:.2f} | {100 * sh:.2f} | "
                  + ' | '.join(' · '.join(f'{np.mean(dr[wm][x]):+.3f}' for x in ('full', 'dev', 'dir')) for wm in ('same48', 'diff48', 'same384')) + f' | {cdr:+.3f} |')
        dec['p0_primary'] = dec['p0']['F|c8s8|wave']['label']
    if 'p1' in a.only:
        X, G, S1 = {}, {}, {}
        for j in man['jobs']:
            if j['kind'] in ('train', 'p1'):
                o = out_of(a.state, j['id'])
                if o is None and not (j['kind'] == 'train' and j['fixed'] < 0):
                    raise SystemExit(f'{j["id"]} is not DONE')
                d = json.load(open(os.path.join(o, 'p1.json'))) if o else None
                if j['kind'] == 'train' and j['fixed'] < 0:
                    G[j['id']] = d is not None
                elif j['kind'] == 'train':
                    X[(j['pe'], j['seed'])] = d
                else:
                    S1[(j['pe'], j['cond'], j['seed'])] = d
        fx = {42: '0', 7: '1', 2026: '2'}
        val = lambda d, o='own': float(f1s(d['orders'][o]['conf']).mean())
        dec['gates'], dec['p1'] = G, {}
        w('\n## P1-1. 재현 run: ' + ', '.join(f"{k} {'byte 단위 일치' if v else '불일치 또는 미완료'}" for k, v in G.items()))
        w('\n## P1-2. 8/8 validation macro-F1 (%, seed 42 / 7 / 2026 (**평균**))')
        w('| 위치 편향 | 정상 순서 (기본 model) | 고정 순열 (새 학습) | 무작위 순서 (저장) | 무작위 순서 model을 같은 고정 순열로 평가 | 상태 초기화 | Neocortex 제거 | Spikformer(DE) |')
        w('|---|---|---|---|---|---|---|---|')
        for pe in (0, 1):
            v = {c: [val(S1[(pe, c, s)]) for s in SEEDS] for c in 'FSMUD'}
            v['X'] = [val(X[(pe, s)]) for s in SEEDS]
            v['Sm'] = [val(S1[(pe, 'S', s)], fx[s]) for s in SEEDS]
            fmt = '{:.3f}'
            w(f"| {'켬' if pe else '끔'} | " + ' | '.join(row(v[c], fmt) for c in ('F', 'X', 'S', 'Sm', 'M', 'U', 'D')) + ' |')
            e = dict(values=v)
            d = np.array(v['F']) - np.array(v['X'])
            e['F-X'] = dict(diff=d.tolist(), mean=float(d.mean()), seeds=int((d > 0).sum()), ok=bool(d.mean() >= TH and (d > 0).sum() >= 2))
            for n, (p, q) in {'X-S': ('X', 'S'), 'X-Sm': ('X', 'Sm'), 'X-M': ('X', 'M'), 'X-U': ('X', 'U'), 'X-D': ('X', 'D'), 'F-S': ('F', 'S'), 'F-Sm': ('F', 'Sm'), 'F-M': ('F', 'M'),
                              'F-D': ('F', 'D')}.items():
                t = np.array(v[p]) - np.array(v[q])
                e[n] = dict(diff=t.tolist(), mean=float(t.mean()), verdict=verdict(t))
            e['class'] = {c: np.mean([f1s((X[(pe, s)] if c == 'X' else S1[(pe, c, s)])['orders']['own']['conf']) for s in SEEDS], 0).tolist() for c in 'FXSMUD'}
            e['ce'] = {c: float(np.mean([(X[(pe, s)] if c == 'X' else S1[(pe, c, s)])['orders']['own']['ce'] for s in SEEDS])) for c in 'FXSMUD'}
            e['x_orders'] = {o: [val(X[(pe, s)], o) for s in SEEDS] for o in ('own', 'id', '0', '1', '2')}
            e['s_orders'] = {o: [val(S1[(pe, 'S', s)], o) for s in SEEDS] for o in ('0', '1', '2')}
            e['energy_x'] = [X[(pe, s)]['energy']['syn_energy_uJ'] for s in SEEDS]
            dec['p1'][str(pe)] = e
        w('\n## P1-3. 차이 (%p) 와 판정')
        w('| 비교 | 위치 편향 끔 | 판정 | 위치 편향 켬 | 판정 |')
        w('|---|---|---|---|---|')
        A, B = dec['p1']['0'], dec['p1']['1']
        w(f"| 정상 - 고정 순열 (주 판정: 평균 0.5 이상, 2/3 seed) | {row(A['F-X']['diff'])} | {'통과' if A['F-X']['ok'] else '미통과'} | {row(B['F-X']['diff'])} | {'통과' if B['F-X']['ok'] else '미통과'} |")
        for n, t in (('X-S', '고정 순열 - 무작위 순서'), ('X-Sm', '고정 순열 - 무작위 순서 (같은 순열로 평가)'), ('X-M', '고정 순열 - 상태 초기화'), ('X-U', '고정 순열 - Neocortex 제거'), ('X-D', '고정 순열 - Spikformer(DE)'),
                     ('F-S', '정상 - 무작위 순서'), ('F-Sm', '정상 - 무작위 순서 (고정 순열로 평가)'), ('F-M', '정상 - 상태 초기화'), ('F-D', '정상 - Spikformer(DE)')):
            w(f"| {t} | {row(A[n]['diff'])} | {A[n]['verdict']} | {row(B[n]['diff'])} | {B[n]['verdict']} |")
        w('\n## P1-4. class별 F1 (%, seed 평균), cross-entropy, 고정 순열 model을 다른 순서로 평가')
        w('| 위치 편향 | model | N | S | V | F | Q | CE |')
        w('|---|---|---|---|---|---|---|---|')
        nm = dict(F='정상', X='고정 순열', S='무작위 순서', M='상태 초기화', U='Neocortex 제거', D='Spikformer(DE)')
        for pe in ('0', '1'):
            for c in 'FXSMUD':
                w(f"| {'켬' if pe == '1' else '끔'} | {nm[c]} | " + ' | '.join(f'{v:.2f}' for v in dec['p1'][pe]['class'][c]) + f" | {dec['p1'][pe]['ce'][c]:.4f} |")
        w('\n| 위치 편향 | 학습한 순열 | 원래 순서 | k = 0 | k = 1 | k = 2 |')
        w('|---|---|---|---|---|---|')
        for pe in ('0', '1'):
            w(f"| {'켬' if pe == '1' else '끔'} | " + ' | '.join(row(dec['p1'][pe]['x_orders'][o], '{:.2f}') for o in ('own', 'id', '0', '1', '2')) + ' |')
        dec['p1_primary'] = dict(bias_off=A['F-X']['ok'], bias_on=B['F-X']['ok'], stop=not (A['F-X']['ok'] or B['F-X']['ok']), gates_ok=all(G.values()))
    if 'p0' in a.only and 'p1' in a.only:
        dec['stage2_basis'] = bool(dec['p0_primary'] in ('R1', 'R2') and not dec['p1_primary']['stop'])
    open(os.path.join(a.out, 'tables_qa37.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dec, open(os.path.join(a.out, 'decision.json'), 'w'), indent=1, allow_nan=False)
    print('p0 primary', dec.get('p0_primary'), '| blank dominant', {c: v['yes'] for c, v in dec.get('blank_dominant', {}).items()}, '| p1', dec.get('p1_primary'), '| stage 2 basis', dec.get('stage2_basis'))


if __name__ == '__main__':
    main()
