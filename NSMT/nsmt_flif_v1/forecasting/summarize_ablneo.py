"""MODI 2026-12-05 (Neocortex-removal ablation on ETT, user request 12-05: "Neocortex를 제거했을 때 어떻게 변하는지 ablation study ...
p8/s4와 p32/16의 성능 변화를 표로 ... pop LIF (나) + wd3 & ETT 데이터셋 전부(720 예측 길이만)"). No training: stored runs + wd3 refits.
Full = pop LIF (나) rd_pop_lif_memd; w/o Neocortex = spkall_lif (the same model with the Neocortex removed: the hippocampus queries come
from the hippocampus itself, SSA; see classification/head_refit_abl.py). ETTh1 / ETTh2 / ETTm1 / ETTm2, H720 only, input 96,
seeds 42 / 7 / 2026 (12 pairs per comparison), at patch 8 / stride 4 (NSMT setting, 24 tokens) and patch 32 / stride 16 (6 tokens).
Sources (every JSON's trained head must reproduce its logged test MSE / MAE within 2e-6; wd3 row = l1_rows / wd3 with beta 3):
  full  P8/S4    ETTh2 / ETTm2 hwd3grid run_pop_p8_s4_*      ETTh1 / ETTm1 lenp8-refit run_L96_*
  full  P32/S16  ETTh2 / ETTm2 hwd3grid run_pop_p32_s16_*    ETTh1 / ETTm1 headrefit run_m1_* (energy from flif-v1-ett-m1 raw.txt)
  w/o   P8/S4    ETTh2 / ETTm2 hwd3grid run_sf_p8_s4_*       ETTh1 / ETTm1 ablneo-refit run_sf_p8_s4_*
  w/o   P32/S16  ETTh2 / ETTm2 hwd3grid run_sf_p32_s16_*     ETTh1 / ETTm1 ablneo-refit run_sf_p32_s16_*
Rule (as every ETT comparison since 11-27): R = mean over the 12 pairs of (MSE_A / MSE_B - 1); "better" R <= -1 % with >= 8 / 12 pairs
lower, "worse" the mirror, else "no clear difference"; adoption bar: 4-dataset mean MSE and MAE both >= 0.001 lower and energy <= 1.5x.
Gap change g = r(P8/S4) - r(P32/S16) per pair (%p): "larger at P8/S4" mean <= -1 with >= 8 / 12 negative, "smaller" the mirror.
Main (pre-registered 12-05): M1 full wd3 - w/o wd3 at P8/S4, M2 the same at P32/S16, M3 Neocortex-effect change between the two settings.
Report only: full wd3 - w/o trained head (asymmetric, the user's 12-05 choice "wd3 우리 모델에만"), trained - trained, each model's
P8/S4 - P32/S16, SpikF paper H720 values. Any missing / duplicate / non-finite value, mismatched run, or wrong beta stops.
usage (forecasting folder): python summarize_ablneo.py [results dir]  -> results/flif-v1-ett-ablneo-summary.md / -decision.json
"""
import glob
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DSS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
SEEDS = (42, 7, 2026)
PL = 720
KEYS = [(ds, s) for ds in DSS for s in SEEDS]
SETS = ('p8_s4', 'p32_s16')
LABEL = {'p8_s4': 'P8/S4 (24 tokens)', 'p32_s16': 'P32/S16 (6 tokens)'}
SPIKF = {'ETTh1': (0.474, 0.459), 'ETTh2': (0.416, 0.436), 'ETTm1': (0.461, 0.430), 'ETTm2': (0.405, 0.397)}   # SpikF paper, H720


def stop(msg):
    raise SystemExit(f'STOP: {msg}')


def fin(*v):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


def src(res, model, setting, ds, s):
    """path of the JSON for one cell"""
    h12 = ds in ('ETTh1', 'ETTm1')
    if model == 'full':
        if setting == 'p8_s4':
            return os.path.join(res, 'flif-v1-ett-lenp8-refit', f'run_L96_{ds}_{PL}_{s}.json') if h12 else \
                os.path.join(res, 'flif-v1-ett-hwd3grid', f'run_pop_p8_s4_{ds}_{PL}_{s}.json')
        return os.path.join(res, 'flif-v1-ett-headrefit', f'run_m1_{ds}_{PL}_{s}.json') if h12 else \
            os.path.join(res, 'flif-v1-ett-hwd3grid', f'run_pop_p32_s16_{ds}_{PL}_{s}.json')
    return os.path.join(res, 'flif-v1-ett-ablneo-refit', f'run_sf_{setting}_{ds}_{PL}_{s}.json') if h12 else \
        os.path.join(res, 'flif-v1-ett-hwd3grid', f'run_sf_{setting}_{ds}_{PL}_{s}.json')


def m1_energy(res):
    """dir -> syn_energy_uJ of the flif-v1-ett-m1 rd_pop_lif_memd_p32 rows (patch=32, no other override)"""
    out = {}
    for ln in open(os.path.join(res, 'flif-v1-ett-m1', 'raw.txt')):
        if ln.startswith('SKIP'):
            stop('flif-v1-ett-m1 has a SKIP line')
        if not ln.startswith('RESULT'):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        if d['cond'] == 'rd_pop_lif_memd' and d.get('patch') == '32' and 'head' not in d and 'stride' not in d:
            if d['dir'] in out:
                stop(f'duplicate dir in flif-v1-ett-m1: {d["dir"]}')
            out[d['dir']] = float(d['syn_energy_uJ'])
    return out


def load(res):
    """{(model, setting): {(ds, seed): dict(head=(mse, mae), wd3=(mse, mae), e=energy, epoch=wd3 epoch, dir=...)}}"""
    E = m1_energy(res)
    D, dirs = {}, set()
    for model in ('full', 'wo'):
        for setting in SETS:
            M = {}
            for ds, s in KEYS:
                fn = src(res, model, setting, ds, s)
                if not os.path.exists(fn):
                    stop(f'missing {fn}')
                r = json.load(open(fn))
                if r['ds'] != ds or int(r['pl']) != PL or int(r['seed']) != s:
                    stop(f'{fn}: {r["ds"]} {r["pl"]} {r["seed"]}')
                if r['dir'] in dirs:
                    stop(f'{fn}: run used twice {r["dir"]}')
                dirs.add(r['dir'])
                P = 8 if setting == 'p8_s4' else 32
                want = '_ssaT4_nope_nalif_wdx_vpe4' if model == 'wo' else '_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx_vpe4'
                if f'+patch_size+{P}+' not in r['dir'] or not r['dir'].endswith(want) or f'/p{PL}/' not in r['dir'] or f'/{ds}/' not in r['dir']:
                    stop(f'{fn}: run folder {r["dir"]}')
                head = tuple(r['head']['test'])
                if abs(head[0] - r['logged'][0]) > 2e-6 or abs(head[1] - r['logged'][1]) > 2e-6:
                    stop(f'{fn}: trained head {head} vs logged {r["logged"]}')
                w = r['wd3'] if 'wd3' in r else [x for x in r['l1_rows'] if x['beta'] == 3.0]
                if isinstance(w, list):
                    if len(w) != 1:
                        stop(f'{fn}: {len(w)} beta-3 rows')
                    w = w[0]
                if w['beta'] != 3.0:
                    stop(f'{fn}: beta {w["beta"]}')
                e = r.get('syn_energy_uJ', E.get(r['dir']))
                if e is None:
                    stop(f'{fn}: no energy')
                v = (head[0], head[1], w['test'][0], w['test'][1], float(e))
                if not fin(*v):
                    stop(f'{fn}: values {v}')
                M[(ds, s)] = dict(head=v[:2], wd3=v[2:4], e=v[4], epoch=w['epoch'], dir=r['dir'], sha=r.get('sha'))
            D[(model, setting)] = M
    return D


def compare(A, B):
    """A, B: {key: (mse, mae, energy)}"""
    rs = [A[k][0] / B[k][0] - 1 for k in KEYS]
    R = 100 * st.mean(rs)
    lo, hi = sum(x < 0 for x in rs), sum(x > 0 for x in rs)
    v = 'better' if R <= -1 and lo >= 8 else 'worse' if R >= 1 and hi >= 8 else 'no clear difference'
    a = [st.mean(A[k][i] for k in KEYS) for i in (0, 1)]
    b = [st.mean(B[k][i] for k in KEYS) for i in (0, 1)]
    ma = [b[i] - a[i] for i in (0, 1)]
    ex = st.mean(A[k][2] for k in KEYS) / st.mean(B[k][2] for k in KEYS)
    per = {ds: 100 * st.mean(A[(ds, s)][0] / B[(ds, s)][0] - 1 for s in SEEDS) for ds in DSS}
    return dict(R=R, lower=lo, higher=hi, verdict=v, A=a, B=b, margin=ma, energy_x=ex, per_ds_R=per,
                bar='pass' if ma[0] >= 0.001 and ma[1] >= 0.001 and ex <= 1.5 else 'below')


def gap_change(A8, B8, A32, B32):
    g = [100 * ((A8[k][0] / B8[k][0] - 1) - (A32[k][0] / B32[k][0] - 1)) for k in KEYS]
    m = st.mean(g)
    neg, pos = sum(x < 0 for x in g), sum(x > 0 for x in g)
    v = 'larger at P8/S4' if m <= -1 and neg >= 8 else 'smaller at P8/S4' if m >= 1 and pos >= 8 else 'no change'
    return dict(g=m, negative=neg, positive=pos, verdict=v)


def view(D, model, setting, head):
    return {k: D[(model, setting)][k][head] + (D[(model, setting)][k]['e'],) for k in KEYS}


def build(res):
    D = load(res)
    F = {s: view(D, 'full', s, 'wd3') for s in SETS}
    Ft = {s: view(D, 'full', s, 'head') for s in SETS}
    W = {s: view(D, 'wo', s, 'wd3') for s in SETS}
    Wt = {s: view(D, 'wo', s, 'head') for s in SETS}
    out = dict(M1=compare(F['p8_s4'], W['p8_s4']), M2=compare(F['p32_s16'], W['p32_s16']),
               M3=gap_change(F['p8_s4'], W['p8_s4'], F['p32_s16'], W['p32_s16']))
    out['report'] = {
        'full wd3 - w/o trained head': {s: compare(F[s], Wt[s]) for s in SETS},
        'full trained - w/o trained': {s: compare(Ft[s], Wt[s]) for s in SETS},
        'full wd3 - full trained': {s: compare(F[s], Ft[s]) for s in SETS},
        'w/o wd3 - w/o trained': {s: compare(W[s], Wt[s]) for s in SETS},
        'P8/S4 - P32/S16': {'full wd3': compare(F['p8_s4'], F['p32_s16']), 'w/o wd3': compare(W['p8_s4'], W['p32_s16']),
                            'full trained': compare(Ft['p8_s4'], Ft['p32_s16']), 'w/o trained': compare(Wt['p8_s4'], Wt['p32_s16'])},
        'gap change, w/o trained head': gap_change(F['p8_s4'], Wt['p8_s4'], F['p32_s16'], Wt['p32_s16']),
    }
    cells = {}
    for name, M in (('full wd3', F), ('full trained head', Ft), ('w/o Neocortex wd3', W), ('w/o Neocortex trained head', Wt)):
        for s in SETS:
            cells[f'{name} | {s}'] = {ds: [st.mean(M[s][(ds, x)][i] for x in SEEDS) for i in (0, 1, 2)] for ds in DSS}
    out['cells'] = cells
    out['seeds'] = {f'{name} | {s}': {ds: [M[s][(ds, x)][0] for x in SEEDS] for ds in DSS}
                    for name, M in (('full wd3', F), ('w/o Neocortex wd3', W), ('w/o Neocortex trained head', Wt)) for s in SETS}
    out['wd3_epochs'] = {f'{m} | {s}': [D[(m, s)][k]['epoch'] for k in KEYS] for m in ('full', 'wo') for s in SETS}
    out['refit_shas'] = sorted({str(D[('wo', s)][(ds, x)]['sha']) for s in SETS for ds in ('ETTh1', 'ETTm1') for x in SEEDS})
    return out


def row(name, c):
    return (f"| {name} | {c['A'][0]:.5f} / {c['A'][1]:.5f} | {c['B'][0]:.5f} / {c['B'][1]:.5f} | {c['R']:+.3f} % | {c['lower']} / {c['higher']} | "
            f"{c['verdict']} | {c['margin'][0]:+.5f} / {c['margin'][1]:+.5f} | {c['energy_x']:.2f}x | {c['bar']} | "
            + ', '.join(f"{ds} {c['per_ds_R'][ds]:+.2f}" for ds in DSS) + ' |')


HDR = ['| A - B | A MSE / MAE | B MSE / MAE | R | A lower / higher | verdict | margin MSE / MAE (+ = A better) | energy A / B | bar | R per dataset (%) |',
       '|---|---|---|---|---|---|---|---|---|---|']


def markdown(o):
    L = ['# Neocortex-removal ablation, ETT H720 (ETTh1 / ETTh2 / ETTm1 / ETTm2, input 96, seeds 42 / 7 / 2026)', '',
         'Full = pop LIF (나) (rd_pop_lif_memd); w/o Neocortex = the same model without the Neocortex path (hippocampus queries from the '
         'hippocampus itself = spkall_lif). wd3 = body-frozen head refit with weight decay 3. No training; 12 new refits '
         '(w/o Neocortex, ETTh1 / ETTm1), the rest from committed refit JSONs.', '',
         f"refit code sha of the new refits: {o['refit_shas']}", '',
         '## main (both models with the wd3 head)', '', *HDR,
         row('M1 full - w/o Neocortex, P8/S4', o['M1']), row('M2 full - w/o Neocortex, P32/S16', o['M2']), '',
         '| M3 Neocortex effect, P8/S4 - P32/S16 (%p per pair) | mean g | negative / positive | verdict |', '|---|---|---|---|',
         f"| full wd3 vs w/o wd3 | {o['M3']['g']:+.3f} | {o['M3']['negative']} / {o['M3']['positive']} | {o['M3']['verdict']} |", '',
         '## report only', '', *HDR]
    for name, d in o['report'].items():
        if name.startswith('gap'):
            continue
        for k, c in d.items():
            L.append(row(f'{name}, {LABEL.get(k, k)}', c))
    g = o['report']['gap change, w/o trained head']
    L += ['', f"gap change with the w/o-Neocortex trained head: {g['g']:+.3f} %p ({g['negative']} / {g['positive']}), {g['verdict']}", '',
          '## per dataset (mean of 3 seeds), MSE / MAE, energy uJ', '',
          '| model | setting | ' + ' | '.join(DSS) + ' | 4-dataset mean | energy uJ |', '|---|---|' + '---|' * (len(DSS) + 2)]
    for name, c in o['cells'].items():
        m, s = name.split(' | ')
        L.append(f'| {m} | {LABEL[s]} | ' + ' | '.join(f'{c[ds][0]:.4f} / {c[ds][1]:.4f}' for ds in DSS) +
                 f' | {st.mean(c[ds][0] for ds in DSS):.5f} / {st.mean(c[ds][1] for ds in DSS):.5f} | {st.mean(c[ds][2] for ds in DSS):.2f} |')
    L.append('| SpikF (paper) | | ' + ' | '.join(f'{SPIKF[ds][0]:.3f} / {SPIKF[ds][1]:.3f}' for ds in DSS) +
             f' | {st.mean(SPIKF[ds][0] for ds in DSS):.5f} / {st.mean(SPIKF[ds][1] for ds in DSS):.5f} | |')
    L += ['', '## per seed MSE (seeds 42, 7, 2026)', '', '| model | setting | ' + ' | '.join(DSS) + ' |', '|---|---|' + '---|' * len(DSS)]
    for name, c in o['seeds'].items():
        m, s = name.split(' | ')
        L.append(f'| {m} | {LABEL[s]} | ' + ' | '.join(', '.join(f'{x:.4f}' for x in c[ds]) for ds in DSS) + ' |')
    L += ['', 'wd3 refit epochs (ETTh1 x3, ETTh2 x3, ETTm1 x3, ETTm2 x3): ' + '; '.join(f'{k} {v}' for k, v in o['wd3_epochs'].items())]
    return '\n'.join(L) + '\n'


def main():
    res = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'results')
    o = build(res)
    md = markdown(o)
    open(os.path.join(res, 'flif-v1-ett-ablneo-summary.md'), 'w').write(md)
    json.dump(o, open(os.path.join(res, 'flif-v1-ett-ablneo-decision.json'), 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    main()
