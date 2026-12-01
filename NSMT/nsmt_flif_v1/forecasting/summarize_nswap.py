"""MODI 2026-12-02 (Neocortex neuron swap, plan 1-snuggly-galaxy.md; pre-registered in docs/MODI_PROJECT_LOG.md): decisions of the
nswap batch, fail closed (any SKIP, missing / duplicate / unexpected row, non-finite value, setting outside the plan, two code shas,
a reproduction that differs from its stored run, or a comparator set that is not exactly 3 seeds per cell: STOP, no verdict).
Part 1 (current structure, patch 32 / stride 16):  dh = rd_dh_memd (official DH-SNN Neocortex), tl = rd_pop_lif_memd_ltau with
  taulr 0.02, against pop = rd_pop_lif_memd (fixed tau) and sf = spkall_lif (Spikformer(DE)); ETT comparators from suite flif-v1-ett-m1
  (patch 32, flat head), MIT-BIH from flif-v1-mitbih-rd / flif-v1-mitbih-r1.
  D1 dh - pop, D2 dh - tl, D3 tl - pop, D4 dh - sf and tl - sf.
Part 2 (patch / stride 8 / 4 and 16 / 8): sel = rd_selflif_memd (memory+f-LIF, q 0.5, alpha 0.7), q1 = rd_flif7_memd (f-LIF alpha 0.7),
  pop, sf, all trained in this batch.  E1 sel - q1, E2 sel - pop, E3 sel - sf (per task and point); E4 (report only) sel at each
  point - pop at patch 32 (the current base; different patch, no verdict).
Rules (both reported for every comparison): ETT (12 pairs: ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026) R = mean pairwise
  MSE ratio - 1; 'better' if R <= -1 % and >= 8 / 12 pairs lower, 'worse' if R >= +1 % and >= 8 / 12 higher, else 'no clear
  difference'; adoption bar: 4-cell mean MSE and MAE both lower by >= 0.001 and energy (syops) <= 1.5x. MIT-BIH (3 seed pairs):
  d = mean macro-F1 difference in %p; 'better' if d >= +0.5 and >= 2 / 3 seeds higher, 'worse' if d <= -0.5 and >= 2 / 3 lower,
  else 'no clear difference'; adoption bar: d >= +0.1 %p and energy <= 1.5x.
usage (forecasting folder): python summarize_nswap.py [--root <nsmt_flif_v1>]   -> results/flif-v1-nswap-summary.md / -decision.json
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ('42', '7', '2026')
ETT_CELLS = [(ds, pl) for ds in ('ETTh1', 'ETTm1') for pl in ('96', '720')]
SUE, SUM, SUER, SUMR = 'flif-v1-ett-nswap', 'flif-v1-mitbih-nswap', 'flif-v1-ett-nswap-repro', 'flif-v1-mitbih-nswap-repro'
C = {'dh': 'rd_dh_memd', 'tl': 'rd_pop_lif_memd_ltau', 'pop': 'rd_pop_lif_memd', 'sf': 'spkall_lif', 'sel': 'rd_selflif_memd',
     'q1': 'rd_flif7_memd'}
NAMES = {'dh': 'DH-SNN Neocortex', 'tl': 'pop LIF (나) learnable tau, tau lr 0.02', 'pop': 'pop LIF (나)', 'sf': 'Spikformer(DE)',
         'sel': 'memory+f-LIF', 'q1': 'f-LIF q = 1 (alpha 0.7)'}
POINTS = {'8/4': (None, '8'), '16/8': ('16', '16')}          # point -> (ETT RESULT patch, MIT-BIH RESULT patch); stride = patch / 2
EXTRA_ETT = ('emb', 'tl', 'lr', 'pt', 'bs', 'wu', 'drop', 'auxs', 'wd', 'head', 'stride')
EXTRA_MIT = ('bs', 'wu', 'auxs', 'stride')
BAR_ETT, BAR_MIT, EMAX = 0.001, 0.1, 1.5
MIT_OPT = ('patch', 'taulr')                                 # optional MIT-BIH fields this batch may set


def stop(msg):
    sys.exit(f'STOP: {msg}')


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def read(root, task, suite):
    rows = []
    p = os.path.join(root, 'forecasting' if task == 'ett' else 'classification', 'results', suite, 'raw.txt')
    for l in open(p):
        if l.startswith('SKIP'):
            stop(f'SKIP line in {suite}')
        if l.startswith('RESULT'):
            rows.append(kv(l))
    return rows


def key(task, d):
    return (d['ds'], d['pl'], d['seed']) if task == 'ett' else (d['seed'],)


def want_keys(task):
    return {(ds, pl, s) for ds, pl in ETT_CELLS for s in SEEDS} if task == 'ett' else {(s,) for s in SEEDS}


def metrics(task):
    return ('mse', 'mae', 'syn_energy_uJ') if task == 'ett' else ('f1', 'syn_energy_uJ')


def pick(task, rows, name, keep):
    got = {}
    for d in rows:
        if keep(d):
            k = key(task, d)
            if k in got:
                stop(f'duplicate {name} {k}')
            for m in metrics(task):
                v = float(d.get(m, 'nan'))
                if not math.isfinite(v):
                    stop(f'non-finite {m} in {name} {k}')
            got[k] = d
    want = want_keys(task)
    if set(got) != want:
        stop(f'{name} has {len(got)} runs ({sorted(set(got) - want)} unexpected), missing {sorted(want - set(got))}')
    return got


def ett_plain(d, patch):
    return d.get('patch') == patch and not any(k in d for k in EXTRA_ETT) and 'taulr' not in d


def ett_setting(d, suite):
    if d.get('pe') != '0' or d.get('seq_len') != '96' or d.get('wdx') != '1' or d.get('vpe') != '4' or any(k in d for k in EXTRA_ETT):
        stop(f'{suite} {d["cond"]} {key("ett", d)}: setting pe {d.get("pe")} seq {d.get("seq_len")} wdx {d.get("wdx")} vpe {d.get("vpe")} '
             f'extra {[k for k in EXTRA_ETT if k in d]}')


def mit_setting(d, suite, alpha='0.5'):
    if (d.get('pe') != '0' or d.get('wdx') != '1' or d.get('lr') != '0.01' or d.get('val') != '0' or d.get('epochs') != '30'
            or d.get('dataset') != 'MITBIH' or any(k in d for k in EXTRA_MIT) or d.get('alpha') != alpha):
        stop(f'{suite} {d["cond"]} seed {d.get("seed")}: setting pe {d.get("pe")} wdx {d.get("wdx")} lr {d.get("lr")} val {d.get("val")} '
             f'epochs {d.get("epochs")} alpha {d.get("alpha")} (want {alpha}) extra {[k for k in EXTRA_MIT if k in d]}')


def mit_plain(d):
    return not any(k in d for k in EXTRA_MIT + MIT_OPT) and d.get('pe') == '0' and d.get('wdx') == '1' and d.get('lr') == '0.01' \
        and d.get('val') == '0'


def load(root):
    ne, nm = read(root, 'ett', SUE), read(root, 'mit', SUM)
    re_, rm = read(root, 'ett', SUER), read(root, 'mit', SUMR)
    shas = {d['sha'] for d in ne + nm + re_ + rm}
    if len(shas) != 1:
        stop(f'code shas {sorted(shas)} in the nswap suites')
    M = {}
    # ---- ETT, new rows
    allowed = {(C['dh'], '32', None), (C['tl'], '32', '0.02')} | {(C[m], POINTS[p][0], None) for m in ('sel', 'q1', 'pop', 'sf') for p in POINTS}
    for d in ne:
        ett_setting(d, SUE)
        if (d['cond'], d.get('patch'), d.get('taulr')) not in allowed:
            stop(f'{SUE}: unexpected row {d["cond"]} patch {d.get("patch")} taulr {d.get("taulr")}')
    if len(ne) != 24 + 96:
        stop(f'{SUE} has {len(ne)} rows, expected 120')
    M[('ett', 'dh', 'p32')] = pick('ett', ne, 'ETT dh', lambda d: d['cond'] == C['dh'])
    M[('ett', 'tl', 'p32')] = pick('ett', ne, 'ETT tl', lambda d: d['cond'] == C['tl'])
    for p, (pe, _) in POINTS.items():
        for m in ('sel', 'q1', 'pop', 'sf'):
            M[('ett', m, p)] = pick('ett', ne, f'ETT {m} {p}', lambda d, c=C[m], pe=pe: d['cond'] == c and d.get('patch') == pe)
    m1 = read(root, 'ett', 'flif-v1-ett-m1')
    for m in ('pop', 'sf'):
        M[('ett', m, 'p32')] = pick('ett', m1, f'ETT {m} p32 (m1)', lambda d, c=C[m]: d['cond'] == c and ett_plain(d, '32'))
    # ---- MIT-BIH, new rows
    allowed = {(C['dh'], None, None), (C['tl'], None, '0.02')} | {(C[m], POINTS[p][1], None) for m in ('sel', 'q1', 'pop', 'sf') for p in POINTS}
    for d in nm:
        mit_setting(d, SUM, '0.7' if d['cond'] in (C['sel'], C['q1']) else '0.5')
        if (d['cond'], d.get('patch'), d.get('taulr')) not in allowed:
            stop(f'{SUM}: unexpected row {d["cond"]} patch {d.get("patch")} taulr {d.get("taulr")}')
    if len(nm) != 6 + 24:
        stop(f'{SUM} has {len(nm)} rows, expected 30')
    M[('mit', 'dh', 'p32')] = pick('mit', nm, 'MIT dh', lambda d: d['cond'] == C['dh'])
    M[('mit', 'tl', 'p32')] = pick('mit', nm, 'MIT tl', lambda d: d['cond'] == C['tl'])
    for p, (_, pm) in POINTS.items():
        for m in ('sel', 'q1', 'pop', 'sf'):
            M[('mit', m, p)] = pick('mit', nm, f'MIT {m} {p}', lambda d, c=C[m], pm=pm: d['cond'] == c and d.get('patch') == pm)
    rd, r1 = read(root, 'mit', 'flif-v1-mitbih-rd'), read(root, 'mit', 'flif-v1-mitbih-r1')
    M[('mit', 'pop', 'p32')] = pick('mit', rd, 'MIT pop p32 (rd)', lambda d: d['cond'] == C['pop'] and mit_plain(d))
    M[('mit', 'sf', 'p32')] = pick('mit', r1, 'MIT sf p32 (r1)', lambda d: d['cond'] == C['sf'] and mit_plain(d))
    # ---- reproduction gate (string-identical except time_s / sha / dir)
    for task, rows, suite, ref, want in (('ett', re_, SUER, M[('ett', 'pop', 'p32')], ('ETTh1', '96', '42')),
                                         ('mit', rm, SUMR, M[('mit', 'pop', 'p32')], ('42',))):
        if len(rows) != 1 or rows[0]['cond'] != C['pop'] or key(task, rows[0]) != want:
            stop(f'{suite}: expected one {C["pop"]} row {want}, got {[(d["cond"], key(task, d)) for d in rows]}')
        d, s = rows[0], ref[want]
        diff = sorted(k for k in set(d) | set(s) if k not in ('time_s', 'sha', 'dir') and d.get(k) != s.get(k))
        if diff:
            stop(f'reproduction {suite} differs from the stored run in {diff}: ' + '; '.join(f'{k} {s.get(k)} -> {d.get(k)}' for k in diff[:6]))
    return M, shas.pop()


def cmean(task, g, k):
    if task == 'ett':
        return st.mean(st.mean(float(g[(ds, pl, s)][k]) for s in SEEDS) for ds, pl in ETT_CELLS)
    return st.mean(float(g[(s,)][k]) for s in SEEDS)


def compare(task, A, B):
    keys = sorted(want_keys(task))
    e = cmean(task, A, 'syn_energy_uJ') / cmean(task, B, 'syn_energy_uJ')
    if task == 'ett':
        rel = [float(A[k]['mse']) / float(B[k]['mse']) - 1 for k in keys]
        n = len(keys); need = -(-2 * n // 3)
        R = 100 * st.mean(rel); lo = sum(x < 0 for x in rel); hi = sum(x > 0 for x in rel)
        v = 'better' if (R <= -1 and lo >= need) else 'worse' if (R >= 1 and hi >= need) else 'no clear difference'
        dm = cmean(task, B, 'mse') - cmean(task, A, 'mse'); da = cmean(task, B, 'mae') - cmean(task, A, 'mae')
        acc = dm >= BAR_ETT - 1e-12 and da >= BAR_ETT - 1e-12
        return dict(R=R, better_pairs=lo, worse_pairs=hi, n=n, verdict=v, margin_mse=dm, margin_mae=da, energy_x=e,
                    adoption='pass' if acc and e <= EMAX else ('energy over' if acc else 'below'))
    dif = [100 * (float(A[k]['f1']) - float(B[k]['f1'])) for k in keys]
    d = st.mean(dif); up = sum(x > 0 for x in dif); dn = sum(x < 0 for x in dif)
    v = 'better' if (d >= .5 and up >= 2) else 'worse' if (d <= -.5 and dn >= 2) else 'no clear difference'
    acc = d >= BAR_MIT - 1e-12
    return dict(d_pp=d, better_seeds=up, worse_seeds=dn, n=3, verdict=v, energy_x=e, per_seed_pp={s: x for s, x in zip([k[0] for k in keys], dif)},
                adoption='pass' if acc and e <= EMAX else ('energy over' if acc else 'below'))


COMPARISONS = [('D1', ('dh', 'p32'), ('pop', 'p32')), ('D2', ('dh', 'p32'), ('tl', 'p32')), ('D3', ('tl', 'p32'), ('pop', 'p32')),
               ('D4 dh', ('dh', 'p32'), ('sf', 'p32')), ('D4 tl', ('tl', 'p32'), ('sf', 'p32'))] + \
              [(f'{e} {p}', (a, p), (b, p)) for p in POINTS for e, a, b in (('E1', 'sel', 'q1'), ('E2', 'sel', 'pop'), ('E3', 'sel', 'sf'))]
REPORT = [(f'E4 {p}', ('sel', p), ('pop', 'p32')) for p in POINTS] + \
         [(f'info {p} q1 - pop', ('q1', p), ('pop', p)) for p in POINTS] + [(f'info {p} pop - pop p32', ('pop', p), ('pop', 'p32')) for p in POINTS] + \
         [(f'info {p} sf - sf p32', ('sf', p), ('sf', 'p32')) for p in POINTS]


def fmt(task, c):
    if task == 'ett':
        return (f"R {c['R']:+.2f} % ({c['better_pairs']}/{c['n']} lower), margin MSE {c['margin_mse']:+.4f} MAE {c['margin_mae']:+.4f}, "
                f"energy {c['energy_x']:.2f}x -> {c['verdict']}; adoption bar: {c['adoption']}")
    ps = ', '.join(f"{s} {c['per_seed_pp'][s]:+.2f}" for s in SEEDS)
    return (f"d {c['d_pp']:+.2f} %p ({c['better_seeds']}/3 higher; {ps}), energy {c['energy_x']:.2f}x -> {c['verdict']}; "
            f"adoption bar: {c['adoption']}")


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.dirname(HERE)); ap.add_argument('--out', default=None)
    a = ap.parse_args(argv)
    M, sha = load(a.root)
    out = a.out or os.path.join(HERE, 'results')
    dec, lines = {'sha': sha, 'decisions': {}, 'report_only': {}}, [f'# nswap summary (code {sha})', '']
    for title, items, sect in (('Decisions (pre-registered)', COMPARISONS, 'decisions'), ('Report only', REPORT, 'report_only')):
        lines += [f'## {title}', '']
        for task in ('ett', 'mit'):
            for name, A, B in items:
                c = compare(task, M[(task,) + A], M[(task,) + B])
                dec[sect][f'{task} {name}'] = c
                lines.append(f"- {'ETT' if task == 'ett' else 'MIT-BIH'} {name}: {NAMES[A[0]]} {A[1]} vs {NAMES[B[0]]} {B[1]}: {fmt(task, c)}")
        lines.append('')
    lines += ['## Means (per model and point; ETT 4-cell mean MSE / MAE, MIT-BIH macro-F1 %; energy uJ syops; Neocortex firing rate)', '']
    for (task, m, p), g in sorted(M.items()):
        if task == 'ett':
            rho = [float(d['rho_neo']) for d in g.values() if d.get('rho_neo') not in (None, 'None')]
            lines.append(f"- ETT {NAMES[m]} {p}: MSE {cmean(task, g, 'mse'):.5f} MAE {cmean(task, g, 'mae'):.5f} energy {cmean(task, g, 'syn_energy_uJ'):.3f}"
                         + (f" rho_neo {st.mean(rho):.4f}" if rho else ''))
        else:
            per = ' / '.join(f"{100 * float(g[(s,)]['f1']):.2f}" for s in SEEDS)
            rho = [float(d['rho_neo']) for d in g.values() if d.get('rho_neo') not in (None, 'None')]
            lines.append(f"- MIT-BIH {NAMES[m]} {p}: macro-F1 {100 * cmean(task, g, 'f1'):.2f} (seeds 42 / 7 / 2026: {per}) energy "
                         f"{cmean(task, g, 'syn_energy_uJ'):.3f}" + (f" rho_neo {st.mean(rho):.4f}" if rho else ''))
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, 'flif-v1-nswap-summary.md'), 'w').write('\n'.join(lines) + '\n')
    json.dump(dec, open(os.path.join(out, 'flif-v1-nswap-decision.json'), 'w'), indent=1, sort_keys=True)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
