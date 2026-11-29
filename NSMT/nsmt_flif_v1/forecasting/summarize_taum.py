"""MODI 2026-11-30 ((나), pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-30): readings of suite flif-v1-ett-taum (patch 32 /
stride 16, 6 tokens). Fail closed: any missing / duplicate / unexpected row, SKIP, non-finite value, more than one code sha per suite, or
missing spike-rate file stops without a decision.
Models (12 runs each: ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026):
  taum      pop LIF (나), tau 1.463 / 2.417 / 4.395 / 8.385 (= 1 / (1 - (1 - 1/tau)^4) of 4 / 8 / 16 / 32)   suite rows cond rd_pop_lif_memd
  taum_nml  its memoryless Neocortex; taum_nshuf its order-shuffled Neocortex
  lif32 / flif32  LIF / f-LIF Neocortex (tau 2) rd_lif_memd / rd_flif_memd
  current   tuned pop LIF (나), tau 4-32, patch 32 (flif-v1-ett-memdtune, patch=32 rows without emb / tl / lr)
  sf32      Spikformer(DE) (SF-de) spkall_lif, patch 32 (flif-v1-ett-p32); nml32 / nshuf32 = the tau 4-32 controls (flif-v1-ett-p32)
Comparisons A vs B (pairs = same cell and seed): clear difference R = mean(A / B - 1) of MSE over 12 pairs, "better" if R <= -1 % and
A lower in >= 8 of 12 ("worse" mirrored, else "no clear difference"); adoption: margin = B - A of the 4-cell means (mean of 3 seeds
per cell, then 4 cells) >= 0.001 on MSE AND MAE, energy A / B <= 1.5 -> "pass" ("energy over" / "below").
Pre-registered decisions:
  D1 base model: taum replaces current iff T1 (taum vs current) adoption = pass
  D2 Neocortex contribution at patch 32 shown iff T2 (taum vs sf32) = pass AND (T3 taum vs taum_nml = pass OR T4 taum vs taum_nshuf = pass)
  D3 lif32 / flif32 vs sf32 = pass -> "candidate (no memoryless / shuffled control in this batch)"
Descriptive: Neocortex spike rates (input neuron, layer 0, layer 1 on ETTm2) from each run's log/neuron_energy.csv; SpikF references.
usage (forecasting folder): python summarize_taum.py [--root <nsmt_flif_v1 dir>]   -> results/flif-v1-ett-taum/{summary.md, decision.json}
"""
import argparse
import csv
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SU = 'flif-v1-ett-taum'
PTV = '1.463,2.417,4.395,8.385'
CELLS = (('ETTh2', '96'), ('ETTh2', '720'), ('ETTm2', '96'), ('ETTm2', '720'))
SEEDS = ('42', '7', '2026')
BAR, EMAX = 0.001, 1.5
NEW = {'taum': 'rd_pop_lif_memd', 'taum_nml': 'rd_pop_lif_memd_nml', 'taum_nshuf': 'rd_pop_lif_memd_nshuf', 'lif32': 'rd_lif_memd',
       'flif32': 'rd_flif_memd'}
NAMES = {'taum': 'pop LIF (나), tau matched', 'taum_nml': 'tau matched, memoryless Neocortex', 'taum_nshuf': 'tau matched, order-shuffled Neocortex',
         'lif32': 'LIF Neocortex', 'flif32': 'f-LIF Neocortex', 'current': 'pop LIF (나), tau 4-32 (current base)', 'sf32': 'Spikformer(DE) (SF-de)',
         'nml32': 'tau 4-32, memoryless Neocortex', 'nshuf32': 'tau 4-32, order-shuffled Neocortex'}
NEO = (('input', 'encoding_neo.emb_lif.neuron'), ('layer 0', 'time_block.Mem.0.lif.neuron'), ('layer 1', 'time_block.Mem.1.lif.neuron'))


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def read(root, suite):
    p = os.path.join(root, 'forecasting', 'results', suite, 'raw.txt')
    rows = []
    for l in open(p):
        if l.startswith('SKIP'):
            sys.exit(f'STOP: SKIP line in {suite}')
        if l.startswith('RESULT'):
            rows.append(kv(l))
    return rows


def pick(rows, name, keep):
    got = {}
    for d in rows:
        if keep(d):
            k = (d['ds'], d['pl'], d['seed'])
            if k in got:
                sys.exit(f'STOP: duplicate {name} {k}')
            for m in ('mse', 'mae', 'syn_energy_uJ'):
                if not math.isfinite(float(d[m])):
                    sys.exit(f'STOP: non-finite {m} in {name} {k}')
            got[k] = d
    want = {(ds, pl, s) for ds, pl in CELLS for s in SEEDS}
    if set(got) != want:
        sys.exit(f'STOP: {name} has {len(got)} runs, missing {sorted(want - set(got))}')
    return got


def load(root):
    new = read(root, SU)
    conds = set(NEW.values())
    bad = [d['cond'] for d in new if d['cond'] not in conds]
    if bad:
        sys.exit(f'STOP: unexpected cond in {SU}: {sorted(set(bad))}')
    if len({d['sha'] for d in new}) != 1:
        sys.exit(f'STOP: {SU} has shas {sorted({d["sha"] for d in new})}')
    M = {}
    for m, c in NEW.items():
        pt = PTV if m.startswith('taum') else None
        for d in new:
            if d['cond'] == c and (d.get('patch') != '32' or d.get('pt') != pt or 'stride' in d or d.get('pe') != '0'):
                sys.exit(f'STOP: {m} row with patch {d.get("patch")} pt {d.get("pt")} stride {d.get("stride")} pe {d.get("pe")}')
        M[m] = pick(new, m, lambda d, c=c: d['cond'] == c)
    M['current'] = pick(read(root, 'flif-v1-ett-memdtune'), 'current', lambda d: d['cond'] == 'rd_pop_lif_memd' and d.get('patch') == '32'
                        and not any(k in d for k in ('emb', 'tl', 'lr', 'stride', 'pt')))
    p32 = read(root, 'flif-v1-ett-p32')
    for m, c in (('sf32', 'spkall_lif'), ('nml32', 'rd_pop_lif_memd_nml'), ('nshuf32', 'rd_pop_lif_memd_nshuf')):
        M[m] = pick(p32, m, lambda d, c=c: d['cond'] == c and d.get('patch') == '32')
    return M


def c4(g, k):
    return st.mean(st.mean(float(g[(ds, pl, s)][k]) for s in SEEDS) for ds, pl in CELLS)


def compare(A, B):
    keys = [(ds, pl, s) for ds, pl in CELLS for s in SEEDS]
    rel = [float(A[k]['mse']) / float(B[k]['mse']) - 1 for k in keys]
    R = 100 * st.mean(rel); lo = sum(x < 0 for x in rel); hi = sum(x > 0 for x in rel)
    v = 'better' if (R <= -1 and lo >= 8) else 'worse' if (R >= 1 and hi >= 8) else 'no clear difference'
    dm = c4(B, 'mse') - c4(A, 'mse'); da = c4(B, 'mae') - c4(A, 'mae'); e = c4(A, 'syn_energy_uJ') / c4(B, 'syn_energy_uJ')
    acc = dm >= BAR - 1e-12 and da >= BAR - 1e-12
    return dict(R=R, lower=lo, verdict=v, margin_mse=dm, margin_mae=da, energy_x=e,
                adoption='pass' if acc and e <= EMAX else ('energy over' if acc else 'below'))


def rates(d):
    p = os.path.join(d['dir'], 'log', 'neuron_energy.csv')
    if not os.path.isfile(p):
        sys.exit(f'STOP: missing {p}')
    return {x['module']: float(x['rho']) for x in csv.DictReader(open(p))}


def spikf():
    sys.path.insert(0, os.path.join(HERE, '..', 'classification'))
    from summarize_rd import spikf_refs
    R = spikf_refs()
    return {nm: (st.mean(c[0] for c in v), st.mean(c[1] for c in v)) for nm, v in R.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default=os.path.dirname(HERE)); a = ap.parse_args(argv)
    M = load(a.root)
    T = {'T1': ('taum', 'current'), 'T2': ('taum', 'sf32'), 'T3': ('taum', 'taum_nml'), 'T4': ('taum', 'taum_nshuf'),
         'T5': ('lif32', 'sf32'), 'T6': ('flif32', 'sf32'), 'T7': ('lif32', 'current'), 'T8': ('flif32', 'current'),
         'T9': ('taum_nml', 'sf32'), 'R1': ('current', 'sf32'), 'R2': ('current', 'nml32')}
    C = {t: compare(M[x], M[y]) for t, (x, y) in T.items()}
    d1 = 'taum replaces the base' if C['T1']['adoption'] == 'pass' else 'base unchanged (tuned pop LIF (나), tau 4-32)'
    d2 = C['T2']['adoption'] == 'pass' and (C['T3']['adoption'] == 'pass' or C['T4']['adoption'] == 'pass')
    d3 = {m: ('candidate (no memoryless / shuffled control in this batch)' if C[t]['adoption'] == 'pass' else 'not shown')
          for m, t in (('lif32', 'T5'), ('flif32', 'T6'))}
    rate = {}
    for m in ('taum', 'taum_nml', 'taum_nshuf', 'lif32', 'flif32', 'current', 'nml32', 'nshuf32'):
        R_ = {k: rates(d) for k, d in M[m].items()}
        rate[m] = {}
        for lab, mod in NEO:
            v = [R_[k][mod] for k in R_ if mod in R_[k]]
            if lab != 'layer 1' and len(v) != 12:
                sys.exit(f'STOP: {m} {mod} in {len(v)} runs')
            rate[m][lab] = (100 * st.mean(v), 100 * min(v), 100 * max(v)) if v else None
    ref = spikf()
    L = ['# (나): Neocortex time constants matched to the token step, patch 32 / stride 16 (pre-registered reading)', '',
         'Pre-registered: docs/MODI_PROJECT_LOG.md 2026-11-30. Code shas: ' + '; '.join(f"{m} {','.join(sorted({d['sha'] for d in M[m].values()}))}" for m in M), '',
         '## Decisions', '',
         f'- **D1 base model: {d1}** (T1 adoption {C["T1"]["adoption"]})',
         f'- **D2 Neocortex contribution at patch 32: {"shown" if d2 else "not shown"}** (T2 {C["T2"]["adoption"]}, T3 {C["T3"]["adoption"]}, T4 {C["T4"]["adoption"]})',
         f'- D3 LIF Neocortex: {d3["lif32"]}; f-LIF Neocortex: {d3["flif32"]}', '',
         '## Comparisons (A vs B; R = mean(A / B - 1) of MSE over 12 pairs; margin = B - A, positive = A better)', '',
         '| id | A | B | R % | A lower | verdict | margin MSE / MAE | energy A/B | adoption |', '|---|---|---|---|---|---|---|---|---|']
    for t, (x, y) in T.items():
        c = C[t]
        L.append(f"| {t} | {NAMES[x]} | {NAMES[y]} | {c['R']:+.2f} | {c['lower']}/12 | {c['verdict']} | {c['margin_mse']:+.4f} / {c['margin_mae']:+.4f} | "
                 f"{c['energy_x']:.2f} | {c['adoption']} |")
    L += ['', '## Per cell (test MSE / MAE, mean of 3 seeds) and Neocortex spike rates', '',
          '| model | ' + ' | '.join(f'{ds} H{pl}' for ds, pl in CELLS) + ' | 4-cell | energy µJ | vs SpikF paper | Neocortex input % | layer 0 % | layer 1 % (ETTm2) |',
          '|---' * (len(CELLS) + 7) + '|']
    for m in ('taum', 'taum_nml', 'taum_nshuf', 'lif32', 'flif32', 'current', 'nml32', 'nshuf32', 'sf32'):
        g = M[m]
        cells = [f"{st.mean(float(g[(ds, pl, s)]['mse']) for s in SEEDS):.4f} / {st.mean(float(g[(ds, pl, s)]['mae']) for s in SEEDS):.4f}" for ds, pl in CELLS]
        dm = ref['SpikF (paper)'][0] - c4(g, 'mse'); da = ref['SpikF (paper)'][1] - c4(g, 'mae')
        rr = rate.get(m, {})
        fr = [('—' if not rr or rr.get(lab) is None else f'{rr[lab][0]:.3f} ({rr[lab][1]:.3f} .. {rr[lab][2]:.3f})') for lab, _ in NEO]
        L.append(f'| {NAMES[m]} | ' + ' | '.join(cells) + f" | {c4(g, 'mse'):.4f} / {c4(g, 'mae'):.4f} | {c4(g, 'syn_energy_uJ'):.2f} | "
                 f"{dm:+.4f} / {da:+.4f} ({'pass' if dm >= BAR - 1e-12 and da >= BAR - 1e-12 else 'not passed'}) | " + ' | '.join(fr) + ' |')
    L += ['', 'SpikF references (4-cell): ' + ', '.join(f'{nm} {v[0]:.4f} / {v[1]:.4f}' for nm, v in ref.items()), '',
          'Best epoch : best val : epochs run : step (new suite):', '']
    for m in NEW:
        L.append(f'- {NAMES[m]}: ' + ', '.join(f"{ds} H{pl} s{s} {M[m][(ds, pl, s)].get('best_epoch_val_epochs', '?')}" for ds, pl in CELLS for s in SEEDS))
    L.append('- run time (s): ' + ', '.join(f"{NAMES[m]} {min(int(d['time_s']) for d in M[m].values())}-{max(int(d['time_s']) for d in M[m].values())}" for m in NEW))
    os.makedirs(os.path.join(a.root, 'forecasting', 'results', SU), exist_ok=True)
    open(os.path.join(a.root, 'forecasting', 'results', SU, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    dec = dict(D1=d1, D2='shown' if d2 else 'not shown', D3=d3, comparisons=C, rates=rate)
    json.dump(dec, open(os.path.join(a.root, 'forecasting', 'results', SU, 'decision.json'), 'w'), indent=1)
    print('\n'.join(L))
    return dec


if __name__ == '__main__':
    main()
