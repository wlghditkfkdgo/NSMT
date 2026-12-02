"""MODI 2026-12-02 (dhtau; user decision 12-02 "2. (나)"; pre-registered in docs/MODI_PROJECT_LOG.md): decisions of the ETT DH-SNN
Neocortex with time constants matched to the token count, fail closed (any SKIP, missing / duplicate / unexpected row, non-finite
value, setting outside the plan, two code shas in the new suites, a reproduction that differs from its stored run: STOP, no verdict).
New model dht = rd_dh_memd with DHTAU=taum (layers.DH_TAU_INITS['taum']: branch tau 1.463-8.385, soma tau 2), patch 32 / stride 16
(6 tokens), DH weights at the model lr, tau lr 0.02; suite flif-v1-ett-dhtau, ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026.
Comparators (stored, as summarize_nswap.load picks them): pop = pop LIF (나) (flif-v1-ett-m1), dh = DH official init (flif-v1-ett-nswap),
tl = pop LIF (나) learnable tau, tau lr 0.02 (flif-v1-ett-nswap), sf = Spikformer(DE) (flif-v1-ett-m1).
  F1 dht - pop (main question)   F2 dht - dh (effect of the init)   F3 dht - sf   F4 dht - tl
Rules: summarize_nswap.compare (ETT, both reported): R = mean pairwise MSE ratio - 1; 'better' if R <= -1 % and >= 8 / 12 lower,
'worse' if R >= +1 % and >= 8 / 12 higher, else 'no clear difference'; adoption bar: 4-cell mean MSE and MAE both lower by >= 0.001 and
energy (syops) <= 1.5x.
Firing (G, from each run's log/neuron_energy.csv, test pass): a run 'carries the input' if the DH input layer and DH layer 0 both fire
(rate > 0); G holds if >= 10 / 12 runs carry the input. The readout input-dependence check (check_dhtau_silent.py) runs after this.
Reproduction gate: suite flif-v1-ett-dhtau-repro = rd_dh_memd official init ETTh1 H96 seed 42; every field equal to the stored
flif-v1-ett-nswap row except time_s / sha / dir.
usage (forecasting folder): python summarize_dhtau.py [--root <nsmt_flif_v1>] [--repro-only]
  -> results/flif-v1-dhtau-summary.md / -decision.json
"""
import argparse
import csv
import json
import math
import os
import statistics as st

import summarize_nswap as S

HERE = os.path.dirname(os.path.abspath(__file__))
SU, SUR = 'flif-v1-ett-dhtau', 'flif-v1-ett-dhtau-repro'
COND = 'rd_dh_memd'
LAYERS = ('encoding_neo.layer', 'time_block.Mem.0', 'time_block.Mem.1')
G_NEED = 10
COMPARISONS = [('F1', 'dht', 'pop'), ('F2', 'dht', 'dh'), ('F3', 'dht', 'sf'), ('F4', 'dht', 'tl')]
NAMES = dict(S.NAMES, dht='DH-SNN Neocortex, tau init matched (taum)', dh='DH-SNN Neocortex, official init')


def repro(root, stored):
    rows = S.read(root, 'ett', SUR)
    want = ('ETTh1', '96', '42')
    if len(rows) != 1 or rows[0]['cond'] != COND or S.key('ett', rows[0]) != want or 'dhtau' in rows[0] or 'dhlr' in rows[0]:
        S.stop(f'{SUR}: expected one official {COND} row {want}, got {[(d["cond"], S.key("ett", d), d.get("dhtau")) for d in rows]}')
    d, s = rows[0], stored[want]
    diff = sorted(k for k in set(d) | set(s) if k not in ('time_s', 'sha', 'dir') and d.get(k) != s.get(k))
    if diff:
        S.stop(f'reproduction {SUR} differs from the stored run in {diff}: ' + '; '.join(f'{k} {s.get(k)} -> {d.get(k)}' for k in diff[:6]))
    return d['sha']


def firing(d):
    p = os.path.join(d['dir'], 'log', 'neuron_energy.csv')
    neo = {r['module']: float(r['rho']) for r in csv.DictReader(open(p)) if r['path'] == 'neo'}
    if sorted(neo) != sorted(LAYERS) or not all(math.isfinite(v) for v in neo.values()):
        S.stop(f'{p}: Neocortex layers {sorted(neo)}')
    return [neo[k] for k in LAYERS]


def load(root):
    M, sha_old = S.load(root)
    rows = S.read(root, 'ett', SU)
    for d in rows:
        S.ett_setting(d, SU)
        if d['cond'] != COND or d.get('patch') != '32' or d.get('dhtau') != 'taum' or 'dhlr' in d or 'taulr' in d:
            S.stop(f'{SU}: unexpected row {d["cond"]} patch {d.get("patch")} dhtau {d.get("dhtau")} dhlr {d.get("dhlr")} taulr {d.get("taulr")}')
    if len(rows) != 12:
        S.stop(f'{SU} has {len(rows)} rows, expected 12')
    g = S.pick('ett', rows, 'ETT dht', lambda d: True)
    sha_r = repro(root, M[('ett', 'dh', 'p32')])
    shas = {d['sha'] for d in rows} | {sha_r}
    if len(shas) != 1:
        S.stop(f'code shas {sorted(shas)} in {SU} / {SUR}')
    out = {'dht': g}
    for m in ('pop', 'dh', 'sf', 'tl'):
        out[m] = M[('ett', m, 'p32')]
    return out, shas.pop(), sha_old


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--repro-only', action='store_true')
    a = ap.parse_args(argv)
    if a.repro_only:
        M, _ = S.load(a.root)
        print(f'reproduction gate PASS ({SUR} = stored flif-v1-ett-nswap row, sha {repro(a.root, M[("ett", "dh", "p32")])})')
        return
    G, sha, sha_old = load(a.root)
    fire = {k: firing(d) for k, d in G['dht'].items()}
    carry = sum(r[0] > 0 and r[1] > 0 for r in fire.values())
    fire_old = {k: firing(d) for k, d in G['dh'].items()}
    carry_old = sum(r[0] > 0 and r[1] > 0 for r in fire_old.values())
    dec = dict(code_sha=sha, comparator_sha=sha_old, G=dict(carry=carry, n=12, need=G_NEED, holds=carry >= G_NEED, official_carry=carry_old))
    L = [f'# dhtau: ETT DH-SNN Neocortex with time constants matched to the token count (code {sha}; comparators {sha_old})', '',
         '## G: does the DH Neocortex carry the input? (test pass, rate % per layer: input / layer 0 / layer 1; seeds 42 / 7 / 2026)', '',
         '| cell | tau init matched (taum) | official init (nswap) |', '|---|---|---|']
    for ds, pl in S.ETT_CELLS:
        f = lambda F: ' ; '.join('/'.join(f'{100 * x:.2f}' for x in F[(ds, pl, s)]) for s in S.SEEDS)
        L.append(f'| {ds} H{pl} | {f(fire)} | {f(fire_old)} |')
    L += ['', f'runs whose input layer and layer 0 both fire: taum {carry} / 12, official {carry_old} / 12 -> G '
              f'{"holds" if carry >= G_NEED else "does not hold"} (need >= {G_NEED} / 12)', '', '## Decisions (both verdicts)', '']
    for name, A, B in COMPARISONS:
        c = S.compare('ett', G[A], G[B])
        dec[name] = dict(A=A, B=B, **c)
        L.append(f'- {name} {NAMES[A]} - {NAMES[B]}: {S.fmt("ett", c)}')
    L += ['', '## 4-cell means', '', '| model | MSE | MAE | energy uJ (syops) | rho_neo % |', '|---|---|---|---|---|']
    for m in ('dht', 'dh', 'pop', 'tl', 'sf'):
        g = G[m]
        vals = [d.get('rho_neo') for d in g.values()]                     # Spikformer(DE) rows: rho_neo=None (no Neocortex)
        rho = st.mean(float(v) for v in vals) if all(v not in (None, 'None') for v in vals) else float('nan')
        L.append(f"| {NAMES[m]} | {S.cmean('ett', g, 'mse'):.5f} | {S.cmean('ett', g, 'mae'):.5f} | {S.cmean('ett', g, 'syn_energy_uJ'):.3f} | "
                 f"{100 * rho:.3f} |")
    out = os.path.join(a.root, 'forecasting', 'results')                  # the root's own results folder (tests use a scratch root)
    open(os.path.join(out, 'flif-v1-dhtau-summary.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dec, open(os.path.join(out, 'flif-v1-dhtau-decision.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
