"""MODI 2026-12-10 (user 12-10 "1. 세기를 맞춰서 regularization을 해보자. MIT-BIH에서 head wd 0.5-1+dropout 0.1로 돌려보자.
- 이것도 (A) reg 만 적용 -> (A)+(B)=(C) patch 조정까지 적용 순으로 진행"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-10).
pop LIF (나) (rd_pop_lif_memd) on MIT-BIH, lr 0.01, 30 epochs cosine, seeds 42 / 7 / 2026, the stored base protocol otherwise.
Head weight decay matched to the ETT per-step strength (AdamW shrinks a weight by lr x wd per step: ETT wd 10 at lr 5e-4 / 1e-3 =
0.005 / 0.01; MIT-BIH peak lr 0.00905 -> wd 0.5 / 1 = 0.0045 / 0.009), head dropout 0.1 as in the ETT recipe.

New suites (classification/results/<suite>/raw.txt):
  flif-v1-mitbih-mitwd-repro   gate G2: rd_pop_lif_memd seed 42, patch 32, no recipe, new code -> every field shared with the stored
                               flif-v1-mitbih-rd row is the same string except time_s / sha / dir
  stage 1  flif-v1-mitbih-w05d01    (A05) HWD=0.5 DROP=0.1, patch 32        flif-v1-mitbih-w1d01    (A1) HWD=1 DROP=0.1, patch 32
  stage 2  flif-v1-mitbih-p8w05d01  (C05) PATCH=8 HWD=0.5 DROP=0.1         flif-v1-mitbih-p8w1d01  (C1) PATCH=8 HWD=1 DROP=0.1
Stored references (raw.txt fields and sha checked; their run folders live in other checkouts): base flif-v1-mitbih-rd (sha
ebcf18399), (A10) flif-v1-mitbih-hd01, (B) flif-v1-mitbih-p8, (C10) flif-v1-mitbih-p8hd01 (all three sha 6d891801d).
Fail-closed loading of the new suites = summarize_mitreg.load_arm (no SKIP; cond; seeds once; one sha shared with the gate; lr 0.01,
val 0, pe 0, wdx 1, epochs = epochs_run = 30; hwd / hdrop / patch / stride exactly as the arm; finite values, f1 in (0, 1]; run
folder checks). Report column: the hippocampus input LIF firing (encoding.emb_lif rho in <run>/log/neuron_energy.csv; every run's
file must exist and hold that row).
Verdicts (both readings always reported; d = X - Y in macro-F1 %p, paired by seed): "better" if mean d >= +0.5 %p and d > 0 in
>= 2 / 3 seeds, "worse" the mirror, else "no clear difference"; bar: mean d >= +0.1 %p and energy (syn_energy_uJ mean) <= 1.5x.
  stage 1: R4 (A05) - base, R5 (A1) - base; report: (A05) - (A10), (A1) - (A10), (A1) - (A05).
  stage 2: R6 (C05) - base, R7 (C1) - base; report: (C05) - (B), (C1) - (B), (C05) - (C10), (C1) - (C10), (C05) - (A05), (C1) - (A1).
usage (classification folder): python summarize_mitwd.py --stage 1|2 [--root <nsmt_flif_v1 folder>] | --gate-only
"""
import argparse
import csv
import json
import math
import os
import statistics as st
import sys

import summarize_mitreg as SM
from summarize_mitreg import SEEDS, COND, Stop, stop

HERE = os.path.dirname(os.path.abspath(__file__))
NONE4 = {'hwd': None, 'hdrop': None, 'patch': None, 'stride': None}
ARMS = {   # suite, RESULT fields (None = must be absent), run-folder tag suffix
    'A05': ('flif-v1-mitbih-w05d01', {'hwd': '0.5', 'hdrop': '0.1', 'patch': None, 'stride': None}, '_hwd0.5_hdo0.1'),
    'A1': ('flif-v1-mitbih-w1d01', {'hwd': '1', 'hdrop': '0.1', 'patch': None, 'stride': None}, '_hwd1_hdo0.1'),
    'C05': ('flif-v1-mitbih-p8w05d01', {'hwd': '0.5', 'hdrop': '0.1', 'patch': '8', 'stride': None}, '_p8_hwd0.5_hdo0.1'),
    'C1': ('flif-v1-mitbih-p8w1d01', {'hwd': '1', 'hdrop': '0.1', 'patch': '8', 'stride': None}, '_p8_hwd1_hdo0.1'),
}
STAGE_ARMS = {'1': ('A05', 'A1'), '2': ('A05', 'A1', 'C05', 'C1')}
GATE = ('flif-v1-mitbih-mitwd-repro', NONE4, '')
REFS = {   # stored references: suite, fields, sha
    'A10': ('flif-v1-mitbih-hd01', {'hwd': '10', 'hdrop': '0.1', 'patch': None, 'stride': None}, '6d891801d'),
    'B': ('flif-v1-mitbih-p8', {'hwd': None, 'hdrop': None, 'patch': '8', 'stride': None}, '6d891801d'),
    'C10': ('flif-v1-mitbih-p8hd01', {'hwd': '10', 'hdrop': '0.1', 'patch': '8', 'stride': None}, '6d891801d'),
}
BASE_SHA = 'ebcf18399'
NAMES = {'base': 'base: patch 32 / stride 16 (11 tokens), no head regularisation (stored 11-28)',
         'A10': '(A10) head wd 10 + dropout 0.1, patch 32 (stored 12-10)',
         'B': '(B) patch 8 / stride 4 (46 tokens), no head regularisation (stored 12-10)',
         'C10': '(C10) patch 8 + head wd 10 + dropout 0.1 (stored 12-10)',
         'A05': '(A05) head wd 0.5 + dropout 0.1, patch 32',
         'A1': '(A1) head wd 1 + dropout 0.1, patch 32',
         'C05': '(C05) patch 8 + head wd 0.5 + dropout 0.1',
         'C1': '(C1) patch 8 + head wd 1 + dropout 0.1'}


def load_ref(root, suite, want, sha):
    """A stored suite: rows of cond rd_pop_lif_memd with exactly these fields, seeds 42 / 7 / 2026 once, one sha = sha, lr 0.01,
    val 0, pe 0, wdx 1, epochs = epochs_run = 30, finite values (the run folder is not required to be under root)."""
    out = {}
    for d in SM.parse(os.path.join(root, 'classification', 'results', suite, 'raw.txt')):
        where = f'{suite} seed {d.get("seed")}'
        if d.get('cond') != COND or d.get('seed') not in SEEDS:
            stop(f'{where}: unexpected row (cond {d.get("cond")})')
        if d['seed'] in out:
            stop(f'{where}: duplicate seed')
        for k, v in (('lr', '0.01'), ('val', '0'), ('pe', '0'), ('wdx', '1'), ('epochs', '30'), ('epochs_run', '30'),
                     ('dataset', 'MITBIH'), ('sha', sha)):
            if d.get(k) != v:
                stop(f'{where}: {k}={d.get(k)} (want {v})')
        for k, v in want.items():
            if (v is None and k in d) or (v is not None and d.get(k) != v):
                stop(f'{where}: {k}={d.get(k)} (want {v})')
        for k in ('f1', 'overall_acc', 'syn_energy_uJ', 'rho_neo', 'rho_hippo', 'time_s') + tuple(f'f1_{i}' for i in range(5)):
            SM.fnum(d, k, where)
        out[d['seed']] = d
    if set(out) != set(SEEDS):
        stop(f'{suite}: seeds {sorted(out)} (want {list(SEEDS)})')
    return out


def load_base(root):
    b = SM.load_stored(root, SM.BASE)
    for s in SEEDS:
        if b[s].get('sha') != BASE_SHA:
            stop(f'{SM.BASE} seed {s}: sha {b[s].get("sha")} (want {BASE_SHA})')
        for k in ('overall_acc', 'rho_neo', 'rho_hippo', 'time_s') + tuple(f'f1_{i}' for i in range(5)):
            SM.fnum(b[s], k, f'{SM.BASE} seed {s}')
    return b


def emb_rho(d, where):
    p = os.path.join(d['dir'], 'log', 'neuron_energy.csv')
    if not os.path.isfile(p):
        stop(f'{where}: no {p}')
    rows = [r for r in csv.DictReader(open(p)) if r.get('module') == 'encoding.emb_lif.neuron']
    if len(rows) != 1:
        stop(f'{where}: {len(rows)} encoding.emb_lif.neuron rows in {p}')
    v = float(rows[0]['rho'])
    if not (math.isfinite(v) and 0 <= v <= 1):
        stop(f'{where}: encoding.emb_lif rho {v}')
    return v


def gate(root):
    seen = set()
    g = SM.load_arm(root, GATE[0], GATE[1], GATE[2], seen, seeds=('42',))
    b = load_base(root)
    ok, msg = SM.same_fields(g['42'], b['42'])
    if not ok:
        stop(f'GATE FAIL: {msg}')
    return dict(fields=msg, sha=g['42']['sha'], stored_sha=b['42']['sha'], dir=g['42']['dir'])


def build(root, stage):
    G = gate(root)
    seen = set()
    M = {'base': load_base(root)}
    for k, (suite, want, sha) in REFS.items():
        M[k] = load_ref(root, suite, want, sha)
    arms = STAGE_ARMS[stage]
    for a in arms:
        suite, want, suf = ARMS[a]
        M[a] = SM.load_arm(root, suite, want, suf, seen)
    shas = {M[a]['42']['sha'] for a in arms} | {G['sha']}
    if len(shas) != 1:
        stop(f'new suites and the gate do not share one code sha: {sorted(shas)}')
    V = {'R4 (A05) - base': SM.verdict(M['A05'], M['base']), 'R5 (A1) - base': SM.verdict(M['A1'], M['base'])}
    if stage == '2':
        V['R6 (C05) - base'] = SM.verdict(M['C05'], M['base'])
        V['R7 (C1) - base'] = SM.verdict(M['C1'], M['base'])
    V['report (A05) - (A10)'] = SM.verdict(M['A05'], M['A10'])
    V['report (A1) - (A10)'] = SM.verdict(M['A1'], M['A10'])
    V['report (A1) - (A05)'] = SM.verdict(M['A1'], M['A05'])
    if stage == '2':
        for c, a in (('C05', 'A05'), ('C1', 'A1')):
            V[f'report ({c}) - (B)'] = SM.verdict(M[c], M['B'])
            V[f'report ({c}) - (C10)'] = SM.verdict(M[c], M['C10'])
            V[f'report ({c}) - ({a})'] = SM.verdict(M[c], M[a])
    keys = ('base', 'A10', 'B', 'C10') + arms
    E = {k: {s: emb_rho(M[k][s], f'{k} seed {s}') for s in SEEDS} for k in keys}
    return dict(G=G, M=M, V=V, E=E, sha=G['sha'], keys=keys)


def md(B, stage):
    M, V, E = B['M'], B['V'], B['E']
    L = [f'# MIT-BIH head regularisation at the ETT per-step strength: pop LIF (나) (rd_pop_lif_memd), stage {stage} '
         f'(generated by summarize_mitwd.py; new suites at sha {B["sha"]})', '',
         'lr 0.01, 30 epochs cosine, batch 512, seeds 42 / 7 / 2026 (columns in this order). Values in %; cell = mean (42 / 7 / 2026).', '',
         f'Gate G2 (rd_pop_lif_memd seed 42, patch 32, no recipe, new code) vs stored {SM.BASE} (sha {B["G"]["stored_sha"]}): PASS, '
         f'{B["G"]["fields"]} (time_s / sha / dir not compared).', '',
         '## Verdicts (d = X - Y in macro-F1 %p, paired by seed)', '',
         '| comparison | mean d | d per seed (42 / 7 / 2026) | d > 0 / d < 0 | clear difference (±0.5 %p, 2 / 3) | energy X / Y | bar (+0.1 %p, <= 1.5x) |',
         '|---|---|---|---|---|---|---|']
    for k, v in V.items():
        L.append(f"| {k} | {v['mean_d']:+.2f} | " + ' / '.join(f'{x:+.2f}' for x in v['d'])
                 + f" | {v['pos']} / {v['neg']} | {v['verdict']} | {v['energy_x']:.3f}x | {v['bar']} |")
    L += ['', '## Cells', '', '| model | macro-F1 | accuracy | energy (uJ) | rho_neo | rho_hippo | hippocampus input LIF rho | time (s) |',
          '|---|---|---|---|---|---|---|---|']
    for k in B['keys']:
        r = M[k]
        e = [E[k][s] for s in SEEDS]
        L.append(f"| {NAMES[k]} | {SM.cell(r, 'f1')} | {SM.cell(r, 'overall_acc')} | {SM.cell(r, 'syn_energy_uJ', 1)} | "
                 f"{SM.cell(r, 'rho_neo', 1, '{:.4f}')} | {SM.cell(r, 'rho_hippo', 1, '{:.4f}')} | "
                 f"{st.mean(e):.4f} (" + ' / '.join(f'{x:.4f}' for x in e) + f") | {SM.cell(r, 'time_s', 1, '{:.0f}')} |")
    L += ['', '## Per-class F1 (N / S / V / F / Q; mean of 3 seeds)', '', '| model | ' + ' | '.join(SM.CLS) + ' |', '|---|---|---|---|---|---|']
    for k in B['keys']:
        L.append(f'| {NAMES[k]} | ' + ' | '.join(f"{100 * st.mean(float(M[k][s][f'f1_{i}']) for s in SEEDS):.2f}" for i in range(5)) + ' |')
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--stage', choices=('1', '2'))
    ap.add_argument('--gate-only', action='store_true')
    a = ap.parse_args()
    try:
        if a.gate_only:
            g = gate(a.root)
            print(f"GATE PASS: {g['fields']} (stored sha {g['stored_sha']}, new sha {g['sha']})")
            return
        if a.stage is None:
            stop('--stage 1 | 2 (or --gate-only)')
        B = build(a.root, a.stage)
        L = md(B, a.stage)
        res = os.path.join(a.root, 'classification', 'results')
        name = f'flif-v1-mitbih-mitwd-s{a.stage}'
        open(os.path.join(res, f'{name}-summary.md'), 'w').write('\n'.join(L) + '\n')
        js = dict(sha=B['sha'], gate=B['G'], verdicts=B['V'], emb_lif_rho=B['E'],
                  cells={k: {s: {f: B['M'][k][s][f] for f in ('f1', 'overall_acc', 'syn_energy_uJ', 'rho_neo', 'rho_hippo', 'time_s', 'sha', 'dir')
                                 if f in B['M'][k][s]} for s in SEEDS} for k in B['M']})
        json.dump(js, open(os.path.join(res, f'{name}-decision.json'), 'w'), indent=1)
        print('\n'.join(L))
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
