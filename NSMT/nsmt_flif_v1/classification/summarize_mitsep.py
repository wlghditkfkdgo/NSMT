"""MODI 2026-12-11 (user 12-11 "1. MIT-BIH 에 대해서 dropout 0.1과 weighte decay를 각각 적용한 실험을 진행해줘."; pre-registered in
docs/MODI_PROJECT_LOG.md 2026-12-11): head dropout and head weight decay applied SEPARATELY to pop LIF (나) (rd_pop_lif_memd) on
MIT-BIH, patch 32 / stride 16 (11 tokens), lr 0.01, 30 epochs cosine, batch 512, seeds 42 / 7 / 2026 (the stored base protocol).
The 12-10 mitwd stage 1 applied them together: (A05) head wd 0.5 + dropout 0.1 -0.55 %p (worse), (A1) wd 1 + dropout 0.1 -0.39 %p.

New suites (classification/results/<suite>/raw.txt):
  flif-v1-mitbih-mitsep-repro  gate G3: rd_pop_lif_memd seed 42, patch 32, no regularisation, new code -> every field shared with the
                               stored flif-v1-mitbih-rd row is the same string except time_s / sha / dir
  flif-v1-mitbih-d01   (D)   DROP=0.1 only   (head dropout 0.1 on the pooled feature in front of the head)
  flif-v1-mitbih-w05   (W05) HWD=0.5 only    (weight decay 0.5 on the head weight only)
  flif-v1-mitbih-w1    (W1)  HWD=1 only
Stored references: base flif-v1-mitbih-rd (sha ebcf18399); (A05) flif-v1-mitbih-w05d01, (A1) flif-v1-mitbih-w1d01 (sha ef5ac6bc6,
run folders in the mitwd worktree). Loading = summarize_mitreg.load_arm / summarize_mitwd.load_ref (fail closed: no SKIP, cond, seeds
once, one sha shared with the gate, lr 0.01, val 0, pe 0, wdx 1, epochs = epochs_run = 30, hwd / hdrop / patch / stride exactly as
the arm, finite values, run folder checks). Report column: hippocampus input LIF firing (summarize_mitwd.emb_rho).
Verdicts (both readings always; d = X - Y in macro-F1 %p, paired by seed): "better" if mean d >= +0.5 %p and d > 0 in >= 2 / 3, "worse"
the mirror, else "no clear difference"; bar: mean d >= +0.1 %p and energy (syn_energy_uJ mean) <= 1.5x.
  S1 (D) - base, S2 (W05) - base, S3 (W1) - base.
  report: (A05) - (W05) (dropout added to wd 0.5), (A05) - (D) (wd 0.5 added to dropout), (A1) - (W1), (A1) - (D), (W1) - (W05);
  interaction per seed I = (A) - (D) - (W) + base (0 = the two effects add up).
usage (classification folder): python summarize_mitsep.py [--root <nsmt_flif_v1 folder>] | --gate-only
"""
import argparse
import json
import os
import statistics as st
import sys

import summarize_mitreg as SM
import summarize_mitwd as SW
from summarize_mitreg import SEEDS, Stop, stop

HERE = os.path.dirname(os.path.abspath(__file__))
NONE4 = SW.NONE4
ARMS = {   # suite, RESULT fields (None = must be absent), run-folder tag suffix
    'D': ('flif-v1-mitbih-d01', {'hwd': None, 'hdrop': '0.1', 'patch': None, 'stride': None}, '_hdo0.1'),
    'W05': ('flif-v1-mitbih-w05', {'hwd': '0.5', 'hdrop': None, 'patch': None, 'stride': None}, '_hwd0.5'),
    'W1': ('flif-v1-mitbih-w1', {'hwd': '1', 'hdrop': None, 'patch': None, 'stride': None}, '_hwd1'),
}
GATE = ('flif-v1-mitbih-mitsep-repro', NONE4, '')
REFS = {
    'A05': ('flif-v1-mitbih-w05d01', {'hwd': '0.5', 'hdrop': '0.1', 'patch': None, 'stride': None}, 'ef5ac6bc6'),
    'A1': ('flif-v1-mitbih-w1d01', {'hwd': '1', 'hdrop': '0.1', 'patch': None, 'stride': None}, 'ef5ac6bc6'),
}
NAMES = {'base': 'base: no head regularisation (stored 11-28)',
         'D': '(D) head dropout 0.1 only',
         'W05': '(W05) head wd 0.5 only',
         'W1': '(W1) head wd 1 only',
         'A05': '(A05) head wd 0.5 + dropout 0.1 (stored 12-10)',
         'A1': '(A1) head wd 1 + dropout 0.1 (stored 12-10)'}


def gate(root):
    seen = set()
    g = SM.load_arm(root, GATE[0], GATE[1], GATE[2], seen, seeds=('42',))
    b = SW.load_base(root)
    ok, msg = SM.same_fields(g['42'], b['42'])
    if not ok:
        stop(f'GATE FAIL: {msg}')
    return dict(fields=msg, sha=g['42']['sha'], stored_sha=b['42']['sha'], dir=g['42']['dir'])


def interaction(A, D, W, B):
    return [100 * (float(A[s]['f1']) - float(D[s]['f1']) - float(W[s]['f1']) + float(B[s]['f1'])) for s in SEEDS]


def build(root):
    G = gate(root)
    seen = set()
    M = {'base': SW.load_base(root)}
    for k, (suite, want, sha) in REFS.items():
        M[k] = SW.load_ref(root, suite, want, sha)
    for a, (suite, want, suf) in ARMS.items():
        M[a] = SM.load_arm(root, suite, want, suf, seen)
    shas = {M[a]['42']['sha'] for a in ARMS} | {G['sha']}
    if len(shas) != 1:
        stop(f'new suites and the gate do not share one code sha: {sorted(shas)}')
    V = {'S1 (D) - base': SM.verdict(M['D'], M['base']),
         'S2 (W05) - base': SM.verdict(M['W05'], M['base']),
         'S3 (W1) - base': SM.verdict(M['W1'], M['base']),
         'report (A05) - (W05)': SM.verdict(M['A05'], M['W05']),
         'report (A05) - (D)': SM.verdict(M['A05'], M['D']),
         'report (A1) - (W1)': SM.verdict(M['A1'], M['W1']),
         'report (A1) - (D)': SM.verdict(M['A1'], M['D']),
         'report (W1) - (W05)': SM.verdict(M['W1'], M['W05'])}
    I = {'I05 = (A05) - (D) - (W05) + base': interaction(M['A05'], M['D'], M['W05'], M['base']),
         'I1 = (A1) - (D) - (W1) + base': interaction(M['A1'], M['D'], M['W1'], M['base'])}
    keys = ('base', 'D', 'W05', 'W1', 'A05', 'A1')
    E = {k: {s: SW.emb_rho(M[k][s], f'{k} seed {s}') for s in SEEDS} for k in keys}
    return dict(G=G, M=M, V=V, I=I, E=E, sha=G['sha'], keys=keys)


def md(B):
    M, V, E = B['M'], B['V'], B['E']
    L = [f'# MIT-BIH head dropout and head weight decay applied separately: pop LIF (나) (rd_pop_lif_memd), patch 32 '
         f'(generated by summarize_mitsep.py; new suites at sha {B["sha"]})', '',
         'lr 0.01, 30 epochs cosine, batch 512, seeds 42 / 7 / 2026 (columns in this order). Values in %; cell = mean (42 / 7 / 2026).', '',
         f'Gate G3 (rd_pop_lif_memd seed 42, patch 32, no regularisation, new code) vs stored {SM.BASE} (sha {B["G"]["stored_sha"]}): '
         f'PASS, {B["G"]["fields"]} (time_s / sha / dir not compared).', '',
         '## Verdicts (d = X - Y in macro-F1 %p, paired by seed)', '',
         '| comparison | mean d | d per seed (42 / 7 / 2026) | d > 0 / d < 0 | clear difference (±0.5 %p, 2 / 3) | energy X / Y | bar (+0.1 %p, <= 1.5x) |',
         '|---|---|---|---|---|---|---|']
    for k, v in V.items():
        L.append(f"| {k} | {v['mean_d']:+.2f} | " + ' / '.join(f'{x:+.2f}' for x in v['d'])
                 + f" | {v['pos']} / {v['neg']} | {v['verdict']} | {v['energy_x']:.3f}x | {v['bar']} |")
    L += ['', '## Interaction (report; 0 = the separate effects add up)', '', '| quantity | mean (%p) | per seed (42 / 7 / 2026) |', '|---|---|---|']
    for k, v in B['I'].items():
        L.append(f'| {k} | {st.mean(v):+.2f} | ' + ' / '.join(f'{x:+.2f}' for x in v) + ' |')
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
    ap.add_argument('--gate-only', action='store_true')
    a = ap.parse_args()
    try:
        if a.gate_only:
            g = gate(a.root)
            print(f"GATE PASS: {g['fields']} (stored sha {g['stored_sha']}, new sha {g['sha']})")
            return
        B = build(a.root)
        L = md(B)
        res = os.path.join(a.root, 'classification', 'results')
        open(os.path.join(res, 'flif-v1-mitbih-mitsep-summary.md'), 'w').write('\n'.join(L) + '\n')
        js = dict(sha=B['sha'], gate=B['G'], verdicts=B['V'], interaction=B['I'], emb_lif_rho=B['E'],
                  cells={k: {s: {f: B['M'][k][s][f] for f in ('f1', 'overall_acc', 'syn_energy_uJ', 'rho_neo', 'rho_hippo', 'time_s', 'sha', 'dir')
                                 if f in B['M'][k][s]} for s in SEEDS} for k in B['M']})
        json.dump(js, open(os.path.join(res, 'flif-v1-mitbih-mitsep-decision.json'), 'w'), indent=1)
        print('\n'.join(L))
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
