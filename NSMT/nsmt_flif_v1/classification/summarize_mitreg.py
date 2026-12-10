"""MODI 2026-12-10 (user 12-10 "MIT-BIH에서 ... 우선 ETT 설정 대로 조정해보고 실험 결과를 분석해보자. (A) regularization 적용 후 실험
(B) patch 8/ slide 4 실험 (C) (A)와 (B)의 결과를 확인한 뒤에 (A)+(B) 착수"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-10).
pop LIF (나) (rd_pop_lif_memd) on MIT-BIH, lr 0.01, 30 epochs cosine, seeds 42 / 7 / 2026, the stored base protocol otherwise.

Suites (classification/results/<suite>/raw.txt):
  flif-v1-mitbih-mitreg-repro  gate G1: rd_pop_lif_memd seed 42, patch 32, no recipe, new code -> every field shared with the stored
                               flif-v1-mitbih-rd row is the same string except time_s / sha / dir
  flif-v1-mitbih-hd01          (A) HWD=10 DROP=0.1 (head weight decay 10 on head.weight, dropout 0.1 on the pooled feature), patch 32
  flif-v1-mitbih-p8            (B) PATCH=8 (stride 4 = patch / 2, the runner default; 46 tokens), no recipe
  flif-v1-mitbih-p8hd01        (C) PATCH=8 HWD=10 DROP=0.1 (part c only, after A / B are logged)
  stored: flif-v1-mitbih-rd (base, sha ebcf18399), flif-v1-mitbih-nswap (patch 8 / 16 rows of 12-02, sha e39f0d32d; report only).
Fail-closed loading: no SKIP line; cond rd_pop_lif_memd only; seeds 42 / 7 / 2026 exactly once; one sha per new suite and the gate's
sha; lr 0.01, val 0, pe 0, wdx 1, epochs = epochs_run = 30; hwd / hdrop / patch / stride exactly as the arm; f1 / overall_acc /
syn_energy_uJ finite and f1 in (0, 1]; run folder absolute, normalised, no symbolic link, inside <log>/<suite>/MITBIH/, tag
rd_pop_lif_memd_lr0.01_v0_wdx<arm suffix>+seed<s>+, on disk, all folders pairwise different on disk (device, inode).
Verdicts (both readings always reported; d = A - B in macro-F1 %p, paired by seed):
  "better" if mean d >= +0.5 %p and d > 0 in >= 2 / 3 seeds, "worse" the mirror, else "no clear difference"; bar: mean d >= +0.1 %p
  and energy (syn_energy_uJ mean of the 3 runs) <= 1.5x.
  part ab: R1 (A) - base, R2 (B) - base; report: B (new) vs stored 12-02 patch-8 rows (field identity), accuracy, per-class F1,
  energy, firing, time.  part c: R3 (C) - base; report: (C) - (A), (C) - (B).
usage (classification folder): python summarize_mitreg.py --part ab|c [--root <nsmt_flif_v1 folder>] | --gate-only
"""
import argparse
import json
import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ('42', '7', '2026')
COND = 'rd_pop_lif_memd'
ARMS = {   # suite, RESULT fields that must be present with these values (absent = must be absent), tag suffix
    'A': ('flif-v1-mitbih-hd01', {'hwd': '10', 'hdrop': '0.1', 'patch': None, 'stride': None}, '_hwd10_hdo0.1'),
    'B': ('flif-v1-mitbih-p8', {'hwd': None, 'hdrop': None, 'patch': '8', 'stride': None}, '_p8'),
    'C': ('flif-v1-mitbih-p8hd01', {'hwd': '10', 'hdrop': '0.1', 'patch': '8', 'stride': None}, '_p8_hwd10_hdo0.1'),
}
GATE = ('flif-v1-mitbih-mitreg-repro', {'hwd': None, 'hdrop': None, 'patch': None, 'stride': None}, '')
BASE = 'flif-v1-mitbih-rd'
NSWAP = 'flif-v1-mitbih-nswap'
NAMES = {'base': 'pop LIF (나), patch 32 / stride 16 (11 tokens), no head regularisation (stored 11-28)',
         'A': '(A) + head wd 10 + head dropout 0.1, patch 32 / stride 16',
         'B': '(B) patch 8 / stride 4 (46 tokens), no head regularisation',
         'C': '(C) patch 8 / stride 4 + head wd 10 + head dropout 0.1'}
SKIPF = ('time_s', 'sha', 'dir')
CLS = ('N', 'S', 'V', 'F', 'Q')


class Stop(Exception):
    pass


def stop(msg):
    raise Stop(msg)


def parse(path):
    if not os.path.isfile(path):
        stop(f'missing {path}')
    rows = []
    for ln in open(path):
        if not ln.strip():
            continue
        if ln.startswith('SKIP'):
            stop(f'{path}: SKIP line: {ln.strip()[:120]}')
        if not ln.startswith('RESULT'):
            stop(f'{path}: unexpected line: {ln.strip()[:120]}')
        rows.append(dict(re.findall(r'(\S+)=(\S+)', ln)))
    return rows


def fnum(d, k, where):
    if k not in d:
        stop(f'{where}: no {k}')
    try:
        v = float(d[k])
    except ValueError:
        stop(f'{where}: {k}={d[k]} not a number')
    if not math.isfinite(v):
        stop(f'{where}: {k}={d[k]} not finite')
    return v


def check_dir(d, suite, seed, suffix, root, seen):
    p = d.get('dir', '')
    where = f'{suite} seed {seed}'
    if not p or not os.path.isabs(p) or os.path.normpath(p) != p:
        stop(f'{where}: run folder not an absolute normalised path: {p}')
    if os.path.realpath(p) != p:
        stop(f'{where}: run folder is or passes through a symbolic link: {p}')
    logroot = os.path.join(root, 'classification', 'log', suite, 'MITBIH') + os.sep
    if not p.startswith(logroot):
        stop(f'{where}: run folder outside {logroot}: {p}')
    if f'+{COND}_lr0.01_v0_wdx{suffix}+seed{seed}+' not in p or not os.path.basename(p).startswith(f'seed{seed}_'):
        stop(f'{where}: run folder without the tag {COND}_lr0.01_v0_wdx{suffix}+seed{seed}+: {p}')
    if not os.path.isdir(p):
        stop(f'{where}: run folder not on disk: {p}')
    s = os.stat(p)
    if (s.st_dev, s.st_ino) in seen:
        stop(f'{where}: run folder is the same folder on disk as another run: {p}')
    seen.add((s.st_dev, s.st_ino))


def load_arm(root, suite, want, suffix, seen, seeds=SEEDS):
    rows = parse(os.path.join(root, 'classification', 'results', suite, 'raw.txt'))
    out = {}
    for d in rows:
        where = f'{suite} seed {d.get("seed")}'
        if d.get('cond') != COND:
            stop(f'{where}: cond {d.get("cond")} (want {COND})')
        s = d.get('seed')
        if s not in seeds:
            stop(f'{where}: unexpected seed')
        if s in out:
            stop(f'{where}: duplicate seed')
        for k, v in (('lr', '0.01'), ('val', '0'), ('pe', '0'), ('wdx', '1'), ('epochs', '30'), ('epochs_run', '30'),
                     ('dataset', 'MITBIH')):
            if d.get(k) != v:
                stop(f'{where}: {k}={d.get(k)} (want {v})')
        for k, v in want.items():
            if v is None and k in d:
                stop(f'{where}: unexpected {k}={d[k]}')
            if v is not None and d.get(k) != v:
                stop(f'{where}: {k}={d.get(k)} (want {v})')
        f1 = fnum(d, 'f1', where)
        if not 0 < f1 <= 1:
            stop(f'{where}: f1={f1} outside (0, 1]')
        for k in ('overall_acc', 'syn_energy_uJ', 'rho_neo', 'rho_hippo', 'time_s') + tuple(f'f1_{i}' for i in range(5)):
            fnum(d, k, where)
        check_dir(d, suite, s, suffix, root, seen)
        out[s] = d
    if set(out) != set(seeds):
        stop(f'{suite}: seeds {sorted(out)} (want {list(seeds)})')
    shas = {d['sha'] for d in out.values()}
    if len(shas) != 1:
        stop(f'{suite}: more than one code sha {sorted(shas)}')
    return out


def load_stored(root, suite, patch=None):
    rows = parse(os.path.join(root, 'classification', 'results', suite, 'raw.txt'))
    out = {}
    for d in rows:
        if d.get('cond') != COND or d.get('patch') != patch:
            continue
        s = d.get('seed')
        if s in out:
            stop(f'{suite}: duplicate {COND} seed {s} (patch {patch})')
        if s in SEEDS:
            fnum(d, 'f1', f'{suite} seed {s}')
            fnum(d, 'syn_energy_uJ', f'{suite} seed {s}')
            out[s] = d
    if set(out) != set(SEEDS):
        stop(f'{suite}: stored {COND} (patch {patch}) seeds {sorted(out)} (want {list(SEEDS)})')
    return out


def same_fields(a, b):
    ka = {k for k in a if k not in SKIPF}
    kb = {k for k in b if k not in SKIPF}
    if ka != kb:
        return False, f'field sets differ: {sorted(ka ^ kb)}'
    diff = [k for k in sorted(ka) if a[k] != b[k]]
    return (not diff), (f'{len(ka)} fields identical' if not diff else 'differs in ' + ', '.join(f'{k} {b[k]} -> {a[k]}' for k in diff))


def gate(root):
    seen = set()
    g = load_arm(root, GATE[0], GATE[1], GATE[2], seen, seeds=('42',))
    st_ = load_stored(root, BASE)
    ok, msg = same_fields(g['42'], st_['42'])
    if not ok:
        stop(f'GATE FAIL: {msg}')
    return dict(fields=msg, sha=g['42']['sha'], stored_sha=st_['42']['sha'], dir=g['42']['dir'])


def verdict(A, B):
    d = [100 * (float(A[s]['f1']) - float(B[s]['f1'])) for s in SEEDS]
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= 0.5 and pos >= 2) else 'worse' if (m <= -0.5 and neg >= 2) else 'no clear difference'
    ea = st.mean(float(A[s]['syn_energy_uJ']) for s in SEEDS)
    eb = st.mean(float(B[s]['syn_energy_uJ']) for s in SEEDS)
    ex = ea / eb
    bar = 'pass' if (m >= 0.1 and ex <= 1.5) else 'below'
    return dict(d=d, mean_d=m, pos=pos, neg=neg, verdict=v, energy_x=ex, bar=bar)


def cell(rows, k, scale=100, fmt='{:.2f}'):
    v = [scale * float(rows[s][k]) for s in SEEDS]
    return fmt.format(st.mean(v)) + ' (' + ' / '.join(fmt.format(x) for x in v) + ')'


def build(root, part):
    G = gate(root)
    seen = set()
    M = {'base': load_stored(root, BASE)}
    arms = ('A', 'B') if part == 'ab' else ('A', 'B', 'C')
    for a in arms:
        suite, want, suf = ARMS[a]
        M[a] = load_arm(root, suite, want, suf, seen)
    shas = {M[a]['42']['sha'] for a in arms} | {G['sha']}
    if len(shas) != 1:
        stop(f'new suites and the gate do not share one code sha: {sorted(shas)}')
    V = {'R1 (A) - base': verdict(M['A'], M['base']), 'R2 (B) - base': verdict(M['B'], M['base'])}
    if part == 'c':
        V['R3 (C) - base'] = verdict(M['C'], M['base'])
        V['report (C) - (A)'] = verdict(M['C'], M['A'])
        V['report (C) - (B)'] = verdict(M['C'], M['B'])
    nsw = load_stored(root, NSWAP, patch='8')
    rep = {s: same_fields(M['B'][s], nsw[s])[1] for s in SEEDS}
    return dict(G=G, M=M, V=V, rep=rep, sha=G['sha'], arms=arms)


def md(B, part):
    M, V = B['M'], B['V']
    keys = ('base',) + B['arms']
    L = [f'# MIT-BIH with the ETT recipe: pop LIF (나) (rd_pop_lif_memd), part {part} (generated by summarize_mitreg.py; new suites at sha {B["sha"]})', '',
         'lr 0.01, 30 epochs cosine, batch 512, seeds 42 / 7 / 2026 (columns in this order). Values in %; cell = mean (42 / 7 / 2026).', '',
         f'Gate G1 (rd_pop_lif_memd seed 42, patch 32, no recipe, new code) vs stored {BASE} (sha {B["G"]["stored_sha"]}): PASS, {B["G"]["fields"]} (time_s / sha / dir not compared).', '',
         '## Verdicts (d = A - B in macro-F1 %p, paired by seed)', '',
         '| comparison | mean d | d per seed (42 / 7 / 2026) | d > 0 / d < 0 | clear difference (±0.5 %p, 2 / 3) | energy A / B | bar (+0.1 %p, <= 1.5x) |',
         '|---|---|---|---|---|---|---|']
    for k, v in V.items():
        L.append(f"| {k} | {v['mean_d']:+.2f} | " + ' / '.join(f'{x:+.2f}' for x in v['d'])
                 + f" | {v['pos']} / {v['neg']} | {v['verdict']} | {v['energy_x']:.3f}x | {v['bar']} |")
    L += ['', '## Cells', '', '| model | macro-F1 | accuracy | energy (uJ) | rho_neo | rho_hippo | time (s) |', '|---|---|---|---|---|---|---|']
    for k in keys:
        r = M[k]
        L.append(f"| {NAMES[k]} | {cell(r, 'f1')} | {cell(r, 'overall_acc')} | {cell(r, 'syn_energy_uJ', 1)} | "
                 f"{cell(r, 'rho_neo', 1, '{:.4f}')} | {cell(r, 'rho_hippo', 1, '{:.4f}')} | {cell(r, 'time_s', 1, '{:.0f}')} |")
    L += ['', '## Per-class F1 (N / S / V / F / Q; mean of 3 seeds)', '', '| model | ' + ' | '.join(CLS) + ' |', '|---|---|---|---|---|---|']
    for k in keys:
        L.append(f'| {NAMES[k]} | ' + ' | '.join(f"{100 * st.mean(float(M[k][s][f'f1_{i}']) for s in SEEDS):.2f}" for i in range(5)) + ' |')
    L += ['', f'## Report: (B) new runs vs the stored 12-02 patch-8 rows ({NSWAP}, sha e39f0d32d)', '']
    for s in SEEDS:
        L.append(f'- seed {s}: {B["rep"][s]}')
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--part', choices=('ab', 'c'))
    ap.add_argument('--gate-only', action='store_true')
    a = ap.parse_args()
    try:
        if a.gate_only:
            g = gate(a.root)
            print(f"GATE PASS: {g['fields']} (stored sha {g['stored_sha']}, new sha {g['sha']})")
            return
        if a.part is None:
            stop('--part ab | c (or --gate-only)')
        B = build(a.root, a.part)
        L = md(B, a.part)
        res = os.path.join(a.root, 'classification', 'results')
        name = 'flif-v1-mitbih-mitreg' + ('' if a.part == 'ab' else '-c')
        open(os.path.join(res, f'{name}-summary.md'), 'w').write('\n'.join(L) + '\n')
        js = dict(sha=B['sha'], gate=B['G'], verdicts=B['V'], report_b_vs_stored=B['rep'],
                  cells={k: {s: {f: B['M'][k][s][f] for f in ('f1', 'overall_acc', 'syn_energy_uJ', 'rho_neo', 'rho_hippo', 'time_s', 'sha', 'dir')
                                 if f in B['M'][k][s]} for s in SEEDS} for k in B['M']})
        json.dump(js, open(os.path.join(res, f'{name}-decision.json'), 'w'), indent=1)
        print('\n'.join(L))
    except Stop as e:
        print(f'STOP: {e}', file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
