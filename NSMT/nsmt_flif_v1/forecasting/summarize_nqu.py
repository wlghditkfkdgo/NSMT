"""MODI 2026-12-10 (user request 12-10 item 6, "Exp A: 그렇다면 Neocortex만 제거하는 ablation에서 query layer의 입력이 'memberane
potential' 혹은 'continuous emb'이어야 한다는 것이지? 이부분에 대해서도 실험을 진행해서 기존의 Neo 제거(즉, Spikformer(DE)) 실험과 어떻게
양상이 달라지는지 점검해줘."; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-10, driver scripts/nqu_driver.sh).
Four models, the same hippocampus, head and training recipe:
  F = rd_pop_lif_memd       pop LIF (나): query = q_bn(Neocortex Mem.1 soma membrane before reset)
  U = rd_pop_lif_memd_nqu   Neocortex removed, query interface kept: query = q_bn(u0), u0 = BN(emb_linear(token)) (the input current
                            the Neocortex stream starts from); no Neocortex neuron / layer runs
  M = rd_pop_lif_memd_nml   Neocortex layers kept, memory removed (every token its own 1-step sequence)
  D = spkall_lif            Spikformer(DE) without position bias (the stored "w/o Neocortex" ablation of 12-05 / 12-08)
ETT: H720, main recipe (body wd 0.06, head weights wd 10, head dropout 0.1), patch 8 / stride 4, seeds 42 / 7 / 2026, 4 datasets,
input 96 and 336. MIT-BIH: the stored protocol (patch 32 / stride 16, lr 0.01, 30 epochs, no head regularisation), seeds 42 / 7 / 2026.
  rows  F 96 flif-v1-ett-hdrop0.1; D 96 flif-v1-ett-hd01-wo96; M 96 flif-v1-ett-ordctl (ETTh1 / ETTm1, H720 rows of that cond only)
        + flif-v1-ett-nml96b (ETTh2 / ETTm2, new); U 96 flif-v1-ett-nqu96 (new); F 336 flif-v1-ett-hd01-full336 (ETTh1 / ETTm1) +
        flif-v1-ett-abl336b-full (ETTh2 / ETTm2); D 336 flif-v1-ett-hd01-wo336 + flif-v1-ett-abl336b-wo; M 336 flif-v1-ett-nml336 (new);
        U 336 flif-v1-ett-nqu336 (new). MIT-BIH: F flif-v1-mitbih-rd, D flif-v1-mitbih-r1, M flif-v1-mitbih-ctl (that cond only),
        U flif-v1-mitbih-nqu (new). Every row: recipe fields, finite numbers, the full grid, one row per cell, its run folder inside its
        suite with its model tag, on disk, no symbolic link, every folder used a different folder on disk; each new suite one sha = the
        gate sha.
  gate  (--gate-only, and again in the full run) flif-v1-ett-nqu-repro (3 rows: F / D / M input 96), flif-v1-ett-nqu-repro336 (2 rows:
        F / D input 336), flif-v1-mitbih-nqu-repro (3 rows: F / D / M), all ETTh1 H720 / MIT-BIH seed 42: each row string-identical to
        its stored row in every field except time_s / sha / dir; one sha over the 8. Otherwise STOP (nothing judged).
  ETT verdicts (R = mean pair (MSE_A / MSE_B - 1) in %; "better" R <= -1 with >= 8 of 12 pairs lower, "worse" the mirror, else "no
        clear difference"; bar: 4-dataset mean MSE and MAE both >= 0.001 lower and energy <= 1.5x; g = r(336) - r(96) per pair in %p,
        "grows" mean <= -1 with >= 8 of 12 negative, "shrinks" the mirror, else "no change"):
    N1(L) F - U   at L = 96 and 336 (what the Neocortex adds beyond its own input current as the query)
    N2(L) U - D   at L = 96 and 336 (the query interface with no Neocortex vs Spikformer(DE))
    N3(L) M - U   at L = 96 and 336 (Neocortex layers without memory vs no Neocortex)
    N4    g of F - U (336 vs 96)
    report: F - M(L), F - D(L), g of F - M, U - D, F - D; per dataset R; the split ln(F / D) = ln(F / U) + ln(U / D) (pair means of
            100 ln, exact); per-seed cells; best epochs
  MIT-BIH verdicts (macro-F1 difference in %p, "better" mean >= +0.5 with >= 2 of 3 seeds higher, "worse" the mirror, else "no clear
        difference"; bar: mean >= +0.1 %p and energy <= 1.5x): N5 F - U, N6 U - D, N7 M - U; report F - M, F - D.
usage (forecasting folder): python summarize_nqu.py [--res results] [--cls ../classification/results] [--gate-only]
  -> <res>/flif-v1-nqu-summary.md, <res>/flif-v1-nqu-decision.json (gate-only: prints, writes nothing)
"""
import argparse
import json
import math
import os
import re
import statistics as st
import sys

import summarize_hd01 as S
from summarize_hwd import num, rows, stop

HERE = os.path.dirname(os.path.abspath(__file__))
POP, WO, NML, NQU = 'rd_pop_lif_memd', 'spkall_lif', 'rd_pop_lif_memd_nml', 'rd_pop_lif_memd_nqu'
HWD, SEEDS, DSS = S.HWD, S.SEEDS, S.DSS
D1, D2 = ('ETTh1', 'ETTm1'), ('ETTh2', 'ETTm2')
K4 = [(ds, s) for ds in DSS for s in SEEDS]
GE, GE3, GM = 'flif-v1-ett-nqu-repro', 'flif-v1-ett-nqu-repro336', 'flif-v1-mitbih-nqu-repro'
NEW = dict(M336='flif-v1-ett-nml336', U336='flif-v1-ett-nqu336', M96b='flif-v1-ett-nml96b', U96='flif-v1-ett-nqu96')
NEWM = 'flif-v1-mitbih-nqu'
ST = dict(F96='flif-v1-ett-hdrop0.1', D96='flif-v1-ett-hd01-wo96', M96a='flif-v1-ett-ordctl', F336a='flif-v1-ett-hd01-full336',
          F336b='flif-v1-ett-abl336b-full', D336a='flif-v1-ett-hd01-wo336', D336b='flif-v1-ett-abl336b-wo')
STM = dict(F=('flif-v1-mitbih-rd', POP), D=('flif-v1-mitbih-r1', WO), M=('flif-v1-mitbih-ctl', NML))
SKIPF = ('time_s', 'sha', 'dir')
NAMES = dict(F='pop LIF (나) (query = q_bn(Neocortex membrane))', U='U: Neocortex removed, query = q_bn(u0)',
             M='M: Neocortex without memory (memoryless)', D='Spikformer(DE) (w/o Neocortex, stored ablation)')


# ---------------------------------------------------------------- folders
def folder(p, where, seen):
    if not p or not os.path.isabs(p) or os.path.normpath(p) != p:
        stop(f'{where}: run folder is not an absolute normalised path: {p}')
    if not os.path.isdir(p):
        stop(f'{where}: run folder missing on disk: {p}')
    if os.path.realpath(p) != p:
        stop(f'{where}: run folder is or passes through a symbolic link: {p} -> {os.path.realpath(p)}')
    s = os.stat(p)
    if (s.st_dev, s.st_ino) in seen:
        stop(f'{where}: run folder is the same folder on disk as {seen[(s.st_dev, s.st_ino)]}: {p}')
    seen[(s.st_dev, s.st_ino)] = where


# ---------------------------------------------------------------- ETT
def ett_ok(d, cond, seq):
    return S.recipe(d, cond, seq) and d.get('pl') == '720'


def load_ett(res, suite, cond, seq, dss, seen, only=False):
    """{(ds, seed): values} for `cond` at H720 / input seq; only=True: rows of other conds / horizons in the suite are skipped (a
    stored multi-condition suite), else every row must be one of ours."""
    out, shas = {}, set()
    for d in rows(res, suite):
        if only and (d.get('cond') != cond or d.get('pl') != '720'):
            continue
        where = f'{suite} {d.get("cond")} {d.get("ds")} H{d.get("pl")} seed {d.get("seed")} seq {d.get("seq_len")}'
        if not ett_ok(d, cond, seq):
            stop(f'{where}: unexpected row (cond / H720 / hwd / drop / seq_len / override / wdx / vpe / pe)')
        k = (d.get('ds'), d.get('seed'))
        if k[0] not in dss or k[1] not in SEEDS:
            stop(f'{where}: cell outside the grid')
        if k in out:
            stop(f'{where}: duplicate row')
        if f'/{suite}/{k[0]}/p720/' not in d['dir'] or f'+{cond}_hwd{HWD}+seed{k[1]}+' not in d['dir'] \
                or not d['dir'].endswith(f'_wdx_hwd{HWD}_vpe4'):
            stop(f'{where}: run folder outside the suite / without the {cond}_hwd{HWD} tag: {d["dir"]}')
        folder(d['dir'], where, seen)
        out[k] = num(d, where)
        out[k]['sha'] = d['sha']
        shas.add(d['sha'])
    want = {(ds, s) for ds in dss for s in SEEDS}
    if set(out) != want:
        stop(f'{suite} {cond}: {len(out)} / {len(want)} runs; missing {sorted(want - set(out))[:6]}')
    if len(shas) != 1:
        stop(f'{suite} {cond}: {len(shas)} code versions {sorted(shas)}')
    return out, shas.pop()


def merge(a, b, what):
    if set(a) & set(b):
        stop(f'{what}: overlapping cells')
    return {**a, **b}


def compare(A, B):
    c = S.compare(A, B, K4)
    c['need'] = math.ceil(2 * len(K4) / 3)
    return c


def gap(AL, BL, A0, B0):
    need = math.ceil(2 * len(K4) / 3)
    g = [100 * ((AL[k]['mse'] / BL[k]['mse'] - 1) - (A0[k]['mse'] / B0[k]['mse'] - 1)) for k in K4]
    m = st.mean(g)
    neg, pos = sum(x < 0 for x in g), sum(x > 0 for x in g)
    v = 'grows' if m <= -1 and neg >= need else 'shrinks' if m >= 1 and pos >= need else 'no change'
    return dict(n=len(K4), need=need, g=m, negative=neg, positive=pos, verdict=v,
                per_ds={ds: st.mean(x for x, k in zip(g, K4) if k[0] == ds) for ds in DSS})


def split(F, U, D):
    """pair means of 100 ln(MSE ratio): ln(F / D) = ln(F / U) + ln(U / D) exactly"""
    a = [100 * math.log(F[k]['mse'] / D[k]['mse']) for k in K4]
    b = [100 * math.log(F[k]['mse'] / U[k]['mse']) for k in K4]
    c = [100 * math.log(U[k]['mse'] / D[k]['mse']) for k in K4]
    return dict(FD=st.mean(a), FU=st.mean(b), UD=st.mean(c),
                per_ds={ds: dict(FD=st.mean(x for x, k in zip(a, K4) if k[0] == ds), FU=st.mean(x for x, k in zip(b, K4) if k[0] == ds),
                                 UD=st.mean(x for x, k in zip(c, K4) if k[0] == ds)) for ds in DSS})


# ---------------------------------------------------------------- MIT-BIH
def parse_cls(path):
    if not os.path.isfile(path):
        stop(f'missing {path}')
    out = []
    for ln in open(path):
        if not ln.strip():
            continue
        if ln.startswith('SKIP'):
            stop(f'{path}: SKIP line: {ln.strip()[:120]}')
        if not ln.startswith('RESULT'):
            stop(f'{path}: unexpected line: {ln.strip()[:120]}')
        out.append(dict(re.findall(r'(\S+)=(\S+)', ln)))
    return out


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


def load_cls(cls, suite, cond, seen, seeds=SEEDS, only=False):
    out = {}
    for d in parse_cls(os.path.join(cls, suite, 'raw.txt')):
        if only and (d.get('cond') != cond or any(k in d for k in ('patch', 'stride', 'hwd', 'hdrop'))):
            continue
        s = d.get('seed')
        where = f'{suite} {d.get("cond")} seed {s}'
        if d.get('cond') != cond:
            stop(f'{where}: cond (want {cond})')
        if s not in seeds:
            if only:
                continue
            stop(f'{where}: unexpected seed')
        if s in out:
            stop(f'{where}: duplicate seed')
        for k, v in (('lr', '0.01'), ('val', '0'), ('pe', '0'), ('wdx', '1'), ('epochs', '30'), ('epochs_run', '30'), ('dataset', 'MITBIH')):
            if d.get(k) != v:
                stop(f'{where}: {k}={d.get(k)} (want {v})')
        for k in ('patch', 'stride', 'hwd', 'hdrop'):
            if k in d:
                stop(f'{where}: unexpected {k}={d[k]}')
        f1 = fnum(d, 'f1', where)
        if not 0 < f1 <= 1:
            stop(f'{where}: f1={f1} outside (0, 1]')
        for k in ('overall_acc', 'syn_energy_uJ', 'rho_hippo') + tuple(f'acc{i}' for i in range(5)):
            fnum(d, k, where)
        p = d.get('dir', '')
        if f'/{suite}/MITBIH/' not in p or f'+{cond}_lr0.01_v0_wdx+seed{s}+' not in p or not os.path.basename(p).startswith(f'seed{s}_'):
            stop(f'{where}: run folder outside the suite / without the {cond}_lr0.01_v0_wdx tag: {p}')
        folder(p, where, seen)
        out[s] = d
    if set(out) != set(seeds):
        stop(f'{suite} {cond}: seeds {sorted(out)} (want {list(seeds)})')
    return out


def verdict_cls(A, B):
    d = [100 * (float(A[s]['f1']) - float(B[s]['f1'])) for s in SEEDS]
    m = st.mean(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (m >= 0.5 and pos >= 2) else 'worse' if (m <= -0.5 and neg >= 2) else 'no clear difference'
    ex = st.mean(float(A[s]['syn_energy_uJ']) for s in SEEDS) / st.mean(float(B[s]['syn_energy_uJ']) for s in SEEDS)
    return dict(d=d, mean_d=m, pos=pos, neg=neg, verdict=v, energy_x=ex, bar='pass' if (m >= 0.1 and ex <= 1.5) else 'below')


# ---------------------------------------------------------------- gate
def same_fields(g, r, name):
    ka, kb = {k for k in g if k not in SKIPF}, {k for k in r if k not in SKIPF}
    diff = sorted(ka ^ kb) + [k for k in sorted(ka & kb) if g[k] != r[k]]
    if diff:
        stop(f'gate {name}: differs from the stored run in {diff[:8]}: '
             + '; '.join(f'{k} {r.get(k)} -> {g.get(k)}' for k in diff[:6]))
    return len(ka)


def pick(rs, pred, name):
    x = [d for d in rs if pred(d)]
    if len(x) != 1:
        stop(f'{name}: {len(x)} matching rows, want 1')
    return x[0]


def gate(res, cls):
    seen, out, shas = {}, {}, set()
    isg = lambda cond, seq: (lambda d: ett_ok(d, cond, seq) and d.get('ds') == 'ETTh1' and d.get('seed') == '42')
    for suite, n, items in ((GE, 3, (('G1', POP, '96', ST['F96']), ('G3', WO, '96', ST['D96']), ('G5', NML, '96', ST['M96a']))),
                            (GE3, 2, (('G2', POP, '336', ST['F336a']), ('G4', WO, '336', ST['D336a'])))):
        got = rows(res, suite)
        if len(got) != n:
            stop(f'{suite}: {len(got)} rows, want {n}')
        for name, cond, seq, ref in items:
            g = pick(got, isg(cond, seq), f'{suite} {name}')
            r = pick(rows(res, ref), isg(cond, seq), f'{ref} stored {name} row')
            nf = same_fields(g, r, name)
            p = g['dir']
            if f'/{suite}/ETTh1/p720/' not in p or f'+{cond}_hwd{HWD}+seed42+' not in p or not p.endswith(f'_wdx_hwd{HWD}_vpe4'):
                stop(f'gate {name}: run folder outside {suite} / without the {cond}_hwd{HWD} tag: {p}')
            folder(p, f'gate {name}', seen)
            folder(r['dir'], f'stored {name} ({ref})', seen)
            out[name] = dict(fields=nf, mse=g['mse'], mae=g['mae'], sha=g['sha'], stored_sha=r['sha'], ref=ref)
            shas.add(g['sha'])
    got = parse_cls(os.path.join(cls, GM, 'raw.txt'))
    if len(got) != 3:
        stop(f'{GM}: {len(got)} rows, want 3')
    for name, key in (('G6', 'F'), ('G7', 'D'), ('G8', 'M')):
        suite, cond = STM[key]
        g = load_cls(cls, GM, cond, seen, seeds=('42',), only=True)['42']
        r = load_cls(cls, suite, cond, seen, seeds=('42',), only=True)['42']
        nf = same_fields(g, r, name)
        out[name] = dict(fields=nf, f1=g['f1'], sha=g['sha'], stored_sha=r['sha'], ref=suite)
        shas.add(g['sha'])
    if len(shas) != 1:
        stop(f'gate: {len(shas)} code versions over the 8 gate runs {sorted(shas)}')
    out['sha'] = shas.pop()
    return out


# ---------------------------------------------------------------- build
def build(res, cls):
    g = gate(res, cls)
    seen = {}
    A = {}
    A['F96'], _ = load_ett(res, ST['F96'], POP, '96', DSS, seen)
    A['D96'], _ = load_ett(res, ST['D96'], WO, '96', DSS, seen)
    ma, _ = load_ett(res, ST['M96a'], NML, '96', D1, seen, only=True)
    mb, s1 = load_ett(res, NEW['M96b'], NML, '96', D2, seen)
    A['M96'] = merge(ma, mb, 'M input 96')
    A['U96'], s2 = load_ett(res, NEW['U96'], NQU, '96', DSS, seen)
    fa, _ = load_ett(res, ST['F336a'], POP, '336', D1, seen)
    fb, _ = load_ett(res, ST['F336b'], POP, '336', D2, seen)
    A['F336'] = merge(fa, fb, 'F input 336')
    da, _ = load_ett(res, ST['D336a'], WO, '336', D1, seen)
    db, _ = load_ett(res, ST['D336b'], WO, '336', D2, seen)
    A['D336'] = merge(da, db, 'D input 336')
    A['M336'], s3 = load_ett(res, NEW['M336'], NML, '336', DSS, seen)
    A['U336'], s4 = load_ett(res, NEW['U336'], NQU, '336', DSS, seen)
    C = {k: load_cls(cls, su, cond, seen, only=True) for k, (su, cond) in STM.items()}
    C['U'] = load_cls(cls, NEWM, NQU, seen)
    s5 = {d['sha'] for d in C['U'].values()}
    if len(s5) != 1:
        stop(f'{NEWM}: {len(s5)} code versions')
    for su, s in ((NEW['M96b'], s1), (NEW['U96'], s2), (NEW['M336'], s3), (NEW['U336'], s4), (NEWM, next(iter(s5)))):
        if s != g['sha']:
            stop(f'{su}: sha {s} differs from the gate sha {g["sha"]}')
    o = dict(gate=g, sha=g['sha'], ett={}, mit={})
    for L in ('96', '336'):
        F, U, M, D = A['F' + L], A['U' + L], A['M' + L], A['D' + L]
        o['ett'][L] = dict(N1=compare(F, U), N2=compare(U, D), N3=compare(M, U), FM=compare(F, M), FD=compare(F, D), split=split(F, U, D))
    G = lambda a, b: gap(A[a + '336'], A[b + '336'], A[a + '96'], A[b + '96'])
    o['ett']['N4'] = G('F', 'U')
    o['ett']['g'] = dict(FM=G('F', 'M'), UD=G('U', 'D'), FD=G('F', 'D'), MU=G('M', 'U'))
    o['ett']['cells'] = {k: {f'{ds} {s}': dict(mse=v[(ds, s)]['mse'], mae=v[(ds, s)]['mae'], e=v[(ds, s)]['syn_energy_uJ'],
                                               be=v[(ds, s)]['best_epoch']) for ds, s in K4} for k, v in A.items()}
    o['mit'] = dict(N5=verdict_cls(C['F'], C['U']), N6=verdict_cls(C['U'], C['D']), N7=verdict_cls(C['M'], C['U']),
                    FM=verdict_cls(C['F'], C['M']), FD=verdict_cls(C['F'], C['D']),
                    cells={k: {s: dict(f1=float(v[s]['f1']), e=float(v[s]['syn_energy_uJ']), rho_neo=v[s].get('rho_neo'),
                                       rho_hippo=float(v[s]['rho_hippo'])) for s in SEEDS} for k, v in C.items()})
    return o


# ---------------------------------------------------------------- report
def crow(name, c):
    return (f'| {name} | {c["R"]:+.3f} % | {c["lower"]} / {c["n"]} | {c["verdict"]} | {c["margin"][0]:+.6f} / {c["margin"][1]:+.6f} | '
            f'{c["energy_x"]:.3f}x | {c["bar"]} | ' + ' / '.join(f'{c["per_ds_R"][ds]:+.2f}' for ds in DSS) + ' |')


def markdown(o):
    L = [f'# condition U (Neocortex removed, query = q_bn(u0)) vs F / M / D — ETT H720 and MIT-BIH', '',
         f'gate PASS (8 runs, sha {o["gate"]["sha"]}): ' + ', '.join(f'{k} {v["fields"]} fields' for k, v in o['gate'].items() if k != 'sha'),
         '', 'Models: ' + '; '.join(f'{k} = {v}' for k, v in NAMES.items()), '',
         '## ETT (12 pairs = 4 datasets x 3 seeds; better / worse: R <= -1 % / >= +1 % with >= 8 pairs; bar: MSE and MAE margin >= '
         '0.001, energy <= 1.5x)', '',
         '| comparison | R | lower | verdict | margin MSE / MAE | energy | bar | R ETTh1 / ETTh2 / ETTm1 / ETTm2 |', '|---|---|---|---|---|---|---|---|']
    for Lx in ('96', '336'):
        e = o['ett'][Lx]
        for k, nm in (('N1', 'N1 F - U'), ('N2', 'N2 U - D'), ('N3', 'N3 M - U'), ('FM', 'report F - M'), ('FD', 'report F - D')):
            L.append(crow(f'{nm} (input {Lx})', e[k]))
    L += ['', '| length change g = r(336) - r(96) | g (%p) | negative | verdict | ETTh1 / ETTh2 / ETTm1 / ETTm2 |', '|---|---|---|---|---|']
    for nm, c in [('N4 F - U', o['ett']['N4'])] + [(f'report {k[0]} - {k[1]}', v) for k, v in o['ett']['g'].items()]:
        L.append(f'| {nm} | {c["g"]:+.3f} | {c["negative"]} / {c["n"]} | {c["verdict"]} | '
                 + ' / '.join(f'{c["per_ds"][ds]:+.2f}' for ds in DSS) + ' |')
    L += ['', '| split of the Neocortex-removal gap (pair mean of 100 ln MSE ratio) | ln(F / D) | = ln(F / U) | + ln(U / D) |',
          '|---|---|---|---|']
    for Lx in ('96', '336'):
        s = o['ett'][Lx]['split']
        L.append(f'| input {Lx}, 4 datasets | {s["FD"]:+.3f} | {s["FU"]:+.3f} | {s["UD"]:+.3f} |')
        for ds in DSS:
            p = s['per_ds'][ds]
            L.append(f'| input {Lx}, {ds} | {p["FD"]:+.3f} | {p["FU"]:+.3f} | {p["UD"]:+.3f} |')
    L += ['', '### cells (MSE / MAE / energy uJ / best epoch; seeds 42, 7, 2026)', '',
          '| model, input | ' + ' | '.join(f'{ds} {s}' for ds, s in K4) + ' |', '|---' * (len(K4) + 1) + '|']
    for k in ('F96', 'U96', 'M96', 'D96', 'F336', 'U336', 'M336', 'D336'):
        c = o['ett']['cells'][k]
        L.append(f'| {k} | ' + ' | '.join(f'{c[f"{ds} {s}"]["mse"]:.4f} / {c[f"{ds} {s}"]["mae"]:.4f} / {c[f"{ds} {s}"]["e"]:.2f} / '
                                          f'{c[f"{ds} {s}"]["be"]}' for ds, s in K4) + ' |')
    m = o['mit']
    L += ['', '## MIT-BIH (3 seeds; better / worse: mean macro-F1 difference >= +0.5 / <= -0.5 %p with >= 2 seeds; bar: >= +0.1 %p, '
          'energy <= 1.5x)', '', '| comparison | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |', '|---|---|---|---|---|---|']
    for k, nm in (('N5', 'N5 F - U'), ('N6', 'N6 U - D'), ('N7', 'N7 M - U'), ('FM', 'report F - M'), ('FD', 'report F - D')):
        c = m[k]
        L.append(f'| {nm} | ' + ' / '.join(f'{x:+.2f}' for x in c['d']) + f' | {c["mean_d"]:+.2f} | {c["verdict"]} | {c["energy_x"]:.3f}x | {c["bar"]} |')
    L += ['', '| model | macro-F1 42 / 7 / 2026 | energy uJ | rho_neo | rho_hippo |', '|---|---|---|---|---|']
    for k in ('F', 'U', 'M', 'D'):
        c = m['cells'][k]
        L.append(f'| {k} | ' + ' / '.join(f'{100 * c[s]["f1"]:.2f}' for s in SEEDS) + ' | ' + ' / '.join(f'{c[s]["e"]:.2f}' for s in SEEDS)
                 + ' | ' + ' / '.join(str(c[s]['rho_neo']) for s in SEEDS) + ' | ' + ' / '.join(f'{c[s]["rho_hippo"]:.4f}' for s in SEEDS) + ' |')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=os.path.join(HERE, 'results'))
    ap.add_argument('--cls', default=os.path.join(HERE, '..', 'classification', 'results'))
    ap.add_argument('--gate-only', action='store_true')
    ap.add_argument('--out', default=None, help='output folder (default: --res)')
    a = ap.parse_args()
    if a.gate_only:
        g = gate(a.res, a.cls)
        print('GATE PASS: ' + ', '.join(f'{k} {v["fields"]} fields' for k, v in g.items() if k != 'sha') + f', sha {g["sha"]}')
        return
    o = build(a.res, a.cls)
    out = a.out or a.res
    open(os.path.join(out, 'flif-v1-nqu-summary.md'), 'w').write(markdown(o))
    json.dump(o, open(os.path.join(out, 'flif-v1-nqu-decision.json'), 'w'), indent=1)
    print(markdown(o))


if __name__ == '__main__':
    sys.exit(main())
