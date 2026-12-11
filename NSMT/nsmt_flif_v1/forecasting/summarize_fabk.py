"""MODI 2026-12-11 (user requests 12-11: item 2 short time constants, item 3 first-token fill, idea A Neocortex on the hippocampus
embedding, idea B kd loss; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-11, driver scripts/fabk_driver.sh).
Four changes of pop LIF (나) (rd_pop_lif_memd), each alone, against the stored base runs (and Spikformer(DE) as a report):
  fill  rd_pop_lif_memd_fill   every Neocortex population neuron starts its branches at its own token-0 input current
  hq    rd_pop_lif_memd_hq     idea A: no Neocortex embedding; the Neocortex layers run on the hippocampus embedding output (spikes
                               and input current), one query per hippocampus step
  kd    rd_pop_lif_memd_kd     idea B: + KDW x MSE(low-rank decoder(last Neocortex layer spikes), hippocampus output T_h mean,
                               detached) in the training loss (KDW per dataset, kdw= in the row)
  spt   rd_pop_lif_memd pt=PTS item 2: branch time constants (1.156518, 1.581977, 2.541494, 4.520812) = Euler values of
                               continuous 0.5 / 1 / 2 / 4 (1 - 1 / tau = exp(-1 / tau_c)); default 4 / 8 / 16 / 32
ETT: H720, input 96, main recipe (hwd 10, drop 0.1), patch 8 / stride 4, ETTh1 / ETTh2 / ETTm1 / ETTm2 x seeds 42 / 7 / 2026.
MIT-BIH: the stored protocol (patch 32 / stride 16, lr 0.01, 30 epochs), seeds 42 / 7 / 2026.
  rows  base: ETT flif-v1-ett-hdrop0.1 (training sha 1bc86ed99), MIT-BIH flif-v1-mitbih-rd (ebcf18399); Spikformer(DE): ETT
        flif-v1-ett-hd01-wo96 (024e4ef91), MIT-BIH flif-v1-mitbih-r1 (546d16ba5) -- stored suites keep their own training sha (checked
        per suite); new suites flif-v1-{ett,mitbih}-{fill,hq,kd,spt}: recipe fields, the change's own field (kdw / pt) with the
        pre-registered value and no other override, finite numbers, the full grid, one row per cell, its run folder inside its suite
        with its model tag, on disk, no symbolic link, every folder a different folder on disk; each new suite one sha = the gate sha.
  gate  (--gate-only, and again in the full run) flif-v1-ett-fabk-repro (rd_pop_lif_memd ETTh1 H720 seed 42) and
        flif-v1-mitbih-fabk-repro (rd_pop_lif_memd seed 42): each row string-identical to its stored row in every field except
        time_s / sha / dir; one sha over the two. Otherwise STOP (nothing judged).
  ETT verdicts per change X vs base (R = mean over the 12 pairs of (MSE_X / MSE_base - 1) in %; "better" R <= -1 with >= 8 of 12
        pairs lower, "worse" the mirror, else "no clear difference"; adoption bar (a different aggregate): 4-dataset mean MSE and MAE
        both >= 0.001 lower and energy (ratio of the 12-run mean syn_energy_uJ) <= 1.5x). Report: X vs Spikformer(DE), per dataset R.
  MIT-BIH verdicts per change X vs base (macro-F1 difference in %p, "better" mean >= +0.5 with >= 2 of 3 seeds higher, "worse" the
        mirror, else "no clear difference"; bar: mean >= +0.1 %p and energy (ratio of the 3-run means) <= 1.5x). Report: X vs
        Spikformer(DE). These are operating rules, not significance tests (3 seeds).
usage (forecasting folder): python summarize_fabk.py [--res results] [--cls ../classification/results] [--gate-only] [--out dir]
  -> <out>/flif-v1-fabk-summary.md, <out>/flif-v1-fabk-decision.json (gate-only: prints, writes nothing)
"""
import argparse
import json
import math
import os
import re
import sys

import summarize_hd01 as S
import summarize_nqu as Q
from summarize_hwd import num, rows, stop
from summarize_hdrop import OTHER

HERE = os.path.dirname(os.path.abspath(__file__))
POP, WO = Q.POP, Q.WO
SEEDS, DSS, K4 = Q.SEEDS, Q.DSS, Q.K4
PTS = '1.156518,1.581977,2.541494,4.520812'
KDW = {'ETTh1': '2', 'ETTh2': '1', 'ETTm1': '1', 'ETTm2': '0.9', 'MITBIH': '5'}
CH = ('fill', 'hq', 'kd', 'spt')
COND = dict(fill=POP + '_fill', hq=POP + '_hq', kd=POP + '_kd', spt=POP)
ISO = dict(fill='_nifirst_', hq='_nfh_', kd=None, spt='_pt' + PTS.replace(',', '-') + '_')   # run-folder name marker (config._iso)
ST = dict(base=('flif-v1-ett-hdrop0.1', POP, '1bc86ed99'), D=('flif-v1-ett-hd01-wo96', WO, '024e4ef91'))
STM = dict(base=('flif-v1-mitbih-rd', POP, 'ebcf18399'), D=('flif-v1-mitbih-r1', WO, '546d16ba5'))
GE, GM = 'flif-v1-ett-fabk-repro', 'flif-v1-mitbih-fabk-repro'
NAMES = dict(fill='first-token fill (--neo_init first)', hq='idea A: Neocortex on the hippocampus embedding (--neo_from_hippo 1)',
             kd='idea B: kd loss on the last Neocortex spikes (--neo_kd_w)', spt=f'short time constants (--pop_taus {PTS})')


def allfin(d, where):
    """Codex implementation audit 2026-12-11 (P2): every numeric value of a used row is finite (not only the judged columns); parts
    of compound fields (a:b:c, a/b, a,b) are checked one by one; text fields are left alone."""
    for k, v in d.items():
        if k == 'dir':
            continue
        for part in re.split(r'[:,/]', str(v)):
            try:
                f = float(part)
            except ValueError:
                continue
            if not math.isfinite(f):
                stop(f'{where}: {k}={v} not finite')


def iso(x, ds):
    return f'_kd{KDW[ds]}-r0-d0.1-wd1_' if x == 'kd' else ISO[x]


# ---------------------------------------------------------------- ETT
def ett_ok(d, x, ds):
    """recipe of the stored base + exactly the change's own field"""
    extra = {'kdw': KDW.get(ds)} if x == 'kd' else {'pt': PTS} if x == 'spt' else {}
    if not (d.get('cond') == COND[x] and d.get('pl') == '720' and d.get('hwd') == S.HWD and d.get('drop') == S.DROP
            and d.get('seq_len') == '96' and d.get('wdx') == '1' and d.get('vpe') == '4' and d.get('pe') == '0'):
        return False
    if any(k in d for k in OTHER if k not in extra) or ('kdw' in d and 'kdw' not in extra):
        return False
    return all(d.get(k) == v for k, v in extra.items())


def load_new_ett(res, x, seen):
    suite, cond = f'flif-v1-ett-{x}', COND[x]
    out, shas = {}, set()
    for d in rows(res, suite):
        ds, s = d.get('ds'), d.get('seed')
        where = f'{suite} {d.get("cond")} {ds} H{d.get("pl")} seed {s}'
        if ds not in DSS or s not in SEEDS:
            stop(f'{where}: cell outside the grid')
        allfin(d, where)
        if not ett_ok(d, x, ds):
            stop(f'{where}: unexpected row (cond / H720 / hwd / drop / seq_len 96 / wdx / vpe / pe / override / kdw / pt)')
        k = (ds, s)
        if k in out:
            stop(f'{where}: duplicate row')
        p = d.get('dir', '')
        ptx = ('_pt' + PTS.replace(',', '-')) if x == 'spt' else ''
        kdx = f'_kdw{KDW[ds]}' if x == 'kd' else ''
        if (f'/{suite}/{ds}/p720/' not in p or f'+{cond}{ptx}_hwd{S.HWD}{kdx}+seed{s}+' not in p
                or not p.endswith(f'_wdx_hwd{S.HWD}_vpe4') or iso(x, ds) not in os.path.basename(p)):
            stop(f'{where}: run folder outside the suite / without the {x} tag: {p}')
        Q.folder(p, where, seen)
        out[k] = num(d, where)
        out[k]['sha'] = d['sha']
        out[k]['params'] = d.get('params')
        shas.add(d['sha'])
    if set(out) != set(K4):
        stop(f'{suite}: {len(out)} / {len(K4)} runs; missing {sorted(set(K4) - set(out))[:6]}')
    if len(shas) != 1:
        stop(f'{suite}: {len(shas)} code versions {sorted(shas)}')
    return out, shas.pop()


def load_stored_ett(res, key, seen):
    suite, cond, sha = ST[key]
    for d in rows(res, suite):
        if d.get('cond') == cond and d.get('pl') == '720':
            allfin(d, f'{suite} {cond} {d.get("ds")} seed {d.get("seed")}')
    out, s = Q.load_ett(res, suite, cond, '96', DSS, seen)
    if s != sha:
        stop(f'{suite}: training sha {s} (want {sha})')
    return out


# ---------------------------------------------------------------- MIT-BIH
def load_new_cls(cls, x, seen):
    suite, cond = f'flif-v1-mitbih-{x}', COND[x]
    out = {}
    for d in Q.parse_cls(os.path.join(cls, suite, 'raw.txt')):
        s = d.get('seed')
        where = f'{suite} {d.get("cond")} seed {s}'
        if d.get('cond') != cond:
            stop(f'{where}: cond (want {cond})')
        allfin(d, where)
        if s not in SEEDS:
            stop(f'{where}: unexpected seed')
        if s in out:
            stop(f'{where}: duplicate seed')
        for k, v in (('lr', '0.01'), ('val', '0'), ('pe', '0'), ('wdx', '1'), ('epochs', '30'), ('epochs_run', '30'), ('dataset', 'MITBIH'),
                     ('aux', '0'), ('alpha', '0.5')):
            if d.get(k) != v:
                stop(f'{where}: {k}={d.get(k)} (want {v})')
        for k in ('patch', 'stride', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'auxs'):
            if k in d:
                stop(f'{where}: unexpected {k}={d[k]}')
        if (d.get('kdw') != (KDW['MITBIH'] if x == 'kd' else None)) or (d.get('pt') != (PTS if x == 'spt' else None)):
            stop(f'{where}: kdw={d.get("kdw")} pt={d.get("pt")} (pre-registered: kd kdw={KDW["MITBIH"]}, spt pt={PTS}, else none)')
        f1 = Q.fnum(d, 'f1', where)
        if not 0 < f1 <= 1:
            stop(f'{where}: f1={f1} outside (0, 1]')
        for k in ('overall_acc', 'syn_energy_uJ', 'rho_hippo') + tuple(f'acc{i}' for i in range(5)):
            Q.fnum(d, k, where)
        p = d.get('dir', '')
        ptx = ('_pt' + PTS.replace(',', '-')) if x == 'spt' else ''
        kdx = f'_kdw{KDW["MITBIH"]}' if x == 'kd' else ''
        if (f'/{suite}/MITBIH/' not in p or f'+{cond}_lr0.01_v0_wdx{ptx}{kdx}+seed{s}+' not in p
                or not os.path.basename(p).startswith(f'seed{s}_') or iso(x, 'MITBIH') not in os.path.basename(p) + '_'):
            stop(f'{where}: run folder outside the suite / without the {x} tag: {p}')
        Q.folder(p, where, seen)
        out[s] = d
    if set(out) != set(SEEDS):
        stop(f'{suite}: seeds {sorted(out)} (want {list(SEEDS)})')
    shas = {d['sha'] for d in out.values()}
    if len(shas) != 1:
        stop(f'{suite}: {len(shas)} code versions')
    return out, shas.pop()


def load_stored_cls(cls, key, seen):
    suite, cond, sha = STM[key]
    out = Q.load_cls(cls, suite, cond, seen, only=True)
    for s_, d in out.items():
        allfin(d, f'{suite} {cond} seed {s_}')
    shas = {d['sha'] for d in out.values()}
    if shas != {sha}:
        stop(f'{suite}: training sha {sorted(shas)} (want {sha})')
    return out


# ---------------------------------------------------------------- gate
def gate(res, cls):
    seen, out = {}, {}
    got = rows(res, GE)
    if len(got) != 1:
        stop(f'{GE}: {len(got)} rows, want 1')
    isg = lambda d: Q.ett_ok(d, POP, '96') and d.get('ds') == 'ETTh1' and d.get('seed') == '42'
    g = Q.pick(got, isg, f'{GE} G1')
    r = Q.pick(rows(res, ST['base'][0]), isg, f'{ST["base"][0]} stored row')
    allfin(g, 'gate G1'); allfin(r, 'stored G1')
    if r['sha'] != ST['base'][2]:
        stop(f'gate G1: stored row training sha {r["sha"]} (want {ST["base"][2]})')
    nf = Q.same_fields(g, r, 'G1 (ETT)')
    p = g['dir']
    if f'/{GE}/ETTh1/p720/' not in p or f'+{POP}_hwd{S.HWD}+seed42+' not in p or not p.endswith(f'_wdx_hwd{S.HWD}_vpe4'):
        stop(f'gate G1: run folder outside {GE} / without the {POP}_hwd{S.HWD} tag: {p}')
    Q.folder(p, 'gate G1', seen)
    Q.folder(r['dir'], 'stored G1', seen)
    out['G1'] = dict(fields=nf, mse=g['mse'], mae=g['mae'], sha=g['sha'], stored_sha=r['sha'], ref=ST['base'][0])
    gc = Q.parse_cls(os.path.join(cls, GM, 'raw.txt'))
    if len(gc) != 1:
        stop(f'{GM}: {len(gc)} rows, want 1')
    g2 = Q.load_cls(cls, GM, POP, seen, seeds=('42',), only=True)['42']
    r2 = Q.load_cls(cls, STM['base'][0], POP, seen, seeds=('42',), only=True)['42']
    allfin(g2, 'gate G2'); allfin(r2, 'stored G2')
    if r2['sha'] != STM['base'][2]:
        stop(f'gate G2: stored row training sha {r2["sha"]} (want {STM["base"][2]})')
    nf2 = Q.same_fields(g2, r2, 'G2 (MIT-BIH)')
    out['G2'] = dict(fields=nf2, f1=g2['f1'], sha=g2['sha'], stored_sha=r2['sha'], ref=STM['base'][0])
    if g['sha'] != g2['sha']:
        stop(f'gate: two code versions over the 2 gate runs ({g["sha"]}, {g2["sha"]})')
    out['sha'] = g['sha']
    return out


# ---------------------------------------------------------------- build
def build(res, cls):
    g = gate(res, cls)
    seen = {}
    A = {k: load_stored_ett(res, k, seen) for k in ('base', 'D')}
    C = {k: load_stored_cls(cls, k, seen) for k in ('base', 'D')}
    for x in CH:
        A[x], s1 = load_new_ett(res, x, seen)
        C[x], s2 = load_new_cls(cls, x, seen)
        for su, s in ((f'flif-v1-ett-{x}', s1), (f'flif-v1-mitbih-{x}', s2)):
            if s != g['sha']:
                stop(f'{su}: sha {s} differs from the gate sha {g["sha"]}')
    o = dict(gate=g, sha=g['sha'], kdw=KDW, pt=PTS, ett={}, mit={})
    for x in CH:
        o['ett'][x] = dict(vs_base=Q.compare(A[x], A['base']), vs_D=Q.compare(A[x], A['D']))
        o['mit'][x] = dict(vs_base=Q.verdict_cls(C[x], C['base']), vs_D=Q.verdict_cls(C[x], C['D']))
    o['ett']['base_vs_D'] = Q.compare(A['base'], A['D'])
    o['mit']['base_vs_D'] = Q.verdict_cls(C['base'], C['D'])
    o['ett']['cells'] = {k: {f'{ds} {s}': dict(mse=v[(ds, s)]['mse'], mae=v[(ds, s)]['mae'], e=v[(ds, s)]['syn_energy_uJ'],
                                               be=v[(ds, s)]['best_epoch']) for ds, s in K4} for k, v in A.items()}
    o['mit']['cells'] = {k: {s: dict(f1=float(v[s]['f1']), e=float(v[s]['syn_energy_uJ']), params=v[s].get('params'),
                                     rho_neo=v[s].get('rho_neo'), rho_hippo=float(v[s]['rho_hippo']),
                                     f1_class=[v[s].get(f'f1_{i}') for i in range(5)]) for s in SEEDS} for k, v in C.items()}
    return o


# ---------------------------------------------------------------- report
def markdown(o):
    L = ['# pop LIF (나) changes (first-token fill, idea A, idea B, short time constants) vs the stored base — ETT H720 and MIT-BIH', '',
         f'gate PASS (2 runs, sha {o["gate"]["sha"]}): ' + ', '.join(f'{k} {v["fields"]} fields' for k, v in o['gate'].items() if k != 'sha'),
         '', 'Changes: ' + '; '.join(f'{k} = {v}' for k, v in NAMES.items()) + f'. kd weights {json.dumps(o["kdw"])}.', '',
         '## ETT (12 pairs = 4 datasets x 3 seeds; R = mean pair (MSE_X / MSE_ref - 1); better / worse: R <= -1 % / >= +1 % with >= 8 '
         'pairs; bar (4-dataset mean MSE and MAE margins >= 0.001, energy ratio of means <= 1.5x) is a different aggregate)', '',
         '| comparison | R | lower | verdict | margin MSE / MAE (ref - X) | energy | bar | R ETTh1 / ETTh2 / ETTm1 / ETTm2 |',
         '|---|---|---|---|---|---|---|---|']
    for x in CH:
        L.append(Q.crow(f'{x} - base', o['ett'][x]['vs_base']))
    for x in CH:
        L.append(Q.crow(f'report {x} - Spikformer(DE)', o['ett'][x]['vs_D']))
    L.append(Q.crow('report base - Spikformer(DE)', o['ett']['base_vs_D']))
    L += ['', '### cells (MSE / MAE / energy uJ / best epoch; seeds 42, 7, 2026)', '',
          '| model | ' + ' | '.join(f'{ds} {s}' for ds, s in K4) + ' |', '|---' * (len(K4) + 1) + '|']
    for k in ('base',) + CH + ('D',):
        c = o['ett']['cells'][k]
        L.append(f'| {k} | ' + ' | '.join(f'{c[f"{ds} {s}"]["mse"]:.4f} / {c[f"{ds} {s}"]["mae"]:.4f} / {c[f"{ds} {s}"]["e"]:.2f} / '
                                          f'{c[f"{ds} {s}"]["be"]}' for ds, s in K4) + ' |')
    m = o['mit']
    L += ['', '## MIT-BIH (3 seeds; better / worse: mean macro-F1 difference >= +0.5 / <= -0.5 %p with >= 2 seeds; bar: >= +0.1 %p, '
          'energy <= 1.5x)', '', '| comparison | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |', '|---|---|---|---|---|---|']
    for x in CH:
        c = m[x]['vs_base']
        L.append(f'| {x} - base | ' + ' / '.join(f'{v:+.2f}' for v in c['d']) + f' | {c["mean_d"]:+.2f} | {c["verdict"]} | {c["energy_x"]:.3f}x | {c["bar"]} |')
    for x in CH + ('base',):
        c = m[x]['vs_D'] if x != 'base' else m['base_vs_D']
        L.append(f'| report {x} - Spikformer(DE) | ' + ' / '.join(f'{v:+.2f}' for v in c['d']) + f' | {c["mean_d"]:+.2f} | {c["verdict"]} | '
                 f'{c["energy_x"]:.3f}x | {c["bar"]} |')
    L += ['', '| model | macro-F1 42 / 7 / 2026 | energy uJ | params | rho_neo | rho_hippo |', '|---|---|---|---|---|---|']
    for k in ('base',) + CH + ('D',):
        c = m['cells'][k]
        L.append(f'| {k} | ' + ' / '.join(f'{100 * c[s]["f1"]:.2f}' for s in SEEDS) + ' | ' + ' / '.join(f'{c[s]["e"]:.2f}' for s in SEEDS)
                 + f' | {c["42"]["params"]} | ' + ' / '.join(str(c[s]['rho_neo']) for s in SEEDS) + ' | '
                 + ' / '.join(f'{c[s]["rho_hippo"]:.4f}' for s in SEEDS) + ' |')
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
    open(os.path.join(out, 'flif-v1-fabk-summary.md'), 'w').write(markdown(o))
    json.dump(o, open(os.path.join(out, 'flif-v1-fabk-decision.json'), 'w'), indent=1)
    print(markdown(o))


if __name__ == '__main__':
    sys.exit(main())
