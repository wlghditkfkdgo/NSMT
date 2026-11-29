"""Label-free re-selection of the AD SpkMixer setting by the validation reconstruction MSE (2026-11-30, exp/f-lif-pop-v3;
PROJECT_LOG 11-30 pre-registration; user "(A) 진행" = the 11-30 01:24 alternative (A)). No training.

Rule (fixed before computing; written and committed before the first run of this file):
- Pool, per dataset: every candidate tag that the tune3 stage selections listed for that dataset
  (results/flif-v1-ad-tune3/selection_<stage>_rows.json, stages epochs / width / depth / patch / lr / res), deduplicated.
  Rows: holdout 0, seeds 42 / 7 / 2026, from flif-v1-ad-energy / flif-v1-ad-iand / flif-v1-ad-tune2 / flif-v1-ad-tune3
  (one (dataset, tag, seed) row in one suite only, as adtune.py).
- Score: seed mean of val_mse_best. The validation set is the last 20 % of the training file. The holdout-0 runs also train on
  it (TSLib's loader since beb2cb0), so the score is not a held-out measure.
- Selected: the lowest score; scores within 1e-12 -> the lower seed-mean syn_energy_uJ; then the earlier candidate in the pool order.
- No test label and no test score is used for the choice. The user's residual rule (11-29) needs test metrics, so it is not applied.
- Report: test metrics of the selected setting; the AD rule vs each of the five DNN rows (flif-v1-ad-dnn) on aucpr / aucroc /
  pa_f1 / raw_f1, as summarize_addnn.py (r = 100 (A - B) / B per seed, R = mean over MSL / SMAP / PSM of the seed-mean r;
  A better: R >= +2 and >= 6 of 9 pairs higher; A worse: the mirror; else no clear difference), the mean difference and the
  energy ratio (mean over datasets of the seed-mean ratio); the same for the references (tuned = test-selected OR, G5 start);
  the 11-29 14:37 readings of "comparable": (가) mean >= the weakest DNN mean, (나) % vs the DNN mean (reported, no X chosen),
  (다) "A worse" for at most 2 of the 5 DNNs; descriptive: Spearman rank correlation between the score and the seed-mean test
  AUC-PR over each dataset's pool, and the selected candidate's rank by test AUC-PR in its pool.
- Fails closed (exit 2): a missing seed, a duplicate row, a non-finite value, energy_check != ok, a SKIP line in a source suite.
  Self-check: the tuned-vs-DNN comparisons recomputed here must equal results/check-addnn-20261129/summary_addnn.json (1e-9).
usage (from cinc_mixer_v1/): python -B results/check-advalsel-20261130/valsel_ad.py
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
R_ = os.path.join(C, 'results')
DSS, SEEDS = ('MSL', 'SMAP', 'PSM'), ('42', '7', '2026')
SRC = ('flif-v1-ad-energy', 'flif-v1-ad-iand', 'flif-v1-ad-tune2', 'flif-v1-ad-tune3')
STAGES = ('epochs', 'width', 'depth', 'patch', 'lr', 'res')
DNNS = ('ETSformer', 'PatchTST', 'Informer', 'Autoformer', 'FEDformer')
MET = ('aucpr', 'aucroc', 'pa_f1', 'raw_f1')
KEYS = MET + ('val_mse_best', 'syn_energy_uJ')
G5 = {'MSL': 'spkmx_lif_muxlin_or_lr0.002_L1', 'SMAP': 'spkmx_lif_muxlin_or_lr0.002_L1', 'PSM': 'spkmx_lif_muxlin_iand_lr0.002_L1'}
FAIL = []


def stop(m):
    print(f'STOP: {m}')
    sys.exit(2)


def rows(su):
    p = os.path.join(R_, su, 'raw.txt')
    out = []
    for l in open(p):
        if l.startswith('SKIP'):
            stop(f'SKIP line in {su}')
        if l.startswith('RESULT'):
            r = dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
            r['_su'] = su
            out.append(r)
    return out


def three(L, pred, what):
    m = [r for r in L if pred(r)]
    got = sorted(r['seed'] for r in m)
    if got != sorted(SEEDS):
        stop(f'{what}: seeds {got}')
    out = {}
    for r in m:
        if r.get('energy_check') != 'ok':
            stop(f'{what} seed {r["seed"]}: energy_check {r.get("energy_check")}')
        v = {k: float(r[k]) for k in KEYS}
        if not all(math.isfinite(x) for x in v.values()):
            stop(f'{what} seed {r["seed"]}: non-finite')
        out[r['seed']] = v
    return out


mean = lambda x: sum(x) / len(x)
smean = lambda A, ds, k: mean([A[ds][s][k] for s in SEEDS])


def compare(A, B, k):
    rd, flat, dd, es = [], [], [], []
    for ds in DSS:
        r_ = [100 * (A[ds][s][k] - B[ds][s][k]) / B[ds][s][k] for s in SEEDS]
        rd.append(mean(r_)); flat += r_
        dd.append(smean(A, ds, k) - smean(B, ds, k))
        es.append(smean(A, ds, 'syn_energy_uJ') / smean(B, ds, 'syn_energy_uJ'))
    R, hi, lo = mean(rd), sum(t > 0 for t in flat), sum(t < 0 for t in flat)
    v = 'A better' if R >= 2 and hi >= 6 else ('A worse' if R <= -2 and lo >= 6 else 'no clear difference')
    return dict(R=R, r_ds=rd, hi=hi, lo=lo, verdict=v, d_mean=mean(dd), energy=mean(es))


def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i])
    rk = [0.] * len(x)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
            j += 1
        for t in range(i, j + 1):
            rk[o[t]] = (i + j) / 2 + 1
        i = j + 1
    return rk


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else float('nan')


# ---- pool
ALL = {su: rows(su) for su in SRC}
spk = [r for su in SRC for r in ALL[su] if r.get('holdout') == '0']
seen = {}
for r in spk:
    k = (r['ds'], r['tag'], r['seed'])
    if k in seen:
        stop(f'duplicate row {k} in {seen[k]} and {r["_su"]}')
    seen[k] = r['_su']
pool = {ds: [] for ds in DSS}
for st in STAGES:
    J = json.load(open(os.path.join(R_, 'flif-v1-ad-tune3', f'selection_{st}_rows.json')))
    for key, v in J.items():
        ds = key.split(' ', 1)[0]
        if ds not in pool:
            stop(f'unknown dataset in {st}: {key}')
        if v['tag'] not in [c['tag'] for c in pool[ds]]:
            pool[ds].append(dict(tag=v['tag'], suites=v.get('suites'), first_stage=st))
P = {}
for ds in DSS:
    for c in pool[ds]:
        d = three(spk, lambda r, ds=ds, t=c['tag']: r['ds'] == ds and r['tag'] == t, f'{ds} {c["tag"]}')
        src = sorted({seen[(ds, c['tag'], s)] for s in SEEDS})
        if c['suites'] is not None and sorted(c['suites']) != src:
            stop(f'{ds} {c["tag"]}: suites {src} != selection file {c["suites"]}')
        c['src'] = src
        c['score'] = mean([d[s]['val_mse_best'] for s in SEEDS])
        c['energy'] = mean([d[s]['syn_energy_uJ'] for s in SEEDS])
        c['test_aucpr'] = mean([d[s]['aucpr'] for s in SEEDS])
        P[(ds, c['tag'])] = d

# ---- selection (no test value used)
sel = {}
for ds in DSS:
    best = None
    for c in pool[ds]:
        if best is None or c['score'] < best['score'] - 1e-12 or (abs(c['score'] - best['score']) <= 1e-12 and c['energy'] < best['energy']):
            best = c
    sel[ds] = best['tag']

# ---- arms
dnn = rows('flif-v1-ad-dnn')
if len(dnn) != 45 or len({r['sha'] for r in dnn}) != 1:
    stop(f'DNN suite: {len(dnn)} rows, shas {sorted({r["sha"] for r in dnn})}')
rr = json.load(open(os.path.join(R_, 'check-adtune3-20261129', 'res_rule_adtune3.json')))
tun = {ds: rr['arms']['selection'][ds]['tag'] for ds in DSS}
arm = lambda tags: {ds: three(spk, lambda r, ds=ds: r['ds'] == ds and r['tag'] == tags[ds], f'{ds} {tags[ds]}') for ds in DSS}
A = {'SpkMixer val-MSE selected (label-free)': arm(sel),
     'SpkMixer tuned (OR, test-selected)': arm(tun),
     'SpkMixer start (11-19 G5)': arm(G5)}
B = {f'DNN {n}': {ds: three(dnn, lambda r, ds=ds, n=n: r['ds'] == ds and r['cond'] == f'dnn_{n}', f'{ds} dnn_{n}') for ds in DSS} for n in DNNS}

# ---- self-check against the 11-29 summary
S = json.load(open(os.path.join(R_, 'check-addnn-20261129', 'summary_addnn.json')))
if S['final_tags'] != tun:
    stop(f'tuned tags {tun} != summary {S["final_tags"]}')
n_ok = 0
for c in S['comparisons']:
    if c['A'] != 'SpkMixer tuned (OR, test-selected)':
        continue
    m = compare(A[c['A']], B[c['B']], c['metric'])
    ok = abs(m['R'] - c['R']) < 1e-9 and m['hi'] == c['hi'] and m['lo'] == c['lo'] and m['verdict'] == c['verdict'] and \
        abs(m['d_mean'] - c['d_mean']) < 1e-9 and abs(m['energy'] - c['energy']) < 1e-9
    n_ok += ok
print(('PASS' if n_ok == 20 else 'FAIL') + f' self-check: {n_ok} / 20 tuned-vs-DNN comparisons equal summary_addnn.json')
if n_ok != 20:
    FAIL.append('self-check')

# ---- comparisons and readings
comp = []
for a in A:
    for b in B:
        for k in MET:
            comp.append(dict(A=a, B=b, metric=k, **compare(A[a], B[b], k)))
sel_vs_tun = {k: compare(A['SpkMixer val-MSE selected (label-free)'], A['SpkMixer tuned (OR, test-selected)'], k) for k in MET}
dm = lambda X, k: mean([smean(X, ds, k) for ds in DSS])
read = {}
for a in A:
    read[a] = {}
    for k in MET:
        dv = [dm(B[b], k) for b in B]
        v = dm(A[a], k)
        nw = sum(c['verdict'] == 'A worse' for c in comp if c['A'] == a and c['metric'] == k)
        read[a][k] = dict(mean=v, dnn_min=min(dv), dnn_mean=mean(dv), dnn_max=max(dv), rank=1 + sum(x > v for x in dv),
                          ga=v >= min(dv), na_pct=100 * (v - mean(dv)) / mean(dv), worse=nw, da=nw <= 2)
    read[a]['energy'] = dm(A[a], 'syn_energy_uJ')
corr = {}
for ds in DSS:
    sc = [c['score'] for c in pool[ds]]
    au = [c['test_aucpr'] for c in pool[ds]]
    srt = sorted(pool[ds], key=lambda c: -c['test_aucpr'])
    corr[ds] = dict(n=len(pool[ds]), spearman=spearman(sc, au),
                    sel_rank_by_test_aucpr=1 + [c['tag'] for c in srt].index(sel[ds]),
                    tuned_rank_by_score=1 + [c['tag'] for c in sorted(pool[ds], key=lambda c: c['score'])].index(tun[ds]))

# ---- write
out = dict(selected=sel, tuned=tun, g5=G5, pool={ds: pool[ds] for ds in DSS}, comparisons=comp, sel_vs_tuned=sel_vs_tun,
           readings=read, correlation=corr,
           arms={a: {ds: {k: smean(X, ds, k) for k in KEYS} for ds in DSS} for a, X in {**A, **B}.items()})
json.dump(out, open(os.path.join(HERE, 'valsel_ad.json'), 'w'), indent=1)
L = ['# AD: label-free re-selection by validation MSE (valsel_ad.py; rule in the docstring)', '',
     '## Selected settings (lowest seed-mean validation MSE in the tune3 pool)', '',
     '| dataset | pool size | selected (val-MSE) | test-selected (tuned) | Spearman(val MSE, test AUC-PR) | selected rank by test AUC-PR | tuned rank by val MSE |',
     '|---|--:|---|---|--:|--:|--:|']
for ds in DSS:
    c = corr[ds]
    L.append(f'| {ds} | {c["n"]} | `{sel[ds]}` | `{tun[ds]}` | {c["spearman"]:+.3f} | {c["sel_rank_by_test_aucpr"]} / {c["n"]} | {c["tuned_rank_by_score"]} / {c["n"]} |')
L += ['', '## Pool (seed means; sorted by validation MSE)', '']
for ds in DSS:
    L += [f'### {ds}', '', '| tag | first stage | val MSE | test AUC-PR % | energy µJ |', '|---|---|--:|--:|--:|']
    for c in sorted(pool[ds], key=lambda c: c['score']):
        mark = ' **(selected)**' if c['tag'] == sel[ds] else (' (tuned)' if c['tag'] == tun[ds] else '')
        L.append(f'| `{c["tag"]}`{mark} | {c["first_stage"]} | {c["score"]:.6f} | {100 * c["test_aucpr"]:.2f} | {c["energy"]:.2f} |')
    L.append('')
L += ['## Test metrics % (seed means) and energy µJ', '', '| row | MSL AUC-PR / ROC / PA-F1 | SMAP | PSM | mean AUC-PR | mean AUC-ROC | mean PA-F1 | mean raw F1 | mean energy |',
      '|---|---|---|---|--:|--:|--:|--:|--:|']
for a, X in {**A, **B}.items():
    cells = [' / '.join(f'{100 * smean(X, ds, k):.2f}' for k in ('aucpr', 'aucroc', 'pa_f1')) for ds in DSS]
    L.append(f'| {a} | ' + ' | '.join(cells) + ' | ' + ' | '.join(f'{100 * dm(X, k):.2f}' for k in MET) + f' | {dm(X, "syn_energy_uJ"):.2f} |')
L += ['', '## Readings of "comparable" (11-29 14:37): (가) >= weakest DNN, (나) % vs the DNN mean, (다) "A worse" for <= 2 of 5', '',
      '| row | metric | mean | DNN min / mean / max | rank of 6 | (가) | (나) % | worse | (다) |', '|---|---|--:|---|--:|---|--:|--:|---|']
for a in A:
    for k in MET:
        x = read[a][k]
        L.append(f'| {a} | {k} | {100 * x["mean"]:.2f} | {100 * x["dnn_min"]:.2f} / {100 * x["dnn_mean"]:.2f} / {100 * x["dnn_max"]:.2f} | {x["rank"]} | '
                 f'{"pass" if x["ga"] else "fail"} | {x["na_pct"]:+.2f} | {x["worse"]} / 5 | {"pass" if x["da"] else "fail"} |')
L += ['', '## AD rule, A vs each DNN', '', '| A | metric | B | R % | per-dataset r % | higher / lower | verdict | mean Δ | energy A/B (upper bound) |',
      '|---|---|---|--:|---|---|---|--:|--:|']
for c in comp:
    L.append(f'| {c["A"]} | {c["metric"]} | {c["B"]} | {c["R"]:+.2f} | ' + ' / '.join(f'{x:+.2f}' for x in c['r_ds']) +
             f' | {c["hi"]} / {c["lo"]} | {c["verdict"]} | {c["d_mean"]:+.4f} | {c["energy"]:.3f} |')
L += ['', '## val-MSE selected vs test-selected tuned (AD rule)', '', '| metric | R % | higher / lower | verdict | mean Δ | energy ratio |', '|---|--:|---|---|--:|--:|']
for k, c in sel_vs_tun.items():
    L.append(f'| {k} | {c["R"]:+.2f} | {c["hi"]} / {c["lo"]} | {c["verdict"]} | {c["d_mean"]:+.4f} | {c["energy"]:.3f} |')
open(os.path.join(HERE, 'valsel_ad.md'), 'w').write('\n'.join(L) + '\n')
print('ALL CHECKS PASSED' if not FAIL else f'{len(FAIL)} CHECK(S) FAILED')
sys.exit(2 if FAIL else 0)
