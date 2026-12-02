"""make_refs_rest.py (2026-12-02, exp/f-lif-pop-v3; pre-registration "remaining NSMT forecasting datasets"; user 12-02: compare with the
SNN baselines and then the DNN baselines). No training. Reference rows (input 96, H 96 / 192 / 336 / 720 / Avg, MSE and MAE) for
Weather, Electricity (ECL), Traffic, Exchange (and the 4 ETT datasets, from the same published tables, for the 8-dataset table), read
from the published tables (pdftotext -layout text, kept local):
  SNN  SpikF                                  SpikF (ICML 2025) Table 11 "Full results of long-term prediction" (column SpikF)
       (SpikeRNN / iSpikformer: no input-96 values for these datasets in SpikF or NSMT; none used)
  DNN  the 5 rows of the NSMT paper's Table 13: Informer, FEDformer, ETSformer, Autoformer from TimesNet (ICLR 2023) Table 13;
       PatchTST from SpikF Table 11 (TimesNet has no PatchTST). Autoformer is also in SpikF Table 11 (cross-check, report).
Values written = the published sources (not the NSMT paper, which is not published, user 11-24). Every NSMT Table 13 number of the
8 datasets is compared with them; mismatches are listed (report).
Checks (fail closed, exit 2): 40 rows parsed per table in the expected dataset order; the ETT horizon rows parsed here equal refs16.json
(SpikF from SpikF Table 11; Informer / FEDformer / ETSformer / Autoformer from TimesNet; PatchTST from SpikF; and NSMT Table 13's ETT
rows), which validates the column and row mapping. ETT Avg rows that differ are listed (first run: PatchTST ETTh1 Avg MAE 0.455 in
NSMT Table 13 / refs16.json vs 0.454 in SpikF Table 11; the 11-24 trace checked horizon cells only).
usage (from cinc_mixer_v1/): python -B results/check-fcrest-20261202/make_refs_rest.py <timesnet_layout.txt> <spikf_layout.txt> <nsmt_layout.txt>
      -> results/check-fcrest-20261202/{refs_rest.json, refs_rest.txt}
"""
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(HERE)
HO = ('96', '192', '336', '720', 'Avg')


def stop(m):
    print('STOP:', m); sys.exit(2)


def rows_after(path, title, n, k):
    L = open(path, encoding='utf-8').read().splitlines()
    i = next((j for j, l in enumerate(L) if title in l), None)
    if i is None:
        stop(f'{title!r} not found in {path}')
    rx = re.compile(r'(?:^|\s)(96|192|336|720|Avg)\s+((?:\d+\.\d+\s+){%d}\d+\.\d+)(?:\s|$)' % (n - 1))
    out = []
    for l in L[i:i + 600]:
        m = rx.search(l)
        if m:
            out.append((m.group(1), [float(x) for x in m.group(2).split()]))
        if len(out) == k:
            break
    if len(out) != k:
        stop(f'{path}: {len(out)} rows after {title!r} (want {k})')
    return out


def table(path, title, models, dsorder):
    rows = rows_after(path, title, 2 * len(models), 5 * len(dsorder))
    t = {}
    for b, ds in enumerate(dsorder):
        for j, h in enumerate(HO):
            lab, v = rows[5 * b + j]
            if lab != h:
                stop(f'{path}: {ds} row {j} label {lab} (want {h})')
            for mi, m in enumerate(models):
                t.setdefault(m, {})[f'{ds} {h}'] = [v[2 * mi], v[2 * mi + 1]]
    return t


tn_p, sf_p, ns_p = sys.argv[1:4]
TN = table(tn_p, 'Table 13: Full results for the long-term forecasting task',
           ['TimesNet', 'ETSformer', 'LightTS', 'DLinear', 'FEDformer', 'Stationary', 'Autoformer', 'Pyraformer', 'Informer', 'LogTrans',
            'Reformer', 'LSSL', 'LSTM'], ['ETTm1', 'ETTm2', 'ETTh1', 'ETTh2', 'Electricity', 'Traffic', 'Weather', 'Exchange'])
SF = table(sf_p, 'Table 11. Full results of long-term prediction',
           ['SpikF', 'iTransformer', 'RLinear', 'PatchTST', 'Crossformer', 'TimesNet', 'DLinear', 'SCINet', 'Autoformer'],
           ['Electricity', 'Weather', 'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Traffic', 'Exchange'])
NS = table(ns_p, 'Table 13: Full results on full data', ['Informer', 'FEDformer', 'PatchTST', 'ETSformer', 'Autoformer', 'NSMT'],
           ['ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Traffic', 'Electricity', 'Exchange', 'Weather'])
# mapping check on ETT
r16 = json.load(open(os.path.join(R, 'ett-full16-20261124', 'refs16.json')))['models']
ETT = [f'{d} {h}' for d in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2') for h in HO[:4]]   # horizon cells (the 11-24 trace scope)
ETTA = [f'{d} Avg' for d in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')]
src = {'SpikF': SF['SpikF'], 'Informer': TN['Informer'], 'FEDformer': TN['FEDformer'], 'ETSformer': TN['ETSformer'],
       'Autoformer': TN['Autoformer'], 'PatchTST': SF['PatchTST']}
bad = [(m, c) for m in src for c in ETT if src[m][c] != r16[m]['rows'][c]]
bad += [(m + ' (NSMT)', c) for m in ('Informer', 'FEDformer', 'PatchTST', 'ETSformer', 'Autoformer') for c in ETT if NS[m][c] != r16[m]['rows'][c]]
if bad:
    stop(f'ETT mapping check failed for {len(bad)} cells, e.g. {bad[:5]}')
avg_diff = [(m, c, r16[m]['rows'][c], src[m][c]) for m in src for c in ETTA if src[m][c] != r16[m]['rows'][c]]   # report only
NEW = ('Weather', 'Electricity', 'Traffic', 'Exchange')
ALL = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2') + NEW                   # ETT rows also from the published sources (for the 8-dataset table)
cells = [f'{d} {h}' for d in ALL for h in HO]
out = {'datasets': list(ALL), 'horizons': list(HO), 'models': {}, 'source_md5': {}}
for name, p in (('timesnet', tn_p), ('spikf', sf_p), ('nsmt', ns_p)):
    out['source_md5'][name] = hashlib.md5(open(p, 'rb').read()).hexdigest()
roles = {'SpikF': ('SNN', 'SpikF Table 11'), 'Informer': ('DNN', 'TimesNet Table 13'), 'FEDformer': ('DNN', 'TimesNet Table 13'),
         'PatchTST': ('DNN', 'SpikF Table 11'), 'ETSformer': ('DNN', 'TimesNet Table 13'), 'Autoformer': ('DNN', 'TimesNet Table 13')}
for m, (role, s) in roles.items():
    out['models'][m] = dict(role=role, source=s, rows={c: src[m][c] for c in cells})
L = ['# Reference rows for Weather / Electricity / Traffic / Exchange (input 96), from the published tables', '',
     f'source text md5: {out["source_md5"]}', 'ETT mapping check: every ETT horizon cell (16 x 6 models + NSMT Table 13 DNN rows) of the parsed tables equals refs16.json (PASS)',
     'ETT Avg rows, refs16.json (taken from NSMT Table 13 / 14) vs the published source (report): ' +
     ('; '.join(f'{m} {c}: refs16 {x} vs source {y}' for m, c, x, y in avg_diff) if avg_diff else 'all equal'), '',
     '## NSMT Table 13 vs the published sources (report; the published values are used)', '', '| model | cell | NSMT Table 13 | source value | source |', '|---|---|---|---|---|']
nm = 0
for m in ('Informer', 'FEDformer', 'PatchTST', 'ETSformer', 'Autoformer'):
    for c in cells:
        if NS[m][c] != src[m][c]:
            nm += 1
            L.append(f'| {m} | {c} | {NS[m][c][0]:.3f} / {NS[m][c][1]:.3f} | {src[m][c][0]:.3f} / {src[m][c][1]:.3f} | {roles[m][1]} |')
L += ['', f'mismatching cells: {nm} of {5 * len(cells)} (each cell = MSE / MAE pair; 8 datasets x 5 rows incl. Avg)']
ac = sum(TN['Autoformer'][c] != SF['Autoformer'][c] for c in cells)
L.append(f'Autoformer TimesNet Table 13 vs SpikF Table 11 on the 8 datasets: {ac} of {len(cells)} cells differ')
L += ['', '## SpikF (SNN) and NSMT Table 13 NSMT column, dataset averages (Avg rows as published)', '', '| dataset | SpikF | NSMT (paper, not used) |', '|---|---|---|']
for d in NEW:
    L.append(f'| {d} | {SF["SpikF"][d + " Avg"][0]:.3f} / {SF["SpikF"][d + " Avg"][1]:.3f} | {NS["NSMT"][d + " Avg"][0]:.3f} / {NS["NSMT"][d + " Avg"][1]:.3f} |')
json.dump(out, open(os.path.join(HERE, 'refs_rest.json'), 'w'), indent=1)
open(os.path.join(HERE, 'refs_rest.txt'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
