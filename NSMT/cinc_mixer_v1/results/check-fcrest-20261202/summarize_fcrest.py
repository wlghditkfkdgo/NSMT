"""summarize_fcrest.py (2026-12-03, exp/f-lif-pop-v3; PROJECT_LOG 12-02 23:37 pre-registration "remaining NSMT forecasting datasets",
section 5; written while the pool ran, before any result was read). No training.
Inputs: the 48 head-refit JSONs (refit/<DS>_H<PL>_seed<S>.json: Weather / Electricity / Traffic from suite flif-v1-fc-rest-nsmt,
Exchange from flif-v1-fc-exchange-nsmt), refs_rest.json (published reference rows, 8 datasets), the ETT final of 12-02 21:41
(check-hreg-20261202/hreg_adopt.json) for the 8-dataset table, results/flif-v1-fc-rest-nsmt/raw.txt (sha check).
  ours      per cell (dataset, horizon) the mean over seeds 42 / 7 / 2026; dataset Avg = mean of the 4 horizon cells. Main = head weight
            decay 3 (arm '3'); the trained head (arm 'keep') is reported too.
  refs      published cell values; dataset Avg = the published Avg row.
  K1 (SNN, main)  per dataset: margin = SpikF - ours (MSE, MAE); both >= +0.001 -> 'ours better', both <= -0.001 -> 'SpikF better',
            else 'within 0.001 / mixed'; and the number of horizon cells (of 4) where ours is lower, for MSE and MAE
  K2 (DNN)  per dataset, the same margin rule against Informer, FEDformer, PatchTST, ETSformer, Autoformer; rows beaten
  K3 (paper tables)  (i) Weather / Electricity / Traffic / Exchange per horizon + Avg: Ours, SpikF and the 5 DNN rows; (ii) the 8-dataset
            Avg table (ETT from 21:41, references from refs_rest.json = published sources); bold = best, underline = second best on the
            3-decimal values shown (ties share); 1st count; Markdown and LaTeX
  K4 (report)  wd 3 vs trained head per dataset: R % = mean over the 4 cells of the seed-mean r = 100 (A - B) / B; pairs lower of 12
  energy    logged syops energy (syn_energy_uJ) of ours, per dataset at H720 and the mean over the 4 horizons; SpikF energy not measured
Fail closed (exit 2): not exactly the 48 (dataset, horizon, seed) refit JSONs; arms keep / 3 missing; a non-finite value; keep test MSE !=
logged (relative 1e-5); forward-path test of arm 3 != cached (relative 1e-5); a new-suite run without exactly one RESULT line in raw.txt,
or with a sha other than --sha; a missing reference cell.
usage (from cinc_mixer_v1/): python -B results/check-fcrest-20261202/summarize_fcrest.py --sha <training sha>
       [--refit_dir <dir>] [--raw <raw.txt>] [--out_dir <dir>]
"""
import argparse
import glob
import json
import math
import os
import statistics as st
import sys

D = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(D)
ap = argparse.ArgumentParser()
ap.add_argument('--sha', required=True)
ap.add_argument('--refit_dir', default=os.path.join(D, 'refit'))
ap.add_argument('--raw', default=os.path.join(R, 'flif-v1-fc-rest-nsmt', 'raw.txt'))
ap.add_argument('--out_dir', default=D)
a = ap.parse_args()
NEW = ('Weather', 'Electricity', 'Traffic', 'Exchange')
ETT = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
HS = ('96', '192', '336', '720')
SEEDS = ('42', '7', '2026')
DNN = ('Informer', 'FEDformer', 'PatchTST', 'ETSformer', 'Autoformer')
COLS = ('Ours', 'SpikF') + DNN
SU = {'Weather': 'flif-v1-fc-rest-nsmt', 'Electricity': 'flif-v1-fc-rest-nsmt', 'Traffic': 'flif-v1-fc-rest-nsmt',
      'Exchange': 'flif-v1-fc-exchange-nsmt'}
M = 0.001
EPS = 1e-12


def stop(m):
    print('STOP: ' + m)
    sys.exit(2)


def fin(x, w):
    if not (isinstance(x, (int, float)) and math.isfinite(x)):
        stop(f'non-finite {w}: {x}')
    return x


# ---------- refit JSONs ----------
runs = {}
for p in sorted(glob.glob(os.path.join(a.refit_dir, '*.json'))):
    o = json.load(open(p))
    k = (o['ds'], o['pl'], o['seed'])
    if k in runs:
        stop(f'duplicate run {k}')
    runs[k] = o
want = {(d, h, s) for d in NEW for h in HS for s in SEEDS}
if set(runs) != want:
    stop(f'refit runs: {len(runs)}; missing {sorted(want - set(runs))[:4]}, extra {sorted(set(runs) - want)[:4]}')
raw = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in open(a.raw) if l.startswith('RESULT')]
for k, o in runs.items():
    if o['suite'] != SU[k[0]]:
        stop(f'{k}: suite {o["suite"]}')
    for arm in ('keep', '3'):
        if arm not in o['arms']:
            stop(f'{k}: arm {arm} missing')
        for f in ('val_mae', 'test_mse', 'test_mae'):
            fin(o['arms'][arm][f], f'{k} {arm} {f}')
    if abs(o['arms']['keep']['test_mse'] - o['logged_mse']) > 1e-5 * o['logged_mse']:
        stop(f'{k}: keep test MSE != logged')
    for f in ('mse', 'mae'):
        x, y = o['arms']['3'].get(f'fwd_test_{f}', float('nan')), o['arms']['3'][f'test_{f}']
        if not (math.isfinite(x) and abs(x - y) <= 1e-5 * abs(y)):
            stop(f'{k}: forward test {f} != cached')
    fin(o['syn_energy_uJ'], f'{k} energy')
    if k[0] != 'Exchange':
        m = [r for r in raw if (r.get('ds'), r.get('pl'), r.get('seed'), r.get('tag')) == (k[0], k[1], k[2], o['tag'])]
        if len(m) != 1:
            stop(f'{k}: {len(m)} RESULT lines in {a.raw}')
        if m[0].get('sha') != a.sha:
            stop(f'{k}: sha {m[0].get("sha")} != {a.sha}')
        if abs(float(m[0]['mse']) - o['logged_mse']) > 1e-12:
            stop(f'{k}: logged MSE differs from raw.txt')
refs = json.load(open(os.path.join(D, 'refs_rest.json')))['models']
for m in ('SpikF',) + DNN:
    for d in ETT + NEW:
        for h in HS + ('Avg',):
            v = refs[m]['rows'].get(f'{d} {h}')
            if v is None or len(v) != 2:
                stop(f'reference {m} {d} {h} missing')
            fin(v[0], m); fin(v[1], m)
ett = json.load(open(os.path.join(R, 'check-hreg-20261202', 'hreg_adopt.json')))['per_cell']

# ---------- values ----------
V = {}                                                            # (model, ds, h) -> (mse, mae); h includes 'Avg'


def ours_cell(d, h, arm):
    rs = [runs[(d, h, s)]['arms'][arm] for s in SEEDS]
    return (st.mean(r['test_mse'] for r in rs), st.mean(r['test_mae'] for r in rs))


for d in NEW:
    for h in HS:
        V[('Ours', d, h)] = ours_cell(d, h, '3')
        V[('Ours-keep', d, h)] = ours_cell(d, h, 'keep')
    for arm in ('Ours', 'Ours-keep'):
        V[(arm, d, 'Avg')] = tuple(st.mean(V[(arm, d, h)][i] for h in HS) for i in (0, 1))
for d in ETT:
    for h in HS:
        V[('Ours', d, h)] = tuple(ett[f'{d} {h}']['wd3'])
        V[('Ours-keep', d, h)] = tuple(ett[f'{d} {h}']['keep'])
    for arm in ('Ours', 'Ours-keep'):
        V[(arm, d, 'Avg')] = tuple(st.mean(V[(arm, d, h)][i] for h in HS) for i in (0, 1))
for m in ('SpikF',) + DNN:
    for d in ETT + NEW:
        for h in HS + ('Avg',):
            V[(m, d, h)] = tuple(refs[m]['rows'][f'{d} {h}'])


def verdict(ref, ours):
    dm, da = ref[0] - ours[0], ref[1] - ours[1]
    if dm >= M - EPS and da >= M - EPS:
        return dm, da, 'ours better'
    if dm <= -M + EPS and da <= -M + EPS:
        return dm, da, 'ref better'
    return dm, da, 'within 0.001 / mixed'


out = {'K1': {}, 'K2': {}, 'K4': {}, 'energy': {}, 'cells': {f'{m} {d} {h}': V[(m, d, h)] for (m, d, h) in V}}
L = ['# Remaining NSMT forecasting datasets: summary (summarize_fcrest.py)', '',
     f'training sha {a.sha}; 48 head refits; ours = seed means (42 / 7 / 2026), head weight decay 3 (fixed in advance from ETT) unless noted', '',
     '## K1 (SNN, main): ours vs SpikF (SpikF Table 11), dataset Avg; margin = SpikF - ours', '',
     '| dataset | ours (wd 3) MSE / MAE | ours (trained head) | SpikF | margin MSE / MAE | verdict | cells lower MSE / MAE (of 4) |', '|---|---|---|---|---|---|---|']
for d in NEW:
    o, k, s_ = V[('Ours', d, 'Avg')], V[('Ours-keep', d, 'Avg')], V[('SpikF', d, 'Avg')]
    dm, da, v = verdict(s_, o)
    lo = (sum(V[('Ours', d, h)][0] < V[('SpikF', d, h)][0] for h in HS), sum(V[('Ours', d, h)][1] < V[('SpikF', d, h)][1] for h in HS))
    v = v.replace('ref better', 'SpikF better')
    out['K1'][d] = dict(ours=o, ours_keep=k, spikf=s_, margin_mse=dm, margin_mae=da, verdict=v, cells_lower=lo)
    L.append(f'| {d} | {o[0]:.4f} / {o[1]:.4f} | {k[0]:.4f} / {k[1]:.4f} | {s_[0]:.3f} / {s_[1]:.3f} | {dm:+.4f} / {da:+.4f} | **{v}** | {lo[0]} / {lo[1]} |')
L += ['', '## K2 (DNN): ours (wd 3) vs the 5 DNN rows, dataset Avg; margin = row - ours (MSE / MAE)', '',
      '| dataset | ' + ' | '.join(DNN) + ' | rows beaten (both >= 0.001) |', '|---|' + '---|' * (len(DNN) + 1)]
for d in NEW:
    cells_, nb = [], 0
    out['K2'][d] = {}
    for m in DNN:
        dm, da, v = verdict(V[(m, d, 'Avg')], V[('Ours', d, 'Avg')])
        nb += v == 'ours better'
        out['K2'][d][m] = dict(margin_mse=dm, margin_mae=da, verdict=v)
        cells_.append(f'{dm:+.4f} / {da:+.4f}' + (' ✓' if v == 'ours better' else ''))
    out['K2'][d]['rows_beaten'] = nb
    L.append(f'| {d} | ' + ' | '.join(cells_) + f' | {nb} / 5 |')
L += ['', '## K4 (report): head weight decay 3 vs trained head (A = wd 3, B = trained)', '',
      '| dataset | MSE R % | MSE pairs lower (of 12) | MAE R % | MAE pairs lower | Avg d MSE / MAE |', '|---|--:|--:|--:|--:|---|']
for d in NEW:
    rr = {}
    for i, f in enumerate(('test_mse', 'test_mae')):
        cr, lo = [], 0
        for h in HS:
            r_ = [100 * (runs[(d, h, s)]['arms']['3'][f] - runs[(d, h, s)]['arms']['keep'][f]) / runs[(d, h, s)]['arms']['keep'][f] for s in SEEDS]
            lo += sum(x < 0 for x in r_)
            cr.append(st.mean(r_))
        rr[f] = (st.mean(cr), lo)
    dd = (V[('Ours', d, 'Avg')][0] - V[('Ours-keep', d, 'Avg')][0], V[('Ours', d, 'Avg')][1] - V[('Ours-keep', d, 'Avg')][1])
    out['K4'][d] = dict(mse=rr['test_mse'], mae=rr['test_mae'], d_avg=dd)
    L.append(f'| {d} | {rr["test_mse"][0]:+.3f} | {rr["test_mse"][1]} | {rr["test_mae"][0]:+.3f} | {rr["test_mae"][1]} | {dd[0]:+.5f} / {dd[1]:+.5f} |')
L += ['', '## Energy of ours (syops, uJ; logged, seed mean); SpikF energy not measured on these datasets', '', '| dataset | H720 | mean of 4 horizons |', '|---|--:|--:|']
for d in NEW:
    e720 = st.mean(runs[(d, '720', s)]['syn_energy_uJ'] for s in SEEDS)
    e4 = st.mean(st.mean(runs[(d, h, s)]['syn_energy_uJ'] for s in SEEDS) for h in HS)
    out['energy'][d] = dict(h720=e720, mean4=e4)
    L.append(f'| {d} | {e720:.2f} | {e4:.2f} |')


# ---------- K3 paper tables ----------
def marks(vals):
    u = sorted(set(vals.values()))
    return {m: ('b' if v == u[0] else 'u' if len(u) > 1 and v == u[1] else '') for m, v in vals.items()}


def fmt(s, mk, tex):
    if tex:
        return {'b': f'\\textbf{{{s}}}', 'u': f'\\underline{{{s}}}', '': s}[mk]
    return {'b': f'**{s}**', 'u': f'<u>{s}</u>', '': s}[mk]


def table(rows, tex):
    first = {m: 0 for m in COLS}
    body = []
    for d, h in rows:
        cells_ = []
        mk = [marks({m: round(V[(m, d, h)][i], 3) for m in COLS}) for i in (0, 1)]
        for m in COLS:
            for i in (0, 1):
                cells_.append(fmt(f'{V[(m, d, h)][i]:.3f}', mk[i][m], tex))
                first[m] += mk[i][m] == 'b'
        body.append((d, h, cells_))
    return body, first


T1_rows = [(d, h) for d in NEW for h in HS + ('Avg',)]
T2_rows = [(d, 'Avg') for d in ETT + NEW]
b1, f1 = table(T1_rows, False)
b2, f2 = table(T2_rows, False)
P = ['# Paper tables: forecasting, look-back 96 (generated by summarize_fcrest.py)', '',
     '## Table D. Weather / Electricity / Traffic / Exchange: Ours vs SpikF (SNN) and the DNN baselines', '',
     '| Dataset | H | ' + ' | '.join(f'{m} MSE | {m} MAE' for m in COLS) + ' |', '|---|---|' + '--:|' * (2 * len(COLS))]
for d, h, c in b1:
    P.append(f'| {d if h == "96" else ""} | {h} | ' + ' | '.join(c) + ' |')
P.append('| 1st Count | | ' + ' | '.join(f'{f1[m]} | ' for m in COLS).rstrip(' |') + ' |')
P += ['', '## Table E. Eight datasets, averages over the 4 horizons', '', '| Dataset | ' + ' | '.join(f'{m} MSE | {m} MAE' for m in COLS) + ' |',
      '|---|' + '--:|' * (2 * len(COLS))]
for d, h, c in b2:
    P.append(f'| {d} | ' + ' | '.join(c) + ' |')
P.append('| 1st Count | ' + ' | '.join(f'{f2[m]} | ' for m in COLS).rstrip(' |') + ' |')
P += ['', 'Notes: Ours = SpkMixer (LIF), mean of 3 seeds, forecast head re-trained with weight decay 3 (value chosen on ETT test, user '
      'decision 12-02; fixed in advance for Weather / Electricity / Traffic / Exchange). SpikF from SpikF (ICML 2025) Table 11; Informer, '
      'FEDformer, ETSformer, Autoformer from TimesNet (ICLR 2023) Table 13; PatchTST from SpikF Table 11. Avg of the baselines = '
      'published Avg rows. Bold = best, underline = second best (3-decimal values shown).']
out['first_count'] = dict(table_D=f1, table_E=f2)
# LaTeX
bt1, _ = table(T1_rows, True)
bt2, _ = table(T2_rows, True)
TX = ['% generated by summarize_fcrest.py; needs \\usepackage{booktabs,multirow,graphicx}; not compiled here', '\\begin{table*}[t]', '\\centering',
      '\\caption{Long-term forecasting results (look-back window 96). Lower is better. Best in \\textbf{bold}, second best \\underline{underlined}.}',
      '\\label{tab:fc_rest}', '\\resizebox{\\linewidth}{!}{', '\\begin{tabular}{ll' + 'cc' * len(COLS) + '}', '\\toprule',
      '\\multicolumn{2}{c}{Models} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{m}}}' for m in COLS) + ' \\\\',
      ' '.join(f'\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(len(COLS))),
      '\\multicolumn{2}{c}{Metric} & ' + ' & '.join('MSE & MAE' for _ in COLS) + ' \\\\', '\\midrule']
for d, h, c in bt1:
    TX.append((f'\\multirow{{5}}{{*}}{{{d}}}' if h == '96' else '') + f' & {h} & ' + ' & '.join(c) + ' \\\\')
    if h == 'Avg':
        TX.append('\\midrule')
TX += ['\\multicolumn{2}{c}{1st Count} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{f1[m]}}}' for m in COLS) + ' \\\\', '\\bottomrule',
       '\\end{tabular}}', '\\end{table*}', '', '\\begin{table*}[t]', '\\centering',
       '\\caption{Long-term forecasting results averaged over the prediction lengths \\{96, 192, 336, 720\\} (look-back window 96).}',
       '\\label{tab:fc_avg8}', '\\resizebox{\\linewidth}{!}{', '\\begin{tabular}{l' + 'cc' * len(COLS) + '}', '\\toprule',
       'Models & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{m}}}' for m in COLS) + ' \\\\',
       ' '.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(COLS))),
       'Metric & ' + ' & '.join('MSE & MAE' for _ in COLS) + ' \\\\', '\\midrule']
for d, h, c in bt2:
    TX.append(f'{d} & ' + ' & '.join(c) + ' \\\\')
TX += ['\\midrule', '1st Count & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{f2[m]}}}' for m in COLS) + ' \\\\', '\\bottomrule', '\\end{tabular}}', '\\end{table*}']
os.makedirs(a.out_dir, exist_ok=True)
open(os.path.join(a.out_dir, 'summary_fcrest.md'), 'w').write('\n'.join(L) + '\n')
open(os.path.join(a.out_dir, 'paper_tables_fcrest.md'), 'w').write('\n'.join(P) + '\n')
open(os.path.join(a.out_dir, 'paper_tables_fcrest.tex'), 'w').write('\n'.join(TX) + '\n')
json.dump(out, open(os.path.join(a.out_dir, 'summary_fcrest.json'), 'w'), indent=1)
print('\n'.join(L))
print()
print('\n'.join(P))
