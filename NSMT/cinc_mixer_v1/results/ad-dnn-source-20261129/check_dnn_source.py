"""Cross-check of the AD DNN rows against the original papers (2026-11-29, exp/f-lif-pop-v3; no training; user 11-29 "우선적으로는
'원문 pdf'를 찾아서 성능 지표를 대조해줘").
Our rows (summarize_adtune2.py PAPER = results/ad-f1-20261128 paper_table9) were copied from NSMT Table 9. Sources read here (pdftotext
-layout of the arXiv PDFs, kept local):
  TimesNet (Wu et al., ICLR 2023), arXiv 2210.02186 (version of 2023-04-12, "Published as a conference paper at ICLR 2023"), Table 15
    "Full results for the anomaly detection task": ETSformer, Informer, Autoformer, FEDformer (PatchTST is not in this table);
  One Fits All / GPT4TS (Zhou et al., NeurIPS 2023), arXiv 2302.11939v6, Table 27 "Full results for the anomaly detection": PatchTST;
  NSMT.pdf (local, md5 84078f8d...) Table 9, to see where the copy differs.
Column orders are read from the table headers (TimesNet / OFA: SMD MSL SMAP SWaT PSM; NSMT: SMD MSL SMAP PSM SWAT) and checked.
Also: our G5 and IAND-all point-adjusted P / R / F1 (results/ad-f1-20261128/summary_ad_f1.json, 3-seed means) against the corrected rows.
usage (from cinc_mixer_v1/): python -B results/ad-dnn-source-20261129/check_dnn_source.py --timesnet <txt> --ofa <txt> --nsmt <txt>
"""
import argparse
import json
import os
import re
import sys

H = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
for k in ('timesnet', 'ofa', 'nsmt'):
    ap.add_argument('--' + k, required=True)
a = ap.parse_args()
NUM = re.compile(r'\d+\.\d+|\d+\.\d*')


def table(path, caption, names, order):
    L = open(path).read().splitlines()
    i = next(j for j, l in enumerate(L) if caption in l)
    hdr = next(l for l in L[i:i + 12] if 'SMD' in l and 'MSL' in l)
    got = re.findall(r'SMD|MSL|SMAP|SWaT|SWAT|PSM', hdr)
    if [g.upper() for g in got] != [o.upper() for o in order]:
        sys.exit(f'STOP: header order {got} != {order} in {path}')
    out = {}
    for n in names:
        row = next((l for l in L[i:i + 60] if re.match(r'\s*(\d+\s+)?' + re.escape(n) + r'\b', l)), None)
        if row is None:
            sys.exit(f'STOP: row {n} not found in {path}')
        body = re.sub(r'^\s*(\d+\s+)?' + re.escape(n) + r'\s*(\(\d{4}a?\))?', '', row)
        v = [float(x) for x in NUM.findall(body)][:16]
        if len(v) != 16:
            sys.exit(f'STOP: row {n} has {len(v)} numbers in {path}')
        out[n] = {ds: tuple(v[3 * j:3 * j + 3]) for j, ds in enumerate(order)}
        out[n]['avg'] = v[15]
    return out


TN = table(a.timesnet, 'Table 15: Full results for the anomaly detection task', ['ETSformer', 'Informer', 'Autoformer', 'FEDformer'],
           ['SMD', 'MSL', 'SMAP', 'SWaT', 'PSM'])
OF = table(a.ofa, 'Table 27: Full results for the anomaly detection', ['PatchTST'], ['SMD', 'MSL', 'SMAP', 'SWaT', 'PSM'])
NS = table(a.nsmt, 'Table 9: Full results on full data', ['ETSformer', 'PatchTST', 'Informer', 'Autoformer', 'FEDformer'],
           ['SMD', 'MSL', 'SMAP', 'PSM', 'SWAT'])
SRC = {**{n: ('TimesNet Table 15', TN[n]) for n in TN}, 'PatchTST': ('One Fits All Table 27', OF['PatchTST'])}
S = json.load(open(os.path.join(H, '..', 'ad-f1-20261128', 'summary_ad_f1.json')))
OURS = S['paper_table9']                                                   # our copy: [MSL, SMAP, PSM] x (P, R, F1)
DSS = ('MSL', 'SMAP', 'PSM')
rep = ['# AD DNN rows: our copy (from NSMT Table 9) vs the original papers', '',
       '| model | dataset | our copy P / R / F1 | original P / R / F1 | source | equal | original SWaT P / R / F1 |', '|---|---|---|---|---|---|---|']
mism, corr = [], {}
for n in ('ETSformer', 'PatchTST', 'Informer', 'Autoformer', 'FEDformer'):
    src, t = SRC[n]
    corr[n] = [list(t[ds]) for ds in DSS]
    for j, ds in enumerate(DSS):
        o = tuple(OURS[n][j]); g = t[ds]
        eq = all(abs(x - y) < 1e-9 for x, y in zip(o, g))
        if not eq:
            mism.append((n, ds))
        rep.append(f'| {n} | {ds} | {" / ".join(f"{x:.2f}" for x in o)} | {" / ".join(f"{x:.2f}" for x in g)} | {src} | {"yes" if eq else "**no**"} | '
                   + (' / '.join(f'{x:.2f}' for x in t['SWaT']) if ds == 'PSM' else '') + ' |')
    if any(abs(x - y) > 1e-9 for j, ds in enumerate(DSS) for x, y in zip(NS[n][ds], OURS[n][j])):
        sys.exit(f'STOP: our copy of {n} differs from NSMT Table 9 itself')
rep += ['', f'Mismatches: {len(mism)} of 15 (model, dataset) cells: {mism}. Our copy equals NSMT Table 9 in all 15 cells (checked).', '']
rep += ['NSMT Table 9 vs the originals, PSM and SWaT columns:', '', '| model | NSMT PSM | NSMT SWaT | original PSM | original SWaT |', '|---|---|---|---|---|']
f = lambda t: ' / '.join(f'{x:.2f}' for x in t)
for n in corr:
    rep.append(f'| {n} | {f(NS[n]["PSM"])} | {f(NS[n]["SWAT"])} | {f(SRC[n][1]["PSM"])} | {f(SRC[n][1]["SWaT"])} |')
# our models vs the corrected rows (point-adjusted F1, the TSLib / paper convention)
arms = {'G5 (MSL / SMAP OR, PSM IAND)': S['arms']['G5 (MSL / SMAP OR, PSM IAND)'], 'IAND-all': S['arms']['IAND-all']}
rep += ['', '## Our models (11-19 / 11-28 runs, 3-seed means, point-adjusted F1 %) vs the DNN rows', '',
        '| row | MSL | SMAP | PSM | mean of 3 |', '|---|--:|--:|--:|--:|']
res = {}
for nm, A in arms.items():
    v = [100 * A[ds]['pa_f1'] for ds in DSS]
    rep.append(f'| {nm} | ' + ' | '.join(f'{x:.2f}' for x in v) + f' | {sum(v) / 3:.2f} |')
    res[nm] = v
for lab, tab in (('original', corr), ('NSMT copy', {n: OURS[n] for n in corr})):
    for n, t in tab.items():
        v = [t[j][2] for j in range(3)]
        rep.append(f'| {n} ({lab}) | ' + ' | '.join(f'{x:.2f}' for x in v) + f' | {sum(v) / 3:.2f} |')
rep += ['', '## Differences (ours - DNN, F1 %p; positive = ours higher), original rows', '', '| ours | DNN | MSL | SMAP | PSM | mean of 3 |', '|---|---|--:|--:|--:|--:|']
diff = {}
for nm, v in res.items():
    for n, t in corr.items():
        d = [v[j] - t[j][2] for j in range(3)]
        diff[f'{nm} - {n}'] = d + [sum(d) / 3]
        rep.append(f'| {nm} | {n} | ' + ' | '.join(f'{x:+.2f}' for x in d) + f' | {sum(d) / 3:+.2f} |')
wins = {nm: sum(1 for n in corr if diff[f'{nm} - {n}'][3] > 0) for nm in res}
rep += ['', 'Rows beaten on the mean F1 of the three datasets: ' + ', '.join(f'{nm} {w} of 5' for nm, w in wins.items()), '']
open(os.path.join(H, 'dnn_source.md'), 'w').write('\n'.join(rep) + '\n')
json.dump(dict(original=corr, nsmt_copy={n: OURS[n] for n in corr}, mismatches=mism, ours=res, diff=diff, wins=wins,
               sources={'TimesNet': 'arXiv 2210.02186 (2023-04-12), Table 15', 'One Fits All': 'arXiv 2302.11939v6, Table 27'}),
          open(os.path.join(H, 'dnn_source.json'), 'w'), indent=1)
print('\n'.join(rep))
