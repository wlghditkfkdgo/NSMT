"""paper_tables.py (2026-12-02, exp/f-lif-pop-v3; user request 12-02: "SpikF의 결과는 원문 값을 그대로 차용 ... ETT: NSMT원문-예측표에 선택된
SNN baseline값들과 비교, MIT-BIH 분류: NSMT원문-분류표에 선택된 SNN baseline들과 비교 ... '논문용 표로'"). No training; tables only.
  T1  ETT long-term forecasting, look-back 96, SNN models. Ours = SpkMixer (LIF, muxlin IAND; the 48 first-chain bodies + forecast head
      refit with head-only weight decay 3, user decision 12-02, PROJECT_LOG 21:41; seed means of 42 / 7 / 2026). Baselines = the SNN rows of
      the NSMT paper's forecasting tables (Table 4 / 14): SpikF, SpikeRNN, iSpikformer, with the values published in SpikF (ICML 2025)
      Table 12 (= NSMT Table 14 on all 20 rows; refs16.json, checked 11-24). NSMT itself is left out (user 11-24).
      Avg rows: baselines = their published Avg rows; ours = mean of the 4 horizons. Bold = best, underline = second best, decided on
      the 3-decimal values shown (ties share the mark). 1st count over the 40 entries (20 rows x MSE / MAE).
  T2  energy at H720 per dataset (syops, uJ; AC 0.9 pJ, MAC 4.6 pJ): ours (logged syn_energy_uJ, seed mean) vs SpikF (syops count of the
      official SpikF code and trained H720 checkpoints, our recount, results/ett-full16-20261124/spikf16). SpikeRNN / iSpikformer: none.
      ETTm1: the recount and SpikF's own run log both give 1050.53 uJ; the NSMT paper Table 6 prints 1050.47 (= its ETTh2 value). 1050.53 is used.
  (First run printed the MIT-BIH bold / underline marks with "lower is better" for accuracy and F1; fixed, with a direction self-check.)
  T3  MIT-BIH (5 classes): ours = SpkMixer IAND lr 0.01 (MIT-BIH base, user 11-28; seed means, macro-F1, last-epoch weights, beat-level
      random 70 / 30 split; results/mitbih-lit-20261128/summary_mitbih_lit.json) vs the SNN ECG models of the NSMT paper's Table 5,
      values as printed there (the NSMT row is left out). Those values come from each model's own paper; they were NOT re-checked
      against the original papers here, and their splits / F1 definitions / energy methods differ. Rana and Kim report power (mW): not ranked.
Fail closed (exit 2): a missing / non-finite value; ours != hreg_adopt.json per_cell (1e-12); a Table 5 number not on its row's line of
the NSMT PDF text (pdftotext -layout); summary_mitbih_lit.json literature != the Table 5 numbers used here.
usage (from cinc_mixer_v1/): python -B results/paper-tables-20261202/paper_tables.py [--pdf <NSMT.pdf>]
      -> results/paper-tables-20261202/{paper_tables.md, paper_tables.tex, paper_tables.json}
"""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics as st
import subprocess
import sys

D = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(D)
ap = argparse.ArgumentParser()
ap.add_argument('--pdf', default='/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/papers/NSMT.pdf')
a = ap.parse_args()
DS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
HS = ('96', '192', '336', '720')
SEEDS = ('42', '7', '2026')
BASE = ('SpikF', 'SpikeRNN', 'iSpikformer')
MODELS = ('Ours',) + BASE


def stop(m):
    print('STOP: ' + m)
    sys.exit(2)


def fin(x, what):
    if not (isinstance(x, (int, float)) and math.isfinite(x)):
        stop(f'non-finite {what}: {x}')
    return x


# ---------- ETT ----------
refs = json.load(open(os.path.join(R, 'ett-full16-20261124', 'refs16.json')))['models']
adopt = json.load(open(os.path.join(R, 'check-hreg-20261202', 'hreg_adopt.json')))
runs = json.load(open(os.path.join(R, 'check-hreg-20261202', 'hreg_refit.json')))['runs']
by = {}
for r in runs:
    k = (r['ds'], r['pl'], r['seed'])
    if k in by:
        stop(f'duplicate run {k}')
    by[k] = r
val = {}                                                          # (model, ds, h) -> (mse, mae)
sd = {}
for ds in DS:
    for h in HS:
        rs = [by.get((ds, h, s)) for s in SEEDS]
        if None in rs:
            stop(f'missing run {ds} H{h}')
        m = (st.mean(fin(r['arms']['3']['test_mse'], 'mse') for r in rs), st.mean(fin(r['arms']['3']['test_mae'], 'mae') for r in rs))
        pc = adopt['per_cell'][f'{ds} {h}']['wd3']
        if abs(m[0] - pc[0]) > 1e-12 or abs(m[1] - pc[1]) > 1e-12:
            stop(f'ours {ds} H{h} != hreg_adopt.json')
        val[('Ours', ds, h)] = m
        sd[(ds, h)] = (st.stdev(r['arms']['3']['test_mse'] for r in rs), st.stdev(r['arms']['3']['test_mae'] for r in rs))
        val[('Ours', ds, h, 'E')] = st.mean(fin(r['syn_energy_uJ'], 'energy') for r in rs)
    val[('Ours', ds, 'Avg')] = tuple(st.mean(val[('Ours', ds, h)][i] for h in HS) for i in (0, 1))
    for b in BASE:
        for h in HS + ('Avg',):
            v = refs[b]['rows'].get(f'{ds} {h}')
            if v is None or len(v) != 2:
                stop(f'missing {b} {ds} {h}')
            val[(b, ds, h)] = (fin(v[0], b), fin(v[1], b))
SPE = {}
for ds in DS:
    for r in csv.DictReader(open(os.path.join(R, 'ett-full16-20261124', 'spikf16', f'spikf_syops_{ds}.csv'))):
        if r['pl'] == '720':
            if 'trained' not in r['weights']:
                stop(f'SpikF H720 energy of {ds} not from a trained checkpoint')
            SPE[ds] = fin(float(r['energy_uJ']), 'SpikF energy')
if set(SPE) != set(DS):
    stop('SpikF H720 energy incomplete')


def marks(vals, higher=False):                                    # vals: model -> displayed float; lower is better unless higher
    u = sorted(set(vals.values()), reverse=higher)
    return {m: ('b' if v == u[0] else 'u' if len(u) > 1 and v == u[1] else '') for m, v in vals.items()}


ROWS = [(ds, h) for ds in DS for h in HS + ('Avg',)]
mk, first = {}, {m: 0 for m in MODELS}
for ds, h in ROWS:
    for i in (0, 1):
        shown = {m: round(val[(m, ds, h)][i], 3) for m in MODELS}
        mm = marks(shown)
        for m in MODELS:
            mk[(m, ds, h, i)] = mm[m]
            first[m] += mm[m] == 'b'


def md_cell(m, ds, h, i):
    s = f'{val[(m, ds, h)][i]:.3f}'
    return {'b': f'**{s}**', 'u': f'<u>{s}</u>', '': s}[mk[(m, ds, h, i)]]


def tex_cell(m, ds, h, i):
    s = f'{val[(m, ds, h)][i]:.3f}'
    return {'b': f'\\textbf{{{s}}}', 'u': f'\\underline{{{s}}}', '': s}[mk[(m, ds, h, i)]]


md = ['# Paper tables (2026-12-02; generated by paper_tables.py)', '',
      '## Table A. Long-term forecasting on ETT with SNN-based models (look-back window 96)', '',
      '| Dataset | H | ' + ' | '.join(f'{m} MSE | {m} MAE' for m in MODELS) + ' |', '|---|---|' + '--:|' * (2 * len(MODELS))]
for ds, h in ROWS:
    md.append(f'| {ds if h == "96" else ""} | {h} | ' + ' | '.join(f'{md_cell(m, ds, h, 0)} | {md_cell(m, ds, h, 1)}' for m in MODELS) + ' |')
md.append('| 1st Count | | ' + ' | '.join(f'{first[m]} | ' for m in MODELS).rstrip(' |') + ' |')
avg16 = {m: tuple(st.mean(val[(m, ds, h)][i] for ds in DS for h in HS) for i in (0, 1)) for m in MODELS}
md += ['', 'Mean over the 16 (dataset, horizon) cells, MSE / MAE: ' + '; '.join(f'{m} {avg16[m][0]:.4f} / {avg16[m][1]:.4f}' for m in MODELS), '',
       'Notes: Ours = mean of 3 seeds (42 / 7 / 2026). Baseline values are those published in SpikF (ICML 2025) Table 12, which the NSMT '
       'paper also used (Table 14). Bold = best, underline = second best (on the 3-decimal values shown). The forecast head of Ours was '
       're-trained with weight decay 3, a value chosen by looking at test results (user decision 12-02).', '',
       f'Seed standard deviation of Ours (test MSE), mean over the 16 cells: {st.mean(v[0] for v in sd.values()):.4f} '
       f'(min {min(v[0] for v in sd.values()):.4f}, max {max(v[0] for v in sd.values()):.4f}).', '',
       '## Table B. Theoretical energy (uJ, syops: AC 0.9 pJ, MAC 4.6 pJ) at prediction length 720', '',
       '| Dataset | SpikF | Ours | Ours / SpikF |', '|---|--:|--:|--:|']
for ds in DS:
    md.append(f'| {ds} | {SPE[ds]:.2f} | **{val[("Ours", ds, "720", "E")]:.2f}** | {val[("Ours", ds, "720", "E")] / SPE[ds]:.4f} |')
eo, es = st.mean(val[('Ours', ds, '720', 'E')] for ds in DS), st.mean(SPE[ds] for ds in DS)
md += [f'| Avg. | {es:.2f} | **{eo:.2f}** | {eo / es:.4f} |', '',
       'Notes: SpikF = syops count of the official SpikF code with its trained H720 checkpoints (our recount). Ours = logged syops count, '
       'mean of 3 seeds; the head refit does not change it. SpikeRNN / iSpikformer do not report energy.', '']

# ---------- MIT-BIH ----------
T5 = [('Y. Xing et al. [44]', 'Xing et al. [44]', '98.26', '89.09', '346.33'),
      ('A. Rana and K. Kim [30]', 'Rana and K. Kim [30]', '93.8', '86.4', '278 (mW)'),
      ('M. Scrugli et al. [33]', 'Scrugli et al. [33]', '98.4', '-', '50.98'),
      ('K. Buettner and A. George [5]', 'Buettner and A. George [5]', '97.8', '87.9', '34.5'),
      ('B. Reddy et al. [32]', 'Reddy et al. [32]', '85.94', '-', '-')]
txt = subprocess.run(['pdftotext', '-layout', a.pdf, '-'], capture_output=True, text=True).stdout
if not txt:
    stop(f'could not read {a.pdf}')
pdf_md5 = hashlib.md5(open(a.pdf, 'rb').read()).hexdigest()
for name, key, acc, f1, e in T5:
    lines = [l for l in txt.splitlines() if key in l]
    if len(lines) != 1:
        stop(f'Table 5 row {name}: {len(lines)} lines in the PDF text')
    toks = lines[0].split(key, 1)[1].split()
    want = [acc, f1] + e.split()
    if toks[:len(want)] != want:
        stop(f'Table 5 row {name}: PDF tokens {toks[:len(want)]} != {want}')
mit = json.load(open(os.path.join(R, 'mitbih-lit-20261128', 'summary_mitbih_lit.json')))
lit = {r[0]: r for r in mit['literature']}
for name, _, acc, f1, e in T5:
    r = lit.get(name)
    if r is None or abs(r[1] - float(acc)) > 1e-9 or (f1 == '-') != (r[2] is None) or (f1 != '-' and abs(r[2] - float(f1)) > 1e-9):
        stop(f'summary_mitbih_lit.json literature row {name} != Table 5')
o = mit['ours']['SpkMixer IAND (base, lr 0.01)']
oa, of, oe, osd = 100 * fin(o['overall_acc'], 'acc'), 100 * fin(o['f1'], 'f1'), fin(o['syn_energy_uJ'], 'energy'), 100 * fin(o['f1_sd'], 'f1 sd')
rowsM = [(n, float(ac), None if f == '-' else float(f), (float(e) if e.replace('.', '').isdigit() else None), e) for n, _, ac, f, e in T5]
rowsM.append(('Ours (SpkMixer)', oa, of, oe, f'{oe:.2f}'))
mA = marks({r[0]: round(r[1], 2) for r in rowsM}, higher=True)   # accuracy, F1: higher is better; energy: lower is better
mF = marks({r[0]: round(r[2], 2) for r in rowsM if r[2] is not None}, higher=True)
mE = marks({r[0]: round(r[3], 2) for r in rowsM if r[3] is not None})
if not (mA['Ours (SpkMixer)'] == 'b' and mA['B. Reddy et al. [32]'] == '' and mE['Ours (SpkMixer)'] == 'b'):   # direction self-check
    stop('MIT-BIH marks: direction check failed')


def fm(s, m, tex=False):
    if tex:
        return {'b': f'\\textbf{{{s}}}', 'u': f'\\underline{{{s}}}', '': s}[m]
    return {'b': f'**{s}**', 'u': f'<u>{s}</u>', '': s}[m]


md += ['## Table C. MIT-BIH arrhythmia classification (5 classes) with SNN-based ECG models', '', '| Model | Acc (%) | F1 (%) | Energy (uJ) |', '|---|--:|--:|--:|']
for n, ac, f, e, es_ in rowsM:
    acs = f'{ac:.2f}' if n.startswith('Ours') else next(t[2] for t in T5 if t[0] == n)
    fs = '-' if f is None else (f'{f:.2f}' if n.startswith('Ours') else next(t[3] for t in T5 if t[0] == n))
    esh = es_.replace(' (mW)', ' mW†') if 'mW' in es_ else es_
    md.append(f'| {n} | {fm(acs, mA[n])} | {fm(fs, mF.get(n, ""))} | {fm(esh, mE.get(n, ""))} |')
md += ['', f'Notes: Baseline values as printed in the NSMT paper Table 5 ("taken from the corresponding papers"); not re-checked against the '
       f'original papers. Ours = mean of 3 seeds (42 / 7 / 2026), F1 = macro-F1 over the 5 classes (seed sd {osd:.2f} %p), energy = syops '
       '(AC 0.9 pJ, MAC 4.6 pJ), beat-level random 70 / 30 split. Splits, F1 averaging and energy methods differ between papers. '
       '† power reported in mW (not ranked). Bold = best, underline = second best.', '',
       f'Sources: refs16.json (SpikF Table 12 = NSMT Table 14), hreg_adopt.json, hreg_refit.json, spikf16/spikf_syops_*.csv, '
       f'summary_mitbih_lit.json, NSMT PDF md5 {pdf_md5}.']

# ---------- LaTeX ----------
tx = ['% generated by paper_tables.py (2026-12-02); needs \\usepackage{booktabs,multirow,graphicx}; not compiled here (no LaTeX on the server)', '\\begin{table}[t]', '\\centering',
      '\\caption{Long-term forecasting results of SNN-based models on ETT (look-back window 96). Lower is better. '
      'Best in \\textbf{bold}, second best \\underline{underlined}.}', '\\label{tab:ett_snn}', '\\resizebox{\\linewidth}{!}{',
      '\\begin{tabular}{ll' + 'cc' * len(MODELS) + '}', '\\toprule',
      '\\multicolumn{2}{c}{Models} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{m}}}' for m in MODELS) + ' \\\\',
      ' '.join(f'\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(len(MODELS))),
      '\\multicolumn{2}{c}{Metric} & ' + ' & '.join('MSE & MAE' for _ in MODELS) + ' \\\\', '\\midrule']
for ds in DS:
    for h in HS + ('Avg',):
        lead = f'\\multirow{{5}}{{*}}{{{ds}}}' if h == '96' else ''
        tx.append(f'{lead} & {h} & ' + ' & '.join(f'{tex_cell(m, ds, h, 0)} & {tex_cell(m, ds, h, 1)}' for m in MODELS) + ' \\\\')
    tx.append('\\midrule')
tx += ['\\multicolumn{2}{c}{1st Count} & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{{first[m]}}}' for m in MODELS) + ' \\\\', '\\bottomrule',
       '\\end{tabular}}', '\\end{table}', '',
       '\\begin{table}[t]', '\\centering', '\\caption{Theoretical energy consumption ($\\mu$J) on ETT with prediction length 720.}',
       '\\label{tab:ett_energy}', '\\begin{tabular}{lcc}', '\\toprule', 'Dataset & SpikF & Ours \\\\', '\\midrule']
for ds in DS:
    tx.append(f'{ds} & {SPE[ds]:.2f} & \\textbf{{{val[("Ours", ds, "720", "E")]:.2f}}} \\\\')
tx += [f'\\midrule', f'Avg. & {es:.2f} & \\textbf{{{eo:.2f}}} \\\\', '\\bottomrule', '\\end{tabular}', '\\end{table}', '',
       '\\begin{table}[t]', '\\centering', '\\caption{Performance comparison of SNN-based models on the MIT-BIH dataset. '
       'Baseline results are taken from the corresponding papers.}', '\\label{tab:mitbih_snn}', '\\begin{tabular}{lccc}', '\\toprule',
       'Models & Acc (\\%) & F1 (\\%) & Energy ($\\mu$J) \\\\', '\\midrule']
for n, ac, f, e, es_ in rowsM:
    acs = f'{ac:.2f}' if n.startswith('Ours') else next(t[2] for t in T5 if t[0] == n)
    fs = '-' if f is None else (f'{f:.2f}' if n.startswith('Ours') else next(t[3] for t in T5 if t[0] == n))
    esh = es_.replace(' (mW)', ' (mW)$^\\dagger$') if 'mW' in es_ else es_
    if n.startswith('Ours'):
        tx.append('\\midrule')
    tx.append(f'{n} & {fm(acs, mA[n], True)} & {fm(fs, mF.get(n, ""), True)} & {fm(esh, mE.get(n, ""), True)} \\\\')
tx += ['\\bottomrule', '\\end{tabular}', '\\par\\vspace{2pt}{\\footnotesize $^\\dagger$ power, not energy.}', '% replace the bracketed reference numbers with \\cite{...}', '\\end{table}']
open(os.path.join(D, 'paper_tables.md'), 'w').write('\n'.join(md) + '\n')
open(os.path.join(D, 'paper_tables.tex'), 'w').write('\n'.join(tx) + '\n')
json.dump(dict(ett={f'{m} {ds} {h}': val[(m, ds, h)] for m in MODELS for ds, h in ROWS}, first_count=first, avg16=avg16,
               energy_h720=dict(spikf=SPE, ours={ds: val[('Ours', ds, '720', 'E')] for ds in DS}),
               mitbih=[dict(model=r[0], acc=r[1], f1=r[2], energy=r[4]) for r in rowsM], pdf_md5=pdf_md5),
          open(os.path.join(D, 'paper_tables.json'), 'w'), indent=1)
print('\n'.join(md))
