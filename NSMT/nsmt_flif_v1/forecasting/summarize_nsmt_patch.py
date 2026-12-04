"""MODI 2026-12-04 (user question 12-04 "원래 NSMT 원문의 세팅 값의 patch/slide크기 를 그대로 사용한 모델은 예측 결과가 어때?"): post hoc
table, no training. The NSMT public ETT scripts use patch 8 for ETTh2 / ETTm2 with stride = patch // 2 = 4 (ours.py, plus one replicated
end patch: 24 tokens), which is the run_ett_dual.sh / run_ett_mixer.sh default. Collects the stored runs at that setting
(flif-v1-ett-rd: LIF / f-LIF / pop LIF (na) with the memd readout; flif-v1-ett-r1: Spikformer(DE) spkall_lif) and the wd3 head refits
(flif-v1-ett-hwd3grid), against the current base P32/S16 and the SpikF paper. Same rule as before (report only): R = mean(MSE_A / MSE_B - 1)
over 12 pairs; "better" R <= -1 % with >= 8 / 12 lower, "worse" mirrored, else "no clear difference"; bar: margins of MSE and MAE >= 0.001
and energy A / B <= 1.5. Stops on missing / duplicate / non-finite rows.
usage (forecasting folder): python summarize_nsmt_patch.py   -> results/flif-v1-ett-nsmtpatch-summary.md
"""
import os, sys, statistics as st, math
FC = os.path.dirname(os.path.abspath(__file__))
OUT = []
def print(*a):
    OUT.append(' '.join(str(x) for x in a))
sys.path.insert(0, FC)
import summarize_hwd3grid as S
DSS, PLS, SEEDS = ('ETTh2', 'ETTm2'), (96, 720), (42, 7, 2026)
OV = ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs', 'head', 'hrank', 'pt', 'taulr', 'dhtau', 'dhlr', 'patch', 'stride')
def rows(suite, cond):
    out = {}
    for ln in open(os.path.join(FC, 'results', suite, 'raw.txt')):
        if not ln.startswith('RESULT'): continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        if d['cond'] != cond or any(k in d for k in OV) or d['ds'] not in DSS or int(d['pl']) not in PLS: continue
        k = (d['ds'], int(d['pl']), int(d['seed']))
        assert k not in out, k
        assert d['pe'] == '0' and d['seq_len'] == '96'
        out[k] = (float(d['mse']), float(d['mae']), float(d['syn_energy_uJ']))
    assert len(out) == 12, (suite, cond, len(out))
    for v in out.values(): assert all(math.isfinite(x) for x in v)
    return out
runs, sha = S.load(os.path.join(FC, 'results', 'flif-v1-ett-hwd3grid'))
def fromgrid(g, part):
    return {(ds, pl, sd): (*runs[(g, ds, pl, sd)][part]['test'][:2], runs[(g, ds, pl, sd)]['syn_energy_uJ']) for ds in DSS for pl in PLS for sd in SEEDS}
M = {
 'LIF P8/S4': rows('flif-v1-ett-rd', 'rd_lif_memd'),
 'f-LIF P8/S4': rows('flif-v1-ett-rd', 'rd_flif_memd'),
 'pop LIF (na) P8/S4': rows('flif-v1-ett-rd', 'rd_pop_lif_memd'),
 'pop LIF (na) P8/S4 wd3': fromgrid('pop_p8_s4', 'wd3'),
 'SF(DE) P8/S4': rows('flif-v1-ett-r1', 'spkall_lif'),
 'SF(DE) P8/S4 wd3': fromgrid('sf_p8_s4', 'wd3'),
 'pop LIF (na) P32/S16': fromgrid('pop_p32_s16', 'head'),
 'pop LIF (na) P32/S16 wd3': fromgrid('pop_p32_s16', 'wd3'),
 'SF(DE) P32/S16': fromgrid('sf_p32_s16', 'head'),
}
# cross-check: trained-head test in grid JSONs == raw.txt values
g = fromgrid('pop_p8_s4', 'head'); r = M['pop LIF (na) P8/S4']
print('check pop P8/S4 grid head vs raw max diff', max(abs(g[k][i] - r[k][i]) for k in g for i in (0, 1)))
g = fromgrid('sf_p8_s4', 'head'); r = M['SF(DE) P8/S4']
print('check SF P8/S4 grid head vs raw max diff', max(abs(g[k][i] - r[k][i]) for k in g for i in (0, 1)))
SPIKF = {('ETTh2', 96): (0.290, 0.336), ('ETTh2', 720): (0.416, 0.436), ('ETTm2', 96): (0.175, 0.251), ('ETTm2', 720): (0.405, 0.397)}
print('\n## per cell (mean of seeds 42 / 7 / 2026; MSE / MAE), 4-cell mean, syn energy (syops)\n')
print('| model | ' + ' | '.join(f'{ds} H{pl}' for ds in DSS for pl in PLS) + ' | mean MSE / MAE | energy uJ | vs SpikF paper MSE / MAE |')
sp = [st.mean(v[i] for v in SPIKF.values()) for i in (0, 1)]
for n, d in M.items():
    cells = [f"{st.mean(d[(ds, pl, s)][0] for s in SEEDS):.4f} / {st.mean(d[(ds, pl, s)][1] for s in SEEDS):.4f}" for ds in DSS for pl in PLS]
    m = [st.mean(v[i] for v in d.values()) for i in (0, 1, 2)]
    print(f'| {n} | ' + ' | '.join(cells) + f' | {m[0]:.5f} / {m[1]:.5f} | {m[2]:.2f} | {sp[0]-m[0]:+.4f} / {sp[1]-m[1]:+.4f} |')
print('| SpikF paper | ' + ' | '.join(f'{SPIKF[(ds, pl)][0]:.3f} / {SPIKF[(ds, pl)][1]:.3f}' for ds in DSS for pl in PLS) + f' | {sp[0]:.4f} / {sp[1]:.4f} | | |')
def cmp(a, b):
    A, B = M[a], M[b]; ks = sorted(A)
    rs = [A[k][0] / B[k][0] - 1 for k in ks]; R = st.mean(rs)
    lo = sum(x < 0 for x in rs); hi = sum(x > 0 for x in rs)
    v = 'better' if R <= -0.01 and lo >= 8 else 'worse' if R >= 0.01 and hi >= 8 else 'no clear difference'
    ma = [st.mean(B[k][i] for k in ks) - st.mean(A[k][i] for k in ks) for i in (0, 1)]
    ex = st.mean(A[k][2] for k in ks) / st.mean(B[k][2] for k in ks)
    bar = 'pass' if ma[0] >= 0.001 and ma[1] >= 0.001 and ex <= 1.5 else 'below'
    print(f'| {a} - {b} | {100*R:+.3f} % | {lo} / {hi} | {v} | {ma[0]:+.5f} / {ma[1]:+.5f} | {ex:.2f}x | {bar} |')
print('\n## comparisons (report only)\n')
print('| A - B | R | A lower / higher | verdict | margin MSE / MAE | energy A/B | bar |')
for a, b in (('pop LIF (na) P8/S4', 'SF(DE) P8/S4'), ('LIF P8/S4', 'SF(DE) P8/S4'), ('f-LIF P8/S4', 'SF(DE) P8/S4'),
             ('pop LIF (na) P8/S4', 'LIF P8/S4'), ('pop LIF (na) P8/S4', 'f-LIF P8/S4'),
             ('pop LIF (na) P8/S4', 'pop LIF (na) P32/S16'), ('SF(DE) P8/S4', 'SF(DE) P32/S16'),
             ('pop LIF (na) P8/S4', 'SF(DE) P32/S16'), ('pop LIF (na) P8/S4 wd3', 'SF(DE) P8/S4 wd3')):
    cmp(a, b)

import builtins
hdr = ['# NSMT public-script patch setting (P8/S4) on ETTh2 / ETTm2 x H96 / H720 -- post hoc, report only', '',
       f'hwd3grid code sha {sha}; flif-v1-ett-rd runs at ebcf18399, flif-v1-ett-r1 Spikformer(DE) at 546d16ba5. "(na)" = (나).']
txt = '\n'.join(hdr + OUT) + '\n'
fixed = []
for ln in txt.split('\n'):
    fixed.append(ln)
    if ln.startswith('| model |'): fixed.append('|' + '---|' * 8)
    if ln.startswith('| A - B |'): fixed.append('|' + '---|' * 7)
txt = '\n'.join(fixed)
open(os.path.join(FC, 'results', 'flif-v1-ett-nsmtpatch-summary.md'), 'w').write(txt)
builtins.print(txt)
