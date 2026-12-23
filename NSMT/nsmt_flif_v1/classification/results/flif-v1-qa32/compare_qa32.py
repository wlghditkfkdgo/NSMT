# Compare my independent qa32 recompute (recompute_qa32.py functions, my own parser and row selection) with the
# judge's decision.json. Written at 06:57:28 KST, after the judge summary (06:55:36) and after printing the decision.json
# structure together with actual values of H1, verdicts, cost, activity, some report rows / cells and the attention ratios
# (06:57:01). (Header corrected after Codex results audit BT P2-1, which found 'field names only' inaccurate.)
# The test_probs.npz count check in compare_qa32.txt was a separate command, not part of this script.
# Usage: python -I -B compare_qa32.py <qa32 raw.txt> <qa30 raw.txt> <qa31 raw.txt> <decision.json> <qa32 log suite dir>
import sys, os, json, glob, csv
from fractions import Fraction as Fr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import recompute_qa32 as R

new, q30, q31 = R.rows(sys.argv[1]), R.rows(sys.argv[2]), R.rows(sys.argv[3])
dec = json.load(open(sys.argv[4]))
logroot = sys.argv[5]
S = R.SEEDS
Km, Kms, F = R.pick(new, 'Km'), R.pick(new, 'Kms'), R.pick(q30, 'F')
n_ok = n_bad = 0


def chk(name, mine, theirs, tol=1e-9):
    global n_ok, n_bad
    if isinstance(mine, str) or isinstance(theirs, str):
        ok = str(mine) == str(theirs)
    else:
        ok = abs(float(mine) - float(theirs)) <= tol * max(1.0, abs(float(theirs)))
    if ok:
        n_ok += 1
    else:
        n_bad += 1
        print(f'MISMATCH {name}: mine {mine} judge {theirs}')


def comp(key, A, B):
    diffs = [R.correct(A[s]) - R.correct(B[s]) for s in S]
    mp, pos, neg, v = R.verdict(diffs)
    eA = [Fr(A[s]['syn_energy_uJ']) for s in S]; eB = [Fr(B[s]['syn_energy_uJ']) for s in S]
    r, corners, b = R.bars(mp, eA, eB)
    j = dec['comparisons'][key]
    for i, s in enumerate(S):
        chk(f'{key} d seed {s} exact', str(Fr(diffs[i] * 100, R.N)), j['d_exact'][i])
    chk(f'{key} mean exact', str(mp), j['mean_exact'])
    chk(f'{key} pos', pos, j['pos']); chk(f'{key} neg', neg, j['neg'])
    chk(f'{key} verdict', v, j['accuracy_verdict']); chk(f'{key} verdict (verdicts)', v, dec['verdicts'][key])
    chk(f'{key} energy exact', str(r), j['energy_x_exact'])
    chk(f'{key} corner hi', float(corners[0]), max(j['energy_x_corners']), 1e-12)
    chk(f'{key} corner lo', float(corners[1]), min(j['energy_x_corners']), 1e-12)
    chk(f'{key} bar A', 'pass' if b['A'] == 'pass' else 'below', j['bar'])
    chk(f'{key} bar B', 'pass' if b['B'] == 'pass' else 'below', j['bar_rev'])
    rd = R.reading(v, b)
    chk(f'{key} reading', rd, j['reading']); chk(f'{key} reading (readings)', rd, dec['readings'][key])
    return mp, v, r, corners


h1 = comp('H1', F, Km)
comp('H2', Km, Kms)
comp('H3', F, Kms)
# per-seed H3 = H1 + H2
for i, s in enumerate(S):
    chk(f'H3 = H1 + H2 seed {s}', Fr(dec['comparisons']['H3']['d_exact'][i]),
        Fr(dec['comparisons']['H1']['d_exact'][i]) + Fr(dec['comparisons']['H2']['d_exact'][i]))
# cost label
mp, v, r, corners = h1
macs = sorted(set(d['MAC_op_M'] for d in list(Km.values()) + list(Kms.values())))
if macs != ['47.0886']:
    lab = 'withheld (MAC count)'
elif v == 'worse':
    lab = 'not supported (accuracy)'
elif all(x < 1 for x in [r] + corners):
    lab = 'supported'
elif all(x >= 1 for x in [r] + corners):
    lab = 'not supported (cost)'
else:
    lab = 'withheld (cost)'
chk('cost label', lab, dec['cost']['result'])
chk('mac_ok', 'True', str(dec['cost']['mac_ok']))
for c, m in (('Km', Km), ('Kms', Kms)):
    for s in S:
        chk(f'MAC {c} seed {s}', m[s]['MAC_op_M'], dec['cost']['mac_counts'][f'{c} seed {s}'])
chk('structure Km MAC-only uJ', float(Fr('47.0886') * Fr('4.6')), dec['cost']['structure']['km_mac_only_uJ'])
chk('structure F mean syn', float(R.mean([Fr(F[s]['syn_energy_uJ']) for s in S])), dec['cost']['structure']['f_mean_syn_uJ'])
# K_ms activity: diag.csv best-epoch row and neuron_energy k_lif rho (from the run folders, my own path walk)
col = 'fr:data_block.0.ssa.k_lif.neuron'
act = []
for s in S:
    ds = glob.glob(os.path.join(logroot, 'SHD', '*', f'*+Kms_pe0+seed{s}+*', f'seed{s}_*', 'log'))
    assert len(ds) == 1, (s, ds)
    best = Kms[s]['best_epoch']
    with open(os.path.join(ds[0], 'diag.csv'), newline='') as f:
        rr = [r for r in csv.DictReader(f) if r['epoch'] == best]
    assert len(rr) == 1, (s, len(rr))
    val = float(rr[0][col]); act.append(val)
    chk(f'Kms diag k_lif seed {s}', val, dec['kms_activity']['per_seed'][s])
    rho = None
    for line in open(os.path.join(ds[0], 'neuron_energy.csv'), encoding='utf-8'):
        if line.startswith('data_block.0.ssa.k_lif.neuron,'):
            rho = float(line.split(',')[5])
    chk(f'Kms test rho k_lif seed {s}', rho, dec['kms_activity']['test_firing'][s])
    with open(os.path.join(ds[0], 'best_epoch.txt')) as f:
        chk(f'Kms best_epoch.txt seed {s}', f.read().split()[0], best)
chk('Kms activity result', 'pass' if all(x >= 0.001 for x in act) else 'low activity', dec['kms_activity']['result'])
# report-only rows
refs = {c: R.pick(q31, c) for c in ('Q0', 'Q1', 'Q2')}
refs.update({c: R.pick(q30, c) for c in ('L', 'D', 'S')})
for an, A in (('Km', Km), ('Kms', Kms)):
    for c, B in refs.items():
        j = dec['report_only'][f'{an} - {c}']
        diffs = [R.correct(A[s]) - R.correct(B[s]) for s in S]
        chk(f'{an} - {c} mean exact', str(Fr(sum(diffs) * 100, R.N * 5)), j['mean_exact'])
        chk(f'{an} - {c} pos', sum(x > 0 for x in diffs), j['pos']); chk(f'{an} - {c} neg', sum(x < 0 for x in diffs), j['neg'])
        eA = R.mean([Fr(A[s]['syn_energy_uJ']) for s in S]); eB = R.mean([Fr(B[s]['syn_energy_uJ']) for s in S])
        chk(f'{an} - {c} energy', float(eA / eB), j['energy_x'])
# cell means (acc %, syn energy) for F / Km / Kms
for c, m in (('F', F), ('Km', Km), ('Kms', Kms)):
    chk(f'cell {c} acc', float(R.mean([Fr(m[s]['acc']) for s in S]) * 100), dec['cells'][c]['acc'], 1e-9)
    chk(f'cell {c} syn', float(R.mean([Fr(m[s]['syn_energy_uJ']) for s in S])), dec['cells'][c]['syn_energy_uJ'], 1e-9)
    chk(f'cell {c} best epochs', str([int(m[s]['best_epoch']) for s in S]), str(dec['cells'][c]['best_epoch']))
# attention-inclusive ratio, from the judge's own attention means (arithmetic only)
fa = dec['cells']['F'].get('attn_uJ_aux')
fsyn = dec['cells']['F']['syn_energy_uJ']
print('F attention mean (judge cells):', fa)
for c in ('Km', 'Kms'):
    cs = dec['cells'][c]
    chk(f'{c} (syn + attn) / F as run', (cs['syn_energy_uJ'] + cs['attn_uJ_aux']) / (fsyn + fa), dec['attention_inclusive_ratio'][c]['as_run'])
print(f'compare: {n_ok} values equal, {n_bad} mismatches')
