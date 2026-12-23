# qa31: compare my recomputation (recompute_qa31.py output) with the three judge jsons, value by value.
# usage: python compare_qa31.py <recompute_out.json> <run classification results dir>
import json, sys

me = json.load(open(sys.argv[1]))
R = sys.argv[2]
jm = json.load(open(f'{R}/flif-v1-qa31-mitbih/flif-v1-qa31-mitbih-decision.json'))
js = json.load(open(f'{R}/flif-v1-shd-qa31/decision.json'))
jd = json.load(open(f'{R}/flif-v1-qa31/direction.json'))
n_ok, bad = 0, []


def eq(tag, a, b, tol=1e-9):
    global n_ok
    if isinstance(a, float) or isinstance(b, float):
        ok = abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)))
    else:
        ok = a == b
    if ok:
        n_ok += 1
    else:
        bad.append((tag, a, b))


def cmp(tag, mine, theirs, registered, verdict_key='verdict'):
    eq(tag + ' n', len(mine['d']), len(theirs['d']))
    for i, (x, y) in enumerate(zip(mine['d'], theirs['d'])):
        eq(f'{tag} d[{i}]', x, y)
    eq(tag + ' mean', mine['mean'], theirs['mean_d'])
    eq(tag + ' pos', mine['pos'], theirs['pos'])
    eq(tag + ' neg', mine['neg'], theirs['neg'])
    if 'energy_x' in theirs:
        eq(tag + ' energy_x', mine['energy_x'], theirs['energy_x'])
    if registered:
        eq(tag + ' verdict', mine['verdict'], theirs[verdict_key])
        eq(tag + ' bar', mine['bar'], theirs['bar'])
        eq(tag + ' bar_rev', mine['bar_rev'], theirs['bar_rev'])


# MIT-BIH
for g in ('G1', 'G2', 'G3', 'G4'):
    cmp('MIT ' + g, me['mitbih'][g], jm['comparisons'][g], True)
    eq('MIT ' + g + ' reading', me['mitbih'][g]['reading'], jm['readings'][g])
    eq('MIT ' + g + ' rounding stable', me['mitbih'][g]['unstable'] == [], jm['comparisons'][g]['rounding'] == 'stable')
    eq('MIT ' + g + ' verdicts dict', me['mitbih'][g]['verdict'], jm['verdicts'][g])
for mine, theirs in (('Q2-F', 'Q2 - F'), ('Q1-L', 'Q1 - L'), ('Q2-Qs', 'Q2 - Qs')):
    cmp('MIT ' + mine, me['mitbih'][mine], jm['report_only'][theirs], False)
eq('MIT rounding flags', [], jm['rounding_flags'])
seeds = ['42', '7', '2026', '123', '1024']
for c, cell in me['mitbih_cells'].items():
    for s in seeds:
        eq(f'MIT cell {c} {s} f1', float(cell[s]['f1']), float(jm['cells'][c][s]['f1']))
        eq(f'MIT cell {c} {s} energy', float(cell[s]['e']), float(jm['cells'][c][s]['syn_energy_uJ']))
        if cell[s]['params'] is not None:
            eq(f'MIT cell {c} {s} params', int(cell[s]['params']), int(jm['cells'][c][s]['params']))
# SHD
for g in ('G1', 'G2', 'G3', 'G4'):
    cmp('SHD ' + g, me['shd'][g], js['comparisons'][g], True, 'accuracy_verdict')
    eq('SHD ' + g + ' reading', me['shd'][g]['reading'], js['readings'][g])
    eq('SHD ' + g + ' reading (cmp)', me['shd'][g]['reading'], js['comparisons'][g]['reading'])
for mine, theirs in (('Q2-F', 'Q2 - F'), ('Q1-L', 'Q1 - L'), ('Q1-D', 'Q1 - D')):
    cmp('SHD ' + mine, me['shd'][mine], js['report_only'][theirs], False)
sub = {x['name']: x for x in js['report_only_subsets']}
for g, a, b in (('G1', 'Q1', 'Q0'), ('G2', 'Q1', 'Q2'), ('G3', 'Q1', 'F'), ('G4', 'Q0', 'F')):
    cmp(f'SHD {g} macroF1', me['shd'][g + ' macroF1'], sub[f'{a} - {b} [macro_f1]'], False)
for s in seeds:
    eq(f'SHD Q2 activity {s}', me['shd_q2_activity']['per_seed'][s], js['q2_activity']['per_seed'][s])
eq('SHD Q2 activity result', me['shd_q2_activity']['result'], js['q2_activity']['result'])
eq('SHD flags', [], js['flags'])
for c, cell in me['shd_cells'].items():
    acc = js['cells'][c]['acc_per_seed']
    for i, s in enumerate(seeds):
        eq(f'SHD cell {c} {s} acc', round(float(cell[s]['acc']) * 100, 4), acc[i], 1e-6)
        eq(f'SHD cell {c} {s} best_epoch', int(cell[s]['best_epoch']), js['cells'][c]['best_epoch'][i])
# joint
eq('joint label', me['joint']['label'], jd['direction'])
eq('joint MIT input', me['joint']['mitbih'], jd['g1_input']['MIT-BIH'])
eq('joint SHD input', me['joint']['shd'], jd['g1_input']['SHD'])
print(f'{n_ok} values match, {len(bad)} differ')
for b in bad:
    print('DIFF', b)
