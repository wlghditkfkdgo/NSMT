"""MODI 2026-12-27 (qa36 / E38): tests of the registered rules in summarize_qa36.py with planted values (independent hand tables).
v2 (after Codex audit CC): the logged F1 enter as their 6-decimal strings (as the judge reads them); + the CC-04 boundary
counterexamples (0.5 %p and 0.1 %p at a rounding corner, stride-8 cells that differ only in the last decimal), CC-02 (withholding
of every verdict), CC-09 (per-run paired differences without a group verdict), CC-08 flags.
v2b (after Codex audit CD): CD-06 monotone against an independent constructive check on a grid (2401 cases) and the 0, w, 2w, 3w
counterexample, the 8/8 sign against an exact 0; CD-05 withholding of mean_8_positive; CD-09 per-run rows of incomplete groups;
CD-03 the first evaluation against its re-evaluation (qa36_driver.v1_v2_problem).
v3 (correction 2, after Codex audit CE): the ETT re-certification rule (the v2b energy-only FAILED reason, the last attempt, the v3
checks and their firing-rate flag) and the per-task sources on planted states (git, sha256 and check_attempt replaced); CE-05 zero
denominators; CE-12 the registered manifest.
v4 (correction 3, after Codex audit CF): CF-12 the pinned training commits and the energy item sets; CF-07 the dependency means exact
until one rounding; the blind certification text. The whole judge against the recomputation: test_qa36_e2e.py.
usage: python -I -B nsmt_flif_v1/classification/scripts/test_summarize_qa36.py   -> 'ALL PASS n' (exit 0) or 'FAILED n'"""
import json
import os
import sys
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa36 as J                                            # noqa: E402

N = [0, 0]


def t(name, got, want):
    ok = got == want
    N[0 if ok else 1] += 1
    if not ok:
        print(f'FAIL {name}: got {got!r}, want {want!r}')


def s(xs):
    return [f'{x:.6f}' for x in xs]


B9 = s([0.9, 0.9, 0.9])
# rule3 / mit_cmp: (A F1 per seed, B F1 per seed) -> verdict
for a, want in (([0.907, 0.905, 0.904], 'better'),          # +0.7 / +0.5 / +0.4, mean +0.533
                ([0.906, 0.899, 0.906], 'no clear difference'),   # +0.6 -0.1 +0.6, mean 0.367
                ([0.910, 0.899, 0.899], 'no clear difference'),   # mean 0.267, 1 positive
                ([0.920, 0.899, 0.899], 'no clear difference'),   # mean 0.6 but only 1 of 3 positive
                ([0.893, 0.895, 0.896], 'worse'),               # mean -0.533
                ([0.900, 0.900, 0.900], 'no clear difference')):
    t(f'mit_cmp {a}', J.mit_cmp(s(a), B9)['verdict'], want)
# exact 0.5 boundary: the rounding check withholds (mean 0.5 exactly with 6-decimal values)
t('rounding boundary', J.mit_cmp(s([0.905] * 3), B9)['verdict'].startswith('withheld (rounding'), True)
t('rounding clear', J.mit_cmp(s([0.9051] * 3), B9)['verdict'], 'better')
# CC-04 counterexample (Codex): 0.904999 vs 0.900000 -> the upper corner is exactly +0.5 %p -> withheld (v1 said 'no clear difference')
t('CC-04 0.5 corner', J.mit_cmp(['0.904999'] * 3, ['0.900000'] * 3)['verdict'].startswith('withheld (rounding'), True)
t('CC-04 0.5 corner mean exact', J.mit_cmp(['0.904999'] * 3, ['0.900000'] * 3)['mean_exact'], '4999/10000')
t('CC-04 0.5 corner negative', J.mit_cmp(['0.900000'] * 3, ['0.904999'] * 3)['verdict'].startswith('withheld (rounding'), True)
t('CC-04 one step inside', J.mit_cmp(['0.904998'] * 3, ['0.900000'] * 3)['verdict'], 'no clear difference')
# adoption bar
c = J.mit_cmp(s([0.902] * 3), B9, [10, 10, 10], [8, 8, 8])
t('bar pass', (c['bar'], round(c['energy_x'], 3)), ('pass', 1.25))
c = J.mit_cmp(s([0.902] * 3), B9, [13, 13, 13], [8, 8, 8])
t('bar energy', c['bar'], 'below')
c = J.mit_cmp(s([0.9005] * 3), B9, [8, 8, 8], [8, 8, 8])
t('bar f1', c['bar'], 'below')
c = J.mit_cmp(['0.900999'] * 3, ['0.900000'] * 3, [8, 8, 8], [8, 8, 8])            # CC-04: the upper corner is exactly +0.1 %p
t('CC-04 0.1 corner', c['bar'], 'withheld (rounding)')
c = J.mit_cmp(['0.901000'] * 3, ['0.900000'] * 3, [12, 12, 12], [8, 8, 8])          # energy exactly 1.5: pass (<= 1.5)
t('bar energy 1.5 exact', c['bar'], 'withheld (rounding)')                          # +0.1 at the nominal, below at the lower corner
c = J.mit_cmp(['0.901200'] * 3, ['0.900000'] * 3, [12, 12, 12], [8, 8, 8])
t('bar energy 1.5 pass', c['bar'], 'pass')
# full-precision values (no rounding check)
t('exact boundary', J.mit_cmp([0.905] * 3, [0.9] * 3, rounded=False)['verdict'],
  J.rule3([100 * (Fr(0.905) - Fr(0.9))] * 3)[3])
# labels
t('labels', J.mit_cmp(s([0.906] * 3), B9, labels=('useful', 'not useful'))['verdict'], 'useful')
# ETT rule: 6 pairs
mb = [1.0] * 6
t('ett better', J.ett_cmp([0.98, 0.98, 0.98, 0.98, 1.0, 1.0], mb)['verdict'], 'better')                  # R -1.33 %, 4 lower
t('ett better 4', J.ett_cmp([0.98, 0.98, 0.98, 0.98, 0.999, 1.001], mb)['verdict'], 'better')          # R -1.33 %, 5 lower
t('ett 3 lower', J.ett_cmp([0.95, 0.95, 0.95, 1.001, 1.001, 1.001], mb)['verdict'], 'no clear difference')
t('ett worse', J.ett_cmp([1.02, 1.02, 1.02, 1.02, 1.0, 1.0], mb)['verdict'], 'worse')
t('ett 3 higher', J.ett_cmp([1.05, 1.05, 1.05, 0.999, 0.999, 0.999], mb)['verdict'], 'no clear difference')
t('ett worse 4', J.ett_cmp([1.02, 1.02, 1.02, 1.02, 1.001, 0.999], mb)['verdict'], 'worse')
t('ett small', J.ett_cmp([0.995] * 6, mb)['verdict'], 'no clear difference')
t('ett 3 pairs', J.ett_cmp([0.98, 0.98, 1.001], [1.0] * 3, n_need=2)['verdict'], 'better')
t('ett exact -1 %', J.ett_cmp([Fr(99, 100)] * 6, [Fr(1)] * 6)['verdict'], 'better')                     # R = -1 % exactly: better
# stride-8 labels (exact values)
v = {'c8s8': [3, 3, 3], 'c16s8': [2, 2, 2], 'c24s8': [1, 1, 1], 'c32s8': [0, 0, 0]}
t('labels mono', (J.labels_s8(v)['largest_at_8'], J.labels_s8(v)['monotone']), ('yes', 'yes'))
v = {'c8s8': [3, 3, 3], 'c16s8': [1, 1, 1], 'c24s8': [2, 2, 2], 'c32s8': [0, 0, 0]}
t('labels not mono', (J.labels_s8(v)['largest_at_8'], J.labels_s8(v)['monotone']), ('yes', 'no'))
v = {'c8s8': [9, 0, 0], 'c16s8': [1, 1, 1], 'c24s8': [0.5, 0.5, 0.5], 'c32s8': [0, 0, 0]}
t('labels seeds', J.labels_s8(v)['largest_at_8'], 'no')                     # mean 3 is largest but only 1 of 3 seeds > 16/8
v = {'c8s8': [1, 1, 1], 'c16s8': [1, 1, 1], 'c24s8': [0, 0, 0], 'c32s8': [0, 0, 0]}
t('labels tie', (J.labels_s8(v)['largest_at_8'], J.labels_s8(v)['monotone']), ('no', 'no'))
v = {'c8s8': [-1, -1, -1], 'c16s8': [-2, -2, -2], 'c24s8': [-3, -3, -3], 'c32s8': [-4, -4, -4]}
t('labels negative max (CC-11)', (J.labels_s8(v)['largest_at_8'], J.labels_s8(v)['mean_8_positive']), ('yes', 'no'))
# CC-04: gaps from 6-decimal F1 (+-1e-4 %p); cells that differ only in the last decimal of F1 -> withheld; clear ones stay


def gaps(fs, xs):
    return [100 * (Fr(a) - Fr(b)) for a, b in zip(fs, xs)]


X = ['0.900000'] * 3
v = {'c8s8': gaps(['0.910001'] * 3, X), 'c16s8': gaps(['0.910000'] * 3, X), 'c24s8': gaps(['0.905000'] * 3, X), 'c32s8': gaps(['0.901000'] * 3, X)}
lab = J.labels_s8(v, J.W_GAP)
t('CC-04 s8 last decimal', (lab['largest_at_8'], lab['monotone']), ('withheld (rounding)', 'withheld (rounding)'))
t('CC-04 s8 last decimal exact', (J.labels_s8(v)['largest_at_8'], J.labels_s8(v)['monotone']), ('yes', 'yes'))   # v1 said yes / yes
v['c8s8'] = gaps(['0.910003'] * 3, X)                                                          # 3e-4 %p > 2 x 1e-4: certain
lab = J.labels_s8(v, J.W_GAP)
t('CC-04 s8 clear', (lab['largest_at_8'], lab['monotone']), ('yes', 'yes'))
v = {'c8s8': gaps(['0.910001'] * 3, X), 'c16s8': gaps(['0.910000'] * 3, X), 'c24s8': gaps(['0.920000'] * 3, X), 'c32s8': gaps(['0.901000'] * 3, X)}
lab = J.labels_s8(v, J.W_GAP)
t('CC-04 s8 certain no beats unknown', (lab['largest_at_8'], lab['monotone']), ('no', 'no'))    # 24/8 clearly larger: no
# CD-06: monotone (strictly decreasing 8/8 > 16/8 > 24/8 > 32/8 seed means, each within +-w) -- exact against an independent
# construction: every choice decreases iff each adjacent pair is separated; some choice decreases iff the greedy choice from 32/8
# up (the smallest admissible value each time) succeeds; means on multiples of w, choices on multiples of w / 4 (exact for this grid)
w = J.W_GAP


def mono_truth(M):
    pts = [[m + Fr(k, 4) * w for k in range(-4, 5)] for m in M]
    every = all(min(pts[i]) > max(pts[i + 1]) for i in range(3))
    cur, some = min(pts[3]), True
    for i in (2, 1, 0):
        c = [q for q in pts[i] if q > cur]
        if not c:
            some = False
            break
        cur = min(c)
    return 'yes' if every else ('no' if not some else 'withheld (rounding)')


grid = [k * w for k in range(-3, 4)]
nbad, nno = 0, 0
for a in grid:
    for b in grid:
        for c_ in grid:
            for d in grid:
                got = J.labels_s8({'c8s8': [a] * 3, 'c16s8': [b] * 3, 'c24s8': [c_] * 3, 'c32s8': [d] * 3}, w)['monotone']
                want = mono_truth([a, b, c_, d])
                nbad += got != want
                nno += want == 'no'
t('CD-06 monotone exact on the grid (2401 cases)', (nbad, nno > 0), (0, True))
v = {'c8s8': [0] * 3, 'c16s8': [w] * 3, 'c24s8': [2 * w] * 3, 'c32s8': [3 * w] * 3}
t('CD-06 counterexample 0, w, 2w, 3w', J.labels_s8(v, w)['monotone'], 'no')
for m8, want in ((2 * w, 'yes'), (w / 2, 'withheld (rounding)'), (w, 'withheld (rounding)'), (-w, 'no'), (Fr(0), 'withheld (rounding)')):
    v = {'c8s8': [m8] * 3, 'c16s8': [0] * 3, 'c24s8': [0] * 3, 'c32s8': [0] * 3}
    t(f'CD-06 8/8 mean > 0 at {m8 / w} w', J.labels_s8(v, w)['mean_8_positive'], want)
v = {'c8s8': [0] * 3, 'c16s8': [0] * 3, 'c24s8': [0] * 3, 'c32s8': [0] * 3}
t('CD-06 8/8 mean exactly 0 without rounding', J.labels_s8(v)['mean_8_positive'], 'no')
# between-cell gap difference (+-2e-4 %p)
c = J.verdict_iv([Fr('0.5001')] * 3, 2 * J.W_GAP, labels=('larger', 'smaller'))
t('gap difference rounding', c['verdict'].startswith('withheld (rounding'), True)
c = J.verdict_iv([Fr('0.5003')] * 3, 2 * J.W_GAP, labels=('larger', 'smaller'))
t('gap difference clear', c['verdict'], 'larger')
# CC-02: every verdict / bar / label withheld, the numbers kept
o = dict(a=dict(verdict='better', bar='pass', mean=0.7, per_dataset=dict(x=dict(verdict='worse'))),
         b=[dict(largest_at_8='yes', monotone='no', mean_8_positive='yes')])
J.withhold_all(o, 'stored-history identity')
t('CC-02 / CD-05 withhold', (o['a']['verdict'], o['a']['bar'], o['a']['mean'], o['a']['per_dataset']['x']['verdict'], o['b'][0]['largest_at_8'],
                             o['b'][0]['monotone'], o['b'][0]['mean_8_positive']),
  ('withheld (stored-history identity)',) * 2 + (0.7,) + ('withheld (stored-history identity)',) * 4)
t('CD-05 registered overlap set', (len(J.REG_OVERLAP), len(set(J.REG_OVERLAP)), sum(x.startswith('mit-') for x in J.REG_OVERLAP)), (33, 33, 27))


# events: planted evaluation records (v2 fields)
def rec(jid, n, base, restore, ctl, task='mitbih', nz=None, applied=None, rabs=1.0):
    key = 'f1' if task == 'mitbih' else 'mse'
    nz = n if nz is None else nz
    ap = n if applied is None else applied
    return dict(job=dict(id=jid), ev=dict(events=dict(
        counts=dict(A=n, B=n, rows_with_A=n, rows_with_B=n, eligible=100, rows=10, A_nz=nz, B_nz=nz),
        base={key: base}, restore_A={key: restore}, restore_B={key: restore},
        ctl_A={str(g): {key: ctl} for g in (0, 1, 2)}, ctl_B={str(g): {key: ctl} for g in (0, 1, 2)},
        ctl_mass={f'{k}{g}': dict(applied_abs=1., total_abs=1., applied_n=ap, total_n=n) for k in 'AB' for g in (0, 1, 2)},
        current={k: dict(restore_abs=rabs, restore_rel=0.01, ctl_rel={str(g): 0.02 for g in (0, 1, 2)}) for k in 'AB'})))


e = J.events([rec('a', 0, 0.9, 0.9, 0.9), rec('b', 0, 0.9, 0.9, 0.9), rec('c', 5, 0.9, 0.89, 0.9)], 'mitbih')
t('events 1 seed', e['A']['verdict'].startswith('estimation impossible (추정 불가'), True)
t('CC-09 per-run differences without a verdict', [round(p['restore_minus_base'], 9) for p in e['A']['per']], [0.0, 0.0, -1.0])
t('CC-09 ctl - restore', round(e['A']['per'][2]['ctl_minus_restore'], 9), 1.0)
e = J.events([rec('a', 3, 0.9, 0.89, 0.9), rec('b', 2, 0.9, 0.89, 0.9), rec('c', 0, 0.9, 0.9, 0.9)], 'mitbih')
t('events 2 seeds', e['A']['verdict'].startswith('estimation impossible'), True)
e = J.events([rec('a', 3, 0.9, 0.89, 0.9), rec('b', 2, 0.9, 0.89, 0.9), rec('c', 1, 0.9, 0.89, 0.9)], 'mitbih')
t('events useful', e['A']['verdict'], 'useful')
e = J.events([rec('a', 3, 0.9, 0.91, 0.9), rec('b', 2, 0.9, 0.91, 0.9), rec('c', 1, 0.9, 0.91, 0.9)], 'mitbih')
t('events restore better', e['A']['verdict'], 'not useful (restore better)')
e = J.events([rec('a', 3, 0.9, 0.9, 0.9, nz=0, rabs=0.0), rec('b', 2, 0.9, 0.9, 0.9, applied=1), rec('c', 1, 0.9, 0.9, 0.9)], 'mitbih')
t('CC-08 flags', ([f[:4] for f in e['A']['per'][0]['flags']], [f[:7] for f in e['A']['per'][1]['flags']], e['A']['per'][2]['flags']),
  (['zero'], ['control'], []))
t('CC-08 current ratio', round(e['A']['per'][2]['ctl_over_restore_current'], 9), 2.0)
E6 = [rec(f'e{i}', 4, 1.0, 1.03, 1.0, 'ett') for i in range(6)]
t('ett events useful', J.events(E6, 'ett')['B']['verdict'], 'useful')
E6 = [rec(f'e{i}', 4, 1.0, 0.97, 1.0, 'ett') for i in range(6)]
t('ett events restore better', J.events(E6, 'ett')['B']['verdict'], 'not useful (restore better)')
E6 = [rec(f'e{i}', 4 if i < 3 else 0, 1.0, 1.03, 1.0, 'ett') for i in range(6)]
e = J.events(E6, 'ett')
t('ett events 3 pairs', e['B']['verdict'].startswith('estimation impossible (추정 불가'), True)
t('CC-09 ett per-run', [round(p['restore_over_base_m1'], 9) for p in e['B']['per']], [0.03, 0.03, 0.03, 0.03, 0.03, 0.03])
# CD-09: an incomplete group keeps the per-run rows of its available runs, the verdict is withheld
e = J.events([rec('a', 3, 0.9, 0.89, 0.9), rec('b', 2, 0.9, 0.89, 0.9)], 'mitbih')
t('CD-09 2 of 3 runs: rows', [p['id'] for p in e['A']['per']], ['a', 'b'])
t('CD-09 2 of 3 runs: withheld', e['A']['verdict'].startswith('withheld (missing or failed runs'), True)
t('CD-09 row has base / restore / ctl / matched fraction', all(k in e['A']['per'][0] for k in ('base', 'restore', 'ctl', 'ctl_matched_abs_frac')), True)
# CD-03: the first evaluation (v1) against its re-evaluation (v2): the same fields apart from the v2 additions, all values equal
V12 = J.drv.v1_v2_problem
v1 = dict(run='r', base=dict(f1=0.9, conf=[[1, 2]]), events=dict(counts=dict(A=1, B=2), change={}), time_s=1.0)
v2 = dict(run='r', base=dict(f1=0.9, conf=[[1, 2]]), events=dict(counts=dict(A=1, B=2, A_nz=1, B_nz=2), change={}, current=dict(A={'x': 1})),
          time_s=2.0, eval_version='v2', job='j', source='s', manifest_sha='m', eval_sha='e', trained_depth=0, seed=42, data_read=None,
          val_result_files='identical', reeval=1)
t('CD-03 v1 = v2', V12(v1, v2), [])
t('CD-03 empty v1', len(V12({}, v2)) > 0, True)
t('CD-03 changed value', V12(v1, dict(v2, events=dict(v2['events'], counts=dict(A=1, B=3, A_nz=1, B_nz=2)))), ['/events/counts/B differs'])
t('CD-03 field missing in v2', V12(v1, dict(v2, base=dict(f1=0.9))), ['/base/conf not in the re-evaluation'])
t('CD-03 field missing in v1 (an incomplete first evaluation)', V12(dict(v1, base=dict(f1=0.9)), v2), ['/base/conf missing in the first evaluation'])
t('CD-03 v1 without an analysis', V12({k: v for k, v in v1.items() if k != 'events'}, v2),
  ['/events/change missing in the first evaluation', '/events/counts/A missing in the first evaluation', '/events/counts/B missing in the first evaluation'])
t('CD-03 nested list', V12(v1, dict(v2, base=dict(f1=0.9, conf=[[1, 3]]))), ['/base/conf differs'])
t('CD-03 v1 with a v2 field', V12(dict(v1, eval_version='v2'), v2), ['/eval_version not in the re-evaluation'])
t('CD-03 re-evaluation written (not compared)', len(V12(v1, dict(v2, val_result_files='written'))), 1)
t('CD-03 not a --reeval run', len(V12(v1, dict(v2, reeval=0))), 1)

# ---------------------------------------------------------------- v3 (correction 2, Codex audit CE)
EW = J.ENERGY_WHY
for name, why, want in (('energy only', 'evaluation: ' + EW[0], True), ('energy and energy_r0', f'evaluation: {EW[0]}; {EW[1]}', True),
                        ('energy_r0 only', 'evaluation: ' + EW[1], True), ('energy and another problem', f'evaluation: {EW[0]}; rsweep keys []', False),
                        ('the same message twice', f'evaluation: {EW[0]}; {EW[0]}', False), ('no evaluation prefix', EW[0], False),
                        ('a check error', 'check error KeyError: x', False), ('None', None, False), ('empty list', 'evaluation: ', False)):
    t(f'v3 energy_only_failure: {name}', J.energy_only_failure(why), want)
t('v3 rate_flagged', (J.rate_flagged(dict(flags=['energy: syops firing rate 1.2 > 1 (counted over repeated module calls)'])),
                      J.rate_flagged(dict(flags=['energy_r0: syops firing rate 1.1 > 1 (...)'])), J.rate_flagged(dict(flags=[])),
                      J.rate_flagged(dict())), (True, True, False, False))
z = J.ett_cmp([0.4, 0.5], [0.4, 0.0])
t('CE-05 ett_cmp zero denominator -> withheld (no R)', (z['verdict'], 'R' in z, z['zero_denominators']), ('withheld (zero denominator)', False, 1))
E6 = [rec(f'e{i}', 4, 1.0, 1.03, 0.0 if i == 2 else 1.0, 'ett') for i in range(6)]
e = J.events(E6, 'ett')
t('CE-05 ett events zero control MSE: withheld, row ratio None', (e['B']['verdict'], e['B']['per'][2]['restore_over_ctl_m1']),
  ('withheld (zero denominator)', None))
E6 = [rec(f'e{i}', 4, 0.0 if i == 0 else 1.0, 1.03, 1.0, 'ett') for i in range(6)]
e = J.events(E6, 'ett')
t('CE-05 ett events zero base MSE: row ratios None, verdict from restore / ctl', (e['B']['per'][0]['restore_over_base_m1'], e['B']['verdict']),
  (None, 'useful'))
t('CE-05 text() prints a zero-denominator row', 'n/a (zero denominator)' in J.text(dict(n_used=0, n_jobs=0, missing=[], failed={},
    stored_identity=dict(identical=0, lines=0, checked=0, gates={}, not_identical=[], not_checked=[]),
    study1_mitbih={}, study1_ett={'events': {'fb': e}}, study2_mitbih={'between cells': {}, 'stride-8 labels': {}})), True)

# Data: the ETT re-certification and the per-task sources, on planted states (git, sha256 and check_attempt replaced)
import shutil                                                         # noqa: E402
import tempfile                                                       # noqa: E402
REGM = json.load(open(os.path.join(HERE, '..', 'results', 'flif-v1-qa36', 'qa36_manifest.json')))
RJ = {j['id']: j for j in REGM['jobs']}


def w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(obj if isinstance(obj, str) else json.dumps(obj))


TM, TT = '29956f7e8ed1656d6bea3824987c20a0bca099f4', 'bc4aa3939bd9059bd216665a25864281b537575e'   # the registered training commits


def data_case(failed_why, attempts=('a1',), named='a1', chk=None, jid='ett-ETTh1-fb-s42', ett_eval_source=TT, msha_ok=True, mit_train=TM,
              ett_train=TT):
    root = tempfile.mkdtemp(prefix='qa36judge.')
    P = {k: os.path.join(root, k) for k in ('nsmt_m', 'nsmt_e', 'nsmt_r', 'judge', 'state_m', 'state_e', 'reeval')}
    for v in P.values():
        os.makedirs(v)
    man = dict(REGM, jobs=[RJ[jid]])
    mp = os.path.join(root, 'manifest.json')
    w(mp, man)
    task = 'mitbih' if jid.startswith('mit') else 'ett'
    st = P['state_m'] if task == 'mitbih' else P['state_e']
    jd = os.path.join(st, 'jobs', jid)
    run = os.path.join(root, 'run')
    w(os.path.join(run, 'log', 'last', 'full_precision.json'), dict(mse=0.4, mae=0.4))
    w(os.path.join(run, 'log', 'full_precision.json'), dict(mse=0.41, mae=0.41))
    for a in attempts:
        w(os.path.join(jd, a, 'cmd.json'), dict(cwd=os.path.join(P['nsmt_e' if task == 'ett' else 'nsmt_m'], 'nsmt_flif_v1', 'classification'),
                                               source=ett_train))
        w(os.path.join(jd, a, 'eval.json'), dict(energy=dict(syn_energy_uJ=1.0), source=ett_train, eval_sha=J.drv.REG_EVAL_SHA,
                                                 manifest_sha=J.drv.REG_MANIFEST_SHA, trained_depth=1))
    if failed_why is not None:
        w(os.path.join(jd, 'FAILED'), dict(attempt=named, why=failed_why, time='t'))
    src = dict(mitbih=dict(state=P['state_m'], nsmt=P['nsmt_m'], train_source=mit_train, reeval=P['reeval'], reeval_nsmt=P['nsmt_r'], eval_source='C4'),
               ett=dict(state=P['state_e'], nsmt=P['nsmt_e'], train_source=ett_train, eval_source=ett_eval_source), judge_source='C4')
    sp = os.path.join(root, 'sources.json')
    w(sp, src)
    heads = {P['nsmt_m']: mit_train, P['nsmt_e']: ett_train, P['nsmt_r']: 'C4', J.drv.NSMT: 'C4'}
    saved = (J.git_head, J.drv.sha256, J.drv.check_attempt)
    J.git_head = lambda path: (heads.get(path), True)
    J.drv.sha256 = lambda path: (J.drv.REG_MANIFEST_SHA if msha_ok else 'x' * 64) if path == mp else \
        (J.drv.REG_EVAL_SHA if path.endswith('eval_qa36.py') else 'y' * 64)
    J.drv.check_attempt = lambda j, att, log_root, argv, eval_path=None, expect=None: dict(chk or dict(ok=True, run=run, flags=[]), run=run)
    try:
        D = J.Data(mp, sp)
        return D, None
    except SystemExit as ex:
        return None, str(ex)
    finally:
        J.git_head, J.drv.sha256, J.drv.check_attempt = saved
        shutil.rmtree(root)


FLAG = ['energy: syops firing rate 1.200000 > 1 (counted over repeated module calls)']
D, _ = data_case('evaluation: ' + EW[0], chk=dict(ok=True, flags=FLAG))
t('v3 re-certified: energy-only FAILED, v3 checks pass with a rate flag', (sorted(D.rec), D.recert, 'recertified' in D.prov['ett-ETTh1-fb-s42'],
                                                                         D.missing, D.bad), (['ett-ETTh1-fb-s42'], ['ett-ETTh1-fb-s42'], True, [], {}))
D, _ = data_case(f'evaluation: {EW[0]}; {EW[1]}', chk=dict(ok=True, flags=FLAG + ['energy_r0: syops firing rate 1.1 > 1']))
t('v3 re-certified: energy and energy_r0 messages', D.recert, ['ett-ETTh1-fb-s42'])
D, _ = data_case('evaluation: ' + EW[0], chk=dict(ok=True, flags=[]))
t('v3 not re-certified: no firing rate above 1', (sorted(D.rec), D.missing, 'no firing rate above 1' in D.bad['ett-ETTh1-fb-s42']),
  ([], ['ett-ETTh1-fb-s42'], True))
D, _ = data_case('evaluation: ' + EW[0], chk=dict(ok=False, why='evaluation: events rows'))
t('v3 not re-certified: the v3 checks fail', (sorted(D.rec), 'not re-certified' in D.bad['ett-ETTh1-fb-s42']), ([], True))
D, _ = data_case('evaluation: rsweep keys []', chk=dict(ok=True, flags=FLAG))
t('v3 not re-certified: another FAILED reason', (sorted(D.rec), D.bad['ett-ETTh1-fb-s42'].startswith('FAILED: ')), ([], True))
D, _ = data_case('evaluation: ' + EW[0], attempts=('a1', 'a2'), named='a1', chk=dict(ok=True, flags=FLAG))
t('v3 not re-certified: not the last attempt', sorted(D.rec), [])
D, _ = data_case('max attempts', named=None, chk=dict(ok=True, flags=FLAG))
t('v3 not re-certified: max attempts', sorted(D.rec), [])
D, _ = data_case('evaluation: ' + EW[0], jid='mit-c16s8-fb-s42', chk=dict(ok=True, flags=FLAG))
t('v3 not re-certified: a MIT-BIH job (ETT only)', (sorted(D.rec), D.bad['mit-c16s8-fb-s42'].startswith('FAILED: ')), ([], True))
_, err = data_case('evaluation: ' + EW[0], ett_eval_source='C4')
t('v3 sources: ETT eval_source != train_source refused', err is not None and 'eval_source must equal train_source' in err, True)
_, err = data_case('evaluation: ' + EW[0], msha_ok=False)
t('CE-12 the judge refuses another manifest', err is not None and 'registered' in err, True)

# ---------------------------------------------------------------- v4 (correction 3, Codex audit CF)
t('CF-12 the pinned commits', J.REG_TRAIN_SOURCE, dict(mitbih=TM, ett=TT))
for name, kw in (('MIT-BIH', dict(mit_train='f' * 40)), ('ETT', dict(ett_train='f' * 40, ett_eval_source='f' * 40))):
    _, err = data_case('evaluation: ' + EW[0], chk=dict(ok=True, flags=FLAG), **kw)
    t(f'CF-12 another {name} training commit refused', err is not None and 'train source' in err and 'registered' in err, True)
FLAG0 = ['energy_r0: syops firing rate 1.100000 > 1 (counted over repeated module calls)']
for name, why, flags, ok in (('energy_r0 named and flagged', EW[1], FLAG0, True), ('both named, both flagged', f'{EW[1]}; {EW[0]}', FLAG + FLAG0, True),
                             ('energy named, energy_r0 flagged', EW[0], FLAG0, False), ('both named, only energy flagged', f'{EW[0]}; {EW[1]}', FLAG, False),
                             ('energy named, both flagged', EW[0], FLAG + FLAG0, False)):
    D, _ = data_case('evaluation: ' + why, chk=dict(ok=True, flags=flags))
    t(f'CF-12 energy items: {name}', (sorted(D.rec), D.recert, sorted(D.missing)),
      ((['ett-ETTh1-fb-s42'],) * 2 + ([],)) if ok else ([], [], ['ett-ETTh1-fb-s42']))
# the blind certification text: the count, the reason without any digit
D, _ = data_case('evaluation: ' + EW[0], chk=dict(ok=False, why='evaluation F1 0.912345 vs logged 0.812345 (> 1e-3)'))
c = J.cert_text(D)
t('blind certification: masked reason', ('certified 0 / 1' in c, '0.91' in c, 'evaluation F# #.###### vs logged #.######' in c), (True, False, True))
D, _ = data_case('evaluation: ' + EW[0], chk=dict(ok=True, flags=FLAG))
t('blind certification: a certified job', J.cert_text(D), 'mitbih: certified 0 / 0\nett: certified 1 / 1')
# CF-07: the means over seeds of the exact per-seed means, rounded once (independent: all terms over the common denominator)
import random                                                         # noqa: E402
rg, ndiff, nbad = random.Random(36), 0, 0
for _ in range(200):
    A = [dict(job=dict(seed=s_, cond='F'), ev=dict(dep=dict(n_pre=5, base=dict(f1=rg.random()), perms=[
        dict(metric=dict(f1=rg.random()), mem_rel=rg.random(), score_rel=rg.random(), attn_rel=rg.random(), flip=rg.random())
        for _ in range(5)]))) for s_ in (42, 7, 2026)]
    o = J.dep_summary(A)
    for k in ('mem_rel', 'score_rel', 'attn_rel'):
        want = float(sum(Fr(p[k]) for a_ in A for p in a_['ev']['dep']['perms']) / 15)
        nbad += o[f'{k}_mean'] != want
        ndiff += float(sum(Fr(float(sum(Fr(p[k]) for p in a_['ev']['dep']['perms']) / 5)) for a_ in A) / 3) != want
    want = float(sum(100 * (Fr(a_['ev']['dep']['base']['f1']) - Fr(p['metric']['f1'])) for a_ in A for p in a_['ev']['dep']['perms']) / 15)
    nbad += o['drop_pp_mean'] != want
t('CF-07 exact dependency means (200 planted groups; the twice-rounded means differ in some)', (nbad, ndiff > 0), (0, True))
zero = [dict(metric=dict(f1=0.9), mem_rel=0., score_rel=0., attn_rel=0., flip=0.) for _ in range(5)]
A = [dict(job=dict(seed=s_, cond='M'), ev=dict(dep=dict(n_pre=5, base=dict(f1=0.9), perms=zero))) for s_ in (42, 7, 2026)]
t('CF-07 M exactly zero passes the sanity check', J.dep_summary(A)['drop_pp_mean'], 0.0)
A[1]['ev']['dep']['perms'] = zero[:4] + [dict(zero[0], mem_rel=1e-300)]
try:
    J.dep_summary(A)
    got = 'accepted'
except SystemExit:
    got = 'refused'
t('CF-07 M with any nonzero change is refused', got, 'refused')
print(f'ALL PASS {N[0]}' if N[1] == 0 else f'FAILED {N[1]} (passed {N[0]})')
sys.exit(0 if N[1] == 0 else 1)
