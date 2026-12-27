"""MODI 2026-12-27 (qa36 / E38): tests of the registered rules in summarize_qa36.py with planted values (independent hand tables).
usage: python -I -B nsmt_flif_v1/classification/scripts/test_summarize_qa36.py   -> 'ALL PASS n' (exit 0) or 'FAILED n'"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_qa36 as J                                            # noqa: E402

N = [0, 0]


def t(name, got, want):
    ok = got == want
    N[0 if ok else 1] += 1
    if not ok:
        print(f'FAIL {name}: got {got!r}, want {want!r}')


# rule3 / mit_cmp: (A F1 per seed, B F1 per seed) -> verdict
for a, b, want in (([0.907, 0.905, 0.904], [0.900, 0.900, 0.900], 'better'),          # +0.7 / +0.5 / +0.4, mean +0.533
                   ([0.906, 0.899, 0.906], [0.900, 0.900, 0.900], 'no clear difference'),   # +0.6 -0.1 +0.6, mean 0.367
                   ([0.910, 0.899, 0.899], [0.900, 0.900, 0.900], 'no clear difference'),   # mean 0.267, 1 positive
                   ([0.920, 0.899, 0.899], [0.900, 0.900, 0.900], 'no clear difference'),   # mean 0.6 but only 1 of 3 positive
                   ([0.893, 0.895, 0.896], [0.900, 0.900, 0.900], 'worse'),               # mean -0.533
                   ([0.900, 0.900, 0.900], [0.900, 0.900, 0.900], 'no clear difference')):
    t(f'mit_cmp {a}', J.mit_cmp(a, b)['verdict'], want)
# exact 0.5 boundary: the rounding check withholds (mean 0.5 exactly with 6-decimal values)
t('rounding boundary', J.mit_cmp([0.905, 0.905, 0.905], [0.900, 0.900, 0.900])['verdict'].startswith('withheld (rounding'), True)
t('rounding clear', J.mit_cmp([0.9051, 0.9051, 0.9051], [0.900, 0.900, 0.900])['verdict'], 'better')
# adoption bar
c = J.mit_cmp([0.902, 0.902, 0.902], [0.900, 0.900, 0.900], [10, 10, 10], [8, 8, 8])
t('bar pass', (c['bar'], round(c['energy_x'], 3)), ('pass', 1.25))
c = J.mit_cmp([0.902, 0.902, 0.902], [0.900, 0.900, 0.900], [13, 13, 13], [8, 8, 8])
t('bar energy', c['bar'], 'below')
c = J.mit_cmp([0.9005, 0.9005, 0.9005], [0.900, 0.900, 0.900], [8, 8, 8], [8, 8, 8])
t('bar f1', c['bar'], 'below')
# labels
t('labels', J.mit_cmp([0.906, 0.906, 0.906], [0.9, 0.9, 0.9], labels=('useful', 'not useful'))['verdict'], 'useful')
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
# stride-8 labels
v = {'c8s8': [3, 3, 3], 'c16s8': [2, 2, 2], 'c24s8': [1, 1, 1], 'c32s8': [0, 0, 0]}
t('labels mono', (J.labels_s8(v)['largest_at_8'], J.labels_s8(v)['monotone']), ('yes', 'yes'))
v = {'c8s8': [3, 3, 3], 'c16s8': [1, 1, 1], 'c24s8': [2, 2, 2], 'c32s8': [0, 0, 0]}
t('labels not mono', (J.labels_s8(v)['largest_at_8'], J.labels_s8(v)['monotone']), ('yes', 'no'))
v = {'c8s8': [9, 0, 0], 'c16s8': [1, 1, 1], 'c24s8': [0.5, 0.5, 0.5], 'c32s8': [0, 0, 0]}
t('labels seeds', J.labels_s8(v)['largest_at_8'], 'no')                     # mean 3 is largest but only 1 of 3 seeds > 16/8
v = {'c8s8': [1, 1, 1], 'c16s8': [1, 1, 1], 'c24s8': [0, 0, 0], 'c32s8': [0, 0, 0]}
t('labels tie', (J.labels_s8(v)['largest_at_8'], J.labels_s8(v)['monotone']), ('no', 'no'))


# events: planted evaluation records
def rec(jid, n, base, restore, ctl, task='mitbih'):
    key = 'f1' if task == 'mitbih' else 'mse'
    return dict(job=dict(id=jid), ev=dict(events=dict(
        counts=dict(A=n, B=n, rows_with_A=n, rows_with_B=n, eligible=100, rows=10),
        base={key: base}, restore_A={key: restore}, restore_B={key: restore},
        ctl_A={str(g): {key: ctl} for g in (0, 1, 2)}, ctl_B={str(g): {key: ctl} for g in (0, 1, 2)},
        ctl_mass={f'{k}{g}': dict(applied_abs=1., total_abs=1., applied_n=1, total_n=1) for k in 'AB' for g in (0, 1, 2)})))


e = J.events([rec('a', 0, 0.9, 0.9, 0.9), rec('b', 0, 0.9, 0.9, 0.9), rec('c', 5, 0.9, 0.89, 0.9)], 'mitbih')
t('events 1 seed', e['A']['verdict'], 'estimation impossible (추정 불가)')
e = J.events([rec('a', 3, 0.9, 0.89, 0.9), rec('b', 2, 0.9, 0.89, 0.9), rec('c', 0, 0.9, 0.9, 0.9)], 'mitbih')
t('events 2 seeds', e['A']['verdict'].startswith('estimation impossible'), True)
e = J.events([rec('a', 3, 0.9, 0.89, 0.9), rec('b', 2, 0.9, 0.89, 0.9), rec('c', 1, 0.9, 0.89, 0.9)], 'mitbih')
t('events useful', e['A']['verdict'], 'useful')
e = J.events([rec('a', 3, 0.9, 0.91, 0.9), rec('b', 2, 0.9, 0.91, 0.9), rec('c', 1, 0.9, 0.91, 0.9)], 'mitbih')
t('events restore better', e['A']['verdict'], 'not useful (restore better)')
E6 = [rec(f'e{i}', 4, 1.0, 1.03, 1.0, 'ett') for i in range(6)]
t('ett events useful', J.events(E6, 'ett')['B']['verdict'], 'useful')
E6 = [rec(f'e{i}', 4, 1.0, 0.97, 1.0, 'ett') for i in range(6)]
t('ett events restore better', J.events(E6, 'ett')['B']['verdict'], 'not useful (restore better)')
E6 = [rec(f'e{i}', 4 if i < 3 else 0, 1.0, 1.03, 1.0, 'ett') for i in range(6)]
t('ett events 3 pairs', J.events(E6, 'ett')['B']['verdict'], 'estimation impossible (추정 불가)')
print(f'ALL PASS {N[0]}' if N[1] == 0 else f'FAILED {N[1]} (passed {N[0]})')
sys.exit(0 if N[1] == 0 else 1)
