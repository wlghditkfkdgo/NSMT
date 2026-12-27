"""MODI 2026-12-27 (qa36 / E38, after Codex audit CC): tests of the v2 completion checks of qa36_driver.py with planted records.
  CC-03: replay_stop (Codex's two counterexamples must not pass), CC-05: crosscheck_eval (a valid planted evaluation passes; Codex's
  counterexample -- an fb run whose evaluation names another run folder and rr_mode inj -- and other single-field changes fail),
  conf_problem, reads_problem (CC-01), procs_of (CC-06: an attempt's processes, a10 is not a1).
v2b (after Codex audit CD): CD-04 malformed evaluations and saved configurations; CD-02 the gate state transitions (STOP restored
  from the records after a restart; STOP written before DONE / FAILED); CD-07 the attempt lock; CD-01 the validation-only data guards
  (the class / file pairs and the data folder refused before any file is opened).
v3 (correction 2, after Codex audit CE): the planted records satisfy the new invariants (energy formula and neuron fields, the events'
  row count and change fields, the registered ETT file and bytes, the new config keys); CE-06 a firing rate above 1 is a flag, not a
  failure; CE-04 / CE-05 / CE-07 / CE-02 / CE-12 counterexamples; CE-03 the restore / gate scan / STOP before each launch; CE-01 the
  re-evaluation wrapper writes eval.rc itself, dead tries, and final failures before successes; CE-12 the stricter pre-check.
v4 (correction 3, after Codex audit CF): CF-01 final evidence whatever the exit code, unsettled tries; CF-03 the manager's main() on
  planted folders with a fake evaluation (a restarted manager retries an interrupted try in the same run; final failures are not
  retried); CF-04 the gate rules and STOP during the GPU query; CF-05 the event control masses; CF-11 JSON files that are no objects.
usage: python -I -B nsmt_flif_v1/classification/scripts/test_qa36_checks.py   -> 'ALL PASS n' (exit 0) or 'FAILED n'"""
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa36_driver as drv                                             # noqa: E402

N = [0, 0]


def t(name, got, want):
    ok = got == want
    N[0 if ok else 1] += 1
    if not ok:
        print(f'FAIL {name}: got {got!r}, want {want!r}')


# ---------------------------------------------------------------- CC-03 replay_stop
n, be, st, tr = drv.replay_stop([1.0, 0.9, 0.8, 0.7], 3, 50)
t('replay improving: not stopped, incomplete', (n, be, st), (4, 3, False))
t('replay improving: trace', tr, [(0, 0), (1, 0), (2, 0), (3, 0)])
n, be, st, tr = drv.replay_stop([1.0, 1.1, 1.2, 1.3, 1.4], 3, 50)
t('replay worsening: stops after 4 epochs', (n, be, st), (4, 0, True))
n, be, st, _ = drv.replay_stop([1.0, 1.0, 1.0, 1.0], 3, 50)
t('replay tie is not an improvement', (n, be, st), (4, 0, True))
n, be, st, _ = drv.replay_stop([1.0, 0.9, 0.95, 0.85, 0.9, 0.9, 0.9], 3, 50)
t('replay reset', (n, be, st), (7, 3, True))
n, be, st, _ = drv.replay_stop([1.0 - 0.01 * i for i in range(50)], 3, 50)
t('replay cap', (n, be, st), (50, 49, False))


def hist_check(vals, printed_best, P=3, E=50):
    """the v2 rule check of check_attempt on a planted history: run length / best epoch / per-epoch best as the code recorded."""
    n, be, st, tr = drv.replay_stop(vals, P, E)
    return n == len(vals) and (st or n == E) and all(printed_best[e] == tr[e][0] for e in range(len(vals)))


t('CC-03 counterexample 1 (improving, stopped, recorded best 0)', hist_check([1.0, 0.9, 0.8, 0.7], [0, 0, 0, 0]), False)
t('CC-03 counterexample 2 (one epoch late)', hist_check([1.0, 1.1, 1.2, 1.3, 1.4], [0, 0, 1, 1, 1]), False)
t('CC-03 valid early stop', hist_check([1.0, 1.1, 1.2, 1.3], [0, 0, 0, 0]), True)

# ---------------------------------------------------------------- CC-05 conf_problem / metric
C = drv.VAL_CLASS_COUNTS


def conf(k=0):
    m = [[C[i] if i == j else 0 for j in range(5)] for i in range(5)]
    m[0][0] -= k; m[0][1] += k
    return m


def mres(k=0):
    cf = conf(k)
    import numpy as np
    a = np.array(cf, dtype=float)
    tp = np.diag(a); fp = a.sum(0) - tp; fn = a.sum(1) - tp
    f1c = [float(2 * x / (2 * x + y + z)) if (2 * x + y + z) else 0. for x, y, z in zip(tp, fp, fn)]
    return dict(f1=drv.f1_from_conf(cf), f1_c=f1c, acc_c=[float(x / n) for x, n in zip(tp, a.sum(1))], tot_acc=float(tp.sum() / a.sum()),
                n=drv.VAL_N, conf=cf)


t('conf ok', drv.conf_problem(conf(3)), None)
t('conf shape', drv.conf_problem([r[:4] for r in conf()]) is not None, True)
bad = conf(); bad[2][2] -= 1
t('conf row sums', drv.conf_problem(bad) is not None, True)
bad = conf(); bad[1][1] = -1; bad[1][0] = 1 + C[1]
t('conf negative', drv.conf_problem(bad) is not None, True)
bad = conf(); bad[0][0] = float(bad[0][0])
t('conf float entry', drv.conf_problem(bad) is not None, True)

# ---------------------------------------------------------------- CC-05 crosscheck_eval
man = json.load(open(os.path.join(HERE, '..', 'results', 'flif-v1-qa36', 'qa36_manifest.json')))
J = {j['id']: j for j in man['jobs']}
RUN = '/x/log/flif-v1-mitbih-qa36v/mit-c16s8-fb-s42/a1/MITBIH/run'
EXP = dict(source='c0ffee', manifest_sha='m' * 64, eval_sha='e' * 64)


def energy(n, rate=0.1, cond='F'):
    """v3: a planted energy record that satisfies the formula of utils.get_energy_consumption and has the registered neuron fields."""
    ac, mac = 2.0e6, 3.0e5
    uj = (0.9 * 1e-12 * ac + 4.6 * 1e-12 * mac) / 1e-6
    nr = {k: 0.5 for k in drv.NEURON_KEYS}
    if cond == 'D':
        nr['rho_neo'] = 'None'
    return dict(total_op=ac + mac, ac_op=ac, mac_op=mac, params=1000., syops_firing_rate=rate, syn_energy_uJ=uj, n_samples=n, neuron=nr)


def my_perms(n_pre):
    """the registered prefix permutations, written out here independently (numpy default_rng(2000 + j), identity skipped)."""
    import numpy as np
    out = []
    for jj in range(5):
        g = np.random.default_rng(2000 + jj)
        pp = g.permutation(n_pre)
        while (pp == np.arange(n_pre)).all():
            pp = g.permutation(n_pre)
        out.append(pp.tolist())
    return out


def ett_m(ds, k=0.):
    return dict(mse=0.4 + k, mae=0.4 + k, n=drv.ETT_WINDOWS[ds] * 96 * 7)


def planted(jid, run):
    j = J[jid]
    mode, r, al, depth = drv.rr_expect(j)
    mit = j['task'] == 'mitbih'
    m = (lambda k=0: mres(int(k * 10))) if mit else (lambda k=0: ett_m(j['dataset'], k))
    base = dict(m(), self_check_equal=(None if j['cond'] == 'D' else True))
    ev = dict(eval_version='v2', job=jid, run=os.path.realpath(run), task='mitbih' if mit else 'ett', rr_mode=mode, rr_r=r, rr_alpha=al,
              trained_depth=depth, seed=j['seed'], n_tokens=j['n_tokens'], analyses=j['analyses'].split(','), base=base, params=1000, **EXP)
    an = ev['analyses']
    ns = drv.VAL_N if mit else drv.ETT_WINDOWS[j['dataset']]
    if 'energy' in an:
        ev['energy'] = energy(ns, cond=j['cond'])
        if mode in ('fb', 'nou'):
            ev['energy_r0'] = energy(ns, cond=j['cond'])
    if 'rsweep' in an:
        ev['rsweep'] = {str(q): (dict(base) if q == depth else m(q)) for q in range(6)}
    if 'zeroshot' in an:
        ev['zeroshot_fb'] = {str(q): m(q) for q in range(1, 6)}
    if 'events' in an:                                                 # no event of kind A (restore / controls = base), 5 of kind B
        rows = int(drv.argv_last(j['argv'], '--hippo_T')) * ns * (1 if mit else 7) * int(drv.argv_last(j['argv'], '-nh')) * j['n_tokens']
        ev['events'] = dict(counts=dict(rows=rows, eligible=50, A=0, B=5, rows_with_A=0, rows_with_B=3, A_nz=0, B_nz=5), base=m(),
                            restore_A=m(), restore_B=m(1), ctl_A={str(g): m() for g in range(3)}, ctl_B={str(g): m(2) for g in range(3)},
                            ctl_mass={**{f'A{g}': dict(applied_abs=0., total_abs=0., applied_n=0, total_n=0) for g in range(3)},
                                      **{f'B{g}': dict(applied_abs=2.5, total_abs=2.5, applied_n=5, total_n=5) for g in range(3)}},
                            change=dict(mem_rel=0.05, score_rel=0.07, feedback_rms=0.06, U_rms=1.0),
                            current=dict(A=dict(restore_abs=0., restore_rel=0., ctl_rel={str(g): 0. for g in range(3)}),
                                                    B=dict(restore_abs=2.5, restore_rel=0.01, ctl_rel={str(g): 0.02 for g in range(3)})))
    if 'dep' in an:
        ev['dep'] = dict(n_tokens=j['n_tokens'], n_pre=j['n_tokens'] // 2, base=m(),
                         perms=[dict(perm=pp, metric=m(1), mem_rel=0.1, score_rel=0.1, attn_rel=0.1, **({'flip': 0.01} if mit else {}))
                                for pp in my_perms(j['n_tokens'] // 2)])
    if mit and 'energy' in an:
        ev['val_result_files'] = 'identical'
    if not mit:
        rows, d0, d1 = drv.ETT_READS[j['dataset']][1]
        b = drv.ETT_BYTES[j['dataset']][1]
        ev['data_read'] = [dict(path=os.path.join(drv.REG_ETT_ROOT, j['dataset'] + '.csv'), rows=rows, bytes=b, rchar=b, first_date=d0, last_date=d1)]
    return ev


for jid in ('mit-c16s8-fb-s42', 'mit-c16s8-F-s7', 'mit-c8s8-M-s42', 'mit-c8s8-D-s2026', 'mit-c16s8-inj-s42', 'ett-ETTh1-fb-s42',
            'ett-ETTm1-F-s7', 'ett-ETTm1-inj-s2026', 'ett-ETTh1-nou-s7'):
    t(f'crosscheck valid {jid}', drv.crosscheck_eval(J[jid], planted(jid, RUN), RUN, EXP), [])
j = J['mit-c16s8-fb-s42']
ev = planted('mit-c16s8-fb-s42', RUN)
bad = copy.deepcopy(ev); bad['run'] = '/other/run'; bad['rr_mode'] = 'inj'          # Codex CC-05 counterexample
t('CC-05 counterexample (other run, rr_mode inj)', len(drv.crosscheck_eval(j, bad, RUN, EXP)) >= 2, True)
for name, mut in (('job id', lambda e: e.__setitem__('job', 'mit-c16s8-nou-s42')),
                  ('task', lambda e: e.__setitem__('task', 'ett')),
                  ('rr_r', lambda e: e.__setitem__('rr_r', 2)),
                  ('alpha', lambda e: e.__setitem__('rr_alpha', 0.5)),
                  ('depth', lambda e: e.__setitem__('trained_depth', 0)),
                  ('seed', lambda e: e.__setitem__('seed', 7)),
                  ('analyses', lambda e: e.__setitem__('analyses', ['base', 'energy'])),
                  ('source', lambda e: e.__setitem__('source', 'deadbeef')),
                  ('manifest sha', lambda e: e.__setitem__('manifest_sha', 'x')),
                  ('eval version', lambda e: e.__setitem__('eval_version', None)),
                  ('base n', lambda e: e['base'].__setitem__('n', 15322)),
                  ('base conf sums', lambda e: e['base']['conf'][0].__setitem__(0, e['base']['conf'][0][0] - 1)),
                  ('base f1 vs conf', lambda e: e['base'].__setitem__('f1', 0.5)),
                  ('self-check', lambda e: e['base'].__setitem__('self_check_equal', None)),
                  ('rsweep at depth', lambda e: e['rsweep'].__setitem__('1', mres(7))),
                  ('rsweep keys', lambda e: e['rsweep'].pop('5')),
                  ('events base', lambda e: e['events'].__setitem__('base', mres(9))),
                  ('events nz > n', lambda e: e['events']['counts'].__setitem__('B_nz', 6)),
                  ('events ctl missing', lambda e: e['events']['ctl_B'].pop('2')),
                  ('energy samples', lambda e: e['energy'].__setitem__('n_samples', 100)),
                  ('energy r0 missing', lambda e: e.pop('energy_r0')),
                  ('val result files', lambda e: e.__setitem__('val_result_files', None))):
    bad = copy.deepcopy(ev); mut(bad)
    t(f'CC-05 {name}', len(drv.crosscheck_eval(j, bad, RUN, EXP)) > 0, True)
# CD-04: malformed evaluations (each one field) must fail
for name, mut in (('events ctl_rel key missing', lambda e: e['events']['current']['B']['ctl_rel'].pop('1')),
                  ('events total_n != events', lambda e: e['events']['ctl_mass']['B0'].__setitem__('total_n', 1)),
                  ('events applied_n > total_n', lambda e: e['events']['ctl_mass']['B1'].__setitem__('applied_n', 6)),
                  ('events applied mass > total', lambda e: e['events']['ctl_mass']['B2'].__setitem__('applied_abs', 3.0)),
                  ('events total |delta| != restored mass', lambda e: e['events']['current']['B'].__setitem__('restore_abs', 9.0)),
                  ('events no-event restore != base', lambda e: e['events'].__setitem__('restore_A', mres(3))),
                  ('events no-event size != 0', lambda e: e['events']['current']['A'].__setitem__('restore_rel', 0.1)),
                  ('events negative size', lambda e: e['events']['current']['B'].__setitem__('restore_rel', -0.1)),
                  ('events rows_with > events', lambda e: e['events']['counts'].__setitem__('rows_with_B', 6)),
                  ('events base conf differs', lambda e: e['events'].__setitem__('base', dict(e['base'], conf=conf(1)))),
                  ('energy non-positive', lambda e: e['energy'].__setitem__('syn_energy_uJ', 0.)),
                  ('energy params', lambda e: e['energy'].__setitem__('params', 999.)),
                  ('energy firing rate < 0', lambda e: e['energy'].__setitem__('syops_firing_rate', -0.1)),
                  ('base per-class F1', lambda e: e['base']['f1_c'].__setitem__(0, 0.5)),
                  ('base total accuracy', lambda e: e['base'].__setitem__('tot_acc', 0.5)),
                  ('val result files written (re-evaluation needs identical)', lambda e: e.__setitem__('val_result_files', 'written'))):
    bad = copy.deepcopy(ev); mut(bad)
    exp2 = dict(EXP, val_result_files=('identical',)) if name.startswith('val result') else EXP
    t(f'CD-04 {name}', len(drv.crosscheck_eval(j, bad, RUN, exp2)) > 0, True)
jF = J['mit-c16s8-F-s7']
evF = planted('mit-c16s8-F-s7', RUN)
for name, mut in (('dep base', lambda e: e['dep'].__setitem__('base', mres(4))), ('dep perms', lambda e: e['dep']['perms'].pop()),
                  ('dep n_pre', lambda e: e['dep'].__setitem__('n_pre', 3)), ('zeroshot keys', lambda e: e['zeroshot_fb'].pop('3')),
                  ('dep a permutation changed', lambda e: e['dep']['perms'][2].__setitem__('perm', list(range(12)))),
                  ('dep empty permutation', lambda e: e['dep']['perms'][0].__setitem__('perm', [])),
                  ('dep flip > 1', lambda e: e['dep']['perms'][1].__setitem__('flip', 1.2)),
                  ('dep negative change', lambda e: e['dep']['perms'][1].__setitem__('mem_rel', -1.))):
    if ('dep' in evF) == name.startswith('dep') or name.startswith('zeroshot'):
        if (name.startswith('dep') and 'dep' in evF) or (name.startswith('zeroshot') and 'zeroshot_fb' in evF):
            bad = copy.deepcopy(evF); mut(bad)
            t(f'CC-05 F {name}', len(drv.crosscheck_eval(jF, bad, RUN, EXP)) > 0, True)
jE = J['ett-ETTh1-fb-s42']
evE = planted('ett-ETTh1-fb-s42', RUN)
for name, mut in (('ett n', lambda e: e['base'].__setitem__('n', 1)),
                  ('ett read rows', lambda e: e['data_read'][0].__setitem__('rows', 17420)),
                  ('ett read last date', lambda e: e['data_read'][0].__setitem__('last_date', '2018-02-20 23:00:00')),
                  ('ett read rchar', lambda e: e['data_read'][0].__setitem__('rchar', 11)),
                  ('ett read bytes (CE-02)', lambda e: e['data_read'][0].update(bytes=10, rchar=10)),
                  ('ett read other file path (CE-02)', lambda e: e['data_read'][0].__setitem__('path', '/d/ETTh1.csv')),
                  ('ett read missing', lambda e: e.__setitem__('data_read', None)),
                  ('ett two reads in eval', lambda e: e['data_read'].append(dict(e['data_read'][0]))),
                  ('ett mse inf', lambda e: e['base'].__setitem__('mse', float('inf'))),
                  ('ett rsweep at depth: mae differs', lambda e: e['rsweep']['1'].__setitem__('mae', 0.41))):
    bad = copy.deepcopy(evE); mut(bad)
    t(f'CC-05 {name}', len(drv.crosscheck_eval(jE, bad, RUN, EXP)) > 0, True)
# reads of a training process: train + val
rd = [dict(path=os.path.join(drv.REG_ETT_ROOT, 'ETTm1.csv'), rows=r_, bytes=b_, rchar=b_, first_date=d0, last_date=d1)
      for (r_, d0, d1), b_ in zip(drv.ETT_READS['ETTm1'], drv.ETT_BYTES['ETTm1'])]
t('CC-01 training reads ok', drv.reads_problem(J['ett-ETTm1-fb-s42'], rd, 'train'), None)
t('CC-01 training reads one missing', drv.reads_problem(J['ett-ETTm1-fb-s42'], rd[1:], 'train') is not None, True)
t('CC-01 wrong dataset file', drv.reads_problem(J['ett-ETTh1-fb-s42'], [dict(x, path=os.path.join(drv.REG_ETT_ROOT, 'ETTh1.csv')) for x in rd], 'train') is not None, True)
t('CE-02 training reads: the val bytes swapped', drv.reads_problem(J['ett-ETTm1-fb-s42'], [dict(rd[0], bytes=rd[1]['bytes'], rchar=rd[1]['bytes']), rd[1]], 'train') is not None, True)
t('CE-02 training reads: a symlink path outside the folder', drv.reads_problem(J['ett-ETTm1-fb-s42'], [dict(x, path='/elsewhere/ETTm1.csv') for x in rd], 'train') is not None, True)
t('CE-05 training reads: rows as a string', drv.reads_problem(J['ett-ETTm1-fb-s42'], [dict(rd[0], rows=str(rd[0]['rows'])), rd[1]], 'train') is not None, True)

# ---------------------------------------------------------------- CD-04 cfg_problem
jS = J['mit-c24s12-S-s42']
argvS = drv.fill_argv(man, jS, '/x')
cfgS = dict(patch_size=24, token_step=12, token_lpad=12, token_pad=1, neo_shuffle=True, neo_memoryless=False, hippo_ssa=False, neo_dh=0,
            data='UEA', data_path='ECG', seq_len=187, root_path=man['placeholders']['{MITDATA}'], val_per_epoch=1, attn_scale_mult=1.0,
            hippo_T=4, num_heads=8)
t('CD-04 cfg S ok', drv.cfg_problem(jS, cfgS, argvS), None)
for name, ch in (('stride', dict(token_step=8)), ('patch', dict(patch_size=16)), ('S flag off', dict(neo_shuffle=False)),
                 ('M flag on', dict(neo_memoryless=True)), ('D flag on', dict(hippo_ssa=True)), ('lpad', dict(token_lpad=0)),
                 ('root', dict(root_path='/elsewhere')), ('neo_dh', dict(neo_dh=1)), ('val_per_epoch (CE-07)', dict(val_per_epoch=2)),
                 ('attn_scale_mult (CE-07)', dict(attn_scale_mult=2.0)), ('hippo_T', dict(hippo_T=2)), ('heads', dict(num_heads=4))):
    t(f'CD-04 cfg {name}', drv.cfg_problem(jS, dict(cfgS, **ch), argvS) is not None, True)
jE2 = J['ett-ETTm1-nou-s7']
cfgE = dict(patch_size=8, neo_shuffle=False, neo_memoryless=False, hippo_ssa=False, neo_dh=0, data='ETTm1', data_path='ETTm1.csv', seq_len=96,
            pred_len=96, root_path=man['placeholders']['{ETTDATA}'], val_per_epoch=1, attn_scale_mult=1.0, hippo_T=4, num_heads=8,
            token_step=0, token_pad=0, token_lpad=0, features='M')
t('CD-04 cfg ETT ok', drv.cfg_problem(jE2, cfgE, drv.fill_argv(man, jE2, '/x')), None)
t('CD-04 cfg ETT wrong file', drv.cfg_problem(jE2, dict(cfgE, data_path='ETTh1.csv'), drv.fill_argv(man, jE2, '/x')) is not None, True)
for name, ch in (('token_step 4', dict(token_step=4)), ('token_pad 1', dict(token_pad=1)), ('token_lpad 4', dict(token_lpad=4)),
                 ('features S', dict(features='S')), ('val_per_epoch 2', dict(val_per_epoch=2)), ('attn_scale_mult 0.5', dict(attn_scale_mult=0.5))):
    t(f'CE-07 cfg ETT {name}', drv.cfg_problem(jE2, dict(cfgE, **ch), drv.fill_argv(man, jE2, '/x')) is not None, True)
for k in ('token_step', 'val_per_epoch', 'attn_scale_mult', 'features'):
    t(f'CE-07 cfg ETT missing key {k}', drv.cfg_problem(jE2, {q: v for q, v in cfgE.items() if q != k}, drv.fill_argv(man, jE2, '/x')) is not None, True)
t('CE-02 cfg: the argv root is not the registered folder', drv.cfg_problem(jE2, dict(cfgE, root_path='/x/ETT-small'),
                                                                          [('/x/ETT-small' if q == man['placeholders']['{ETTDATA}'] else q)
                                                                           for q in drv.fill_argv(man, jE2, '/x')]) is not None, True)
t('CD-04 registered permutations', drv.reg_perms(12) == my_perms(12) and drv.reg_perms(4) == my_perms(4), True)

# ---------------------------------------------------------------- CC-06 procs_of
att = '/s/jobs/x/a1'
lr = '/n/log/suite/x/a1'
tab = [(1, ['bash', '-c', 'cd /s/jobs/x/a1; ...', 'qa36:/s/jobs/x/a1']), (2, ['python', './train.py', '--log_dir', '/n/log/suite/x/a1/MITBIH']),
       (3, ['python', 'eval_qa36.py', '--out', '/s/jobs/x/a1/eval.json']), (4, ['python', './train.py', '--log_dir', '/n/log/suite/x/a10/MITBIH']),
       (5, ['bash', '-c', '...', 'qa36:/s/jobs/x/a10']), (6, ['python', 'qa36_driver.py', '--state', '/s'])]
t('CC-06 procs_of', sorted(drv.procs_of(tab, att, lr)), [1, 2, 3])
t('CC-06 procs_of a10', sorted(drv.procs_of(tab, '/s/jobs/x/a10', '/n/log/suite/x/a10')), [4, 5])

# ---------------------------------------------------------------- CD-02 gate state transitions
import subprocess                                                     # noqa: E402
import tempfile                                                       # noqa: E402
import time                                                           # noqa: E402
import types                                                          # noqa: E402


def fake_driver(state, jobs, smoke=0, all_jobs=None):
    d = object.__new__(drv.Driver)
    d.a = types.SimpleNamespace(smoke=smoke, max_attempts=2, min_free_mib=0)
    d.state, d.jobs, d.all_jobs = state, jobs, (all_jobs if all_jobs is not None else jobs)
    os.makedirs(os.path.join(state, 'jobs'), exist_ok=True)
    return d


def scen(name, setup, want_stop, smoke=0):
    st = tempfile.mkdtemp(prefix='qa36gate.')
    g = dict(id='ett-ETTh1-F-s42', gate=True, task='ett')
    o = dict(id='ett-ETTh1-fb-s42', task='ett')
    d = fake_driver(st, [g, o], smoke)
    jd = os.path.join(st, 'jobs', g['id'])
    os.makedirs(os.path.join(jd, 'a1'))
    setup(jd)
    d.gate_guard()
    t(f'CD-02 {name}', os.path.exists(os.path.join(st, 'STOP')), want_stop)


def w(p, obj):
    with open(p, 'w') as f:
        f.write(obj if isinstance(obj, str) else json.dumps(obj))


scen('early gate failed, STOP lost (restart)', lambda jd: w(os.path.join(jd, 'a1', 'gate_early.json'), dict(ok=False)), True)
scen('early gate record unreadable', lambda jd: w(os.path.join(jd, 'a1', 'gate_early.json'), '{'), True)
scen('early gate passed', lambda jd: w(os.path.join(jd, 'a1', 'gate_early.json'), dict(ok=True)), False)
scen('DONE gate, not identical (restart before STOP)', lambda jd: (w(os.path.join(jd, 'DONE'), dict(attempt='a1')),
                                                                   w(os.path.join(jd, 'a1', 'check.json'), dict(ok=True, stored_identical=False))), True)
scen('DONE gate, check.json missing', lambda jd: w(os.path.join(jd, 'DONE'), dict(attempt='a1')), True)
scen('DONE gate, check not ok', lambda jd: (w(os.path.join(jd, 'DONE'), dict(attempt='a1')),
                                            w(os.path.join(jd, 'a1', 'check.json'), dict(ok=False, stored_identical=True))), True)
scen('DONE gate, identical', lambda jd: (w(os.path.join(jd, 'DONE'), dict(attempt='a1')),
                                         w(os.path.join(jd, 'a1', 'gate_early.json'), dict(ok=True)),
                                         w(os.path.join(jd, 'a1', 'check.json'), dict(ok=True, stored_identical=True))), False)
scen('FAILED gate', lambda jd: w(os.path.join(jd, 'FAILED'), dict(why='x')), True)
# v4 (CF-04): records that are JSON but not objects; a gate whose attempts are used up without a decision
scen('CF-04 early gate record is a list', lambda jd: w(os.path.join(jd, 'a1', 'gate_early.json'), [1]), True)
scen('CF-04 DONE gate, check.json is a list', lambda jd: (w(os.path.join(jd, 'DONE'), dict(attempt='a1')), w(os.path.join(jd, 'a1', 'check.json'), [1])), True)


def two_attempts(jd, second_check):
    os.makedirs(os.path.join(jd, 'a2'))
    w(os.path.join(jd, 'a1', 'check.json'), dict(ok=False, retry=True))
    if second_check:
        w(os.path.join(jd, 'a2', 'check.json'), dict(ok=False, retry=True))


scen('CF-04 gate: both attempts ended without a decision', lambda jd: two_attempts(jd, True), True)
scen('CF-04 gate: the second attempt is still running', lambda jd: two_attempts(jd, False), False)
scen('CF-04 gate: one attempt ended, a retry is left', lambda jd: w(os.path.join(jd, 'a1', 'check.json'), dict(ok=False, retry=True)), False)
scen('smoke: no gate', lambda jd: w(os.path.join(jd, 'FAILED'), dict(why='x')), False, smoke=1)
# decide(): STOP is written before DONE (a gate that is not identical) and before FAILED (a gate job)
for name, res, last in (('not identical', dict(ok=True, stored_identical=False), 'DONE'), ('failed', dict(ok=False, why='x'), 'FAILED')):
    st = tempfile.mkdtemp(prefix='qa36gate.')
    g = dict(id='ett-ETTh1-F-s42', gate=True, task='ett')
    d = fake_driver(st, [g])
    os.makedirs(os.path.join(st, 'jobs', g['id'], 'a1'))
    order, orig = [], drv.put

    def rec_put(path, text, _o=orig):
        order.append(os.path.basename(path))
        _o(path, text)
    drv.put = rec_put
    try:
        d.decide(g, os.path.join(st, 'jobs', g['id'], 'a1'), res)
    finally:
        drv.put = orig
    t(f'CD-02 decide {name}: STOP before {last}', [x for x in order if x in ('STOP', last)], ['STOP', last])

# the main loop: with STOP and no running attempt the driver ends (exit 3) without launching; all decided -> 0; a FAILED job -> 2
for name, files, want, want_launch in (('STOP, undecided jobs left', {'STOP': 'x'}, 3, []),
                                       ('all DONE', {'jobs/ett-ETTh1-F-s42/DONE': '{"attempt": "a1"}', 'jobs/ett-ETTh1-fb-s42/DONE': '{"attempt": "a1"}'}, 0, []),
                                       ('one FAILED', {'jobs/ett-ETTh1-F-s42/DONE': '{"attempt": "a1"}', 'jobs/ett-ETTh1-fb-s42/FAILED': '{}'}, 2, [])):
    st = tempfile.mkdtemp(prefix='qa36loop.')
    d = fake_driver(st, [dict(id='ett-ETTh1-F-s42', task='ett'), dict(id='ett-ETTh1-fb-s42', task='ett')], smoke=1)
    for rel, txt in files.items():
        os.makedirs(os.path.dirname(os.path.join(st, rel)), exist_ok=True)
        w(os.path.join(st, rel), txt)
    d.running, d.slots = {}, [0]
    d.a.max_attempts, d.a.min_free_mib = 2, 0
    launched = []
    d.launch = lambda j, g, tab: launched.append(j['id'])
    d.gpu_free = lambda g: 10 ** 6
    t(f'loop: {name}', (d.run(), launched), (want, want_launch))

# ---------------------------------------------------------------- CD-07 attempt lock
att = tempfile.mkdtemp(prefix='qa36lock.')
t('CD-07 no lock file', drv.lock_held(att), False)
holder = subprocess.Popen(['bash', '-c', f'cd {att}; exec 9>>run.lock; flock -w 60 9 || exit 98; sleep 30'], start_new_session=True)
for _ in range(50):
    if drv.lock_held(att):
        break
    time.sleep(0.1)
t('CD-07 lock held by a running attempt', drv.lock_held(att), True)
second = subprocess.run(['bash', '-c', f'cd {att}; exec 9>>run.lock; flock -w 1 9 || exit 98; echo started'], stdout=subprocess.PIPE, text=True)
t('CD-07 a second wrapper on the same attempt refuses (exit 98)', (second.returncode, second.stdout), (98, ''))
holder.kill()                                                         # the wrapper dies; its child (sleep) keeps fd 9
holder.wait()
t('CD-07 lock still held by the orphaned child of a dead wrapper', drv.lock_held(att), True)
import signal                                                         # noqa: E402
os.killpg(holder.pid, signal.SIGKILL)
for _ in range(50):
    if not drv.lock_held(att):
        break
    time.sleep(0.1)
t('CD-07 lock released when every process of the attempt ended', drv.lock_held(att), False)

# ---------------------------------------------------------------- CD-01 validation-only data guards (nothing opened)
sys.path.insert(0, os.path.join(HERE, '..', '..', 'forecasting'))
import data_provider.data_loader as dl                                # noqa: E402
from data_provider.data_factory import data_provider                  # noqa: E402
nowhere = tempfile.mkdtemp(prefix='qa36noread.')                      # an empty folder: a refused build must not reach a file


def refused(fn):
    try:
        fn()
        return 'built'
    except RuntimeError as e:
        return 'refused' if 'VAL_ONLY' in str(e) and 'nothing opened' in str(e) else f'other RuntimeError {e}'
    except Exception as e:                                             # e.g. FileNotFoundError = a file was opened
        return f'{type(e).__name__}'


dl.VAL_ONLY, dl.VAL_ONLY_ROOT = True, os.path.realpath(nowhere)
try:
    t('CD-01 Dataset_Custom refused', refused(lambda: dl.Dataset_Custom(None, nowhere, flag='val', size=[96, 48, 96], data_path='ETTh1.csv')), 'refused')
    t('CD-01 minute class with ETTh1.csv refused', refused(lambda: dl.Dataset_ETT_minute(None, nowhere, flag='val', size=[96, 48, 96],
                                                                                         data_path='ETTh1.csv')), 'refused')
    t('CD-01 hour class with ETTm1.csv refused', refused(lambda: dl.Dataset_ETT_hour(None, nowhere, flag='val', size=[96, 48, 96],
                                                                                     data_path='ETTm1.csv')), 'refused')
    t('CD-01 other data folder refused', refused(lambda: dl.Dataset_ETT_hour(None, tempfile.mkdtemp(), flag='val', size=[96, 48, 96],
                                                                             data_path='ETTh1.csv')), 'refused')
    t('CD-01 test split refused', refused(lambda: dl.Dataset_ETT_hour(None, nowhere, flag='test', size=[96, 48, 96], data_path='ETTh1.csv')),
      'refused')
    t('CD-01 UEA loader refused', refused(lambda: dl.UEAloader(None, nowhere, flag='val')), 'refused')
    # v3 (CE-02): a missing file is refused before the open; a link is refused; a regular file of the folder is opened (a tiny file:
    # read_head then fails on the line count, a non-guard RuntimeError)
    t('CE-02 registered pair, missing file refused before the open', refused(lambda: dl.Dataset_ETT_hour(None, nowhere, flag='val', size=[96, 48, 96],
                                                                                                         data_path='ETTh1.csv')), 'refused')
    real = tempfile.mkdtemp(prefix='qa36real.')
    with open(os.path.join(real, 'ETTh1.csv'), 'w') as f_:
        f_.write('date,OT\n2016-07-01 00:00:00,1.0\n')
    os.symlink(os.path.join(real, 'ETTh1.csv'), os.path.join(nowhere, 'ETTh1.csv'))
    t('CE-02 a link to a file elsewhere refused before the open', refused(lambda: dl.Dataset_ETT_hour(None, nowhere, flag='val', size=[96, 48, 96],
                                                                                                        data_path='ETTh1.csv')), 'refused')
    os.remove(os.path.join(nowhere, 'ETTh1.csv'))
    dl.VAL_ONLY_ROOT = os.path.realpath(real)
    got = refused(lambda: dl.Dataset_ETT_hour(None, real, flag='val', size=[96, 48, 96], data_path='ETTh1.csv'))
    t('CE-02 a regular file of the folder is opened (too short -> read_head error)', got.startswith('other RuntimeError read_head'), True)
    dl.VAL_ONLY_ROOT = None
    t('CE-02 VAL_ONLY without a root refused', refused(lambda: dl.Dataset_ETT_hour(None, real, flag='val', size=[96, 48, 96], data_path='ETTh1.csv')),
      'refused')
    dl.VAL_ONLY_ROOT = os.path.realpath(nowhere)
    for dd, dp, fl in (('custom', 'ETTh1.csv', 'val'), ('ETTm1', 'ETTh1.csv', 'val'), ('ETTh2', 'ETTh2.csv', 'val'), ('ETTh1', 'ETTh1.csv', 'test')):
        da = types.SimpleNamespace(data=dd, data_path=dp, embed='timeF', batch_size=4, freq='h', task_name='forecasting', root_path=nowhere,
                                   seq_len=96, label_len=48, pred_len=96, features='M', target='OT', seasonal_patterns='Monthly',
                                   num_workers=0, augmentation_ratio=0)
        t(f'CD-01 data_provider {dd} / {dp} / {fl} refused', refused(lambda: data_provider(da, fl)), 'refused')
finally:
    dl.VAL_ONLY, dl.VAL_ONLY_ROOT = False, None

# ---------------------------------------------------------------- CD-03 re-evaluation decisions (qa36_reeval.py)
import qa36_reeval as rv                                              # noqa: E402


def fake_v1(root, check=dict(ok=True), rc='0', ev=None, files=('final+result.csv', 'full_precision.json')):
    att, run = os.path.join(root, 'a1'), os.path.join(root, 'run')
    os.makedirs(att)
    os.makedirs(os.path.join(run, 'log'))
    if check is not None:
        w(os.path.join(att, 'check.json'), check)
    if rc is not None:
        w(os.path.join(att, 'eval.rc'), rc + '\n')
    w(os.path.join(att, 'eval.json'), ev if ev is not None else dict(run=run, base=dict(f1=0.9), energy=dict(syn_energy_uJ=1.)))
    w(os.path.join(att, 'run_dir.txt'), run + '\n')
    for f in files:                                                     # v3 (CE-12): result files that parse
        w(os.path.join(run, 'log', f), 'a,b\n1,2\n' if f.endswith('.csv') else '{"f1": 0.9}')
    return att, run


att, run = fake_v1(tempfile.mkdtemp(prefix='qa36rv.'))
t('CD-03 precheck ok', rv.precheck(att), (run, None))
for name, kw in (('check not ok', dict(check=dict(ok=False))), ('no check.json', dict(check=None)), ('eval.rc 1', dict(rc='1')),
                 ('no eval.rc', dict(rc=None)), ('empty eval.json', dict(ev={})), ('v2 eval.json', dict(ev=dict(eval_version='v2', base={}, energy={}))),
                 ('no energy', dict(ev=dict(base={}))), ('result csv missing', dict(files=('full_precision.json',))),
                 ('result json missing', dict(files=('final+result.csv',)))):
    a_, _ = fake_v1(tempfile.mkdtemp(prefix='qa36rv.'), **kw)
    t(f'CD-03 precheck refuses: {name}', rv.precheck(a_)[1] is not None, True)
out = tempfile.mkdtemp(prefix='qa36rvout.')


def try_dir(jid, k, rc=None, comp=None):
    d = os.path.join(out, jid, f'r{k}')
    os.makedirs(d)
    if rc is not None:
        w(os.path.join(d, 'eval.rc'), rc + '\n')
    if comp is not None:
        w(os.path.join(d, 'compare.json'), comp)
    return d


d_ok = try_dir('ok', 1, '0', dict(ok=True, problems=[]))
t('CD-03 latest_ok: rc 0 + compare ok', (rv.latest_ok(out, 'ok'), rv.final_problem(out, 'ok')), (d_ok, None))
try_dir('nocmp', 1, '0')
t('CD-03 rc 0 without compare.json is not ok (settled on restart)', (rv.latest_ok(out, 'nocmp'), rv.final_problem(out, 'nocmp')), (None, None))
for jid, rc, comp in (('rc3', '3', None), ('rc4', '4', None), ('diff', '0', dict(ok=False, problems=['/base/f1 differs']))):
    try_dir(jid, 1, rc, comp)
    t(f'CD-03 final, no retry: {jid}', (rv.latest_ok(out, jid), rv.final_problem(out, jid) is not None), (None, True))
try_dir('rc1', 1, '1')
t('CD-03 a process failure may be retried', (rv.latest_ok(out, 'rc1'), rv.final_problem(out, 'rc1')), (None, None))
try_dir('retry', 1, '1')
d2 = try_dir('retry', 2, '0', dict(ok=True, problems=[]))
t('CD-03 second try ok', rv.latest_ok(out, 'retry'), d2)
os.makedirs(os.path.join(out, 'pre'))
w(os.path.join(out, 'pre', 'PRECHECK_FAILED'), 'stored result files missing')
t('CD-03 PRECHECK_FAILED is final', rv.final_problem(out, 'pre') is not None, True)

# ---------------------------------------------------------------- v3 (correction 2): CE-06 / CE-04 / CE-05 completion checks
for jid in ('mit-c16s8-fb-s42', 'ett-ETTh1-nou-s7'):
    e6 = planted(jid, RUN)
    e6['energy']['syops_firing_rate'] = 1.3
    t(f'CE-06 {jid}: a firing rate above 1 passes', drv.crosscheck_eval(J[jid], e6, RUN, EXP), [])
    t(f'CE-06 {jid}: and is flagged', len(drv.eval_flags(J[jid], e6)), 1)
t('CE-06 no flag at 0.1', drv.eval_flags(j, ev), [])
evD = planted('mit-c8s8-D-s2026', RUN)
jD = J['mit-c8s8-D-s2026']
for name, jj, e0, mut in (
        ('energy formula', j, ev, lambda e: e['energy'].__setitem__('syn_energy_uJ', e['energy']['syn_energy_uJ'] * 1.001)),
        ('energy neuron key missing', j, ev, lambda e: e['energy']['neuron'].pop('kappa')),
        ('energy neuron extra key', j, ev, lambda e: e['energy']['neuron'].__setitem__('extra', 1.0)),
        ('energy rho_neo None for a model with a Neocortex', j, ev, lambda e: e['energy']['neuron'].__setitem__('rho_neo', 'None')),
        ('energy rho_neo of D numeric', jD, evD, lambda e: e['energy']['neuron'].__setitem__('rho_neo', 0.1)),
        ('energy r0 formula', j, ev, lambda e: e['energy_r0'].__setitem__('ac_op', e['energy_r0']['ac_op'] + 1)),
        ('events rows != T_h x samples x heads x tokens', j, ev, lambda e: e['events']['counts'].__setitem__('rows', e['events']['counts']['rows'] - 1)),
        ('events A + B > eligible', j, ev, lambda e: e['events']['counts'].__setitem__('eligible', 4)),
        ('events eligible > rows x tokens', j, ev, lambda e: e['events']['counts'].__setitem__('eligible', e['events']['counts']['rows'] * 24 + 1)),
        ('events rows_with_B 0 with B events', j, ev, lambda e: e['events']['counts'].__setitem__('rows_with_B', 0)),
        ('events applied count differs between draws', j, ev, lambda e: e['events']['ctl_mass']['B1'].__setitem__('applied_n', 4)),
        ('events B applied < total in every draw', j, ev, lambda e: [e['events']['ctl_mass'][f'B{g}'].__setitem__('applied_n', 4) for g in range(3)]),
        ('events no A event, a nonzero A mass', j, ev, lambda e: e['events']['ctl_mass']['A1'].__setitem__('total_abs', 0.5)),
        ('events change key missing', j, ev, lambda e: e['events']['change'].pop('U_rms')),
        ('events change negative', j, ev, lambda e: e['events']['change'].__setitem__('mem_rel', -0.1)),
        ('events counts extra key', j, ev, lambda e: e['events']['counts'].__setitem__('C', 0)),
        # CE-05: JSON types (bool / string / float where the judge needs an integer or a number)
        ('base n as a string', j, ev, lambda e: e['base'].__setitem__('n', str(drv.VAL_N))),
        ('base n as a float', j, ev, lambda e: e['base'].__setitem__('n', float(drv.VAL_N))),
        ('base f1 as a string', j, ev, lambda e: e['base'].__setitem__('f1', str(e['base']['f1']))),
        ('base f1_c entry as a string', j, ev, lambda e: e['base']['f1_c'].__setitem__(0, str(e['base']['f1_c'][0]))),
        ('rsweep f1 as a string', j, ev, lambda e: e['rsweep']['3'].__setitem__('f1', str(e['rsweep']['3']['f1']))),
        ('events count as a bool', j, ev, lambda e: e['events']['counts'].__setitem__('A', False)),
        ('events applied_n as a float', j, ev, lambda e: [e['events']['ctl_mass'][f'B{g}'].__setitem__('applied_n', 5.0) for g in range(3)]),
        ('events restore_rel as a string', j, ev, lambda e: e['events']['current']['B'].__setitem__('restore_rel', '0.01')),
        ('events ctl metric f1 as a string', j, ev, lambda e: e['events']['ctl_B']['1'].__setitem__('f1', '0.5')),
        ('params as a float', j, ev, lambda e: e.__setitem__('params', 1000.0)),
        ('energy n_samples as a float', j, ev, lambda e: e['energy'].__setitem__('n_samples', float(drv.VAL_N))),
        ('energy ac_op as a string', j, ev, lambda e: e['energy'].__setitem__('ac_op', '2000000.0')),
        ('rr_r as a bool', j, ev, lambda e: e.__setitem__('rr_r', True)),
        ('seed as a string', j, ev, lambda e: e.__setitem__('seed', '42')),
        ('trained depth as a float', j, ev, lambda e: e.__setitem__('trained_depth', 1.0)),
        ('ett mse as a string', jE, evE, lambda e: e['base'].__setitem__('mse', '0.4')),
        ('ett mse negative', jE, evE, lambda e: e['base'].__setitem__('mse', -0.1)),
        ('ett rsweep mae as a string', jE, evE, lambda e: e['rsweep']['3'].__setitem__('mae', '0.4')),
        ('ett read rows as a string', jE, evE, lambda e: e['data_read'][0].__setitem__('rows', str(e['data_read'][0]['rows']))),
        ('dep mem_rel as a string', jF, evF, lambda e: e['dep']['perms'][0].__setitem__('mem_rel', '0.1') if 'dep' in e else e.__setitem__('seed', 'x')),
        ('dep n_pre as a float', jF, evF, lambda e: e['dep'].__setitem__('n_pre', float(e['dep']['n_pre'])) if 'dep' in e else e.__setitem__('seed', 'x'))):
    bad = copy.deepcopy(e0); mut(bad)
    t(f'CE-04/05 {name}', len(drv.crosscheck_eval(jj, bad, RUN, EXP)) > 0, True)
t('CE-04 D planted valid (rho_neo None)', drv.crosscheck_eval(jD, evD, RUN, EXP), [])
# the energy record alone
e_ = energy(drv.VAL_N)
t('CE-04 energy_problem valid', drv.energy_problem(e_, drv.VAL_N, 1000, 'F'), None)
t('CE-04 energy_problem params mismatch', drv.energy_problem(e_, drv.VAL_N, 999, 'F') is not None, True)
t('CE-05 energy_problem params a bool', drv.energy_problem(e_, drv.VAL_N, True, 'F') is not None, True)
t('CE-06 energy_problem rate 2.5 is not a problem', drv.energy_problem(dict(e_, syops_firing_rate=2.5), drv.VAL_N, 1000, 'fb'), None)
t('CE-06 energy_problem rate inf', drv.energy_problem(dict(e_, syops_firing_rate=float('inf')), drv.VAL_N, 1000, 'fb') is not None, True)
t('CE-05 num / jint', (drv.num(1), drv.num(1.5), drv.num(True), drv.num('1'), drv.num(float('nan')), drv.jint(3), drv.jint(3.0), drv.jint(False)),
  (True, True, False, False, False, True, False, False))

# ---------------------------------------------------------------- v3: CE-12 clean_problem refuses a failed git command
orig_run = drv.subprocess.run


def fake_git(rcs):
    def run(args, **kw):
        sub = args[3]
        return types.SimpleNamespace(returncode=rcs.get(sub, 0), stdout='')
    return run


for name, rcs, want in (('status fails', {'status': 128}, True), ('ls-files fails', {'ls-files': 1}, True), ('all ok, nothing changed', {}, False),
                        ('no commit', {'rev-parse': 128}, True)):
    drv.subprocess.run = fake_git(rcs)
    try:
        t(f'CE-12 clean_problem: {name}', drv.clean_problem('/x') is not None, want)
    finally:
        drv.subprocess.run = orig_run

# ---------------------------------------------------------------- v3: CE-03 restore / gate scan / STOP before each launch
st = tempfile.mkdtemp(prefix='qa36ce03.')
g = dict(id='ett-ETTh1-F-s42', gate=True, task='ett')
o = dict(id='ett-ETTh1-fb-s42', task='ett')
d = fake_driver(st, [o], all_jobs=[g, o])                              # the gate is outside --only
w(os.path.join(st, 'jobs', g['id'], 'FAILED') if os.makedirs(os.path.join(st, 'jobs', g['id']), exist_ok=True) is None else None, dict(why='x'))
d.gate_guard()
t('CE-03 a FAILED gate outside --only writes STOP', os.path.exists(os.path.join(st, 'STOP')), True)
# the epoch-0 gate check of every gate attempt at start (also attempts that ended while no driver ran; the gate itself decided)
st = tempfile.mkdtemp(prefix='qa36ce03.')
d = fake_driver(st, [o], all_jobs=[g, o], smoke=1)
for k in (1, 2):
    os.makedirs(os.path.join(st, 'jobs', g['id'], f'a{k}'))
w(os.path.join(st, 'jobs', g['id'], 'DONE'), dict(attempt='a2'))
w(os.path.join(st, 'STOP'), 'x')
calls = []
d.gate_early = lambda jj, att: calls.append((jj['id'], os.path.basename(att)))
d.running, d.slots = {}, [0]
d.a.max_attempts, d.a.min_free_mib = 2, 0
d.launch = lambda jj, gg, tab: None
d.gpu_free = lambda gg: 10 ** 6
t('CE-03 run(): the gate scan covers every gate attempt', (d.run(), calls), (3, [(g['id'], 'a1'), (g['id'], 'a2')]))
# STOP re-checked before each launch: the first launch of the round writes STOP -> no second launch
st = tempfile.mkdtemp(prefix='qa36ce03.')
o2 = dict(id='ett-ETTh1-nou-s7', task='ett')
d = fake_driver(st, [o, o2], smoke=1)
d.running, d.slots = {}, [0, 0]
d.a.max_attempts, d.a.min_free_mib = 2, 0
launched = []


def launch_then_stop(jj, gg, tab):
    launched.append(jj['id'])
    w(os.path.join(st, 'STOP'), 'written by another process')


d.launch = launch_then_stop
d.gpu_free = lambda gg: 10 ** 6
poll0, drv.POLL = drv.POLL, 0
try:
    t('CE-03 STOP written during a round stops the next launch', (d.run(), launched), (3, [o['id']]))
finally:
    drv.POLL = poll0

# ---------------------------------------------------------------- v3: CE-01 the re-evaluation wrapper, dead tries, priorities
out3 = tempfile.mkdtemp(prefix='qa36rv3.')


def try3(jid, k, rc=None, comp=None, dead=None, evj=None):
    d_ = os.path.join(out3, jid, f'r{k}')
    os.makedirs(d_)
    if rc is not None:
        w(os.path.join(d_, 'eval.rc'), rc + '\n')
    if comp is not None:
        w(os.path.join(d_, 'compare.json'), comp)
    if dead is not None:
        w(os.path.join(d_, 'dead.json'), dead)
    if evj is not None:
        w(os.path.join(d_, 'eval.json'), evj)
    return d_


OKC = dict(ok=True, problems=[])
try3('fin3', 1, '3'); try3('fin3', 2, '0', OKC)
t('CE-01 exit 3 then a success: the final failure wins', (rv.latest_ok(out3, 'fin3'), rv.final_problem(out3, 'fin3') is not None), (None, True))
try3('findiff', 1, '0', dict(ok=False, problems=['/base/f1 differs'])); try3('findiff', 2, '0', OKC)
t('CE-01 a v1 / v2 difference then a success: the difference wins', rv.latest_ok(out3, 'findiff'), None)
try3('dead_final', 1, dead=dict(final=True, reason='differs')); try3('dead_final', 2, '0', OKC)
t('CE-01 a final dead try then a success: the dead try wins', (rv.latest_ok(out3, 'dead_final'), rv.final_problem(out3, 'dead_final') is not None),
  (None, True))
try3('dead_int', 1, dead=dict(final=False, reason='interrupted')); d2_ = try3('dead_int', 2, '0', OKC)
t('CE-01 an interrupted dead try then a success: the success is used', (rv.latest_ok(out3, 'dead_int'), rv.final_problem(out3, 'dead_int')), (d2_, None))
try3('dead_unread', 1); w(os.path.join(out3, 'dead_unread', 'r1', 'dead.json'), '{')
t('CE-01 an unreadable dead.json is final', rv.final_problem(out3, 'dead_unread') is not None, True)
try3('cmp_unread', 1, '0'); w(os.path.join(out3, 'cmp_unread', 'r1', 'compare.json'), '{')
t('CE-01 an unreadable compare.json is a difference (final)', rv.final_problem(out3, 'cmp_unread') is not None, True)
os.makedirs(os.path.join(out3, 'pre_ok', 'r1')); w(os.path.join(out3, 'pre_ok', 'PRECHECK_FAILED'), 'x')
w(os.path.join(out3, 'pre_ok', 'r1', 'eval.rc'), '0\n'); w(os.path.join(out3, 'pre_ok', 'r1', 'compare.json'), OKC)
t('CE-01 PRECHECK_FAILED wins over a success', rv.latest_ok(out3, 'pre_ok'), None)
try3('old_int', 1, 'interrupted'); d3_ = try3('old_int', 2, '0', OKC)
t('CE-01 the old interrupted rc (v2b) is not final', rv.latest_ok(out3, 'old_int'), d3_)
# inspect_dead: never an rc, never a success
attI, runI = fake_v1(tempfile.mkdtemp(prefix='qa36rvI.'), ev=dict(run='/r', base=mres(), energy=energy(drv.VAL_N), analyses=['base', 'energy']))
ev1I = json.load(open(os.path.join(attI, 'eval.json')))
v2same = dict(ev1I, eval_version='v2', job='x', source='s', manifest_sha='m', eval_sha='e', trained_depth=0, seed=42, data_read=None,
              val_result_files='identical', reeval=1, time_s=2.0)
for name, evj, want_final in (('no eval.json', None, False), ("eval.json 'differs'", dict(v2same, val_result_files='differs'), True),
                              ('eval.json differs from the first evaluation', dict(v2same, base=mres(3)), True),
                              ('a complete identical eval.json', v2same, False), ('an unreadable eval.json', '{', False),
                              ('CF-11 a list', '[1]', False), ('CF-11 an object without the end markers', dict(ev1I, base=mres(3)), False)):
    dI = try3('insp', len(rv.tries(os.path.join(out3, 'insp'))) + 1, evj=evj)
    rec_ = rv.inspect_dead(attI, dI)
    t(f'CE-01 inspect_dead: {name}', (rec_['final'], os.path.exists(os.path.join(dI, 'eval.rc')), rv.latest_ok(out3, 'insp') is None),
      (want_final, False, True))
    import shutil                                                     # noqa: E402
    shutil.rmtree(os.path.join(out3, 'insp'))
# the wrapper writes eval.rc itself (the manager writes nothing): exit 3 and exit 0, run in their own session
for code in (3, 0):
    dW = tempfile.mkdtemp(prefix='qa36wrap.')
    scr = rv.wrapper_script(dW, '/', [sys.executable, '-I', '-c', f'import sys; sys.exit({code})'])
    pW = subprocess.Popen(['bash', '-c', scr, f'qa36:{dW}'], cwd=dW, stdin=subprocess.DEVNULL, start_new_session=True)
    pW.wait()
    t(f'CE-01 wrapper exit {code}: eval.rc written by the wrapper, no tmp file, lock released',
      (open(os.path.join(dW, 'eval.rc')).read().strip(), os.path.exists(os.path.join(dW, 'eval.rc.tmp')), drv.lock_held(dW)), (str(code), False, False))
dW = tempfile.mkdtemp(prefix='qa36wrap.')
holder = subprocess.Popen(['bash', '-c', f'cd {dW}; exec 9>>run.lock; flock -w 5 9 || exit 98; sleep 20'], start_new_session=True)
for _ in range(50):
    if drv.lock_held(dW):
        break
    time.sleep(0.1)
pW = subprocess.run(['bash', '-c', rv.wrapper_script(dW, '/', [sys.executable, '-I', '-c', 'pass']), f'qa36:{dW}'], cwd=dW)
t('CE-01 a second wrapper on a held try exits 98 without eval.rc', (pW.returncode, os.path.exists(os.path.join(dW, 'eval.rc'))), (98, False))
os.killpg(holder.pid, signal.SIGKILL)
holder.wait()
# CE-12 the stricter pre-check (with the job)
jP = J['mit-c16s8-fb-s42']
good = dict(run=None, base=mres(), energy=energy(drv.VAL_N), energy_r0=energy(drv.VAL_N), rsweep={'0': mres()}, events={'counts': {}},
            analyses=jP['analyses'].split(','))
rootP = tempfile.mkdtemp(prefix='qa36pre.')
attP, runP = fake_v1(rootP, ev=dict(good, run=os.path.realpath(os.path.join(rootP, 'run'))))
t('CE-12 precheck with the job ok', rv.precheck(attP, jP), (runP, None))
for name, mut, files in (('analyses differ', lambda e: e.__setitem__('analyses', ['base', 'energy']), None),
                         ('rsweep missing', lambda e: e.pop('rsweep'), None), ('energy_r0 missing (fb)', lambda e: e.pop('energy_r0'), None),
                         ('base metric invalid', lambda e: e['base'].__setitem__('n', 1), None),
                         ('run of eval.json != run_dir.txt', lambda e: e.__setitem__('run', '/elsewhere'), None),
                         ('job of another id', lambda e: e.__setitem__('job', 'mit-c16s8-nou-s42'), None),
                         ('csv without a row', None, 'csv'), ('json not an object', None, 'json')):
    rootQ = tempfile.mkdtemp(prefix='qa36pre.')
    e_q = dict(copy.deepcopy(good), run=os.path.realpath(os.path.join(rootQ, 'run')))
    if mut:
        mut(e_q)
    aQ, rQ = fake_v1(rootQ, ev=e_q)
    if files == 'csv':
        w(os.path.join(rQ, 'log', 'final+result.csv'), 'a,b\n')
    if files == 'json':
        w(os.path.join(rQ, 'log', 'full_precision.json'), '[1]')
    t(f'CE-12 precheck refuses: {name}', rv.precheck(aQ, jP)[1] is not None, True)

# ---------------------------------------------------------------- v4 (correction 3): CF-05 event control masses
def ev_A(applied_n, applied_abs, total_abs=0.5, n=2):
    """the planted fb evaluation with n events of kind A in one row."""
    e = copy.deepcopy(ev)
    E_ = e['events']
    E_['counts'].update(A=n, rows_with_A=1, A_nz=n)
    E_['restore_A'] = mres(1)
    E_['ctl_A'] = {str(g): mres(0) for g in range(3)}
    for g in range(3):
        E_['ctl_mass'][f'A{g}'] = dict(applied_abs=applied_abs, total_abs=total_abs, applied_n=applied_n, total_n=n)
    E_['current']['A'] = dict(restore_abs=total_abs, restore_rel=0.01, ctl_rel={str(g): 0.0 for g in range(3)})
    return e


def ev_B(**ch):
    e = copy.deepcopy(ev)
    for g in range(3):
        e['events']['ctl_mass'][f'B{g}'].update(ch)
    return e


t('CF-05 A: 2 events, nothing applied, applied mass 0: valid', drv.crosscheck_eval(j, ev_A(0, 0.), RUN, EXP), [])
t('CF-05 A: 2 events, one applied (partial): valid', drv.crosscheck_eval(j, ev_A(1, 0.2), RUN, EXP), [])
t('CF-05 A: nothing applied but an applied mass', len(drv.crosscheck_eval(j, ev_A(0, 0.1), RUN, EXP)) > 0, True)
t('CF-05 B: applied mass below the total mass', len(drv.crosscheck_eval(j, ev_B(applied_abs=2.0), RUN, EXP)) > 0, True)
t('CF-05 B: applied mass = total within the float tolerance: valid', drv.crosscheck_eval(j, ev_B(applied_abs=2.5 - 1e-6), RUN, EXP), [])
t('CF-05 a negative total mass', len(drv.crosscheck_eval(j, ev_A(0, 0., total_abs=-0.5), RUN, EXP)) > 0, True)

# ---------------------------------------------------------------- v4: CF-04 STOP during the GPU query; an unreadable check.json at restore
st = tempfile.mkdtemp(prefix='qa36cf04.')
d = fake_driver(st, [o, o2], smoke=1)
d.running, d.slots = {}, [0, 0]
launched = []


def gpu_then_stop(gg):
    w(os.path.join(st, 'STOP'), 'written during the GPU query')
    return 10 ** 6


d.launch, d.gpu_free = (lambda jj, gg, tab: launched.append(jj['id'])), gpu_then_stop
drv.POLL = 0
try:
    t('CF-04 STOP written during the GPU query: nothing launched', (d.run(), launched), (3, []))
finally:
    drv.POLL = poll0
for nm, txt_ in (('unreadable', '{'), ('a list', '[1]')):
    st = tempfile.mkdtemp(prefix='qa36cf04.')
    d = fake_driver(st, [o], smoke=1)
    d.running, d.slots = {}, [0]
    os.makedirs(os.path.join(st, 'jobs', o['id'], 'a1'))
    w(os.path.join(st, 'jobs', o['id'], 'a1', 'check.json'), txt_)
    d.launch, d.gpu_free = (lambda jj, gg, tab: launched.append(jj['id'])), (lambda gg: 10 ** 6)
    t(f'CF-04 restore with check.json {nm}: FAILED, no exception, no relaunch',
      (d.run(), os.path.exists(os.path.join(st, 'jobs', o['id'], 'FAILED')), launched), (2, True, []))

# ---------------------------------------------------------------- v4: CF-01 final evidence whatever the exit code; unsettled tries
MSG4 = '/x/run: --reeval 1 but the stored [\'/x/run/log/final+result.csv\'] missing\n'
MSG4b = "--reeval 1: /x/run: the stored ['full_precision.json'] missing (nothing evaluated)\n"
differs, other_val = dict(v2same, val_result_files='differs'), dict(v2same, base=mres(3))


def case(jid, *tr):
    """planted tries r1, r2 ... of a job: dict(rc, tmp, out, ev, cmp, dead)."""
    for k_, c_ in enumerate(tr, 1):
        dd_ = try3(jid, k_, c_.get('rc'), c_.get('cmp'), c_.get('dead'), c_.get('ev'))
        if 'tmp' in c_:
            w(os.path.join(dd_, 'eval.rc.tmp'), c_['tmp'] + '\n')
        if 'out' in c_:
            w(os.path.join(dd_, 'eval.stdout'), c_['out'])
    f_ = rv.latest_ok(out3, jid, attI)
    return (os.path.basename(f_) if f_ else None), rv.final_problem(out3, jid, attI) is not None


GOOD = dict(rc='0', cmp=OKC, ev=v2same)
for i, (name, tr, want) in enumerate((
        ('one good try', [GOOD], ('r1', False)),
        ("rc 137 with a complete 'differs', then a success", [dict(rc='137', ev=differs), GOOD], (None, True)),
        ('rc 1 with a complete eval.json that differs from the first evaluation, then a success', [dict(rc='1', ev=other_val), GOOD], (None, True)),
        ('rc 137 with a complete identical eval.json, then a success', [dict(rc='137', ev=v2same), GOOD], ('r2', False)),
        ('rc 1 with an unreadable eval.json, then a success', [dict(rc='1', ev='{'), GOOD], ('r2', False)),
        ('exit 3 left in eval.rc.tmp, interrupted, then a success', [dict(tmp='3', dead=dict(final=False)), GOOD], (None, True)),
        ('exit 4 left in eval.rc.tmp, then a success', [dict(tmp='4', dead=dict(final=False)), GOOD], (None, True)),
        ('exit 137 left in eval.rc.tmp, interrupted, then a success', [dict(tmp='137', dead=dict(final=False)), GOOD], ('r2', False)),
        ('the exit-4 message (write), rc 1, then a success', [dict(rc='1', out='x\n' + MSG4), GOOD], (None, True)),
        ('the exit-4 message (main), interrupted, then a success', [dict(dead=dict(final=False), out=MSG4b), GOOD], (None, True)),
        ('another message with the word missing, then a success', [dict(rc='1', out='KeyError: missing key\n'), GOOD], ('r2', False)),
        ('r1 not settled (no rc, no dead.json), then a success', [dict(), GOOD], (None, False)),
        ('r1 rc 0 not compared yet, then a success', [dict(rc='0', ev=v2same), GOOD], (None, False)),
        ('a success, then an interrupted try', [GOOD, dict(dead=dict(final=False))], (None, False)),
        ('a success, then a try that is not settled', [GOOD, dict()], (None, False)),
        ("a success whose eval.json records 'differs' (tampered compare)", [dict(rc='0', cmp=OKC, ev=differs)], (None, True)),
        ('CF-11 compare.json is a list', [dict(rc='0', cmp=[1], ev=v2same)], (None, True)),
        ('CF-11 dead.json is a list', [dict(dead=[1]), GOOD], (None, True))), 1):
    t(f'CF-01 {name}', case(f'cf{i}', *tr), want)
t('CF-01 without the attempt a value difference after rc 1 is not seen (the judge passes the attempt)', rv.final_problem(out3, 'cf3'), None)
a_, _ = fake_v1(tempfile.mkdtemp(prefix='qa36rv.'), check=[1])
t('CF-11 precheck: check.json is a list -> refused without an exception', rv.precheck(a_), (None, 'check.json not an object'))

# ---------------------------------------------------------------- v4: CF-03 the manager's main() on planted folders, a fake evaluation
FAKE = """import json, os, sys, time
a = sys.argv
o = a[a.index('--out') + 1]
run = a[a.index('--run') + 1]
mode = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mode')).read().split()
k = int(os.path.basename(os.path.dirname(o))[1:])
m = mode[min(k, len(mode)) - 1]
ev = json.load(open(os.path.join(run, 'v1.json')))
ev.update(eval_version='v2', job=a[a.index('--job') + 1], source=a[a.index('--source') + 1], manifest_sha=a[a.index('--manifest_sha') + 1],
          eval_sha='e', trained_depth=1, seed=42, data_read=None, val_result_files='identical', reeval=int(a[a.index('--reeval') + 1]), time_s=1.0)
if m == 'crash':
    sys.exit(1)
if m == 'differs':
    ev['val_result_files'] = 'differs'
if m == 'missing':
    print(f"--reeval 1: {run}: the stored ['full_precision.json'] missing (nothing evaluated)", file=sys.stderr)
    sys.exit(4)
json.dump(ev, open(o, 'w'))
sys.exit(3 if m == 'differs' else 0)
"""


def manager(mode, before=None, done=True):
    """one MIT-BIH job with a DONE attempt, planted earlier tries, the manager's main() -> (exit code, tries, used try, final?)."""
    root = tempfile.mkdtemp(prefix='qa36mgr.')
    jj = J['mit-c16s8-fb-s42']
    sd, od, fd = os.path.join(root, 'state', 'jobs', jj['id']), os.path.join(root, 'out'), os.path.join(root, 'fake')
    os.makedirs(sd); os.makedirs(fd); os.makedirs(od)
    e1 = dict(copy.deepcopy(good), run=os.path.realpath(os.path.join(sd, 'run')))
    at_, run_ = fake_v1(sd, ev=e1)
    w(os.path.join(run_, 'v1.json'), e1)
    if done:
        w(os.path.join(sd, 'DONE'), dict(attempt='a1'))
    w(os.path.join(fd, 'eval_fake.py'), FAKE)
    w(os.path.join(fd, 'mode'), mode)
    mp_ = os.path.join(root, 'manifest.json')
    w(mp_, dict(man, jobs=[jj]))
    if before:
        before(os.path.join(od, jj['id']), e1)
    argv0, eval0, sleep0 = sys.argv, drv.EVAL, rv.time.sleep
    sys.argv = ['qa36_reeval.py', '--manifest', mp_, '--state', os.path.join(root, 'state'), '--out', od, '--slots', '0:1', '--min_free_mib', '0', '--smoke', '1']
    drv.EVAL = os.path.join(fd, 'eval_fake.py')
    rv.time.sleep = lambda x: sleep0(0.05)
    try:
        with open(os.devnull, 'w') as nul:
            so0, sys.stdout = sys.stdout, nul
            try:
                rc_ = rv.main()
            finally:
                sys.stdout = so0
    finally:
        sys.argv, drv.EVAL, rv.time.sleep = argv0, eval0, sleep0
    f_ = rv.latest_ok(od, jj['id'], at_)
    return rc_, rv.tries(os.path.join(od, jj['id'])), (os.path.basename(f_) if f_ else None), rv.final_problem(od, jj['id'], at_) is not None


def r1(**files):
    def fn(jobdir, e1):
        os.makedirs(os.path.join(jobdir, 'r1'))
        for nm, v in files.items():
            nm = {'rc': 'eval.rc', 'ev': 'eval.json', 'cmp': 'compare.json', 'dead': 'dead.json', 'tmp': 'eval.rc.tmp'}[nm]
            w(os.path.join(jobdir, 'r1', nm), v(e1) if callable(v) else v)
    return fn


def full2(**ch):
    return lambda e1: dict(e1, **dict(dict(eval_version='v2', job='x', source='s', manifest_sha='m', eval_sha='e', trained_depth=1, seed=42,
                                           data_read=None, val_result_files='identical', reeval=1, time_s=1.0), **ch))


for name, mode, before, want in (
        ('a fresh job', 'ok', None, (0, [1], 'r1', False)),
        ('CF-03 restart: r1 interrupted (no rc, no dead.json) -> r2 in the same run', 'ok', r1(), (0, [1, 2], 'r2', False)),
        ('CF-03 restart: r1 rc 137, no result -> r2 in the same run', 'ok', r1(rc='137\n'), (0, [1, 2], 'r2', False)),
        ('CF-03 restart: r1 rc 0 not compared -> compared, no r2', 'ok', r1(rc='0\n', ev=full2()), (0, [1], 'r1', False)),
        ("CF-01 restart: r1 rc 137 with a complete 'differs' -> final, no r2", 'ok', r1(rc='137\n', ev=full2(val_result_files='differs')), (2, [1], None, True)),
        ('CF-01 restart: r1 without rc, a complete eval.json with another value -> final, no r2', 'ok', r1(ev=full2(params=1)), (2, [1], None, True)),
        ('CF-01 restart: r1 without rc, exit 3 in eval.rc.tmp -> final, no r2', 'ok', r1(tmp='3\n'), (2, [1], None, True)),
        ('the first try crashes, the second succeeds', 'crash ok', None, (0, [1, 2], 'r2', False)),
        ('two crashes: no third try', 'crash crash', None, (2, [1, 2], None, False)),
        ('CF-03 restart after an interrupted r1, r2 crashes: no third try', 'crash crash', r1(), (2, [1, 2], None, False)),
        ('exit 3 (differs): final, no retry', 'differs ok', None, (2, [1], None, True)),
        ('exit 4 (stored file missing): final, no retry', 'missing ok', None, (2, [1], None, True))):
    t(f'manager: {name}', manager(mode, before), want)
print(f'ALL PASS {N[0]}' if N[1] == 0 else f'FAILED {N[1]} (passed {N[0]})')
sys.exit(0 if N[1] == 0 else 1)
