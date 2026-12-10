"""MODI 2026-12-10: test of summarize_mitwd.py on planted rows (fake root under --tmp; the stored base / reference rows are copied from
this repository's results, so their run folders are the real ones). Checks: gate pass / stop; stage 1 and stage 2 verdicts and the
bar on planted macro-F1 / energy; the hippocampus input LIF column; every fail-closed stop.
usage: python test_summarize_mitwd.py --tmp <empty scratch dir>"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ('42', '7', '2026')
P = argparse.ArgumentParser(); P.add_argument('--tmp', required=True); A = P.parse_args()
TMP = os.path.realpath(A.tmp)
fails = []; npass = 0


def rows_of(suite, patch=None, all_rows=False):
    out = {}
    for ln in open(os.path.join(HERE, 'results', suite, 'raw.txt')):
        if not ln.startswith('RESULT'):
            continue
        d = dict(re.findall(r'(\S+)=(\S+)', ln))
        if d.get('cond') == 'rd_pop_lif_memd' and (all_rows or d.get('patch') == patch) and d['seed'] in SEEDS:
            out[d['seed']] = ln.rstrip('\n')
    assert set(out) == set(SEEDS), (suite, sorted(out))
    return out


BASE = rows_of('flif-v1-mitbih-rd')
REF = {s: rows_of(s, all_rows=True) for s in ('flif-v1-mitbih-hd01', 'flif-v1-mitbih-p8', 'flif-v1-mitbih-p8hd01')}
SUF = {'flif-v1-mitbih-mitwd-repro': '', 'flif-v1-mitbih-w05d01': '_hwd0.5_hdo0.1', 'flif-v1-mitbih-w1d01': '_hwd1_hdo0.1',
       'flif-v1-mitbih-p8w05d01': '_p8_hwd0.5_hdo0.1', 'flif-v1-mitbih-p8w1d01': '_p8_hwd1_hdo0.1'}
FIELDS = {'flif-v1-mitbih-w05d01': (('hwd', '0.5'), ('hdrop', '0.1')), 'flif-v1-mitbih-w1d01': (('hwd', '1'), ('hdrop', '0.1')),
          'flif-v1-mitbih-p8w05d01': (('hwd', '0.5'), ('hdrop', '0.1')), 'flif-v1-mitbih-p8w1d01': (('hwd', '1'), ('hdrop', '0.1'))}
NE_SRC = os.path.join(re.search(r' dir=(\S+)', BASE['42']).group(1), 'log', 'neuron_energy.csv')


def setf(ln, k, v, before='sha'):
    if re.search(rf' {re.escape(k)}=\S+', ln):
        return re.sub(rf' {re.escape(k)}=\S+', f' {k}={v}', ln)
    return ln.replace(f' {before}=', f' {k}={v} {before}=', 1)


def delf(ln, k):
    return re.sub(rf' {re.escape(k)}=\S+', '', ln)


def fval(ln, k):
    return float(re.search(rf' {k}=(\S+)', ln).group(1))


def make(root, suite, seed, ln, sha='abc1234', rho='0.3000'):
    d = os.path.join(root, 'classification', 'log', suite, 'MITBIH', '261210',
                     f'261210+rd_pop_lif_memd_lr0.01_v0_wdx{SUF[suite]}+seed{seed}+model+myModel+x', f'seed{seed}_rec0_x')
    os.makedirs(os.path.join(d, 'log'), exist_ok=True)
    src = open(NE_SRC).read().split('\n')
    out = [re.sub(r'^(encoding\.emb_lif\.neuron,lif,hippo,4,[^,]+,)[^,]+', r'\g<1>' + rho, x) for x in src]
    open(os.path.join(d, 'log', 'neuron_energy.csv'), 'w').write('\n'.join(out))
    for k, v in FIELDS.get(suite, ()):
        ln = setf(ln, k, v)
    if suite.startswith('flif-v1-mitbih-p8w'):
        ln = setf(ln, 'patch', '8')
    ln = setf(ln, 'sha', sha); ln = re.sub(r' dir=\S+', f' dir={d}', ln); ln = setf(ln, 'time_s', '999')
    return ln


def f1(ln, v):
    return setf(ln, 'f1', f'{v:.6f}')


def en(ln, v):
    return setf(ln, 'syn_energy_uJ', f'{v:.6f}')


SG, S05, S1, SC05, SC1 = ('flif-v1-mitbih-mitwd-repro', 'flif-v1-mitbih-w05d01', 'flif-v1-mitbih-w1d01',
                          'flif-v1-mitbih-p8w05d01', 'flif-v1-mitbih-p8w1d01')


def build(name, stage='1', mut=None):
    root = os.path.join(TMP, re.sub(r'[^A-Za-z0-9_.-]', '_', name))
    shutil.rmtree(root, ignore_errors=True)
    res = os.path.join(root, 'classification', 'results')
    os.makedirs(os.path.join(res, 'flif-v1-mitbih-rd'))
    open(os.path.join(res, 'flif-v1-mitbih-rd', 'raw.txt'), 'w').write('\n'.join(BASE[k] for k in SEEDS) + '\n')
    for s, rows in REF.items():
        os.makedirs(os.path.join(res, s)); open(os.path.join(res, s, 'raw.txt'), 'w').write('\n'.join(rows[k] for k in SEEDS) + '\n')
    R = {SG: [make(root, SG, '42', BASE['42'])]}
    # (A05): base + 0.6 / 0.7 / -0.2 %p -> +0.367 no clear difference, bar pass (energy x1.2)
    dA = {'42': 0.006, '7': 0.007, '2026': -0.002}
    R[S05] = [make(root, S05, s, en(f1(BASE[s], fval(BASE[s], 'f1') + dA[s]), 1.2 * fval(BASE[s], 'syn_energy_uJ')), rho='0.2500') for s in SEEDS]
    # (A1): base - 0.6 / - 0.6 / + 0.1 %p -> mean -0.367: no clear difference; energy x1.6 -> bar below
    dB = {'42': -0.006, '7': -0.006, '2026': 0.001}
    R[S1] = [make(root, S1, s, en(f1(BASE[s], fval(BASE[s], 'f1') + dB[s]), 1.6 * fval(BASE[s], 'syn_energy_uJ')), rho='0.4000') for s in SEEDS]
    if stage == '2':   # (C05): base - 2.0 / - 2.1 / - 1.9 -> worse; (C1): base + 0.6 / + 0.6 / + 0.4 -> better, energy x1.5 -> pass
        dC = {'42': -0.020, '7': -0.021, '2026': -0.019}; dD = {'42': 0.006, '7': 0.006, '2026': 0.004}
        R[SC05] = [make(root, SC05, s, en(f1(BASE[s], fval(BASE[s], 'f1') + dC[s]), 3.0 * fval(BASE[s], 'syn_energy_uJ'))) for s in SEEDS]
        R[SC1] = [make(root, SC1, s, en(f1(BASE[s], fval(BASE[s], 'f1') + dD[s]), 1.5 * fval(BASE[s], 'syn_energy_uJ'))) for s in SEEDS]
    if mut:
        mut(R, root)
    for s, lines in R.items():
        os.makedirs(os.path.join(res, s), exist_ok=True)
        open(os.path.join(res, s, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    return root


def run(root, *args):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_mitwd.py'), '--root', root, *args],
                       capture_output=True, text=True, cwd=HERE)
    return p.returncode, p.stdout + p.stderr


def check(name, cond, msg=''):
    global npass
    if cond:
        npass += 1
    else:
        fails.append(f'{name}: {msg}')
        print('FAIL', name, msg[:600])


def rd(v):
    return [round(x, 6) for x in v]


# ---- pass cases
r = build('ok')
rc, out = run(r, '--gate-only'); check('gate pass', rc == 0 and 'GATE PASS' in out and 'fields identical' in out, out)
rc, out = run(r, '--stage', '1'); check('stage 1 runs', rc == 0, out)
js = json.load(open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitwd-s1-decision.json')))
V = js['verdicts']
check('R4 d / verdict / bar', rd(V['R4 (A05) - base']['d']) == [0.6, 0.7, -0.2] and V['R4 (A05) - base']['verdict'] == 'no clear difference'
      and V['R4 (A05) - base']['bar'] == 'pass' and abs(V['R4 (A05) - base']['energy_x'] - 1.2) < 1e-6, str(V['R4 (A05) - base']))
check('R5 d / verdict / bar', rd(V['R5 (A1) - base']['d']) == [-0.6, -0.6, 0.1] and V['R5 (A1) - base']['verdict'] == 'no clear difference'
      and V['R5 (A1) - base']['bar'] == 'below' and abs(V['R5 (A1) - base']['energy_x'] - 1.6) < 1e-6, str(V['R5 (A1) - base']))
check('stage 1 keys', set(V) == {'R4 (A05) - base', 'R5 (A1) - base', 'report (A05) - (A10)', 'report (A1) - (A10)', 'report (A1) - (A05)'}, str(sorted(V)))
a10 = REF['flif-v1-mitbih-hd01']
want = [100 * (fval(BASE[s], 'f1') + {'42': 0.006, '7': 0.007, '2026': -0.002}[s] - fval(a10[s], 'f1')) for s in SEEDS]
check('report (A05) - (A10) uses the stored A10 rows', all(abs(x - y) < 1e-4 for x, y in zip(V['report (A05) - (A10)']['d'], want)), str(V['report (A05) - (A10)']['d']))
check('A1 - A05', rd(V['report (A1) - (A05)']['d']) == [-1.2, -1.3, 0.3], str(V['report (A1) - (A05)']['d']))
check('emb rho of new arms', js['emb_lif_rho']['A05'] == {s: 0.25 for s in SEEDS} and js['emb_lif_rho']['A1'] == {s: 0.4 for s in SEEDS}, str(js['emb_lif_rho']))
check('emb rho of stored base / A10 read from real folders', 0.17 < js['emb_lif_rho']['base']['42'] < 0.2 and 0.6 < js['emb_lif_rho']['A10']['42'] < 0.62,
      str({k: js['emb_lif_rho'][k]['42'] for k in ('base', 'A10', 'B', 'C10')}))
md = open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitwd-s1-summary.md')).read()
check('md row', 'R4 (A05) - base | +0.37 | +0.60 / +0.70 / -0.20 | 2 / 1 | no clear difference | 1.200x | pass' in md, md[:2000])
rc, out = run(r, '--stage', '2'); check('stage 2 without (C) stops', rc == 2 and 'p8w05d01' in out, out)
r = build('ok2', stage='2')
rc, out = run(r, '--stage', '2'); check('stage 2 runs', rc == 0, out)
js = json.load(open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitwd-s2-decision.json')))
V = js['verdicts']
check('R6 worse below', rd(V['R6 (C05) - base']['d']) == [-2.0, -2.1, -1.9] and V['R6 (C05) - base']['verdict'] == 'worse'
      and V['R6 (C05) - base']['bar'] == 'below', str(V['R6 (C05) - base']))
check('R7 better, bar pass at exactly 1.5x', rd(V['R7 (C1) - base']['d']) == [0.6, 0.6, 0.4] and V['R7 (C1) - base']['verdict'] == 'better'
      and V['R7 (C1) - base']['bar'] == 'pass', str(V['R7 (C1) - base']))
check('stage 2 report keys', all(k in V for k in ('report (C05) - (B)', 'report (C1) - (B)', 'report (C05) - (C10)', 'report (C1) - (C10)',
                                                   'report (C05) - (A05)', 'report (C1) - (A1)', 'R4 (A05) - base', 'R5 (A1) - base')), str(sorted(V)))
r = build('bar', stage='2', mut=lambda R, root: R.__setitem__(SC1, [en(x, 1.5000001 * fval(BASE[s], 'syn_energy_uJ')) for x, s in zip(R[SC1], SEEDS)]))
rc, out = run(r, '--stage', '2'); js = json.load(open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitwd-s2-decision.json')))
check('bar energy just above 1.5x below', js['verdicts']['R7 (C1) - base']['bar'] == 'below', str(js['verdicts']['R7 (C1) - base']))


# ---- stops (each a single defect)
def stop_case(name, mut, stage='1', want=None):
    r = build('stop_' + name, stage=stage, mut=mut)
    rc, out = run(r, '--stage', stage)
    check('stop ' + name, rc == 2 and 'STOP' in out and (want is None or want in out), out)


def edit(suite, i, fn):
    return lambda R, root: R[suite].__setitem__(i, fn(R[suite][i]))


def ref_edit(suite, fn):
    def m(R, root):
        p = os.path.join(root, 'classification', 'results', suite, 'raw.txt')
        lines = open(p).read().rstrip('\n').split('\n'); lines[0] = fn(lines[0]); open(p, 'w').write('\n'.join(lines) + '\n')
    return m


stop_case('skip line', lambda R, root: R[S05].append('SKIP(rc=1, no result) cond=rd_pop_lif_memd seed=42'), want='SKIP')
stop_case('missing seed', lambda R, root: R[S1].pop(), want='seeds')
stop_case('duplicate seed', lambda R, root: R[S05].append(R[S05][0]), want='duplicate')
stop_case('two shas', edit(S1, 1, lambda x: setf(x, 'sha', 'zzz9999')), want='sha')
stop_case('gate sha differs from arms', edit(SG, 0, lambda x: setf(x, 'sha', 'zzz9999')), want='sha')
stop_case('A05 hwd 10', edit(S05, 0, lambda x: setf(x, 'hwd', '10')), want='hwd')
stop_case('A1 hwd 0.5', edit(S1, 0, lambda x: setf(x, 'hwd', '0.5')), want='hwd')
stop_case('A05 no hdrop', edit(S05, 0, lambda x: delf(x, 'hdrop')), want='hdrop')
stop_case('A05 with patch', edit(S05, 0, lambda x: setf(x, 'patch', '8')), want='patch')
stop_case('C05 no patch', edit(SC05, 0, lambda x: delf(x, 'patch')), stage='2', want='patch')
stop_case('C1 hwd 10', edit(SC1, 0, lambda x: setf(x, 'hwd', '10')), stage='2', want='hwd')
stop_case('f1 nan', edit(S05, 0, lambda x: setf(x, 'f1', 'nan')), want='finite')
stop_case('epochs_run 29', edit(S1, 0, lambda x: setf(x, 'epochs_run', '29')), want='epochs_run')
stop_case('dir of another suite', lambda R, root: R[S1].__setitem__(0, re.sub(r' dir=\S+', ' dir=' + re.search(r' dir=(\S+)', R[S05][0]).group(1), R[S1][0])), want='outside')
stop_case('ref A10 sha', ref_edit('flif-v1-mitbih-hd01', lambda x: setf(x, 'sha', 'zzz9999')), want='sha')
stop_case('ref B hwd present', ref_edit('flif-v1-mitbih-p8', lambda x: setf(x, 'hwd', '1')), want='hwd')
stop_case('ref C10 seed missing', lambda R, root: open(os.path.join(root, 'classification', 'results', 'flif-v1-mitbih-p8hd01', 'raw.txt'), 'w').write(
    '\n'.join(REF['flif-v1-mitbih-p8hd01'][s] for s in ('42', '7')) + '\n'), want='seeds')
stop_case('ref skip line', ref_edit('flif-v1-mitbih-p8', lambda x: 'SKIP(rc=1) ' + x), want='SKIP')
stop_case('base sha', lambda R, root: open(os.path.join(root, 'classification', 'results', 'flif-v1-mitbih-rd', 'raw.txt'), 'w').write(
    '\n'.join(setf(BASE[s], 'sha', 'zzz9999') for s in SEEDS) + '\n'), want='sha')
def no_ne(R, root):
    d = re.search(r' dir=(\S+)', R[S05][1]).group(1); os.remove(os.path.join(d, 'log', 'neuron_energy.csv'))
stop_case('neuron_energy.csv missing', no_ne, want='neuron_energy')
def no_emb(R, root):
    d = re.search(r' dir=(\S+)', R[S1][2]).group(1); p = os.path.join(d, 'log', 'neuron_energy.csv')
    open(p, 'w').write('\n'.join(x for x in open(p).read().split('\n') if not x.startswith('encoding.emb_lif')))
stop_case('emb_lif row missing', no_emb, want='emb_lif')
for k, v in (('f1', '0.919581'), ('syn_energy_uJ', '7.0'), ('rho_neo', '0.5')):
    stop_case(f'gate {k} differs', edit(SG, 0, lambda x, k=k, v=v: setf(x, k, v)), want='GATE FAIL')
r = build('gateonly_fail', mut=edit(SG, 0, lambda x: setf(x, 'f1', '0.9')))
rc, out = run(r, '--gate-only'); check('gate-only fail', rc == 2 and 'GATE FAIL' in out, out)
rc, out = run(build('nostage')); check('no --stage stops', rc == 2 and '--stage' in out, out)

print(f'{npass} passed, {len(fails)} failed')
print('ALL PASS' if not fails else 'FAIL')
sys.exit(1 if fails else 0)
