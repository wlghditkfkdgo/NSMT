"""MODI 2026-12-11: test of summarize_mitsep.py on planted rows (fake root under --tmp; the stored base / (A05) / (A1) rows are copied
from this repository's results, so their run folders are the real ones). Checks: gate pass / stop; S1-S3 verdicts and the bar on
planted macro-F1 / energy; report rows; the interaction; the hippocampus input LIF column; every fail-closed stop.
usage: python test_summarize_mitsep.py --tmp <empty scratch dir>"""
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
REF = {s: rows_of(s, all_rows=True) for s in ('flif-v1-mitbih-w05d01', 'flif-v1-mitbih-w1d01')}
SG, SD, S05, S1 = 'flif-v1-mitbih-mitsep-repro', 'flif-v1-mitbih-d01', 'flif-v1-mitbih-w05', 'flif-v1-mitbih-w1'
SUF = {SG: '', SD: '_hdo0.1', S05: '_hwd0.5', S1: '_hwd1'}
FIELDS = {SD: (('hdrop', '0.1'),), S05: (('hwd', '0.5'),), S1: (('hwd', '1'),)}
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
    d = os.path.join(root, 'classification', 'log', suite, 'MITBIH', '261211',
                     f'261211+rd_pop_lif_memd_lr0.01_v0_wdx{SUF[suite]}+seed{seed}+model+myModel+x', f'seed{seed}_rec0_x')
    os.makedirs(os.path.join(d, 'log'), exist_ok=True)
    src = open(NE_SRC).read().split('\n')
    out = [re.sub(r'^(encoding\.emb_lif\.neuron,lif,hippo,4,[^,]+,)[^,]+', r'\g<1>' + rho, x) for x in src]
    open(os.path.join(d, 'log', 'neuron_energy.csv'), 'w').write('\n'.join(out))
    for k, v in FIELDS.get(suite, ()):
        ln = setf(ln, k, v)
    ln = setf(ln, 'sha', sha); ln = re.sub(r' dir=\S+', f' dir={d}', ln); ln = setf(ln, 'time_s', '999')
    return ln


def f1(ln, v):
    return setf(ln, 'f1', f'{v:.6f}')


def en(ln, v):
    return setf(ln, 'syn_energy_uJ', f'{v:.6f}')


DD = {'42': 0.006, '7': 0.007, '2026': -0.002}      # (D): +0.367 no clear difference, bar pass (energy x1.0)
DW05 = {'42': -0.006, '7': -0.006, '2026': -0.001}  # (W05): -0.433 no clear difference; energy x1.3 -> below
DW1 = {'42': -0.008, '7': -0.004, '2026': -0.006}   # (W1): -0.6 worse; energy x1.6 -> below


def build(name, mut=None):
    root = os.path.join(TMP, re.sub(r'[^A-Za-z0-9_.-]', '_', name))
    shutil.rmtree(root, ignore_errors=True)
    res = os.path.join(root, 'classification', 'results')
    os.makedirs(os.path.join(res, 'flif-v1-mitbih-rd'))
    open(os.path.join(res, 'flif-v1-mitbih-rd', 'raw.txt'), 'w').write('\n'.join(BASE[k] for k in SEEDS) + '\n')
    for s, rows in REF.items():
        os.makedirs(os.path.join(res, s)); open(os.path.join(res, s, 'raw.txt'), 'w').write('\n'.join(rows[k] for k in SEEDS) + '\n')
    R = {SG: [make(root, SG, '42', BASE['42'])]}
    R[SD] = [make(root, SD, s, en(f1(BASE[s], fval(BASE[s], 'f1') + DD[s]), fval(BASE[s], 'syn_energy_uJ')), rho='0.2500') for s in SEEDS]
    R[S05] = [make(root, S05, s, en(f1(BASE[s], fval(BASE[s], 'f1') + DW05[s]), 1.3 * fval(BASE[s], 'syn_energy_uJ'))) for s in SEEDS]
    R[S1] = [make(root, S1, s, en(f1(BASE[s], fval(BASE[s], 'f1') + DW1[s]), 1.6 * fval(BASE[s], 'syn_energy_uJ')), rho='0.4000') for s in SEEDS]
    if mut:
        mut(R, root)
    for s, lines in R.items():
        os.makedirs(os.path.join(res, s), exist_ok=True)
        open(os.path.join(res, s, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    return root


def run(root, *args):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_mitsep.py'), '--root', root, *args],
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
rc, out = run(r); check('summary runs', rc == 0, out)
js = json.load(open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitsep-decision.json')))
V = js['verdicts']
check('S1 d / verdict / bar', rd(V['S1 (D) - base']['d']) == [0.6, 0.7, -0.2] and V['S1 (D) - base']['verdict'] == 'no clear difference'
      and V['S1 (D) - base']['bar'] == 'pass' and abs(V['S1 (D) - base']['energy_x'] - 1.0) < 1e-6, str(V['S1 (D) - base']))
check('S2 d / verdict / bar', rd(V['S2 (W05) - base']['d']) == [-0.6, -0.6, -0.1] and V['S2 (W05) - base']['verdict'] == 'no clear difference'
      and V['S2 (W05) - base']['bar'] == 'below' and abs(V['S2 (W05) - base']['energy_x'] - 1.3) < 1e-6, str(V['S2 (W05) - base']))
check('S3 worse', rd(V['S3 (W1) - base']['d']) == [-0.8, -0.4, -0.6] and V['S3 (W1) - base']['verdict'] == 'worse'
      and V['S3 (W1) - base']['bar'] == 'below', str(V['S3 (W1) - base']))
check('keys', set(V) == {'S1 (D) - base', 'S2 (W05) - base', 'S3 (W1) - base', 'report (A05) - (W05)', 'report (A05) - (D)',
                         'report (A1) - (W1)', 'report (A1) - (D)', 'report (W1) - (W05)'}, str(sorted(V)))
a05 = REF['flif-v1-mitbih-w05d01']
want = [100 * (fval(a05[s], 'f1') - fval(BASE[s], 'f1') - DW05[s]) for s in SEEDS]
check('report (A05) - (W05) uses the stored A05 rows', all(abs(x - y) < 1e-4 for x, y in zip(V['report (A05) - (W05)']['d'], want)),
      str(V['report (A05) - (W05)']['d']))
check('W1 - W05', rd(V['report (W1) - (W05)']['d']) == [-0.2, 0.2, -0.5], str(V['report (W1) - (W05)']['d']))
I05 = js['interaction']['I05 = (A05) - (D) - (W05) + base']
want = [100 * (fval(a05[s], 'f1') - fval(BASE[s], 'f1') - DD[s] - DW05[s]) for s in SEEDS]
check('interaction I05', all(abs(x - y) < 1e-4 for x, y in zip(I05, want)), f'{I05} vs {want}')
check('emb rho of new arms', js['emb_lif_rho']['D'] == {s: 0.25 for s in SEEDS} and js['emb_lif_rho']['W1'] == {s: 0.4 for s in SEEDS}, str(js['emb_lif_rho']))
check('emb rho of stored base / A05 read from real folders', 0.17 < js['emb_lif_rho']['base']['42'] < 0.2 and 0.2 < js['emb_lif_rho']['A05']['42'] < 0.5,
      str({k: js['emb_lif_rho'][k]['42'] for k in ('base', 'A05', 'A1')}))
md = open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitsep-summary.md')).read()
check('md row', 'S1 (D) - base | +0.37 | +0.60 / +0.70 / -0.20 | 2 / 1 | no clear difference | 1.000x | pass' in md, md[:2000])
r = build('bar', mut=lambda R, root: R.__setitem__(SD, [en(x, 1.5000001 * fval(BASE[s], 'syn_energy_uJ')) for x, s in zip(R[SD], SEEDS)]))
rc, out = run(r); js = json.load(open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitsep-decision.json')))
check('bar energy just above 1.5x below', js['verdicts']['S1 (D) - base']['bar'] == 'below', str(js['verdicts']['S1 (D) - base']))


# ---- stops (each a single defect)
def stop_case(name, mut, want=None):
    r = build('stop_' + name, mut=mut)
    rc, out = run(r)
    check('stop ' + name, rc == 2 and 'STOP' in out and (want is None or want in out), out)


def edit(suite, i, fn):
    return lambda R, root: R[suite].__setitem__(i, fn(R[suite][i]))


def ref_edit(suite, fn):
    def m(R, root):
        p = os.path.join(root, 'classification', 'results', suite, 'raw.txt')
        lines = open(p).read().rstrip('\n').split('\n'); lines[0] = fn(lines[0]); open(p, 'w').write('\n'.join(lines) + '\n')
    return m


stop_case('skip line', lambda R, root: R[SD].append('SKIP(rc=1, no result) cond=rd_pop_lif_memd seed=42'), want='SKIP')
stop_case('missing seed', lambda R, root: R[S1].pop(), want='seeds')
stop_case('duplicate seed', lambda R, root: R[S05].append(R[S05][0]), want='duplicate')
stop_case('two shas', edit(S1, 1, lambda x: setf(x, 'sha', 'zzz9999')), want='sha')
stop_case('gate sha differs from arms', edit(SG, 0, lambda x: setf(x, 'sha', 'zzz9999')), want='sha')
stop_case('D with hwd', edit(SD, 0, lambda x: setf(x, 'hwd', '1')), want='hwd')
stop_case('D hdrop 0.2', edit(SD, 0, lambda x: setf(x, 'hdrop', '0.2')), want='hdrop')
stop_case('W05 with hdrop', edit(S05, 0, lambda x: setf(x, 'hdrop', '0.1')), want='hdrop')
stop_case('W05 hwd 1', edit(S05, 0, lambda x: setf(x, 'hwd', '1')), want='hwd')
stop_case('W1 no hwd', edit(S1, 0, lambda x: delf(x, 'hwd')), want='hwd')
stop_case('W1 with patch', edit(S1, 0, lambda x: setf(x, 'patch', '8')), want='patch')
stop_case('f1 nan', edit(SD, 0, lambda x: setf(x, 'f1', 'nan')), want='finite')
stop_case('epochs_run 29', edit(S1, 0, lambda x: setf(x, 'epochs_run', '29')), want='epochs_run')
stop_case('dir of another suite', lambda R, root: R[S1].__setitem__(0, re.sub(r' dir=\S+', ' dir=' + re.search(r' dir=(\S+)', R[S05][0]).group(1), R[S1][0])), want='outside')
stop_case('ref A05 sha', ref_edit('flif-v1-mitbih-w05d01', lambda x: setf(x, 'sha', 'zzz9999')), want='sha')
stop_case('ref A1 hdrop missing', ref_edit('flif-v1-mitbih-w1d01', lambda x: delf(x, 'hdrop')), want='hdrop')
stop_case('ref A1 seed missing', lambda R, root: open(os.path.join(root, 'classification', 'results', 'flif-v1-mitbih-w1d01', 'raw.txt'), 'w').write(
    '\n'.join(REF['flif-v1-mitbih-w1d01'][s] for s in ('42', '7')) + '\n'), want='seeds')
stop_case('ref skip line', ref_edit('flif-v1-mitbih-w05d01', lambda x: 'SKIP(rc=1) ' + x), want='SKIP')
stop_case('base sha', lambda R, root: open(os.path.join(root, 'classification', 'results', 'flif-v1-mitbih-rd', 'raw.txt'), 'w').write(
    '\n'.join(setf(BASE[s], 'sha', 'zzz9999') for s in SEEDS) + '\n'), want='sha')
def no_ne(R, root):
    d = re.search(r' dir=(\S+)', R[S05][1]).group(1); os.remove(os.path.join(d, 'log', 'neuron_energy.csv'))
stop_case('neuron_energy.csv missing', no_ne, want='neuron_energy')
for k, v in (('f1', '0.919581'), ('syn_energy_uJ', '7.0'), ('rho_neo', '0.5')):
    stop_case(f'gate {k} differs', edit(SG, 0, lambda x, k=k, v=v: setf(x, k, v)), want='GATE FAIL')
r = build('gateonly_fail', mut=edit(SG, 0, lambda x: setf(x, 'f1', '0.9')))
rc, out = run(r, '--gate-only'); check('gate-only fail', rc == 2 and 'GATE FAIL' in out, out)

print(f'{npass} passed, {len(fails)} failed')
print('ALL PASS' if not fails else 'FAIL')
sys.exit(1 if fails else 0)
