"""MODI 2026-12-10: test of summarize_mitreg.py on planted rows (fake root under --tmp; the stored base / nswap rows are copied from
this repository's results). Checks: the gate passes on a copy of the stored row and stops on any field change; verdicts and the bar
on planted macro-F1 / energy; part c; every fail-closed stop.  usage: python test_summarize_mitreg.py --tmp <empty scratch dir>"""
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


def rows_of(suite, patch=None):
    out = {}
    for ln in open(os.path.join(HERE, 'results', suite, 'raw.txt')):
        if not ln.startswith('RESULT'):
            continue
        d = dict(re.findall(r'(\S+)=(\S+)', ln))
        if d.get('cond') == 'rd_pop_lif_memd' and d.get('patch') == patch and d['seed'] in SEEDS:
            out[d['seed']] = ln.rstrip('\n')
    assert set(out) == set(SEEDS), (suite, sorted(out))
    return out


BASE = rows_of('flif-v1-mitbih-rd'); NSW = rows_of('flif-v1-mitbih-nswap', '8')
SUF = {'flif-v1-mitbih-mitreg-repro': '', 'flif-v1-mitbih-hd01': '_hwd10_hdo0.1', 'flif-v1-mitbih-p8': '_p8',
       'flif-v1-mitbih-p8hd01': '_p8_hwd10_hdo0.1'}


def setf(ln, k, v, before='sha'):
    if re.search(rf' {re.escape(k)}=\S+', ln):
        return re.sub(rf' {re.escape(k)}=\S+', f' {k}={v}', ln)
    return ln.replace(f' {before}=', f' {k}={v} {before}=', 1)


def delf(ln, k):
    return re.sub(rf' {re.escape(k)}=\S+', '', ln)


def make(root, suite, seed, ln, sha='abc1234', mkdir=True):
    d = os.path.join(root, 'classification', 'log', suite, 'MITBIH', '261210',
                     f'261210+rd_pop_lif_memd_lr0.01_v0_wdx{SUF[suite]}+seed{seed}+model+myModel+x', f'seed{seed}_rec0_x')
    if mkdir:
        os.makedirs(d, exist_ok=True)
    ln = setf(ln, 'sha', sha); ln = re.sub(r' dir=\S+', f' dir={d}', ln); ln = setf(ln, 'time_s', '999')
    return ln


def f1(ln, v):
    return setf(ln, 'f1', f'{v:.6f}')


def en(ln, v):
    return setf(ln, 'syn_energy_uJ', f'{v:.6f}')


def fval(ln, k):
    return float(re.search(rf' {k}=(\S+)', ln).group(1))


def build(name, part='ab', mut=None):
    """fake root; mut(rows) edits {suite: [lines]} before writing."""
    root = os.path.join(TMP, re.sub(r'[^A-Za-z0-9_.-]', '_', name))   # no spaces: RESULT fields are space separated
    shutil.rmtree(root, ignore_errors=True)
    res = os.path.join(root, 'classification', 'results')
    for s, src in (('flif-v1-mitbih-rd', BASE), ('flif-v1-mitbih-nswap', NSW)):
        os.makedirs(os.path.join(res, s)); open(os.path.join(res, s, 'raw.txt'), 'w').write('\n'.join(src[k] for k in SEEDS) + '\n')
    R = {'flif-v1-mitbih-mitreg-repro': [make(root, 'flif-v1-mitbih-mitreg-repro', '42', BASE['42'])]}
    # (A): base + 0.6 / 0.7 / -0.2 %p -> mean +0.367: no clear difference, bar pass; energy x1.0
    dA = {'42': 0.006, '7': 0.007, '2026': -0.002}
    R['flif-v1-mitbih-hd01'] = [make(root, 'flif-v1-mitbih-hd01', s,
                                     f1(setf(setf(BASE[s], 'hwd', '10'), 'hdrop', '0.1'), fval(BASE[s], 'f1') + dA[s])) for s in SEEDS]
    # (B): the stored patch-8 rows (about -2 %p, energy about x3.1): worse, bar below
    R['flif-v1-mitbih-p8'] = [make(root, 'flif-v1-mitbih-p8', s, NSW[s]) for s in SEEDS]
    if part == 'c':   # (C): base + 1.0 / 0.8 / -0.1 -> +0.567 better; energy x1.4 -> bar pass
        dC = {'42': 0.010, '7': 0.008, '2026': -0.001}
        R['flif-v1-mitbih-p8hd01'] = [make(root, 'flif-v1-mitbih-p8hd01', s,
                                           en(f1(setf(setf(NSW[s], 'hwd', '10'), 'hdrop', '0.1'), fval(BASE[s], 'f1') + dC[s]),
                                              1.4 * fval(BASE[s], 'syn_energy_uJ'))) for s in SEEDS]
    if mut:
        mut(R, root)
    for s, lines in R.items():
        os.makedirs(os.path.join(res, s), exist_ok=True)
        open(os.path.join(res, s, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    return root


def run(root, *args):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_mitreg.py'), '--root', root, *args],
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def check(name, cond, msg=''):
    global npass
    if cond:
        npass += 1
    else:
        fails.append(f'{name}: {msg}')
        print('FAIL', name, msg[:400])


# ---- pass cases
r = build('ok')
rc, out = run(r, '--gate-only'); check('gate pass', rc == 0 and 'GATE PASS' in out and 'fields identical' in out, out)
rc, out = run(r, '--part', 'ab'); check('part ab runs', rc == 0, out)
js = json.load(open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitreg-decision.json')))
v1 = js['verdicts']['R1 (A) - base']; v2 = js['verdicts']['R2 (B) - base']
check('R1 d', [round(x, 6) for x in v1['d']] == [0.6, 0.7, -0.2], str(v1['d']))
check('R1 verdict', v1['verdict'] == 'no clear difference' and v1['bar'] == 'pass' and v1['pos'] == 2 and abs(v1['energy_x'] - 1) < 1e-12, str(v1))
want_d2 = [100 * (fval(NSW[s], 'f1') - fval(BASE[s], 'f1')) for s in SEEDS]
check('R2 d', all(abs(a - b) < 1e-9 for a, b in zip(v2['d'], want_d2)), str(v2['d']))
check('R2 verdict', v2['verdict'] == 'worse' and v2['bar'] == 'below' and v2['energy_x'] > 2.5, str(v2))
check('report B vs stored (only time_s / sha / dir changed)', all(js['report_b_vs_stored'][s].endswith('fields identical') for s in SEEDS),
      str(js['report_b_vs_stored']))
md = open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitreg-summary.md')).read()
check('md seeds order', '(42 / 7 / 2026)' in md and 'R1 (A) - base | +0.37 | +0.60 / +0.70 / -0.20 | 2 / 1 | no clear difference' in md, md[:1500])
rc, out = run(r, '--part', 'c'); check('part c without (C) stops', rc == 2 and 'flif-v1-mitbih-p8hd01' in out, out)
r = build('okc', part='c')
rc, out = run(r, '--part', 'c'); check('part c runs', rc == 0, out)
js = json.load(open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitreg-c-decision.json')))
v3 = js['verdicts']['R3 (C) - base']
check('R3', [round(x, 6) for x in v3['d']] == [1.0, 0.8, -0.1] and v3['verdict'] == 'better' and v3['bar'] == 'pass'
      and abs(v3['energy_x'] - 1.4) < 1e-6, str(v3))
check('report C-A, C-B present', 'report (C) - (A)' in js['verdicts'] and 'report (C) - (B)' in js['verdicts'])
# bar boundary: energy 1.5x passes, above stops passing; mean +0.1 passes
r = build('bar', part='c', mut=lambda R, root: R.__setitem__('flif-v1-mitbih-p8hd01', [en(x, 1.5000001 * fval(BASE[s], 'syn_energy_uJ')) for x, s in zip(R['flif-v1-mitbih-p8hd01'], SEEDS)]))
rc, out = run(r, '--part', 'c'); js = json.load(open(os.path.join(r, 'classification', 'results', 'flif-v1-mitbih-mitreg-c-decision.json')))
check('bar energy > 1.5x below', js['verdicts']['R3 (C) - base']['bar'] == 'below', str(js['verdicts']['R3 (C) - base']))

# ---- stops (each a single defect)
def stop_case(name, mut, part='ab', want=None):
    r = build('stop_' + name, part=part, mut=mut)
    rc, out = run(r, '--part', part)
    check('stop ' + name, rc == 2 and 'STOP' in out and (want is None or want in out), out)


def edit(suite, i, fn):
    return lambda R, root: R[suite].__setitem__(i, fn(R[suite][i]))


SA, SB, SG = 'flif-v1-mitbih-hd01', 'flif-v1-mitbih-p8', 'flif-v1-mitbih-mitreg-repro'
stop_case('skip line', lambda R, root: R[SA].append('SKIP(rc=1, no result) cond=rd_pop_lif_memd seed=42'), want='SKIP')
stop_case('missing seed', lambda R, root: R[SA].pop(), want='seeds')
stop_case('duplicate seed', lambda R, root: R[SA].append(R[SA][0]), want='duplicate')
stop_case('wrong cond', edit(SA, 0, lambda x: x.replace('cond=rd_pop_lif_memd', 'cond=spkall_lif')), want='cond')
stop_case('two shas', edit(SA, 1, lambda x: setf(x, 'sha', 'zzz9999')), want='sha')
stop_case('gate sha differs', edit(SG, 0, lambda x: setf(x, 'sha', 'zzz9999')), want='sha')
stop_case('f1 nan', edit(SA, 0, lambda x: setf(x, 'f1', 'nan')), want='finite')
stop_case('f1 missing', edit(SA, 0, lambda x: delf(x, 'f1')), want='no f1')
stop_case('energy inf', edit(SB, 0, lambda x: setf(x, 'syn_energy_uJ', 'inf')), want='finite')
stop_case('f1 > 1', edit(SA, 0, lambda x: setf(x, 'f1', '1.5')), want='outside')
stop_case('A without hdrop', edit(SA, 0, lambda x: delf(x, 'hdrop')), want='hdrop')
stop_case('A hwd 1', edit(SA, 0, lambda x: setf(x, 'hwd', '1')), want='hwd')
stop_case('A with patch', edit(SA, 0, lambda x: setf(x, 'patch', '8')), want='patch')
stop_case('B with stride', edit(SB, 0, lambda x: setf(x, 'stride', '8')), want='stride')
stop_case('B patch 16', edit(SB, 0, lambda x: setf(x, 'patch', '16')), want='patch')
stop_case('B with hwd', edit(SB, 0, lambda x: setf(x, 'hwd', '10')), want='hwd')
stop_case('epochs_run 29', edit(SA, 0, lambda x: setf(x, 'epochs_run', '29')), want='epochs_run')
stop_case('lr', edit(SA, 0, lambda x: setf(x, 'lr', '0.003')), want='lr')
stop_case('pe 1', edit(SA, 0, lambda x: setf(x, 'pe', '1')), want='pe')
stop_case('wdx missing', edit(SA, 0, lambda x: delf(x, 'wdx')), want='wdx')
stop_case('junk line', lambda R, root: R[SA].append('garbage'), want='unexpected line')


def dirmut(fn):
    def m(R, root):
        ln = R[SA][0]; d = re.search(r' dir=(\S+)', ln).group(1)
        R[SA][0] = re.sub(r' dir=\S+', ' dir=' + fn(d, root), ln)
    return m


def symlinked(d, root):
    alt = os.path.join(root, 'alias'); os.symlink(os.path.join(root, 'classification'), alt)
    return d.replace(os.path.join(root, 'classification'), alt)


def outside(d, root):
    o = os.path.join(root, 'elsewhere', os.path.basename(os.path.dirname(d)), os.path.basename(d)); os.makedirs(o); return o


def missing(d, root):
    return d.replace('seed42_rec0_x', 'seed42_rec0_gone')


def same_inode(d, root):   # the (A) seed-42 row points at the (A) seed-7 folder name? use a hard alias: same folder as gate
    g = os.path.join(root, 'classification', 'log', SA, 'MITBIH', '261210', 'dup+rd_pop_lif_memd_lr0.01_v0_wdx_hwd10_hdo0.1+seed42+model+x')
    os.makedirs(os.path.dirname(g), exist_ok=True); os.symlink(os.path.dirname(d), g)
    return os.path.join(g, os.path.basename(d))


stop_case('dir through symlink', dirmut(symlinked), want='symbolic link')
stop_case('dir outside suite', dirmut(outside), want='outside')
stop_case('dir missing', dirmut(missing), want='not on disk')
stop_case('dir relative', dirmut(lambda d, root: os.path.relpath(d, root)), want='absolute')
stop_case('dir not normalised', dirmut(lambda d, root: d.replace('/MITBIH/', '/MITBIH/./')), want='normalised')
stop_case('dir symlinked parent (same folder)', dirmut(same_inode), want='symbolic link')
stop_case('dir wrong tag', dirmut(lambda d, root: d.replace('_hwd10_hdo0.1+seed42', '+seed42')), want='tag')
def other_suite(R, root):   # a (B) row pointing at an (A) run folder
    d7 = re.search(r' dir=(\S+)', R[SA][1]).group(1)
    R[SB][0] = re.sub(r' dir=\S+', ' dir=' + d7, R[SB][0])
stop_case('dir of another suite', other_suite, want='outside')
# gate: any field change stops
for k, v in (('f1', '0.919581'), ('syn_energy_uJ', '7.0'), ('params', '1'), ('rho_neo', '0.5')):
    stop_case(f'gate {k} differs', edit(SG, 0, lambda x, k=k, v=v: setf(x, k, v)), want='GATE FAIL')
stop_case('gate extra field', edit(SG, 0, lambda x: setf(x, 'patch', '32')), want='patch')
stop_case('gate missing', lambda R, root: R.__setitem__(SG, []), want='seeds')
def no_base(R, root):
    open(os.path.join(root, 'classification', 'results', 'flif-v1-mitbih-rd', 'raw.txt'), 'w').write(BASE['42'] + '\n' + BASE['7'] + '\n')
stop_case('stored base seed missing', no_base, want='stored')
r = build('gateonly_fail', mut=edit(SG, 0, lambda x: setf(x, 'f1', '0.9')))
rc, out = run(r, '--gate-only'); check('gate-only fail', rc == 2 and 'GATE FAIL' in out, out)
rc, out = run(build('nopart'), ); check('no --part stops', rc == 2 and '--part' in out, out)

print(f'{npass} passed, {len(fails)} failed')
print('ALL PASS' if not fails else 'FAIL')
sys.exit(1 if fails else 0)
