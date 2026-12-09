"""MODI 2026-12-09: test of summarize_adaux.py with planted data in a temporary root (stored suites flif-v1-ad, flif-v1-ad-ep100,
flif-v1-ad-hd01, flif-v1-ad-nsmtcap and the random reference copied; the new suites written from stored aux rows with planted changes).
  t1  aux + recipe AUC-PR = aux + 0.02 in all 6 pairs, PA-F1 equal: K1 AUC-PR better (mean +0.02, 6 / 0, bar pass, energy 1.000x),
      PA-F1 no clear difference, bar below; K3 (aux - pop LIF (나)) and K0 means equal a hand calculation from the raw lines
  t2  -0.02 in 4 pairs, +0.001 in 2: worse;  t3  +0.02 in 3, -0.001 in 3: no clear difference (3 < 4), bar pass
  t4  +0.002 everywhere with energy x 1.6: no clear difference, bar below (energy)
  t5  gate-only passes on the planted gate row
  t6  stop cases (exit != 0, no summary file, the expected message): one per fail-closed check
usage (anomaly_detection folder): python test_summarize_adaux.py --tmp <dir>
"""
import argparse
import json
import os
import shutil
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'results')
DS2, SEEDS = ('SMD', 'PSM'), ('42', '7', '2026')
AUX, BASE = 'rd_pop_lif_memd_acc', 'rd_pop_lif_memd'
NEW = 'abc1234'
N = [0]


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        raise SystemExit(f'test failed: {name}')
    N[0] += 1


def kv(ln):
    return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)


def line(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items())


def stored(suite):
    return [kv(ln) for ln in open(os.path.join(SRC, suite, 'raw.txt')) if ln.startswith('RESULT')]


def setf(d, **kw):
    e = {}
    for k, v in d.items():
        if k == 'sha':
            for a, b in kw.pop('_before_sha', {}).items():
                e[a] = b
        e[k] = kw[k] if k in kw else v
    return e


def rundir(root, suite, ds, s, epochs, recipe):
    tg = f'{AUX}_ep{epochs}_pt3' + ('_hwd10_hdrop0.1' if recipe else '')
    p = os.path.join(root, 'anomaly_detection', 'log', suite, ds, '261209', f'261209+{tg}+seed{s}+model+myModel+epoch+{epochs}',
                     f'seed{s}_rec0_nromemd_aprand_wdx' + ('_hwd10' if recipe else ''))
    os.makedirs(p, exist_ok=True)
    return p


def plant(tmp, rec_change=None, energy_x=1.0, mutate=None):
    root = os.path.join(os.path.abspath(tmp), 'root'); shutil.rmtree(root, ignore_errors=True)
    res = os.path.join(root, 'anomaly_detection', 'results'); os.makedirs(res)
    for s in ('flif-v1-ad', 'flif-v1-ad-ep100', 'flif-v1-ad-hd01', 'flif-v1-ad-nsmtcap'):
        os.makedirs(os.path.join(res, s)); shutil.copy(os.path.join(SRC, s, 'raw.txt'), os.path.join(res, s, 'raw.txt'))
    shutil.copy(os.path.join(SRC, 'flif-v1-ad-random.json'), os.path.join(res, 'flif-v1-ad-random.json'))
    a10 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad') if d['cond'] == AUX}
    e100 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad-ep100') if d['cond'] == AUX}
    S = {}
    S['flif-v1-ad-aux-repro'] = [setf(a10[('SMD', '42')], sha=NEW, time_s='1', dir=rundir(root, 'flif-v1-ad-aux-repro', 'SMD', '42', '10', False))]
    S['flif-v1-ad-auxcap'] = [setf(a10[('PSM', s)], epochs='100', sha=NEW, dir=rundir(root, 'flif-v1-ad-auxcap', 'PSM', s, '100', False)) for s in SEEDS]
    nocap = {(d['ds'], d['seed']): d for d in S['flif-v1-ad-auxcap']}; nocap.update(e100)
    rec, i = [], 0
    for ds in DS2:
        for s in SEEDS:
            dlt = rec_change(i) if rec_change else 0.0
            b = nocap[(ds, s)]
            rec.append(setf(b, epochs='100', sha=NEW, dir=rundir(root, 'flif-v1-ad-auxhd01', ds, s, '100', True), aucpr=f"{float(b['aucpr']) + dlt:.6f}",
                            syn_energy_uJ=f"{float(b['syn_energy_uJ']) * energy_x:.6f}", _before_sha={'hwd': '10', 'hdrop': '0.1'}))
            i += 1
    S['flif-v1-ad-auxhd01'] = rec
    if mutate:
        mutate(S, root)
    for s, rows in S.items():
        os.makedirs(os.path.join(res, s), exist_ok=True)
        with open(os.path.join(res, s, 'raw.txt'), 'w') as f:
            for r in rows:
                f.write((r if isinstance(r, str) else line(r)) + '\n')
    return root, nocap


def summ(root, *extra):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_adaux.py'), '--root', root, *extra], capture_output=True, text=True)
    js = os.path.join(root, 'anomaly_detection', 'results', 'flif-v1-ad-aux-decision.json')
    return p, (json.load(open(js)) if os.path.exists(js) else None)


K1 = 'K1 aux + recipe - aux (cap 100)'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    shutil.rmtree(a.tmp, ignore_errors=True); os.makedirs(a.tmp)
    # t1
    root, nocap = plant(a.tmp, rec_change=lambda i: 0.02)
    p, J = summ(root)
    ok('t1 runs', p.returncode == 0 and J is not None, (p.stdout + p.stderr)[-400:])
    r = J['decisions'][K1]['aucpr']
    ok('t1 K1 AUC-PR better, mean +0.02, 6 / 0, bar pass, energy 1.000x', r['verdict'] == 'better' and abs(r['mean_d'] - 0.02) < 2e-6
       and r['pos'] == 6 and r['neg'] == 0 and r['bar'] == 'pass' and abs(r['energy_x'] - 1) < 1e-6, str(r)[:200])
    r = J['decisions'][K1]['pa_f1']
    ok('t1 K1 PA-F1 no clear difference, mean 0, bar below', r['verdict'] == 'no clear difference' and r['mean_d'] == 0 and r['bar'] == 'below')
    pop = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad-nsmtcap') if d['ds'] == 'PSM'}
    pop.update({(d['ds'], d['seed']): d for d in stored('flif-v1-ad-ep100') if d['cond'] == BASE})
    prec = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad-hd01') if d['ds'] in DS2}
    for m in ('aucpr', 'pa_f1'):
        k3 = st.mean(float(nocap[(ds, s)][m]) - float(pop[(ds, s)][m]) for ds in DS2 for s in SEEDS)
        k0 = st.mean(float(prec[(ds, s)][m]) - float(pop[(ds, s)][m]) for ds in DS2 for s in SEEDS)
        ok(f't1 K3 / K0 {m} mean = hand calculation ({k3:+.6f} / {k0:+.6f})',
           abs(J['decisions']['K3 aux - pop LIF (나), no recipe (report only)'][m]['mean_d'] - k3) < 1e-9
           and abs(J['decisions']['K0 pop LIF (나) + recipe - pop LIF (나) (report only)'][m]['mean_d'] - k0) < 1e-9)
    md = open(os.path.join(root, 'anomaly_detection', 'results', 'flif-v1-ad-aux-summary.md')).read()
    ok('t1 summary written with the verdict table and the SMD 42 cell of the recipe row',
       '## verdicts' in md and f"{100 * (float(nocap[('SMD', '42')]['aucpr']) + 0.02):.2f}" in md)
    # t2 - t4
    root, _ = plant(a.tmp, rec_change=lambda i: -0.02 if i < 4 else 0.001)
    r = summ(root)[1]['decisions'][K1]['aucpr']
    ok('t2 -0.02 x 4, +0.001 x 2: worse', r['verdict'] == 'worse' and r['neg'] == 4 and abs(r['mean_d'] - (-0.08 + 0.002) / 6) < 2e-6)
    root, _ = plant(a.tmp, rec_change=lambda i: 0.02 if i < 3 else -0.001)
    r = summ(root)[1]['decisions'][K1]['aucpr']
    ok('t3 +0.02 x 3, -0.001 x 3: no clear difference, bar pass', r['verdict'] == 'no clear difference' and r['pos'] == 3
       and r['bar'] == 'pass' and abs(r['mean_d'] - 0.0095) < 2e-6)
    root, _ = plant(a.tmp, rec_change=lambda i: 0.002, energy_x=1.6)
    r = summ(root)[1]['decisions'][K1]['aucpr']
    ok('t4 +0.002, energy 1.6x: no clear difference, bar below', r['verdict'] == 'no clear difference' and r['bar'] == 'below'
       and abs(r['energy_x'] - 1.6) < 1e-4)
    # t5
    root, _ = plant(a.tmp)
    p, _ = summ(root, '--gate-only')
    ok('t5 gate-only passes', p.returncode == 0 and 'GATE PASS' in p.stdout, p.stdout[-200:] + p.stderr[-200:])

    # t6 stop cases
    def case(name, mutate, want):
        root, _ = plant(a.tmp, mutate=mutate)
        p, J = summ(root)
        ok(f't6 stop: {name}', p.returncode != 0 and J is None and want in (p.stdout + p.stderr), (p.stdout + p.stderr)[-300:])

    def m_skip(S, root): S['flif-v1-ad-auxhd01'].append('SKIP(rc=1, no result) ds=PSM cond=rd_pop_lif_memd_acc seed=42')
    def m_missing(S, root): S['flif-v1-ad-auxhd01'].pop()
    def m_dup(S, root): S['flif-v1-ad-auxcap'].append(dict(S['flif-v1-ad-auxcap'][0]))
    def m_sha(S, root): S['flif-v1-ad-auxcap'][1]['sha'] = 'fff0000'
    def m_gsha(S, root): S['flif-v1-ad-aux-repro'][0]['sha'] = 'fff0000'
    def m_nohwd(S, root): S['flif-v1-ad-auxhd01'][0].pop('hwd')
    def m_hwdcap(S, root): S['flif-v1-ad-auxcap'][0] = setf(S['flif-v1-ad-auxcap'][0], _before_sha={'hwd': '10', 'hdrop': '0.1'})
    def m_nan(S, root): S['flif-v1-ad-auxhd01'][2]['aucpr'] = 'nan'
    def m_epochs(S, root): S['flif-v1-ad-auxhd01'][3]['epochs'] = '10'
    def m_cond(S, root): S['flif-v1-ad-auxcap'][0]['cond'] = BASE
    def m_gate(S, root): S['flif-v1-ad-aux-repro'][0]['aucpr'] = '0.111111'
    def m_gate10(S, root): S['flif-v1-ad-aux-repro'][0]['epochs'] = '100'

    def m_galias(S, root):
        g = S['flif-v1-ad-aux-repro'][0]
        ref = [d for d in stored('flif-v1-ad') if (d['ds'], d['cond'], d['seed']) == ('SMD', AUX, '42')][0]['dir']
        shutil.rmtree(g['dir']); os.symlink(ref, g['dir'])

    def m_ralias(S, root):
        d, c = S['flif-v1-ad-auxhd01'][0], S['flif-v1-ad-auxcap'][0]
        shutil.rmtree(d['dir']); os.symlink(c['dir'], d['dir'])

    def m_gone(S, root):
        shutil.rmtree(S['flif-v1-ad-auxhd01'][4]['dir'])

    def m_outside(S, root):
        d = S['flif-v1-ad-auxhd01'][0]
        d['dir'] = d['dir'].replace('/flif-v1-ad-auxhd01/', '/flif-v1-ad-auxcap/'); os.makedirs(d['dir'], exist_ok=True)

    def m_tag(S, root):
        d = S['flif-v1-ad-auxhd01'][0]
        d['dir'] = d['dir'].replace('_hwd10_hdrop0.1+', '+'); os.makedirs(d['dir'], exist_ok=True)

    case('SKIP line', m_skip, 'SKIP line')
    case('missing row', m_missing, 'missing')
    case('duplicate row', m_dup, 'duplicate row')
    case('second sha in a suite', m_sha, 'code shas')
    case('gate sha differs from the new suites', m_gsha, 'code shas differ')
    case('recipe row without hwd', m_nohwd, 'without hwd=10')
    case('no-recipe row with hwd', m_hwdcap, 'carries hwd')
    case('NaN metric', m_nan, 'not finite')
    case('wrong epoch cap', m_epochs, "'epochs'")
    case('wrong model', m_cond, 'unexpected row')
    case('gate value differs', m_gate, 'fields differ')
    case('gate not at cap 10', m_gate10, 'not the 12-02 protocol')
    case('gate folder = symbolic link to the stored folder', m_galias, 'symbolic link')
    case('recipe folder = symbolic link to an aux folder', m_ralias, 'symbolic link')
    case('run folder missing on disk', m_gone, 'missing on disk')
    case('run folder in another suite', m_outside, 'outside')
    case('run folder without the recipe tag', m_tag, 'without the tag')
    # one folder named twice: the identity check itself must stop (a second path to one folder needs a symbolic link, caught above)
    root, _ = plant(a.tmp)
    sys.path.insert(0, HERE)
    import summarize_adhd01 as H
    try:
        H.distinct([('a', os.path.join(root, 'anomaly_detection')), ('b', os.path.join(root, 'anomaly_detection'))], 'test')
        ok('t6 stop: distinct() on one folder twice', False)
    except SystemExit as e:
        ok('t6 stop: distinct() on one folder twice', 'same folder on disk' in str(e))
    print(f'ALL PASS ({N[0]})')


if __name__ == '__main__':
    main()
