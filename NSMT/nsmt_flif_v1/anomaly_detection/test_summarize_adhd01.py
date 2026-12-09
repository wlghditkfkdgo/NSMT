"""MODI 2026-12-08: test of summarize_adhd01.py with planted data in a temporary root (the stored suites flif-v1-ad, flif-v1-ad-sfde,
flif-v1-ad-ep100 and the random / DNN reference files copied; the new suites written from stored rows with planted metric changes).
  t1  recipe AUC-PR = no recipe + 0.02 in all 12 pairs, PA-F1 equal: H1 AUC-PR better (mean d +0.02 by hand, 12 / 0, bar pass, energy
      1.000x), PA-F1 no clear difference, bar below; H2 / H3 means and the early-stop counts equal a hand calculation from the raw lines
  t2  -0.02 in 8 pairs, +0.001 in 4: worse;  t3  +0.02 in 7, -0.001 in 5 (mean +0.01125): no clear difference, bar pass
  t4  +0.002 everywhere with energy x 1.6: no clear difference, bar below (energy)
  t5  gate-only passes on the planted gate row
  t6  stop cases (exit != 0, no summary file): one per fail-closed check; run-folder cases (added 12-08 23:4x) must also stop with
      their own message. Planted run folders are created under --tmp (<root>/anomaly_detection/log/<suite>/<ds>/...).
      Folder identity cases (added 12-09, audit NF-008-ADHD01-GATE-DIR): repro folder = symbolic link to the stored folder, recipe
      folder = symbolic link to a no-recipe folder, repro suite folder = symbolic link, stored row pointing at the repro folder, stored
      folder missing on disk.
usage (anomaly_detection folder): python test_summarize_adhd01.py --tmp <dir>
"""
import argparse
import json
import math
import os
import shutil
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'results')
DSS, SEEDS = ('SMD', 'MSL', 'SMAP', 'PSM'), ('42', '7', '2026')
CAP = {'SMD': '100', 'MSL': '100', 'SMAP': '50', 'PSM': '100'}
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
    tg = f'rd_pop_lif_memd_ep{epochs}_pt3' + ('_hwd10_hdrop0.1' if recipe else '')
    p = os.path.join(root, 'anomaly_detection', 'log', suite, ds, '261209', f'261209+{tg}+seed{s}+model+myModel+epoch+{epochs}',
                     f'seed{s}_rec0_nromemd_wdx' + ('_hwd10' if recipe else ''))
    os.makedirs(p, exist_ok=True)
    return p


def plant(tmp, rec_change=None, energy_x=1.0, mutate=None):
    root = os.path.join(os.path.abspath(tmp), 'root'); shutil.rmtree(root, ignore_errors=True)
    res = os.path.join(root, 'anomaly_detection', 'results'); os.makedirs(res)
    for s in ('flif-v1-ad', 'flif-v1-ad-sfde', 'flif-v1-ad-ep100'):
        os.makedirs(os.path.join(res, s)); shutil.copy(os.path.join(SRC, s, 'raw.txt'), os.path.join(res, s, 'raw.txt'))
    for f in ('flif-v1-ad-random.json', 'flif-v1-ad-dnnref.json'):
        shutil.copy(os.path.join(SRC, f), os.path.join(res, f))
    b10 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad') if d['cond'] == 'rd_pop_lif_memd'}
    e100 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad-ep100') if d['cond'] == 'rd_pop_lif_memd'}
    S = {}
    S['flif-v1-ad-hd01-repro'] = [setf(b10[('SMD', '42')], sha=NEW, time_s='1', dir=rundir(root, 'flif-v1-ad-hd01-repro', 'SMD', '42', '10', False))]
    S['flif-v1-ad-nsmtcap'] = [setf(b10[(ds, s)], epochs=CAP[ds], sha=NEW, dir=rundir(root, 'flif-v1-ad-nsmtcap', ds, s, CAP[ds], False))
                               for ds in ('MSL', 'SMAP', 'PSM') for s in SEEDS]
    nocap = {(d['ds'], d['seed']): d for d in S['flif-v1-ad-nsmtcap']}; nocap.update(e100)
    rec, i = [], 0
    for ds in DSS:
        for s in SEEDS:
            dlt = rec_change(i) if rec_change else 0.0
            b = nocap[(ds, s)]
            rec.append(setf(b, epochs=CAP[ds], sha=NEW, dir=rundir(root, 'flif-v1-ad-hd01', ds, s, CAP[ds], True), aucpr=f"{float(b['aucpr']) + dlt:.6f}",
                            syn_energy_uJ=f"{float(b['syn_energy_uJ']) * energy_x:.6f}", _before_sha={'hwd': '10', 'hdrop': '0.1'}))
            i += 1
    S['flif-v1-ad-hd01'] = rec
    if mutate:
        mutate(S)
    for s, rows in S.items():
        os.makedirs(os.path.join(res, s), exist_ok=True)
        with open(os.path.join(res, s, 'raw.txt'), 'w') as f:
            for r in rows:
                f.write((r if isinstance(r, str) else line(r)) + '\n')
    return root, nocap, b10


def summ(root, *extra):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_adhd01.py'), '--root', root, *extra], capture_output=True, text=True)
    js = os.path.join(root, 'anomaly_detection', 'results', 'flif-v1-ad-hd01-decision.json')
    return p, (json.load(open(js)) if os.path.exists(js) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    shutil.rmtree(a.tmp, ignore_errors=True); os.makedirs(a.tmp)
    H1, H2, H3 = 'H1 recipe - no recipe (NSMT caps)', 'H2 no recipe: NSMT caps - cap 10 (report only)', 'H3 recipe (NSMT caps) - no recipe (cap 10) (report only)'
    # t1
    root, nocap, b10 = plant(a.tmp, rec_change=lambda i: 0.02)
    p, J = summ(root)
    ok('t1 runs', p.returncode == 0 and J is not None, p.stderr[-300:])
    r = J['decisions'][H1]['aucpr']
    ok('t1 H1 AUC-PR better, mean +0.02, 12 / 0, bar pass, energy 1.000x', r['verdict'] == 'better' and abs(r['mean_d'] - 0.02) < 2e-6
       and r['pos'] == 12 and r['neg'] == 0 and r['bar'] == 'pass' and abs(r['energy_x'] - 1) < 1e-6, str(r)[:200])
    r = J['decisions'][H1]['pa_f1']
    ok('t1 H1 PA-F1 no clear difference, mean 0, bar below', r['verdict'] == 'no clear difference' and r['mean_d'] == 0 and r['bar'] == 'below')
    for m in ('aucpr', 'pa_f1'):
        h2 = st.mean(float(nocap[(ds, s)][m]) - float(b10[(ds, s)][m]) for ds in DSS for s in SEEDS)
        h3 = st.mean(float(nocap[(ds, s)][m]) + (0.02 if m == 'aucpr' else 0) - float(b10[(ds, s)][m]) for ds in DSS for s in SEEDS)
        ok(f't1 H2 / H3 {m} mean = hand calculation ({h2:+.6f} / {h3:+.6f})', abs(J['decisions'][H2][m]['mean_d'] - h2) < 1e-9
           and abs(J['decisions'][H3][m]['mean_d'] - h3) < 2e-6)
    early = sum(float(nocap[(ds, s)]['epochs_run']) < int(CAP[ds]) for ds in DSS for s in SEEDS)
    ok(f'early-stop counts = hand count ({early} / 12 both)', J['early'] == {'rec': early, 'cap': early})
    md = open(os.path.join(root, 'anomaly_detection', 'results', 'flif-v1-ad-hd01-summary.md')).read()
    ok('t1 summary written with the verdict table and the SMD 42 cell of the recipe row',
       '## verdicts' in md and f"{100 * (float(nocap[('SMD', '42')]['aucpr']) + 0.02):.2f}" in md)
    # t2 - t4
    root, *_ = plant(a.tmp, rec_change=lambda i: -0.02 if i < 8 else 0.001)
    r = summ(root)[1]['decisions'][H1]['aucpr']
    ok('t2 -0.02 x 8, +0.001 x 4: worse', r['verdict'] == 'worse' and r['neg'] == 8 and abs(r['mean_d'] - (-0.16 + 0.004) / 12) < 2e-6)
    root, *_ = plant(a.tmp, rec_change=lambda i: 0.02 if i < 7 else -0.001)
    r = summ(root)[1]['decisions'][H1]['aucpr']
    ok('t3 +0.02 x 7, -0.001 x 5: no clear difference, bar pass', r['verdict'] == 'no clear difference' and r['pos'] == 7
       and r['bar'] == 'pass' and abs(r['mean_d'] - 0.01125) < 2e-6)
    root, *_ = plant(a.tmp, rec_change=lambda i: 0.002, energy_x=1.6)
    r = summ(root)[1]['decisions'][H1]['aucpr']
    ok('t4 +0.002 with energy x 1.6: no clear difference, bar below', r['verdict'] == 'no clear difference' and r['bar'] == 'below'
       and abs(r['energy_x'] - 1.6) < 1e-4)
    # t5
    root, *_ = plant(a.tmp)
    p, _ = summ(root, '--gate-only')
    ok('t5 gate-only PASS', p.returncode == 0 and 'GATE PASS' in p.stdout)

    # t6 stop cases
    def m_skip(S): S['flif-v1-ad-hd01'].append('SKIP(rc=1, no result) ds=SMD cond=rd_pop_lif_memd seed=42 out=x')
    def m_missing(S): S['flif-v1-ad-hd01'].pop()
    def m_dup(S): S['flif-v1-ad-nsmtcap'].append(S['flif-v1-ad-nsmtcap'][0])
    def m_epochs(S): S['flif-v1-ad-nsmtcap'][3] = setf(S['flif-v1-ad-nsmtcap'][3], epochs='100')        # a SMAP row at 100
    def m_nodrop(S): S['flif-v1-ad-hd01'][0] = {k: v for k, v in S['flif-v1-ad-hd01'][0].items() if k != 'hdrop'}
    def m_hwd_nc(S): S['flif-v1-ad-nsmtcap'][0] = setf(S['flif-v1-ad-nsmtcap'][0], _before_sha={'hwd': '10'})
    def m_sha2(S): S['flif-v1-ad-hd01'][5] = setf(S['flif-v1-ad-hd01'][5], sha='fff0000')
    def m_nan(S): S['flif-v1-ad-hd01'][2] = setf(S['flif-v1-ad-hd01'][2], aucpr='nan')
    def m_gate(S): S['flif-v1-ad-hd01-repro'][0] = setf(S['flif-v1-ad-hd01-repro'][0], aucpr='0.123456')
    def m_gsha(S): S['flif-v1-ad-hd01-repro'][0] = setf(S['flif-v1-ad-hd01-repro'][0], sha='fff0000')
    def m_ghwd(S): S['flif-v1-ad-hd01-repro'][0] = setf(S['flif-v1-ad-hd01-repro'][0], _before_sha={'hwd': '10'})
    def m_cond(S): S['flif-v1-ad-hd01'][1] = setf(S['flif-v1-ad-hd01'][1], cond='spkall_lif')
    def m_check(S): S['flif-v1-ad-nsmtcap'][1] = setf(S['flif-v1-ad-nsmtcap'][1], check='fail')
    def m_rel(S): S['flif-v1-ad-hd01'][4] = setf(S['flif-v1-ad-hd01'][4], reliance='0')
    def m_smdnc(S): S['flif-v1-ad-nsmtcap'].append(setf(S['flif-v1-ad-nsmtcap'][0], ds='SMD', ar='0.5', tokens='25'))
    cases = [('SKIP line in the recipe suite', m_skip), ('recipe row missing', m_missing), ('duplicate no-recipe row', m_dup),
             ('SMAP no-recipe row at epochs 100', m_epochs), ('recipe row without hdrop', m_nodrop), ('no-recipe row with hwd', m_hwd_nc),
             ('two shas in the recipe suite', m_sha2), ('NaN AUC-PR', m_nan), ('gate field differs', m_gate),
             ('gate sha differs from the new suites', m_gsha), ('gate row with hwd', m_ghwd), ('unexpected cond', m_cond),
             ('check=fail', m_check), ('reliance 0 row', m_rel), ('SMD row in the no-recipe suite', m_smdnc)]
    for name, mu in cases:
        root, *_ = plant(a.tmp, mutate=mu)
        p, J = summ(root)
        ok(f't6 stop: {name}', p.returncode != 0 and 'STOP' in (p.stdout + p.stderr) and J is None, (p.stdout + p.stderr).strip()[-120:])

    # run-folder cases (12-08 23:4x): each must stop with its own message
    def dset(suite, i, f):
        def m(S):
            S[suite][i] = setf(S[suite][i], dir=f(S[suite][i]['dir']))
        return m
    b10dir = next(d['dir'] for d in stored('flif-v1-ad') if (d['ds'], d['cond'], d['seed']) == ('SMD', 'rd_pop_lif_memd', '42'))
    fcases = [('recipe folder in the no-recipe suite', dset('flif-v1-ad-hd01', 0, lambda p: p.replace('/log/flif-v1-ad-hd01/', '/log/flif-v1-ad-nsmtcap/')),
               'run folder outside'),
              ('recipe folder without the recipe tag', dset('flif-v1-ad-hd01', 2, lambda p: p.replace('_hwd10_hdrop0.1+', '+')), 'without the tag'),
              ('recipe folder without the _hwd10 config suffix', dset('flif-v1-ad-hd01', 3, lambda p: p[:-len('_hwd10')]), 'without the tag'),
              ('no-recipe folder with the _hwd10 config suffix', dset('flif-v1-ad-nsmtcap', 1, lambda p: p + '_hwd10'), 'without the tag'),
              ('no-recipe folder at another epoch cap', dset('flif-v1-ad-nsmtcap', 4, lambda p: p.replace('_ep50_pt3+', '_ep10_pt3+')), 'without the tag'),
              ('recipe folder missing on disk', dset('flif-v1-ad-hd01', 5, lambda p: p.replace('/261209/', '/261210/')), 'missing on disk'),
              ('gate folder = the stored cap-10 folder', dset('flif-v1-ad-hd01-repro', 0, lambda p: b10dir), 'run folder outside'),
              ('gate folder not normalised', dset('flif-v1-ad-hd01-repro', 0, lambda p: p.replace('/SMD/261209/', '/SMD/x/../261209/')),
               'not an absolute normalised path'),
              ('gate folder missing on disk', dset('flif-v1-ad-hd01-repro', 0, lambda p: p.replace('/261209/', '/261210/')), 'missing on disk')]

    # folder identity cases (12-09, audit NF-008-ADHD01-GATE-DIR): aliases that pass every name check must still stop
    RP = 'flif-v1-ad-hd01-repro'

    def galias(S):          # the audit's probe: a normally named repro folder that is a symbolic link to the stored folder
        p = S[RP][0]['dir']; os.rmdir(p); os.symlink(b10dir, p)

    def ralias(S):          # a recipe folder that is a symbolic link to a no-recipe folder
        p, q = S['flif-v1-ad-hd01'][4]['dir'], S['flif-v1-ad-nsmtcap'][1]['dir']; os.rmdir(p); os.symlink(q, p)

    def gparent(S):         # the repro suite folder itself is a symbolic link
        sd = S[RP][0]['dir'].split('/SMD/')[0]; os.rename(sd, sd + '_x'); os.symlink(sd + '_x', sd)

    def stored_dir(new):    # rewrite the stored flif-v1-ad SMD 42 row's folder in the planted copy
        def m(S):
            p = S[RP][0]['dir']
            f = os.path.join(p.split('/anomaly_detection/log/')[0], 'anomaly_detection', 'results', 'flif-v1-ad', 'raw.txt')
            L = open(f).read().splitlines()
            hit = [i for i, ln in enumerate(L) if ln.startswith('RESULT') and ' ds=SMD ' in ln and ' cond=rd_pop_lif_memd ' in ln
                   and ' seed=42 ' in ln]
            assert len(hit) == 1
            L[hit[0]] = line(setf(kv(L[hit[0]]), dir=new(p)))
            open(f, 'w').write('\n'.join(L) + '\n')
        return m
    fcases += [('gate folder is a symbolic link to the stored cap-10 folder', galias, 'symbolic link'),
               ('recipe folder is a symbolic link to a no-recipe folder', ralias, 'symbolic link'),
               ('gate suite folder is a symbolic link', gparent, 'symbolic link'),
               ('stored cap-10 row points at the reproduction folder', stored_dir(lambda p: p), 'same folder on disk'),
               ('stored cap-10 folder missing on disk', stored_dir(lambda p: b10dir + '_gone'), 'stored flif-v1-ad run folder missing on disk')]
    for name, mu, want in fcases:
        root, *_ = plant(a.tmp, mutate=mu)
        p, J = summ(root)
        out = (p.stdout + p.stderr).strip()
        ok(f't6 stop: {name}', p.returncode != 0 and 'STOP' in out and want in out and J is None, out[-150:])
    root, *_ = plant(a.tmp)
    p, _ = summ(root, '--gate-only')
    ok('t6 gate-only passes again on the unchanged fixture', p.returncode == 0 and 'GATE PASS' in p.stdout)
    # the ep100 pop LIF rows: one removed
    root, *_ = plant(a.tmp)
    ep = os.path.join(root, 'anomaly_detection', 'results', 'flif-v1-ad-ep100', 'raw.txt')
    L = [ln for ln in open(ep) if not (' cond=rd_pop_lif_memd ' in ln and ' seed=7 ' in ln)]
    open(ep, 'w').writelines(L)
    p, J = summ(root)
    ok('t6 stop: reused SMD no-recipe row missing', p.returncode != 0 and 'STOP' in (p.stdout + p.stderr) and J is None)
    shutil.rmtree(a.tmp, ignore_errors=True)
    print(f'ALL PASS ({N[0]} checks)')


if __name__ == '__main__':
    main()
