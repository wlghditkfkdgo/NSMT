"""MODI 2026-12-09: test of summarize_adnsaux.py with planted data in a temporary root (stored suites flif-v1-ad, flif-v1-ad-sfde,
flif-v1-ad-ep100, flif-v1-ad-nsmtcap and the random reference copied; the new suites and flif-v1-ad-auxcap written from stored rows with
planted changes; planted run folders get a copy of a stored log/neuron_energy.csv of the same dataset).
  s1  Spikformer(DE) at NSMT caps planted = pop LIF (나) - 0.02 AUC-PR on MSL / SMAP / PSM: S1 mean d / pairs / verdict / bar = a hand
      calculation over the 12 pairs (SMD from the stored ep100 rows); C1 mean = hand calculation; summary written
  n1  NSMT aux AUC-PR = accumulation aux + 0.02 (6 pairs), rho_neo = no aux x 1.5, rho_hippo = no aux: N1 AUC-PR better 6 / 0, bar pass;
      N2 mean = hand calculation; F1 rho_neo higher (G 1.5, 6 / 0), F1 rho_hippo no clear change (G 1.0); per-layer table present
  n2  rho_neo x 1.5 in 3 pairs, x 1.0 in 3: G 1.225 but 3 < 4 -> no clear change;  n3  x 0.7 everywhere: lower (G 0.7)
  n4  rho_neo x 1.25 in 4, x 0.9 in 2: G 1.120 < 1.2 -> no clear change
  g1  gate-only passes on the planted gate rows
  x*  stop cases (exit != 0, no summary file, the expected message): one per fail-closed check
usage (anomaly_detection folder): python test_summarize_adnsaux.py --tmp <dir>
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
DSS, DS2, SEEDS = ('SMD', 'MSL', 'SMAP', 'PSM'), ('SMD', 'PSM'), ('42', '7', '2026')
SF, BASE, AUX, NSA = 'spkall_lif', 'rd_pop_lif_memd', 'rd_pop_lif_memd_acc', 'rd_pop_lif_memd_nsaux'
CAP = {'SMD': '100', 'MSL': '100', 'SMAP': '50', 'PSM': '100'}
NSPAR = {'SMD': ('0.2', '0'), 'PSM': ('0.9', '0.25')}
NEW, AUXSHA = 'abc1234', 'def5678'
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
    before = kw.pop('_before_sha', {})
    for k, v in d.items():
        if k == 'sha':
            e.update(before)
        e[k] = kw[k] if k in kw else v
    return e


def rundir(root, suite, ds, s, cond, epochs, csv_from):
    if cond == SF:
        leaf, extra = f'seed{s}_rec0_ssaT4_nope_nalif_wdx', ''
    elif cond == NSA:
        leaf, extra = f'seed{s}_rec0_nromemd_wdx', f'+keep_ratio+{float(NSPAR[ds][1])}'
    elif cond == AUX:
        leaf, extra = f'seed{s}_rec0_nromemd_aprand_wdx', ''
    else:
        leaf, extra = f'seed{s}_rec0_nromemd_wdx', ''
    p = os.path.join(root, 'anomaly_detection', 'log', suite, ds, '261209', f'261209+{cond}_ep{epochs}_pt3+seed{s}+model+myModel{extra}+epoch+{epochs}',
                     leaf)
    os.makedirs(os.path.join(p, 'log'), exist_ok=True)
    if csv_from:
        shutil.copy(os.path.join(csv_from, 'log', 'neuron_energy.csv'), os.path.join(p, 'log', 'neuron_energy.csv'))
    return p


def plant(tmp, sf_change=None, ns_auc=None, ns_rho=None, mutate=None):
    """sf_change(i) -> AUC-PR offset of the planted Spikformer(DE) row vs pop LIF (나) of the same cell (i over MSL / SMAP / PSM x seeds);
    ns_auc(i) -> NSMT-aux AUC-PR offset vs the accumulation aux; ns_rho(i) -> rho_neo factor vs no aux (i over SMD / PSM x seeds)."""
    root = os.path.join(os.path.abspath(tmp), 'root'); shutil.rmtree(root, ignore_errors=True)
    res = os.path.join(root, 'anomaly_detection', 'results'); os.makedirs(res)
    for s in ('flif-v1-ad', 'flif-v1-ad-sfde', 'flif-v1-ad-ep100', 'flif-v1-ad-nsmtcap'):
        os.makedirs(os.path.join(res, s)); shutil.copy(os.path.join(SRC, s, 'raw.txt'), os.path.join(res, s, 'raw.txt'))
    shutil.copy(os.path.join(SRC, 'flif-v1-ad-random.json'), os.path.join(res, 'flif-v1-ad-random.json'))
    p10 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad') if d['cond'] == BASE}
    a10 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad') if d['cond'] == AUX}
    s10 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad-sfde')}
    pop = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad-nsmtcap')}
    pop.update({(d['ds'], d['seed']): d for d in stored('flif-v1-ad-ep100') if d['cond'] == BASE})
    acc = {(d['ds'], d['seed']): d for d in stored('flif-v1-ad-ep100') if d['cond'] == AUX}
    S = {}
    S['flif-v1-ad-nsaux-repro'] = [setf(p10[('SMD', '42')], sha=NEW, time_s='1', dir=rundir(root, 'flif-v1-ad-nsaux-repro', 'SMD', '42', BASE, '10', None)),
                                   setf(s10[('SMD', '42')], sha=NEW, time_s='1', dir=rundir(root, 'flif-v1-ad-nsaux-repro', 'SMD', '42', SF, '10', None))]
    sf, i = [], 0
    for ds in ('MSL', 'SMAP', 'PSM'):
        for s in SEEDS:
            dlt = sf_change(i) if sf_change else 0.0
            sf.append(setf(s10[(ds, s)], epochs=CAP[ds], sha=NEW, dir=rundir(root, 'flif-v1-ad-sfdecap', ds, s, SF, CAP[ds], None),
                           aucpr=f"{float(pop[(ds, s)]['aucpr']) + dlt:.6f}"))
            i += 1
    S['flif-v1-ad-sfdecap'] = sf
    S['flif-v1-ad-auxcap'] = [setf(a10[('PSM', s)], epochs='100', sha=AUXSHA,
                                   dir=rundir(root, 'flif-v1-ad-auxcap', 'PSM', s, AUX, '100', pop[('PSM', s)]['dir'])) for s in SEEDS]
    acc.update({(d['ds'], d['seed']): d for d in S['flif-v1-ad-auxcap']})
    ns, i = [], 0
    for ds in DS2:
        for s in SEEDS:
            b = pop[(ds, s)]
            ns.append(setf(b, cond=NSA, sha=NEW, dir=rundir(root, 'flif-v1-ad-nsaux', ds, s, NSA, '100', b['dir']),
                           aucpr=f"{float(acc[(ds, s)]['aucpr']) + (ns_auc(i) if ns_auc else 0.0):.6f}",
                           rho_neo=f"{float(b['rho_neo']) * (ns_rho(i) if ns_rho else 1.0):.9f}",
                           _before_sha={'nsa': NSPAR[ds][0], 'kr': NSPAR[ds][1]}))
            i += 1
    S['flif-v1-ad-nsaux'] = ns
    R = dict(pop=pop, acc=acc, s10=s10, ns={(d['ds'], d['seed']): d for d in ns}, sf={(d['ds'], d['seed']): d for d in sf})
    if mutate:
        mutate(S, root)
    for s, rows in S.items():
        os.makedirs(os.path.join(res, s), exist_ok=True)
        with open(os.path.join(res, s, 'raw.txt'), 'w') as f:
            for r in rows:
                f.write((r if isinstance(r, str) else line(r)) + '\n')
    return root, R


def summ(root, *extra):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_adnsaux.py'), '--root', root, *extra], capture_output=True, text=True)
    out = {}
    for name in ('flif-v1-ad-sfdecap', 'flif-v1-ad-nsaux'):
        js = os.path.join(root, 'anomaly_detection', 'results', f'{name}-decision.json')
        out[name] = json.load(open(js)) if os.path.exists(js) else None
    return p, out


S1 = 'S1 pop LIF (나) - Spikformer(DE), NSMT caps'
N1, N2 = 'N1 NSMT aux - accumulation aux (cap 100)', 'N2 NSMT aux - no aux (cap 100)'
F1 = 'F1 NSMT aux / no aux'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    shutil.rmtree(a.tmp, ignore_errors=True); os.makedirs(a.tmp)
    # s1
    root, R = plant(a.tmp, sf_change=lambda i: -0.02)
    p, J = summ(root, '--part', 'sfde')
    J = J['flif-v1-ad-sfdecap']
    ok('s1 runs', p.returncode == 0 and J is not None, (p.stdout + p.stderr)[-400:])
    sfc = dict(R['sf']); sfc.update({(d['ds'], d['seed']): d for d in stored('flif-v1-ad-ep100') if d['cond'] == SF})
    for m in ('aucpr', 'pa_f1'):
        d = [float(R['pop'][(ds, s)][m]) - float(sfc[(ds, s)][m]) for ds in DSS for s in SEEDS]
        mu, pos, neg = st.mean(d), sum(x > 0 for x in d), sum(x < 0 for x in d)
        v = 'better' if mu >= 0.01 and pos >= 8 else 'worse' if mu <= -0.01 and neg >= 8 else 'no clear difference'
        r = J['decisions'][S1][m]
        ok(f's1 S1 {m}: mean {mu:+.6f}, {pos} / {neg}, {v} = hand calculation', abs(r['mean_d'] - mu) < 1e-9 and r['pos'] == pos
           and r['neg'] == neg and r['verdict'] == v, str(r)[:200])
        c1 = st.mean(float(sfc[(ds, s)][m]) - float(R['s10'][(ds, s)][m]) for ds in DSS for s in SEEDS)
        ok(f's1 C1 {m} mean = hand calculation ({c1:+.6f})',
           abs(J['decisions']['C1 Spikformer(DE): NSMT caps - cap 10 (report only)'][m]['mean_d'] - c1) < 1e-9)
    r = J['decisions'][S1]['aucpr']
    ok('s1 S1 AUC-PR pairs on MSL / SMAP / PSM are +0.02', all(abs(r['per_dataset'][ds] - 0.02) < 2e-6 for ds in ('MSL', 'SMAP', 'PSM')))
    md = open(os.path.join(root, 'anomaly_detection', 'results', 'flif-v1-ad-sfdecap-summary.md')).read()
    ok('s1 summary written (verdict table, gate line)', '## verdicts' in md and 'Reproduction gates: PASS' in md)
    # n1
    root, R = plant(a.tmp, ns_auc=lambda i: 0.02, ns_rho=lambda i: 1.5)
    p, J = summ(root, '--part', 'nsaux')
    J = J['flif-v1-ad-nsaux']
    ok('n1 runs', p.returncode == 0 and J is not None, (p.stdout + p.stderr)[-400:])
    r = J['decisions'][N1]['aucpr']
    ok('n1 N1 AUC-PR better +0.02, 6 / 0, bar pass', r['verdict'] == 'better' and abs(r['mean_d'] - 0.02) < 2e-6 and r['pos'] == 6
       and r['bar'] == 'pass', str(r)[:200])
    n2 = st.mean(float(R['ns'][k]['aucpr']) - float(R['pop'][k]['aucpr']) for k in [(ds, s) for ds in DS2 for s in SEEDS])
    ok(f'n1 N2 AUC-PR mean = hand calculation ({n2:+.6f})', abs(J['decisions'][N2]['aucpr']['mean_d'] - n2) < 1e-9)
    f = J['firing'][F1]
    ok('n1 F1 rho_neo higher, G 1.5, 6 / 0', f['rho_neo']['reading'] == 'higher' and abs(f['rho_neo']['geo_ratio'] - 1.5) < 1e-6
       and f['rho_neo']['up'] == 6, str(f['rho_neo'])[:200])
    ok('n1 F1 rho_hippo no clear change, G 1.0', f['rho_hippo']['reading'] == 'no clear change' and abs(f['rho_hippo']['geo_ratio'] - 1) < 1e-9)
    md = open(os.path.join(root, 'anomaly_detection', 'results', 'flif-v1-ad-nsaux-summary.md')).read()
    ok('n1 summary has the per-layer tables and a Neocortex layer row', '### per-layer firing rate, SMD' in md and 'neo:time_block.Mem.0' in md)
    # n2 - n4
    root, _ = plant(a.tmp, ns_rho=lambda i: 1.5 if i < 3 else 1.0)
    r = summ(root, '--part', 'nsaux')[1]['flif-v1-ad-nsaux']['firing'][F1]['rho_neo']
    ok('n2 x1.5 in 3, x1.0 in 3: no clear change (3 < 4)', r['reading'] == 'no clear change' and abs(r['geo_ratio'] - math.sqrt(1.5)) < 1e-6
       and r['up'] == 3, str(r)[:160])
    root, _ = plant(a.tmp, ns_rho=lambda i: 0.7)
    r = summ(root, '--part', 'nsaux')[1]['flif-v1-ad-nsaux']['firing'][F1]['rho_neo']
    ok('n3 x0.7: lower', r['reading'] == 'lower' and abs(r['geo_ratio'] - 0.7) < 1e-6)
    root, _ = plant(a.tmp, ns_rho=lambda i: 1.25 if i < 4 else 0.9)
    r = summ(root, '--part', 'nsaux')[1]['flif-v1-ad-nsaux']['firing'][F1]['rho_neo']
    g = math.exp((4 * math.log(1.25) + 2 * math.log(0.9)) / 6)
    ok(f'n4 x1.25 in 4, x0.9 in 2: G {g:.3f} < 1.2 -> no clear change', r['reading'] == 'no clear change' and abs(r['geo_ratio'] - g) < 1e-6)
    # g1
    root, _ = plant(a.tmp)
    p, _ = summ(root, '--gate-only')
    ok('g1 gate-only passes', p.returncode == 0 and 'GATE PASS' in p.stdout, p.stdout[-200:] + p.stderr[-200:])

    # x: stop cases
    def case(name, mutate, want, part='nsaux'):
        root, _ = plant(a.tmp, mutate=mutate)
        p, J = summ(root, '--part', part)
        name_js = 'flif-v1-ad-nsaux' if part == 'nsaux' else 'flif-v1-ad-sfdecap'
        ok(f'x {name}', p.returncode != 0 and J[name_js] is None and want in (p.stdout + p.stderr),
           (p.stdout + p.stderr).strip().splitlines()[-1][:200] if (p.stdout + p.stderr).strip() else '')

    def rowf(suite, i, **kw):
        def m(S, root):
            S[suite][i] = setf(S[suite][i], **kw)
        return m

    def gate_alias(S, root):
        st_dir = [d for d in stored('flif-v1-ad') if (d['ds'], d['cond'], d['seed']) == ('SMD', BASE, '42')][0]['dir']
        lk = os.path.join(root, 'anomaly_detection', 'log', 'flif-v1-ad-nsaux-repro', 'SMD', '261209', 'alias+rd_pop_lif_memd_ep10_pt3+seed42+x')
        os.makedirs(os.path.dirname(lk), exist_ok=True)
        os.symlink(os.path.dirname(st_dir), lk)
        S['flif-v1-ad-nsaux-repro'][0] = setf(S['flif-v1-ad-nsaux-repro'][0], dir=os.path.join(lk, os.path.basename(st_dir)))

    def symlink_ns(S, root):
        d0 = S['flif-v1-ad-nsaux'][0]['dir']
        lk = d0 + '_lnk_nromemd_wdx'
        os.symlink(d0, lk)
        S['flif-v1-ad-nsaux'][0] = setf(S['flif-v1-ad-nsaux'][0], dir=lk)

    def same_dir(S, root):
        S['flif-v1-ad-nsaux'][1] = setf(S['flif-v1-ad-nsaux'][1], seed='42')

    def rm_csv(S, root):
        os.remove(os.path.join(S['flif-v1-ad-nsaux'][2]['dir'], 'log', 'neuron_energy.csv'))

    def rm_dir(S, root):
        shutil.rmtree(S['flif-v1-ad-nsaux'][4]['dir'])

    def no_auxcap(S, root):
        del S['flif-v1-ad-auxcap']

    def skip_ss(S, root):
        S['flif-v1-ad-sfdecap'].append('SKIP(rc=1, no result) ds=MSL cond=spkall_lif seed=42 out=x')

    def drop_kr(S, root):
        d = dict(S['flif-v1-ad-nsaux'][3]); del d['kr']; S['flif-v1-ad-nsaux'][3] = d

    case('gate pop field differs', rowf('flif-v1-ad-nsaux-repro', 0, aucpr='0.5'), 'reproduction gate rd_pop_lif_memd: 1 fields differ')
    case('gate Spikformer(DE) field differs', rowf('flif-v1-ad-nsaux-repro', 1, pa_f1='0.5'), 'reproduction gate spkall_lif: 1 fields differ')
    case('gate one row', lambda S, r: S['flif-v1-ad-nsaux-repro'].pop(), 'rows (want 2)')
    case('gate folder is an alias of the stored folder', gate_alias, 'symbolic link')
    case('gate sha differs between rows', rowf('flif-v1-ad-nsaux-repro', 1, sha='zzz9999'), 'code shas')
    case('Spikformer(DE) SKIP line', skip_ss, 'SKIP line', part='sfde')
    case('Spikformer(DE) duplicate row', lambda S, r: S['flif-v1-ad-sfdecap'].append(S['flif-v1-ad-sfdecap'][0]), 'duplicate row', part='sfde')
    case('Spikformer(DE) missing row', lambda S, r: S['flif-v1-ad-sfdecap'].pop(), 'missing', part='sfde')
    case('Spikformer(DE) SMAP epochs 100', rowf('flif-v1-ad-sfdecap', 3, epochs='100'), "'epochs': '100'", part='sfde')
    case('Spikformer(DE) sha differs from the gates', lambda S, r: [S['flif-v1-ad-sfdecap'].__setitem__(i, setf(x, sha='zzz9999'))
                                                                 for i, x in enumerate(S['flif-v1-ad-sfdecap'])], 'code shas differ', part='sfde')
    case('Spikformer(DE) reliance 1', rowf('flif-v1-ad-sfdecap', 0, reliance='1'), "'reliance': '1'", part='sfde')
    case('Spikformer(DE) row with rho_neo', rowf('flif-v1-ad-sfdecap', 0, rho_neo='0.1'), 'Neocortex firing rate', part='sfde')
    case('Spikformer(DE) AUC-PR not finite', rowf('flif-v1-ad-sfdecap', 2, aucpr='nan'), 'not finite', part='sfde')
    case('NSMT aux wrong alpha', rowf('flif-v1-ad-nsaux', 3, nsa='0.2'), 'want NSMT')
    case('NSMT aux without kr', drop_kr, 'want NSMT')
    case('NSMT aux with hwd', lambda S, r: S['flif-v1-ad-nsaux'].__setitem__(0, setf(S['flif-v1-ad-nsaux'][0], _before_sha={'hwd': '10'})),
         'hwd / hdrop')
    def no_kr(S, root):
        p = os.path.join(root, 'anomaly_detection', 'log', 'flif-v1-ad-nsaux', 'SMD', '261209',
                         '261209+rd_pop_lif_memd_nsaux_ep100_pt3+seed42+model+myModel+keep_ratio+0.15+epoch+100', 'seed42_rec0_nromemd_wdx')
        os.makedirs(p)
        S['flif-v1-ad-nsaux'][0] = setf(S['flif-v1-ad-nsaux'][0], dir=p)

    case('NSMT aux folder without its keep_ratio', no_kr, 'without keep_ratio')
    case('NSMT aux folder missing', rm_dir, 'missing on disk')
    case('NSMT aux folder symbolic link', symlink_ns, 'symbolic link')
    case('NSMT aux duplicate (dataset, seed)', same_dir, 'duplicate row')
    case('NSMT aux rho_neo not finite', rowf('flif-v1-ad-nsaux', 1, rho_neo='nan'), 'not finite')
    case('NSMT aux rho_neo 0', rowf('flif-v1-ad-nsaux', 1, rho_neo='0'), 'not > 0')
    case('NSMT aux epochs 10', rowf('flif-v1-ad-nsaux', 0, epochs='10'), "'epochs': '10'")
    case('NSMT aux wrong cond', rowf('flif-v1-ad-nsaux', 0, cond=BASE), 'unexpected row')
    case('neuron_energy.csv missing', rm_csv, 'neuron_energy.csv')
    case('accumulation-aux suite missing', no_auxcap, 'flif-v1-ad-auxcap/raw.txt missing')
    case('row without the NSMT aux carries nsa', rowf('flif-v1-ad-auxcap', 0, _before_sha={'nsa': '0.9'}), 'nsa')
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_adnsaux.py'), '--root', plant(a.tmp)[0]], capture_output=True, text=True)
    ok('x no --part stops', p.returncode != 0 and '--part' in (p.stdout + p.stderr))
    print(f'ALL PASS {N[0]}')


if __name__ == '__main__':
    main()
