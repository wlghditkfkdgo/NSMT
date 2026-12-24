"""MODI 2026-12-24 (qa33 / E35): tests of summarize_qa33.py (the joint part-A table; nothing trained; CPU, seconds). Both task decisions
are produced by the real task judges on planted rows (stored rows = the committed raw.txt files; the code / gate / artifact / weight
checks stubbed so that the decisions carry registered labels), then:
  1. the joint entries th1_joint / split_joint for every wording (both tasks, one task (<name>), neither; withheld counts as not supported,
     the supported and withheld counts beside, Codex BV);
  2. check_registered: each registration field it requires is broken once (incl. weight list 329 / SHD 168 / MIT-BIH 160, the npz and
     data snapshots, the re-evaluation, the A9 / A10 readings);
  3. same_as_file: equal, changed, missing decision files;
  4. main with the recomputation stubbed: outputs, no overwrite, the registered folder, a decision file that differs;
  5. the recomputation itself on this unregistered state stops (SHD and MIT-BIH judge stops are both turned into a joint STOP), and the
     registered judge calls (SHD npz link, MIT-BIH --data snapshot / --reeval json);
  6. prediction scoring (Codex BV Q5): the transcribed table = predictions_qa33.md, the registered sha256, every category on the planted
     decisions (expectations from the planted offsets / stored rows), and each not-scored path (withheld verdict, a range end within the
     rounding bound, energy corners, rho tie, withheld cost label), PK2 note, PK3 low activity, the denominators.
usage (classification folder): python test_summarize_qa33.py
"""
import contextlib
import copy
import io
import json
import os
import shutil
import sys
import tempfile
from decimal import Decimal as Dc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa33 as JJ  # noqa: E402
import summarize_qa33_mitbih as JM  # noqa: E402
import summarize_qa33_shd as JS  # noqa: E402

SHA = 'abcdef123'
S5 = ('42', '7', '2026', '123', '1024')
FAILS, NPASS = [], [0]
TMP = tempfile.mkdtemp(prefix='qa33j_test_')


def ok(name, cond, msg=''):
    if cond:
        NPASS[0] += 1
    else:
        print(f'FAIL {name}  {msg}')
        FAILS.append(name)


def stops(fn, *a, **k):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a, **k)
    except JJ.Stop as e:
        return str(e) or 'stop'
    return None


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def parse(ln):
    return dict(x.split('=', 1) for x in ln.split()[1:])


def fmt(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items() if not k.startswith('_'))


# ---------------------------------------------------------------- SHD decision (planted rows, S1 of test_summarize_qa33_shd.py)
SX = {'F1': ('F', '0', '1', None, 300544, 390144, '18.1786'), 'F2': ('F', '0', '2', None, 300544, 390144, '27.2947'),
      'D1': ('D', '0', '1', None, 192256, 192256, '9.1418'), 'D2': ('D', '0', '2', None, 192256, 192256, '18.2835'),
      'Fb': ('F', '1', None, None, 302136, 391736, '45.5270'), 'Db': ('D', '1', None, None, 193848, 193848, '36.5670'),
      'Fc': ('F', '0', None, '1', 300544, 390144, '45.5270'), 'Dc': ('D', '0', None, '1', 192256, 192256, '36.5670')}
STO = {(parse(ln)['cond'], parse(ln)['seed']): parse(ln) for ln in open(os.path.join(HERE, 'results', 'flif-v1-shd-qa30', 'raw.txt'))}


def kc(d, f='acc', n=2264):
    return round(float(d[f]) * n)


def plant_shd(c, s, k):
    fam, pe, ht, cz, pu, p, mac = SX[c]
    t = STO[(fam, s)]
    d = {}
    for kk, v in t.items():
        d[kk] = v
        if kk == 'pe':
            if ht:
                d['hippo_T'] = ht
            if cz:
                d['causal'] = cz
    ac = Dc(t['AC_op_M'])
    syn = Dc('0.9') * ac + Dc('4.6') * Dc(mac)
    d.update(pe=pe, params=str(p), params_used=str(pu), params_M=f'{p / 1e6:.6f}', MAC_op_M=mac,
             total_op_M=f"{Dc(t['total_op_M']) - Dc(t['MAC_op_M']) + Dc(mac):.4f}", syn_energy_uJ=f'{syn:.6f}', acc=f'{k / 2264:.6f}',
             acc_unseen45=f"{(kc(t, 'acc_unseen45', 1840) + k - kc(t)) / 1840:.6f}", sha=SHA, dir=f'/x/{c}/{s}')
    for kk in ('fft', 'direct'):
        d[f'total_{kk}_uJ'] = f"{syn + Dc(t[f'neuron_model_{kk}_uJ']):.6f}"
    return d


S1 = {'F1': ('F', -20), 'F2': ('F', -2), 'D1': ('D', -2), 'D2': ('D', 0), 'Fb': ('D', 15), 'Db': ('D', 0), 'Fc': ('F', 0), 'Dc': ('F', 0)}
SHD_RAW = os.path.join(TMP, 'shd_raw.txt')
with open(SHD_RAW, 'w') as f:
    for c, (b, off) in S1.items():
        for s in S5:
            f.write(fmt(plant_shd(c, s, kc(STO[(b, s)]) + off)) + '\n')


def shd_decision():
    save = (JS.registered_code, JS.gate, JS.load_test, JS.artifacts, JS.weights_check)
    JS.registered_code = lambda sha: True
    JS.gate = lambda raw_, ref, sha, glr=None, npz=None: dict(rows=2, fields=35, dirs={'gateF': '/g/F', 'gateD': '/g/D'},
                                                             artifacts={'gateF': dict(dir='/g/F', files={}), 'gateD': dict(dir='/g/D', files={})})
    JS.load_test = lambda npz: (None, None)
    JS.artifacts = lambda N, y, sub, lr: ({k: dict(spk4=0.5, spk5=0.5, attn=dict(qk_adds=1.0, av_adds=1.0, attn_uJ=1.8e-6), rho_k_test=0.1)
                                           for k in N}, {f'{c} seed {s}': dict(dir=d['dir'], files={}) for (c, s), d in N.items()})
    JS.weights_check = lambda path, runs, root: dict(files=329, shd_files=168, sha256='0' * 64)
    try:
        a = JS.parse_args(['--raw', SHD_RAW, '--sha', SHA, '--npz', 'n', '--log_root', '/x/log/flif-v1-shd-qa33', '--gate_raw', 'g',
                           '--weights', 'w'])
        return quiet(JS.build, a)[0]
    finally:
        JS.registered_code, JS.gate, JS.load_test, JS.artifacts, JS.weights_check = save


# ---------------------------------------------------------------- MIT-BIH decision (planted rows, P2 of test_summarize_qa33_mitbih.py)
MX = {'F1': ('rd_pop_lif_memd', '1', 'F', ''), 'F2': ('rd_pop_lif_memd', '2', 'F', ''), 'D1': ('spkall_lif', '1', 'D', ''),
      'D2': ('spkall_lif', '2', 'D', ''), 'Km': ('rd_pop_lif_memd_nkm', None, 'F', '_nkm'), 'Kms': ('rd_pop_lif_memd_nkms', None, 'F', '_nkms'),
      'F4': ('rd_pop_lif_memd', None, 'F', ''), 'D4': ('spkall_lif', None, 'D', '')}
MSTO = {}
for suite, cond, seeds in (('flif-v1-mitbih-rd', 'rd_pop_lif_memd', S5[:3]), ('flif-v1-mitbih-qa15t', 'rd_pop_lif_memd', S5[3:]),
                           ('flif-v1-mitbih-r1', 'spkall_lif', S5[:3]), ('flif-v1-mitbih-qa15t', 'spkall_lif', S5[3:])):
    for ln in open(os.path.join(HERE, 'results', suite, 'raw.txt')):
        d = parse(ln) if ln.strip() else {}
        if d.get('cond') == cond and d.get('seed') in seeds and d.get('pe') == '0' and d.get('val') == '0' and 'patch' not in d:
            MSTO[('F4' if cond.startswith('rd') else 'D4', d['seed'])] = d
MCLS, MLOG = os.path.join(TMP, 'm', 'results'), os.path.join(TMP, 'm', 'log')


def mdir(suite, key, s):
    cond, ht, fam, nk = MX[key]
    run = (f"261224+{cond}_lr0.01_v0_wdx{'_ht' + ht if ht else ''}+seed{s}+model+myModel+keep_ratio+0.15+patch_size+32+time_num_layers+2"
           f"+embed_dim+384+num_heads+8+alpha+{'0.0' if fam == 'F' else '0.1'}+mlp_ratios+1.0+epoch+30+lr+0.01+gating+attn")
    base = (f'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT{ht or 4}_nope_xaquery_ng1{nk}_nresms_nalif_psi0.5_nromemd_wdx' if fam == 'F'
            else f'seed{s}_rec0_tau2.0_wmfull_ssaT{ht or 4}_nope_nalif_wdx')
    return os.path.join(MLOG, suite, 'MITBIH', '261224', run, base)


P2 = {'F1': ('F4', '-0.001', '2.50'), 'F2': ('F4', '-0.002', '4.00'), 'D1': ('D4', '-0.008', '1.40'), 'D2': ('D4', '0', '3.00'),
      'Km': ('F4', '0.001', '13.60'), 'Kms': ('F4', '-0.006', '13.31')}
for suite in ('flif-v1-mitbih-rd', 'flif-v1-mitbih-r1', 'flif-v1-mitbih-qa15t'):
    os.makedirs(os.path.join(MCLS, suite))
    shutil.copy(os.path.join(HERE, 'results', suite, 'raw.txt'), os.path.join(MCLS, suite, 'raw.txt'))
os.makedirs(os.path.join(MCLS, JM.GM))
os.makedirs(os.path.join(MCLS, JM.ST))
with open(os.path.join(MCLS, JM.GM, 'raw.txt'), 'w') as f:
    for c in ('F4', 'D4'):
        f.write(fmt(dict(MSTO[(c, '42')], time_s='999', sha=SHA, dir=mdir(JM.GM, c, '42'))) + '\n')
with open(os.path.join(MCLS, JM.ST, 'raw.txt'), 'w') as f:
    for key, (b, off, e) in P2.items():
        cond, ht, fam, _ = MX[key]
        for s in S5:
            d = {}
            for k, v in MSTO[(b if fam == 'F' else 'D4', s)].items():
                d[k] = v
                if k == 'wdx' and ht:
                    d['ht'] = ht
            t = MSTO[(b if fam == 'F' else 'D4', s)]
            f1 = f"{Dc(MSTO[(b, s)]['f1']) + Dc(off):.6f}"
            d.update(cond=cond, seed=s, sha=SHA, time_s='2500', f1=f1, syn_energy_uJ=e, dir=mdir(JM.ST, key, s))
            # row arithmetic (Codex BV P1-2): the f1 change on f1_3 (x 5), totals = neuron + the planted syn energy
            d['f1_3'] = f"{Dc(t['f1_3']) + 5 * (Dc(f1) - Dc(t['f1'])):.6f}"
            for kk in ('fft', 'direct'):
                d[f'total_{kk}_uJ'] = f"{Dc(t[f'neuron_model_{kk}_uJ']) + Dc(e):.6f}"
            f.write(fmt(d) + '\n')


def mit_decision():
    save = (JM.registered_code, JM.run_check, JM.weights_check, JM.data_check, JM.reeval_check)
    JM.registered_code = lambda sha: True
    JM.run_check = lambda d, key, s, root, epoch=None: dict(
        mac=JM.MAC_REG[JM.GATES[key][0] if key in JM.GATES else key], ac='1.00', k_fire_test=None if key == 'Km' else 0.05, rho={},
        files={f_: 'h' for f_ in JM.RUN_FILES}, dir=d['dir'], result={k_: d[k_] for k_ in ('f1', 'overall_acc')})
    JM.weights_check = lambda path, runs, root: (dict(files=329, mit_files=5 * len(runs), sha256='0' * 64), {})
    JM.data_check = lambda p: dict(path=p, csv_sha256=dict(JJ.REG.MIT_CSV_SHA), read_only=True)

    def rv(path, runs, L, sha, root):
        for r in runs.values():
            r['k_fire_reeval'] = r['k_fire_test']
        return dict(sha256='0' * 64, runs=len(runs), max_dev=dict(f1=0., f1_cls=0., rho=0.))
    JM.reeval_check = rv
    try:
        return quiet(JM.build, MCLS, SHA, check_code=True, check_art=True, weights='w', log=MLOG, data=JJ.REG.MIT_DATA, reeval='r')[0]
    finally:
        JM.registered_code, JM.run_check, JM.weights_check, JM.data_check, JM.reeval_check = save


s0, m0 = shd_decision(), mit_decision()
ok('planted SHD decision registered', s0['registered_reading'] is True, s0['registration'])
ok('planted MIT-BIH decision registered', m0['registered_reading'] is True, m0['registration'])
ok('planted SHD A labels', [s0['labels'][k]['result'] for k in JJ.A_LABELS] == ['shown', 'not supported (accuracy)', 'supported', 'against'],
   [s0['labels'][k]['result'] for k in JJ.A_LABELS])
ok('planted MIT-BIH A labels', [m0['labels'][k]['result'] for k in JJ.A_LABELS] == ['not shown', 'supported', 'supported', 'supported'],
   [m0['labels'][k]['result'] for k in JJ.A_LABELS])

# ============================================================== 1. joint entries
o, L = JJ.joint(s0, m0, SHA)
ok('th1_joint one task (MIT-BIH)', o['th1_joint']['result'] == 'one task (MIT-BIH)', o['th1_joint'])
ok('split_joint one task (MIT-BIH)', o['split_joint']['result'] == 'one task (MIT-BIH)', o['split_joint'])
ok('table', o['a_labels']['SHD']['th2_cost_label']['result'] == 'supported' and o['a_readings']['MIT-BIH']['A7'] == 'shown'
   and o['a_verdicts']['SHD']['A1'] == 'better')
ok('table: A9 / A10 readings of both tasks', all(set(o[k][t]) == set(JJ.A_CMP) and {'A9', 'A10'} <= set(o[k][t])
                                                 for k in ('a_readings', 'a_verdicts') for t in JJ.TASKS))
ok('summary readings table has A9 / A10', any(x.startswith('| task | A1 |') and '| A9 | A10 |' in x for x in L))
ok('joint counts beside th1_joint', o['th1_joint']['supported'] == 1 and o['th1_joint']['withheld'] == 0
   and 'supported 1 / 2, withheld 0 / 2' in o['th1_joint']['text'], o['th1_joint'])
ok('other labels shown, not combined', set(o['other_labels']['SHD']) == {'bias_label', 'causal_label'}
   and set(o['other_labels']['MIT-BIH']) == {'cost_label', 'key_label', 'reference_label'})
ok('summary lines', L[2].startswith('- th1_joint: **one task (MIT-BIH)**') and any(x.startswith('| SHD | shown |') for x in L), L[:4])
for rs, rm, want in (('supported', 'supported', 'both tasks'), ('supported', 'withheld (cost)', 'one task (SHD)'),
                     ('withheld (rounding boundary)', 'supported', 'one task (MIT-BIH)'), ('not supported (cost)', 'withheld (MAC count)', 'neither'),
                     ('withheld', 'not shown', 'neither')):
    r = JJ.joint_of({'SHD': rs, 'MIT-BIH': rm}, 'x')
    ok(f'joint_of {rs} / {rm} -> {want}', r['result'] == want and f'SHD {rs}' in r['text'] and 'no new verdict' in r['text'], r)
    ns, nw = [rs, rm].count('supported'), sum(x.startswith('withheld') for x in (rs, rm))
    ok(f'joint_of {rs} / {rm}: supported {ns}, withheld {nw} beside', r['supported'] == ns and r['withheld'] == nw
       and f'supported {ns} / 2, withheld {nw} / 2' in r['text'], r)
r = JJ.joint_of({'SHD': 'withheld (rounding boundary)', 'MIT-BIH': 'withheld (MAC count)'}, 'x')
ok("joint_of: 'neither' with two withheld tasks names them", r['result'] == 'neither' and r['supported'] == 0 and r['withheld'] == 2
   and 'supported 0 / 2, withheld 2 / 2: SHD, MIT-BIH' in r['text'], r)
r = JJ.joint_of({'SHD': 'not supported (accuracy)', 'MIT-BIH': 'against'}, 'x')
ok("joint_of: 'neither' without withheld", r['result'] == 'neither' and r['withheld'] == 0 and 'withheld 0 / 2)' in r['text'], r)

# ============================================================== 2. check_registered
ok('check_registered pass', stops(JJ.check_registered, s0, m0, SHA) is None)


def broken(which, fn):
    s, m = copy.deepcopy(s0), copy.deepcopy(m0)
    fn(s if which == 'SHD' else m)
    return stops(JJ.check_registered, s, m, SHA) is not None


CASES = [
    ('SHD', 'sha', lambda o: o.update(sha='1234567')), ('MIT-BIH', 'sha', lambda o: o.update(sha='1234567')),
    ('SHD', 'task', lambda o: o.update(task='MIT-BIH')), ('MIT-BIH', 'not registered', lambda o: o.update(registered_reading=False)),
    ('SHD', 'registration.registered', lambda o: o['registration'].update(registered=False)),
    ('MIT-BIH', 'tag', lambda o: o['registration'].update(tag='x')),
    ('SHD', 'weight files 232 (the pre-BV count)', lambda o: o['registration']['weights'].update(files=232)),
    ('MIT-BIH', 'weight files 328', lambda o: o['registration']['weights'].update(files=328)),
    ('SHD', 'SHD weight files 167', lambda o: o['registration']['weights'].update(shd_files=167)),
    ('SHD', 'npz sha256 not the snapshot', lambda o: o['registration'].update(npz_sha256='0' * 64)),
    ('SHD', 'npz sha256 missing', lambda o: o['registration'].update(npz_sha256=None)),
    ('SHD', 'A10 missing', lambda o: (o['verdicts'].pop('A10'), o['readings'].pop('A10'))),
    ('MIT-BIH', 'A9 missing', lambda o: (o['verdicts'].pop('A9'), o['readings'].pop('A9'))),
    ('MIT-BIH', 'no data snapshot', lambda o: o['registration'].update(data=None)),
    ('MIT-BIH', 'data = the main checkout path', lambda o: o['registration']['data'].update(path='/home/x/dataset/mitbih')),
    ('MIT-BIH', 'data csv sha256 differs', lambda o: o['registration']['data'].update(csv_sha256={})),
    ('MIT-BIH', 'data not read-only', lambda o: o['registration']['data'].update(read_only=False)),
    ('MIT-BIH', 'no re-evaluation', lambda o: o['registration'].update(reeval=None)),
    ('MIT-BIH', 're-evaluation of 31 runs', lambda o: o['registration']['reeval'].update(runs=31)),
    ('MIT-BIH', 're-evaluation sha256 not hex', lambda o: o['registration']['reeval'].update(sha256='x')),
    ('MIT-BIH', 'no weights', lambda o: o['registration'].update(weights=None)),
    ('SHD', 'a comparison missing', lambda o: o['verdicts'].pop('C5')), ('MIT-BIH', 'a reading missing', lambda o: o['readings'].pop('H3')),
    ('SHD', 'a label missing', lambda o: o['labels'].pop('causal_label')),
    ('MIT-BIH', 'a label without result', lambda o: o['labels'].update(rep_label=dict(result='none (not a registered reading)'))),
    ('SHD', 'gate not passed', lambda o: o['registration'].update(gate_passed=False)),
    ('SHD', 'gate rows 1', lambda o: o['registration']['gate'].update(rows=1)),
    ('SHD', 'rows 39', lambda o: o['registration'].update(rows=39)), ('SHD', 'artifacts 0', lambda o: o['registration'].update(artifacts=0)),
    ('SHD', 'no code check', lambda o: o['registration'].update(code_checked='no (--no-code-check)')),
    ('MIT-BIH', 'code not checked', lambda o: o['registration'].update(code_checked=False)),
    ('MIT-BIH', 'artifacts not checked', lambda o: o['registration'].update(artifacts_checked=False)),
    ('MIT-BIH', 'gate rows 1', lambda o: o['registration'].update(gate_rows=1)),
    ('MIT-BIH', 'rows 29', lambda o: o['registration'].update(rows=29)), ('MIT-BIH', 'artifacts 31', lambda o: o['registration'].update(artifacts=31)),
    ('MIT-BIH', 'MIT-BIH weight files 64 (the pre-BV count)', lambda o: o['registration']['weights'].update(mit_files=64)),
]
for which, name, fn in CASES:
    ok(f'check_registered stops: {which} {name}', broken(which, fn))
ok('joint stops on an unregistered decision', stops(JJ.joint, dict(s0, registered_reading=False), m0, SHA) is not None)

# ============================================================== 3. same_as_file
D_S, D_M = os.path.join(TMP, 'dS'), os.path.join(TMP, 'dM')
for p, o_ in ((D_S, s0), (D_M, m0)):
    os.makedirs(p)
    json.dump(o_, open(os.path.join(p, 'decision.json'), 'w'), indent=1, default=str, allow_nan=False)
ok('same_as_file equal (SHD)', stops(JJ.same_as_file, 'SHD', s0, D_S) is None)
ok('same_as_file equal (MIT-BIH)', stops(JJ.same_as_file, 'MIT-BIH', m0, D_M) is None)
s1 = copy.deepcopy(s0)
s1['comparisons']['A1']['mean_d'] += 1e-12
ok('same_as_file: a float differs', stops(JJ.same_as_file, 'SHD', s1, D_S) is not None)
ok('same_as_file: missing file', stops(JJ.same_as_file, 'SHD', s0, os.path.join(TMP, 'none')) is not None)

# ============================================================== 4. main with the recomputation stubbed
REC = JJ.recompute
JJ.recompute = lambda sha: (copy.deepcopy(s0), copy.deepcopy(m0))
try:
    out = os.path.join(TMP, 'out')
    ok('main writes', stops(JJ.main, ['--sha', SHA, '--shd', D_S, '--mitbih', D_M, '--out', out]) is None
       and all(os.path.isfile(os.path.join(out, f)) for f in ('joint.json', 'summary.md')))
    jo = json.load(open(os.path.join(out, 'joint.json')))
    ok('joint.json', jo['th1_joint']['result'] == 'one task (MIT-BIH)' and jo['sha'] == SHA and jo['tag'] == JJ.REG.TAG)
    ok('joint.json: predictions scored with the registered file', jo['predictions']['sha256'] == JJ.REG.PRED_SHA
       and len(jo['predictions']['items']) == 39 and jo['predictions']['totals']['verdict']['scored'] == 14)
    ok('summary.md: denominators', 'Denominators: verdict 7 / 14 hit (0 not scored)' in open(os.path.join(out, 'summary.md')).read())
    ok('main: no overwrite', stops(JJ.main, ['--sha', SHA, '--shd', D_S, '--mitbih', D_M, '--out', out]) is not None)
    ok('main: a decision file that differs', stops(JJ.main, ['--sha', SHA, '--shd', D_M, '--mitbih', D_M, '--out', os.path.join(TMP, 'o2')])
       is not None)
    existed = os.path.exists(JJ.REG_OUT)
    ok('main: the registered folder takes the registered task folders only',
       stops(JJ.main, ['--sha', SHA, '--shd', D_S, '--mitbih', D_M]) is not None)
    ok('main: nothing written to the registered folder', os.path.exists(JJ.REG_OUT) == existed)
    ok('main: bad --sha', stops(JJ.main, ['--sha', 'XYZ', '--shd', D_S, '--mitbih', D_M, '--out', os.path.join(TMP, 'o3')]) is not None)
finally:
    JJ.recompute = REC

# ============================================================== 5. the recomputation on this (unregistered) state stops
msg = stops(JJ.recompute, SHA)
ok('recompute: the SHD judge stop becomes a joint STOP', msg is not None and msg.startswith('recomputation (SHD judge)'), msg)
BLD = JS.build
JS.build = lambda a: (s0, None, [])
try:
    msg = stops(JJ.recompute, SHA)
    ok('recompute: the MIT-BIH judge stop becomes a joint STOP', msg is not None and msg.startswith('recomputation (MIT-BIH judge): STOP'), msg)
finally:
    JS.build = BLD
CAP = {}


def jm_build(*a, **k):
    CAP.update(args=a, kw=k)
    return m0, None


BLD, BLDM = JS.build, JM.build
JS.build, JM.build = (lambda a: (s0, None, [])), jm_build
try:
    rs_, rm_ = JJ.recompute(SHA)
    k = CAP['kw']
    ok('recompute: the registered MIT-BIH call (--data snapshot, --reeval json, weight list, log, every check)',
       rm_ is m0 and CAP['args'] == (os.path.join(HERE, 'results'), SHA) and k == dict(
           check_code=True, check_art=True, weights=os.path.join(HERE, 'results', JJ.REG.WEIGHTS), log=os.path.join(HERE, 'log'),
           data=JJ.REG.MIT_DATA, reeval=os.path.join(HERE, 'results', JJ.REG.REEVAL)), CAP)
finally:
    JS.build, JM.build = BLD, BLDM
ok('registered SHD call: npz = the classification dataset link (resolves to the snapshot in the run worktree)',
   JJ.shd_args(SHA)[JJ.shd_args(SHA).index('--npz') + 1] == os.path.join(HERE, 'dataset', 'shd', 'shd_bin10ms_1s.npz'))
ok('registered SHD call = the driver call', JJ.shd_args(SHA)[JJ.shd_args(SHA).index('--weights') + 1] == os.path.join(HERE, 'results', JJ.REG.WEIGHTS)
   and os.path.basename(os.path.dirname(JJ.shd_args(SHA)[1])) == JJ.REG.SHD_MAIN)

# ============================================================== 6. prediction scoring (Codex BV Q5)
from fractions import Fraction as Fr  # noqa: E402
import hashlib  # noqa: E402
import re  # noqa: E402

PF = os.path.join(HERE, JJ.REG.PRED_FILE)
ok('predictions file: the registered sha256', hashlib.sha256(open(PF, 'rb').read()).hexdigest() == JJ.REG.PRED_SHA == JJ.pred_file())
ROWS = {}
for ln in open(PF, encoding='utf-8'):
    m_ = re.match(r'\| (P[ABCK]\d) \|(.*)$', ln)
    if m_:
        ROWS[m_.group(1)] = [x.strip() for x in m_.group(2).split('|')]
ok('predictions file: 16 IDs', sorted(ROWS) == sorted(list(JJ.PRED_CMP) + ['PA6', 'PA7', 'PK3']), sorted(ROWS))


def nums(t):
    return [Fr(x) for x in re.findall(r'[-+]?\d+(?:\.\d+)?', t.replace('\u2212', '-'))]


for pid, parts in JJ.PRED_CMP.items():
    cmp_, verdict, rng = ROWS[pid][0], ROWS[pid][1], ROWS[pid][2]
    want = [Fr(x) for t_, g_, ev, rg in parts for x in rg]
    ok(f'transcription {pid}: verdict', all(verdict.startswith(ev) for _, _, ev, _ in parts), (verdict, parts))
    ok(f'transcription {pid}: range', nums(rng) == want, (rng, want))
    ok(f'transcription {pid}: task / comparison', all(g_ in cmp_ and (t_ in (rng if pid == 'PA5' else cmp_)) for t_, g_, _, _ in parts),
       (cmp_, rng))
ok('transcription PA6', all(x in ROWS['PA6'][2] for x in ('MIT-BIH 0.30\u20130.40', 'SHD 0.30\u20130.45', 'D(T1) / D(T4) 0.22\u20130.32'))
   and [(t_, k_, rg) for t_, k_, rg in JJ.PRED_ENERGY] == [('MIT-BIH', 'F1 / F4', ('0.30', '0.40')), ('MIT-BIH', 'D1 / D4', ('0.22', '0.32')),
                                                          ('SHD', 'F1 / F4', ('0.30', '0.45')), ('SHD', 'D1 / D4', ('0.22', '0.32'))], ROWS['PA6'])
ok('transcription PA7 / PK1 / PK3', '40 / 40 RESULT' in ROWS['PA7'][1] and 'T1 < T4' in ROWS['PA7'][1]
   and 'cost label supported' in ROWS['PK1'][1] and ROWS['PK3'][1] == 'pass')

DD = {'SHD': s0, 'MIT-BIH': m0}
IT, TOT = JJ.score(DD)


def get(items, pid, cat, n=0, task=None):
    xs = [i for i in items if i['id'] == pid and i['category'] == cat and (task is None or i['what'].startswith(task))]
    return xs[n]['score'] if n < len(xs) else None


# independent expectations from the planted offsets (SHD S1: counts; MIT-BIH P2: f1) and the stored rows
kF = {s_: kc(STO[('F', s_)]) for s_ in S5}
kD = {s_: kc(STO[('D', s_)]) for s_ in S5}
b4 = Fr(sum(100 * (kD[s_] + 15 - kF[s_]) for s_ in S5), 5 * 2264)
c2 = Fr(sum(100 * (kF[s_] - kD[s_]) for s_ in S5), 5 * 2264)
EXP = {('PA1', 'verdict'): 'hit', ('PA1', 'range'): 'hit',          # MIT-BIH A1 +0.1 (5 / 5), no clear difference
       ('PA2', 'verdict'): 'miss', ('PA2', 'range'): 'hit',         # SHD A1 +20 counts = +0.883 (5 / 5) better
       ('PA3', 'verdict'): 'hit', ('PA3', 'range'): 'hit',          # MIT-BIH A3 +0.8 better
       ('PA4', 'verdict'): 'hit', ('PA4', 'range'): 'hit',          # SHD A3 +2 counts
       ('PB1', 'verdict'): 'hit', ('PB1', 'range'): 'miss',         # SHD B1 +15 counts = +0.663 better, below [2, 6]
       ('PB2', 'verdict'): 'miss', ('PB2', 'range'): 'miss',        # SHD B3 0
       ('PB3', 'verdict'): 'miss' if b4 <= Fr(-1, 2) else 'hit', ('PB3', 'range'): 'hit' if abs(b4) <= Fr(3, 2) else 'miss',
       ('PC1', 'verdict'): 'miss', ('PC1', 'range'): 'miss',        # SHD C1 0
       ('PC2', 'verdict'): 'hit' if c2 >= Fr(1, 2) else 'miss', ('PC2', 'range'): 'hit' if Fr(3, 2) <= c2 <= 6 else 'miss',
       ('PC3', 'verdict'): 'hit', ('PC3', 'range'): 'hit',          # SHD C3 0
       ('PK1', 'verdict'): 'hit', ('PK1', 'range'): 'hit',          # MIT-BIH H1 -0.1
       ('PK2', 'verdict'): 'miss', ('PK2', 'range'): 'miss'}        # MIT-BIH H2 +0.7 better
for (pid, cat), want in EXP.items():
    ok(f'score {pid} {cat} = {want}', get(IT, pid, cat) == want, [i for i in IT if i['id'] == pid])
ok('score PA5 per task: MIT-BIH A7 +0.7 better (miss) / in range; SHD A7 -18 counts worse (miss) / in range',
   [get(IT, 'PA5', 'verdict', 0), get(IT, 'PA5', 'range', 0), get(IT, 'PA5', 'verdict', 1), get(IT, 'PA5', 'range', 1)]
   == ['miss', 'hit', 'miss', 'hit'] and IT[8]['what'].startswith('MIT-BIH A7') and IT[10]['what'].startswith('SHD A7'))
# PA6 from the planted energies
e = {}
for ln in open(SHD_RAW):
    d_ = parse(ln)
    e.setdefault(d_['cond'] + ('1' if d_.get('hippo_T') == '1' else '2' if d_.get('hippo_T') == '2' else 'x'), []).append(Fr(d_['syn_energy_uJ']))
sF = Fr(sum(e['F1'])) / sum(Fr(STO[('F', s_)]['syn_energy_uJ']) for s_ in S5)
sD = Fr(sum(e['D1'])) / sum(Fr(STO[('D', s_)]['syn_energy_uJ']) for s_ in S5)
mF = Fr(5 * Dc('2.50')) / sum(Fr(MSTO[('F4', s_)]['syn_energy_uJ']) for s_ in S5)
mD = Fr(5 * Dc('1.40')) / sum(Fr(MSTO[('D4', s_)]['syn_energy_uJ']) for s_ in S5)
PA6 = [x['score'] for x in IT if x['id'] == 'PA6']
ok('score PA6: four ratios (MIT-BIH F, D; SHD F, D) from the planted condition-mean energies',
   PA6 == ['hit' if Fr('0.30') <= mF <= Fr('0.40') else 'miss', 'hit' if Fr('0.22') <= mD <= Fr('0.32') else 'miss',
           'hit' if Fr('0.30') <= sF <= Fr('0.45') else 'miss', 'hit' if Fr('0.22') <= sD <= Fr('0.32') else 'miss'], (PA6, mF, mD, sF, sD))
ok('score PA7 run 40 / 40', get(IT, 'PA7', 'run') == 'hit')
ok('score PA7 activity: planted rho equal to the stored -> 4 not scored', [x['score'] for x in IT if x['id'] == 'PA7' and x['category'] == 'activity']
   == ['not scored'] * 4)
ok('score PK1 label supported -> hit; PK3 pass -> hit', get(IT, 'PK1', 'label') == 'hit' and get(IT, 'PK3', 'activity') == 'hit')
ok('score totals = the denominators', TOT == dict(verdict=dict(hit=7, miss=7, not_scored=0, scored=14), range=dict(hit=11, miss=7, not_scored=0, scored=18),
                                                 label=dict(hit=1, miss=0, not_scored=0, scored=1), run=dict(hit=1, miss=0, not_scored=0, scored=1),
                                                 activity=dict(hit=1, miss=0, not_scored=4, scored=1)), TOT)
ok('score: 39 items, 16 IDs', len(IT) == 39 and {i['id'] for i in IT} == set(ROWS))


def variant(task, fn):
    D = {'SHD': copy.deepcopy(s0), 'MIT-BIH': copy.deepcopy(m0)}
    fn(D[task])
    return JJ.score(D)[0]


it = variant('MIT-BIH', lambda o: o['verdicts'].update(A3='withheld'))
ok('MIT-BIH withheld verdict -> not scored; its range still scored', get(it, 'PA3', 'verdict') == 'not scored' and get(it, 'PA3', 'range') == 'hit')
it = variant('MIT-BIH', lambda o: o['comparisons']['A1'].update(mean_exact='-3/10'))
ok('MIT-BIH range end within the rounding bound -> not scored', get(it, 'PA1', 'range') == 'not scored')
it = variant('MIT-BIH', lambda o: o['comparisons']['A1'].update(mean_exact='-2999/10000'))
ok('MIT-BIH range inclusive: mean - bound = the range end -> hit', get(it, 'PA1', 'range') == 'hit')
it = variant('MIT-BIH', lambda o: o['comparisons']['A1'].update(mean_exact='-31/100'))
ok('MIT-BIH range clearly outside -> miss', get(it, 'PA1', 'range') == 'miss')
for me, want in (('3/2', 'hit'), ('-3/2', 'hit'), ('151/100', 'miss')):
    it = variant('SHD', lambda o: o['comparisons']['A1'].update(mean_exact=me))
    ok(f'SHD range inclusive (exact counts, no bound): mean {me} -> {want}', get(it, 'PA2', 'range') == want)
it = variant('MIT-BIH', lambda o: o['report_only']['energy_to_twin'].update({'F1 / F4': dict(energy_x=0.4, energy_exact='2/5', corners=[0.4001, 0.3999])}))
ok('PA6: corners on both sides of a range end -> not scored', [x['score'] for x in it if x['id'] == 'PA6'][0] == 'not scored')
it = variant('MIT-BIH', lambda o: o['report_only']['energy_to_twin'].update({'F1 / F4': dict(energy_x=0.4, energy_exact='2/5', corners=[0.395, 0.39])}))
ok('PA6: ratio at the range end (inclusive), corners inside -> hit', [x['score'] for x in it if x['id'] == 'PA6'][0] == 'hit')
for dv, want in ((-0.01, 'hit'), (0.01, 'miss'), (5e-7, 'not scored')):
    it = variant('MIT-BIH', lambda o: o['cells']['F1'].update(rho_hippo_per_seed=[x + dv for x in o['cells']['F4']['rho_hippo_per_seed']]))
    ok(f'PA7 activity MIT-BIH F: rho_hippo(F1) = rho_hippo(F4) {dv:+g} -> {want}',
       [x['score'] for x in it if x['id'] == 'PA7' and x['what'] == 'MIT-BIH mean rho_hippo F1 < F4'] == [want])
for res, want in (('withheld (rounding boundary)', 'not scored'), ('not supported (accuracy)', 'miss'), ('withheld (MAC count)', 'not scored')):
    it = variant('MIT-BIH', lambda o: o['labels']['cost_label'].update(result=res))
    ok(f'PK1 cost label {res} -> {want}', get(it, 'PK1', 'label') == want)
it = variant('MIT-BIH', lambda o: o['labels']['key_label'].update(result='withheld (low activity)'))
ok('PK2: a key_label withheld for low activity is noted beside; the numeric verdict still scored',
   get(it, 'PK2', 'verdict') == 'miss' and 'key_label withheld (low activity)' in [i for i in it if i['id'] == 'PK2'][0]['note'])
for res, want in (('low activity', 'miss'), ('not checked (no artifacts)', 'not scored')):
    it = variant('MIT-BIH', lambda o: o['kms_activity'].update(result=res))
    ok(f'PK3 {res} -> {want}', get(it, 'PK3', 'activity') == want)
SAVEP = JJ.PRED_PATH
try:
    alt = os.path.join(TMP, 'pred.md')
    open(alt, 'wb').write(open(PF, 'rb').read() + b'\n')
    JJ.PRED_PATH = alt
    ok('predictions file changed -> STOP', 'sha256' in (stops(JJ.pred_file) or ''))
    ok('joint stops on a changed predictions file', stops(JJ.joint, s0, m0, SHA) is not None)
    JJ.PRED_PATH = os.path.join(TMP, 'none.md')
    ok('predictions file missing -> STOP', stops(JJ.pred_file) is not None)
finally:
    JJ.PRED_PATH = SAVEP

shutil.rmtree(TMP, ignore_errors=True)
print(f'{NPASS[0]} PASS / {len(FAILS)} FAIL')
sys.exit(1 if FAILS else 0)
