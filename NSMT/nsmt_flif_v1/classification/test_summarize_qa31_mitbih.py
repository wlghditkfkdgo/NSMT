"""MODI 2026-12-23 (qa31 / E33): tests of summarize_qa31_mitbih.py on a fake result tree with planted answers (nothing trained). The
stored rows are the real committed raw.txt files (copied); the gate and the new rows are planted. Every registered reading / label
branch is checked against planted values, and every fail-closed stop is triggered once (rows, run files, config.pt, stored hashes).
The run folder names and parameter counts below are written out independently of summarize_qa31_mitbih.base_name / PARAMS (copied
from the 1-epoch smoke folders scratch-qa31-smoke-e1, seed 42, and the smoke rows).
usage (classification folder): python test_summarize_qa31_mitbih.py
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa31_mitbih as J  # noqa: E402

SHA = 'abcdef123'
REAL_CLS = os.path.join(HERE, 'results')
S5 = ('42', '7', '2026', '123', '1024')
REAL_BASE = {
    'rd_pop_lif_memd': 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx',
    'rd_pop_lif_memd_q0': 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nqf0_nresms_nalif_psi0.5_nromemd_wdx',
    'rd_pop_lif_memd_q1': 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nqf1_nresms_nalif_psi0.5_nromemd_wdx',
    'rd_pop_lif_memd_q2': 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nqf2_nresms_nalif_psi0.5_nromemd_wdx'}
REAL_PARAMS = {'rd_pop_lif_memd': '1083264', 'rd_pop_lif_memd_q0': '1230720', 'rd_pop_lif_memd_q1': '1673088',
               'rd_pop_lif_memd_q2': '1673088'}
QFORM = {'rd_pop_lif_memd': 'none', 'rd_pop_lif_memd_q0': 'soma_proj', 'rd_pop_lif_memd_q1': 'branch_proj',
         'rd_pop_lif_memd_q2': 'branch_proj_lif'}
REAL_RUN = ('261224+{c}_lr0.01_v0_wdx+seed{s}+model+myModel+keep_ratio+0.15+patch_size+32+time_num_layers+2+embed_dim+384+num_heads+8'
            '+alpha+0.0+mlp_ratios+1.0+epoch+30+lr+0.01+gating+attn')
F_STORED = dict(zip(S5, (0.919580, 0.916718, 0.915101, 0.918246, 0.909957)))    # flif-v1-mitbih-rd / -qa15t (written out here)
Q0C, Q1C, Q2C = 'rd_pop_lif_memd_q0', 'rd_pop_lif_memd_q1', 'rd_pop_lif_memd_q2'
EN = {Q0C: 15.30, Q1C: 37.70, Q2C: 37.70}
FAILS, NPASS = [], [0]


def ok(name, cond, msg=''):
    if cond:
        NPASS[0] += 1
    else:
        print(f'FAIL {name}  {msg}')
        FAILS.append(name)


def read(path):
    return [ln.split() for ln in open(path) if ln.strip()]


def fmt(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items())


def stored_row(suite, cond, seed):
    for t in read(os.path.join(REAL_CLS, suite, 'raw.txt')):
        d = dict(x.split('=', 1) for x in t[1:])
        if d.get('cond') == cond and d.get('seed') == seed and d.get('val') == '0' and d.get('pe') == '0' and 'patch' not in d:
            return d
    raise SystemExit(f'no stored row {suite} {cond} {seed}')


def new_row(cls, suite, cond, seed, f1, energy, tmpl):
    d = dict(tmpl)
    d.update(cond=cond, seed=seed, sha=SHA, time_s='2500', params=REAL_PARAMS[cond])
    d['f1'] = f'{f1:.6f}'
    d['syn_energy_uJ'] = f'{energy:.2f}'
    d['dir'] = os.path.normpath(os.path.join(os.path.abspath(cls), '..', 'log', suite, 'MITBIH', '261224', REAL_RUN.format(c=cond, s=seed),
                                             REAL_BASE[cond].format(s=seed)))
    return d


FR_HEAD = ('shuffle_replay, loss, overall_acc, average_acc, f1, precision, sensitivity, total_op, ACop, MACop, capacity, firing_rate, '
           'energy, acc0, acc1, acc2, acc3, acc4, f1_0, f1_1, f1_2, f1_3, f1_4, neuron_lif_uJ, neuron_model_fft_uJ, '
           'neuron_model_direct_uJ, total_fft_uJ, total_direct_uJ, rho_neo, rho_hippo, n_spiking_layers, kappa, n_test')
BL_HEAD = 'epoch,train_loss,train_ce,train_mse,val_loss,val_ce,val_mse,val_tot_acc,val_acc,val_f1,val_pre'


def weights(cond, share=None):
    import torch
    sd = {'encoding.emb_linear.weight': torch.zeros(384, 32)}
    if cond != J.POP:
        n = 384 if cond == Q0C else 1536
        W = torch.ones(384, n, dtype=torch.float64)
        if share and n == 1536:
            for j, v in enumerate(share):
                W[:, j * 384:(j + 1) * 384] = v ** 0.5
        sd['data_block.0.ssa.q_linear.weight'] = W.float()
    if cond == Q2C:
        sd['data_block.0.ssa.q_lif.neuron.tau'] = torch.tensor(2.0); sd['data_block.0.ssa.q_lif.neuron.b'] = torch.tensor(1.0)
    return sd


def sig(sd):                                               # hand copy of the signature formula (the fixture's own models)
    import hashlib
    return hashlib.sha256('\n'.join(k + ':' + str(tuple(v.shape)) + ':' + str(v.dtype) for k, v in sorted(sd.items())).encode()).hexdigest()


REAL_KEYSIG = dict(J.KEYSIG)
J.KEYSIG = {c: sig(weights(c)) for c in (J.POP, Q0C, Q1C, Q2C)}


def materialize(d, cond, seed, epochs=30, cfg_mut=None, fr_mut=None, share=None, wmut=None):
    """the run folder of a planted row: model_state/{config.pt, best+model.pt}, log/{best_log_0.csv, final+result.csv}"""
    import torch
    ms, lg = os.path.join(d['dir'], 'model_state'), os.path.join(d['dir'], 'log')
    os.makedirs(ms)
    os.makedirs(lg)
    m = json.load(open(J.MANIFEST))
    c = {k: (torch.device(v['__device__']) if isinstance(v, dict) and '__device__' in v else v) for k, v in m['base'].items()}
    c.update(seed=int(seed), neo_qform=QFORM[cond], date=d['dir'].split('/')[-3], model_params=int(d['params']),
             save_result_path=d['dir'], save_log_path=d['dir'] + '/log', save_model_state_path=d['dir'] + '/model_state')
    if cfg_mut:
        cfg_mut(c)
    torch.save(c, os.path.join(ms, 'config.pt'))
    w = weights(cond, share)
    if wmut:
        wmut(w)
    torch.save(w, os.path.join(ms, 'best+model.pt'))
    L = [BL_HEAD] + [f'{i},0.1,0.1,0.4,0.1,0.1,0.4,0.9,0.8,0.7,0.8' for i in range(epochs - 1)]
    L.append(f"{epochs - 1},0.005,0.005,0.46,0.07,0.07,0.46,{d['overall_acc']},{d['average_acc']},{d['f1']},{d['precision']}")
    open(os.path.join(lg, 'best_log_0.csv'), 'w').write('\n'.join(L) + '\n')
    v = dict(shuffle_replay='False', loss='0.069545', total_op='36.72 M Ops', ACop='3.87 M Ops', MACop='0.92 M Ops',
             capacity=f"{int(d['params']) / 1e6:.4f} M", firing_rate=f"{d['firing_rate']} %", energy=f"{d['syn_energy_uJ']} uJ",
             n_spiking_layers='10', kappa='5.111111')
    v.update({k: d[k] for k in J.FR_SAME})
    if fr_mut:
        fr_mut(v)
    hd = [x.strip() for x in FR_HEAD.split(',')]
    open(os.path.join(lg, 'final+result.csv'), 'w').write(FR_HEAD + '\n' + ', '.join(v[k] for k in hd) + '\n')


def tree(q0, q1, q2, mutate=None, gate=None, files=False, fmut=None, energy=None):
    """a fake result tree: the real stored raw files + the planted gate and new rows; q0 / q1 / q2 = macro-F1 per seed"""
    root = tempfile.mkdtemp(prefix='qa31test_')
    cls = os.path.join(root, 'classification', 'results')
    for su in ('flif-v1-mitbih-rd', 'flif-v1-mitbih-qa15t', 'flif-v1-mitbih-qa29t', 'flif-v1-mitbih-qa16t'):
        os.makedirs(os.path.join(cls, su))
        shutil.copy(os.path.join(REAL_CLS, su, 'raw.txt'), os.path.join(cls, su, 'raw.txt'))
    g = dict(stored_row('flif-v1-mitbih-rd', 'rd_pop_lif_memd', '42'))
    g.update(sha=SHA, time_s='999')
    g['dir'] = new_row(cls, J.GM, 'rd_pop_lif_memd', '42', 0.919580, 7.71, g)['dir']
    g['f1'], g['params'] = '0.919580', REAL_PARAMS['rd_pop_lif_memd']
    if gate:
        gate(g)
    if files and not (fmut and fmut.get('gate_nodir')):
        materialize(g, J.POP, '42', **(fmut or {}).get('gate', {}))
    os.makedirs(os.path.join(cls, J.GM))
    open(os.path.join(cls, J.GM, 'raw.txt'), 'w').write(fmt(g) + '\n')
    tq = stored_row('flif-v1-mitbih-rd', 'rd_pop_lif_memd', '42')
    E = dict(EN, **(energy or {}))
    rows = []
    for s in S5:
        for c, v in ((Q1C, q1), (Q2C, q2), (Q0C, q0)):
            rows.append(new_row(cls, J.ST, c, s, v[s], E[c], tq))
    if files:
        for r in rows:
            kw = dict((fmut or {}).get((r['cond'], r['seed']), {}))
            if r['cond'] != Q0C and 'share' not in kw:
                kw['share'] = (0.4, 0.3, 0.2, 0.1)
            materialize(r, r['cond'], r['seed'], **kw)
    if mutate:
        rows = mutate(rows)
    os.makedirs(os.path.join(cls, J.ST))
    open(os.path.join(cls, J.ST, 'raw.txt'), 'w').write(''.join((r if isinstance(r, str) else fmt(r)) + '\n' for r in rows))
    J._RAW.clear()
    return root, cls


def judge(cls, art=False):
    with contextlib.redirect_stdout(io.StringIO()):
        return J.build(cls, SHA, check_code=False, check_art=art)


def stops(cls, art=False):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            J.build(cls, SHA, check_code=False, check_art=art)
    except J.Stop:
        return buf.getvalue().strip()
    return None


def shift(base, dd):
    """per-seed values base[s] + dd[i] (%p)"""
    return {s: base[s] + x / 100. for s, x in zip(S5, dd)}


def main():
    # ---- case A: Q0 = F + 0.1, Q1 = Q0 + 0.6 (G1 shown), Q2 = Q1 (G2 not shown); G3 = +0.7 shown, G4 +0.1 not shown
    q0 = shift(F_STORED, [0.1] * 5)
    q1 = shift(q0, [0.6] * 5)
    q2 = dict(q1)
    root, cls = tree(q0, q1, q2)
    o = judge(cls)
    C, Rd, Lb = o['comparisons'], o['readings'], o['labels']
    ok('A G1 better / shown, mean +0.60', C['G1']['verdict'] == 'better' and Rd['G1'] == 'shown' and abs(C['G1']['mean_d'] - 0.6) < 1e-9,
       (C['G1']['verdict'], C['G1']['mean_d']))
    ok('A G1 energy Q1 / Q0 = 37.70 / 15.30, bar A below (> 1.5), bar B below', abs(C['G1']['energy_x'] - 37.7 / 15.3) < 1e-9
       and C['G1']['bar'] == 'below' and C['G1']['bar_rev'] == 'below', (C['G1']['energy_x'], C['G1']['bar']))
    ok('A branch label: shown text, setting, parameter / information note, last soma note',
       Lb['branch_label'].startswith('MIT-BIH, 11 tokens, relative position bias off: in this retrained comparison of two readout '
                                     'configurations, the query read from the 4 branch states (Q1) is clearly better than the query read '
                                     'from the soma membrane (Q0)')
       and '+442,368 parameters vs W0' in Lb['branch_label'] and "the last soma is not on Q1's task-loss path" in Lb['branch_label'],
       Lb['branch_label'])
    ok('A G2 not shown (0 gaps, equal energy -> no bar)', Rd['G2'] == 'not shown' and C['G2']['pos'] == 0 and C['G2']['neg'] == 0, Rd['G2'])
    ok('A spike label: no clear difference text, activity not recorded note', 'no clear difference between the graded (Q1) and the spike (Q2)'
       in Lb['spike_label'] and 'Q2 query activity not checked on MIT-BIH' in Lb['spike_label'], Lb['spike_label'])
    ok('A branch label: a retrained comparison of two readout configurations, not a stage-2 test',
       'in this retrained comparison of two readout configurations' in Lb['branch_label'] and 'not a test of stage 2' in Lb['branch_label'],
       Lb['branch_label'])
    ok('A G3 shown +0.70, G4 not shown (+0.10, energy Q0 / F > 1.5)', Rd['G3'] == 'shown' and abs(C['G3']['mean_d'] - 0.7) < 1e-9
       and Rd['G4'] == 'not shown', (Rd['G3'], Rd['G4'], C['G4']['energy_x']))
    ok('A reference label: shown, G4 reading beside it, G3 = G1 + G4 note, +589,824', 'the stage-1 branch-state query model (Q1) is clearly '
       'better than the reference F' in Lb['reference_label'] and 'Q0 - F (a learned projection on the soma membrane): not shown' in
       Lb['reference_label'] and 'G3 = G1 + G4 seed by seed' in Lb['reference_label'] and '+589,824' in Lb['reference_label'],
       Lb['reference_label'])
    ok('A G3 = G1 + G4 seed by seed (exact)', o['g3_is_g1_plus_g4'] is True)
    ok('A gate passes, 1 row, 39 fields compared', len(o['gates']) == 1 and o['gates'][0]['fields'] == 39, o['gates'])
    ok('A rows 15', o['rows'] == 15)
    ok('A report only: Q2 - F +0.70, Q1 - L, Q2 - Qs computed on 5 seeds', abs(o['report_only']['Q2 - F']['mean_d'] - 0.7) < 1e-9
       and o['report_only']['Q1 - L']['n'] == 5 and o['report_only']['Q2 - Qs']['n'] == 5)
    ok('A report only: no verdict / bar / reading / rounding keys (Codex BN P2-5)', all(not ({'verdict', 'bar', 'bar_rev', 'status',
       'rounding'} & set(v)) for v in o['report_only'].values()), sorted(o['report_only']['Q1 - L']))
    ok('A registration: not registered without the code / artifact checks (Codex BN P1-1)', o['registration'] == dict(
       registered=False, code_checked=False, artifacts_checked=False, gate_rows=1, rows=15, artifacts=0, tag=J.TAG), o['registration'])
    ok('A verdicts = the comparison status', o['verdicts'] == {k: o['comparisons'][k]['status'] for k in ('G1', 'G2', 'G3', 'G4')})
    ok('A no rounding flags', o['rounding_flags'] == [], o['rounding_flags'])
    md = J.markdown(o)
    ok('A markdown: the three labels and the four registered rows', all(k in md for k in ('branch label (G1)', 'spike label (G2)',
                                                                                          'reference label (G3 / G4)', '| G1 ', '| G4 ')))
    rl = [x for x in md.split('\n') if x.startswith('| Q1 - L ')]
    ok('A markdown: the report-only row has 5 columns (no verdict)', len(rl) == 1 and rl[0].count('|') == 6
       and 'better' not in rl[0] and 'shown' not in rl[0], rl)
    shutil.rmtree(root)
    # ---- case B: G1 reversed (Q1 = Q0 - 1.0 in 4 seeds, +0.1 in one); G2 Q1 - Q2 -0.8 x 5 -> reversed (spike better)
    q0 = shift(F_STORED, [0.2] * 5)
    q1 = shift(q0, [-1.0, -1.0, -1.0, -1.0, 0.1])
    q2 = shift(q1, [0.8] * 5)
    root, cls = tree(q0, q1, q2)
    o = judge(cls)
    ok('B G1 worse / reversed; branch label reversed text', o['readings']['G1'] == 'reversed'
       and 'the soma-membrane query (Q0) is clearly better than the branch-state query (Q1)' in o['labels']['branch_label'],
       o['labels']['branch_label'])
    ok('B G2 reversed; spike label limited to stage 1 (Codex BN P2-7)', o['readings']['G2'] == 'reversed'
       and 'in stage 1 (soma kept), adding the query LIF (Q2) gave a clearly higher macro-F1' in o['labels']['spike_label']
       and 'stage 2' not in o['labels']['spike_label'], o['labels']['spike_label'])
    ok('B G4 Q0 - F +0.2 with energy Q0 / F > 1.5: not shown', o['readings']['G4'] == 'not shown', o['readings']['G4'])
    shutil.rmtree(root)
    # ---- case C: G1 -0.3 x 5 -> reverse bar only (1 / E = 15.3 / 37.7 <= 1.5); G2 +0.3 with equal energy -> bar only
    q0 = shift(F_STORED, [0.0] * 5)
    q1 = shift(q0, [-0.3] * 5)
    q2 = shift(q1, [-0.3] * 5)
    root, cls = tree(q0, q1, q2)
    o = judge(cls)
    ok('C G1 reverse bar only; branch label no clear difference + bar B note', o['readings']['G1'] == 'reverse bar only'
       and '(reverse adoption bar B passed only; no accuracy claim)' in o['labels']['branch_label'], o['labels']['branch_label'])
    ok('C G2 bar only; spike label + bar A note', o['readings']['G2'] == 'bar only'
       and '(adoption bar A passed only; no accuracy claim)' in o['labels']['spike_label'], o['labels']['spike_label'])
    ok('C G3 -0.3 reverse bar only (F / Q1 energy <= 1.5)', o['readings']['G3'] == 'reverse bar only', o['readings']['G3'])
    shutil.rmtree(root)
    # ---- case C2: G1 +0.3 x 5 with Q1 / Q0 energy 2.46 -> not shown (bar A below)
    q1 = shift(q0, [0.3] * 5)
    root, cls = tree(q0, q1, q1)
    o = judge(cls)
    ok('C2 G1 +0.3, energy x2.46: not shown (bar A below)', o['readings']['G1'] == 'not shown' and o['comparisons']['G1']['bar'] == 'below',
       o['readings']['G1'])
    shutil.rmtree(root)
    # ---- case D: mean +0.52 but 3 / 5 seeds -> no clear difference
    q1 = shift(q0, [1.0, 1.0, 1.0, -0.2, -0.2])
    root, cls = tree(q0, q1, q1)
    o = judge(cls)
    ok('D G1 mean >= 0.5 with 3 / 5 seeds: no clear difference', o['comparisons']['G1']['verdict'] == 'no clear difference'
       and o['comparisons']['G1']['mean_d'] > 0.5 and o['comparisons']['G1']['pos'] == 3, o['comparisons']['G1'])
    shutil.rmtree(root)
    # ---- case E: rounding boundary: Q1 - Q0 = +0.5000 every seed -> withheld
    q1 = shift(q0, [0.5] * 5)
    root, cls = tree(q0, q1, q1)
    o = judge(cls)
    ok('E G1 withheld at the rounding boundary (status, reading, label; no clearly-better text)', o['readings']['G1'] == 'withheld'
       and o['comparisons']['G1']['status'] == 'withheld' and o['labels']['branch_label'].startswith('withheld (rounding boundary)')
       and 'clearly better' not in o['labels']['branch_label'], (o['readings']['G1'], o['labels']['branch_label'][:80]))
    md = J.markdown(o)
    row = [ln for ln in md.splitlines() if ln.startswith('| G1 ')][0]
    cols = [x.strip() for x in row.strip('|').split('|')]
    ok('E markdown G1 row: verdict, bar A, bar B and reading columns all withheld', [cols[i] for i in (4, 6, 7, 8)] == ['withheld'] * 4, cols)
    ok('E rounding flag recorded', any(f.startswith('G1') for f in o['rounding_flags']), o['rounding_flags'])
    shutil.rmtree(root)
    # ---- case H: the exact rounding counterexamples (5 pairs, equal energy)
    B = {s: dict(f1='0.900000', syn_energy_uJ='8.00') for s in S5}
    for fa, want_v, want_bar, want_r in (('0.905001', 'better', 'pass', 'shown'), ('0.901001', 'no clear difference', 'pass', 'bar only'),
                                         ('0.905000', 'better', 'pass', 'withheld'), ('0.901000', 'no clear difference', 'pass', 'withheld'),
                                         ('0.899000', 'no clear difference', 'below', 'withheld'),
                                         ('0.898999', 'no clear difference', 'below', 'reverse bar only')):
        A = {s: dict(f1=fa, syn_energy_uJ='8.00') for s in S5}
        with contextlib.redirect_stdout(io.StringIO()):
            c = J.cmp(A, B, S5, 'f1', 'H')
        ok(f'H {fa} / 0.900000 x 5: {want_v}, bar A {want_bar}, reading {want_r}', c['verdict'] == want_v and c['bar'] == want_bar
           and J.reading(c) == want_r, (c['verdict'], c['bar'], c['bar_rev'], J.reading(c), c['rounding']))
    A = {s: dict(f1='0.910000', syn_energy_uJ='12.00') for s in S5}
    with contextlib.redirect_stdout(io.StringIO()):
        c = J.cmp(A, B, S5, 'f1', 'H')
    ok('H energy ratio exactly 1.5 (12.00 / 8.00): bar A pass at the printed values, withheld (a corner exceeds 1.5)',
       c['bar'] == 'pass' and J.reading(c) == 'withheld' and c['energy_exact'] == '3/2', (c['bar'], c['rounding'], c['energy_exact']))
    for bad_f1 in ('0.91358', '9.1358e-01'):
        A = {s: dict(f1=bad_f1, syn_energy_uJ='8.00') for s in S5}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                J.cmp(A, B, S5, 'f1', 'H')
            ok(f'H f1={bad_f1} stops (not 6 decimals)', False)
        except J.Stop:
            ok(f'H f1={bad_f1} stops (not 6 decimals)', True)
    # ---- case J: run files of the gate and the 15 new runs; branch shares (report only)
    q0 = shift(F_STORED, [0.1] * 5)
    q1 = shift(q0, [0.2] * 5)
    root, cls = tree(q0, q1, q1, files=True)
    o = judge(cls, art=True)
    ok('J run files: gate + 15 new run folders checked', len(o['weights_sha256']) == 16, len(o['weights_sha256']))
    bs = o['branch_share']
    ok('J branch shares of W1 = the planted 0.4 / 0.3 / 0.2 / 0.1 (Q1 and Q2, every seed)',
       all(abs(x - y) < 1e-6 for k in ('Q1', 'Q2') for s in S5 for x, y in zip(bs[k][s], (0.4, 0.3, 0.2, 0.1))), bs['Q1']['42'])
    shutil.rmtree(root)
    FCASES = [('gate folder absent', dict(gate_nodir=True), 'not a real folder'),
              ('gate config.pt neo_qform soma_proj', dict(gate=dict(cfg_mut=lambda c: c.update(neo_qform='soma_proj'))), 'config.pt differs'),
              ('Q1 config.pt neo_qform branch_proj_lif', {(Q1C, '7'): dict(cfg_mut=lambda c: c.update(neo_qform='branch_proj_lif'))},
               'config.pt differs'),
              ('Q0 config.pt neo_linrec 1', {(Q0C, '7'): dict(cfg_mut=lambda c: c.update(neo_linrec=1))}, 'config.pt differs'),
              ('Q2 config.pt extra key', {(Q2C, '123'): dict(cfg_mut=lambda c: c.update(neo_new=1))}, 'config.pt differs'),
              ('Q1 best_log_0.csv 29 epochs', {(Q1C, '7'): dict(epochs=29)}, 'best_log_0.csv epochs'),
              ('Q2 final+result f1 differs', {(Q2C, '2026'): dict(fr_mut=lambda v: v.update(f1='0.900000'))}, 'final+result.csv != RESULT'),
              ('Q0 final+result energy differs', {(Q0C, '123'): dict(fr_mut=lambda v: v.update(energy='9.99 uJ'))}, 'final+result.csv'),
              ('Q1 weights without q_linear', {(Q1C, '1024'): dict(wmut=lambda w: w.pop('data_block.0.ssa.q_linear.weight'))},
               'not the registered rd_pop_lif_memd_q1 model'),
              ('Q1 folder holding a Q2 state dict (Codex BN P2-1)', {(Q1C, '7'): dict(wmut=lambda w: w.update(weights(Q2C)))},
               'not the registered rd_pop_lif_memd_q1 model'),
              ('Q2 folder without the query-LIF buffers', {(Q2C, '7'): dict(wmut=lambda w: [w.pop(k) for k in list(w) if 'q_lif' in k])},
               'not the registered rd_pop_lif_memd_q2 model'),
              ('Q0 folder holding a Q1 state dict', {(Q0C, '42'): dict(wmut=lambda w: w.update(weights(Q1C)))},
               'not the registered rd_pop_lif_memd_q0 model'),
              ('gate weights with a q_linear (not F)', dict(gate=dict(wmut=lambda w: w.update(weights(Q0C)))),
               'not the registered rd_pop_lif_memd model'),
              ('NaN in W1', {(Q1C, '123'): dict(wmut=lambda w: w['data_block.0.ssa.q_linear.weight'].__setitem__((0, 0), float('nan')))},
               'non-finite'),
              ('W1 all zero', {(Q2C, '123'): dict(wmut=lambda w: w['data_block.0.ssa.q_linear.weight'].zero_())}, 'squared sum')]
    for name, fm, want in FCASES:
        root, cls = tree(q0, q1, q1, files=True, fmut=fm)
        msg = stops(cls, art=True)
        ok(f'stop (run files): {name}', msg is not None and want in msg, msg)
        shutil.rmtree(root)

    # ---- fail-closed stops on the rows
    def drop(i):
        return lambda rows: rows[:i] + rows[i + 1:]

    def dup(rows):
        return rows + [rows[0]]

    def setf(i, k, v):
        def f(rows):
            rows[i] = dict(rows[i]); rows[i][k] = v
            return rows
        return f

    def skip(rows):
        return rows + ['SKIP(rc=1, no result) cond=rd_pop_lif_memd_q1 seed=42 lr=0.01 val=0 out=x']

    def other(rows):
        r = dict(rows[0]); r['cond'] = 'rd_pop_lif_memd'
        return rows + [r]
    CASES = [('missing seed', drop(3), None, 'seeds'), ('duplicate row', dup, None, 'duplicate seed'),
             ('wrong sha', setf(1, 'sha', '1234567'), None, 'training sha'),
             ('Q2 with the Q0 parameter count', setf(1, 'params', '1230720'), None, 'params='),
             ('Q1 folder of Q0 (_nqf0)', lambda rows: setf(0, 'dir', rows[0]['dir'].replace('_nqf1_', '_nqf0_'))(rows), None, 'run folder'),
             ('a SKIP line', skip, None, 'not a RESULT line'), ('NaN f1', setf(0, 'f1', 'nan'), None, 'not finite'),
             ('a row of another condition (F) in the new suite', other, None, 'unexpected row'),
             ('extra field patch', setf(0, 'patch', '16'), None, 'unexpected row'), ('aux 0.1', setf(0, 'aux', '0.1'), None, 'aux=0.1'),
             ('epochs_run 29', setf(0, 'epochs_run', '29'), None, 'unexpected row'),
             ('gate f1 differs', None, lambda g: g.update(f1='0.919581'), 'differs from the stored row'),
             ('gate seed 7', None, lambda g: g.update(seed='7'), 'want 1, seed 42'),
             ('gate wrong sha', None, lambda g: g.update(sha='1234567'), 'registering commit'),
             ('new seed 99', setf(0, 'seed', '99'), None, 'unexpected seed')]
    for name, mut, gm, want in CASES:
        root, cls = tree(q0, q1, q1, mutate=mut, gate=gm)
        msg = stops(cls)
        ok(f'stop: {name}', msg is not None and want in msg, msg)
        shutil.rmtree(root)
    # stored rows tampered -> hash stop (Qs0, L0, F0)
    for su, a_ in (('flif-v1-mitbih-qa29t', ' cond=rd_pop_lif_spk dataset'), ('flif-v1-mitbih-qa16t', ' cond=rd_pop_lif_memd_lf dataset'),
                   ('flif-v1-mitbih-qa15t', ' cond=rd_pop_lif_memd dataset')):
        root, cls = tree(q0, q1, q1)
        p = os.path.join(cls, su, 'raw.txt')
        L = open(p).read().split('\n')
        i = next(k for k, ln in enumerate(L) if a_ in ln and ' val=0 ' in ln and ' pe=0 ' in ln and ' patch=' not in ln and ' seed=1024 ' in ln)
        L[i] = L[i].replace(' time_s=', ' time_s=1', 1)
        open(p, 'w').write('\n'.join(L))
        J._RAW.clear()
        msg = stops(cls)
        ok(f'stop: a stored row of {su} changed (content hash)', msg is not None and 'content fixed at registration' in msg, msg)
        shutil.rmtree(root)
    # ---- config.pt checks (manifest + switch + run-specific keys)
    import torch
    m = json.load(open(J.MANIFEST))
    d_dir = '/x/flif-v1-mitbih-qa31t/MITBIH/261224/261224+rest/seed42_y'
    for cond in (Q0C, Q1C, Q2C, J.POP):
        c = {k: (torch.device(v['__device__']) if isinstance(v, dict) and '__device__' in v else v) for k, v in m['base'].items()}
        c.update(seed=42, neo_qform=QFORM[cond], date='261224', model_params=int(REAL_PARAMS[cond]), save_result_path=d_dir,
                 save_log_path=d_dir + '/log', save_model_state_path=d_dir + '/model_state')
        d = dict(dir=d_dir, params=REAL_PARAMS[cond])
        x = J.sp(cond)
        ok(f'cfg {cond}: the registered config passes', J.cfg_problems(c, d, x, '42') == {}, J.cfg_problems(c, d, x, '42'))
        c2 = dict(c); c2['neo_qform'] = 'branch_proj' if QFORM[cond] != 'branch_proj' else 'soma_proj'
        ok(f'cfg {cond}: the wrong neo_qform is flagged', 'neo_qform' in J.cfg_problems(c2, d, x, '42'))
        c3 = dict(c); c3['neo_qform'] = 0
        ok(f'cfg {cond}: neo_qform of the wrong type is flagged', 'neo_qform' in J.cfg_problems(c3, d, x, '42'))
    ok('manifest: 153 base keys, delta seed / neo_qform, no neo_qform in the base', len(m['base']) == 153
       and set(m['delta']) == {'seed', 'neo_qform'} and 'neo_qform' not in m['base'])
    # ---- code check helpers (Codex BN P2-4)
    T = 'NSMT/nsmt_flif_v1/classification/'
    ok('outside_change: an executable file below results/ is outside the registered change',
       J.outside_change([T + 'results/flif-v1-qa31/run.py', T + 'qa_20261224/x.sh']) == [T + 'results/flif-v1-qa31/run.py', T + 'qa_20261224/x.sh'])
    ok('outside_change: text results and analysis records are allowed', J.outside_change([T + 'results/flif-v1-qa31/summary.md',
       T + 'qa_20261224/notes.md', T + 'summarize_qa31.py', T + 'model.py', T + 'qa31_shd_config_manifest.json']) == [])
    ok('outside_change: an added unregistered code file is outside', J.outside_change([T + 'new_helper.py']) == [T + 'new_helper.py'])
    ok('blob_problems: the reviewed contents pass', J.blob_problems(lambda f: J.TRAIN_BLOBS[f]) == [])
    ok('blob_problems: one training file with other contents is rejected', J.blob_problems(
       lambda f: '0' * 40 if f.endswith('/layers.py') else J.TRAIN_BLOBS[f]) == [T + 'layers.py'])
    ok('blob_problems: a missing training file is rejected', J.blob_problems(lambda f: None if f.endswith('/model.py') else J.TRAIN_BLOBS[f])
       == [T + 'model.py'])
    ok('real KEYSIG: four registered conditions, sha256 strings', sorted(REAL_KEYSIG) == sorted((J.POP, Q0C, Q1C, Q2C))
       and all(len(v) == 64 for v in REAL_KEYSIG.values()))
    ok('registered parameter counts = the smoke rows (independent copy)', all(str(J.PARAMS[c]) == REAL_PARAMS[c] for c in REAL_PARAMS))
    ok('registered folder names = the smoke folders (independent copy)', all(J.base_name(J.sp(c), '42') == REAL_BASE[c].format(s='42')
                                                                             for c in REAL_BASE))
    print(f'{NPASS[0]} PASS, {len(FAILS)} FAIL')
    print('ALL PASS' if not FAILS else f'FAILED {len(FAILS)}: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
