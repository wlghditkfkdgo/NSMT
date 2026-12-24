"""MODI 2026-12-24 (qa35 / E37): tests of summarize_qa35_mitbih.py (adapted from test_summarize_qa31_mitbih.py) on a fake result tree
with planted answers (nothing trained). The stored rows are the real committed raw.txt files (copied); the gate and the new rows are
planted. Every registered reading / label branch is checked against planted values (G1 S2 - Q1, G2 S2 - F, G3 S2 - S2q), the activity
check at its bounds (0.001 / 0.5 pass; 0.0005 / 0.6 fail) with the labels it withholds, the exact 4-corner rounding withholding, and every
fail-closed stop is triggered once (rows, run files, config.pt, weights, neuron_energy.csv, stored hashes). The run folder names,
parameter counts, module lists and stored values below are written out independently of the judge (copied from the 1-epoch smoke
folders flif-v1-mitbih-qa35-smoke, seed 42, and the committed rows).
usage (classification folder): python test_summarize_qa35_mitbih.py
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa35_mitbih as J  # noqa: E402

SHA = 'abcdef123'
REAL_CLS = os.path.join(HERE, 'results')
S5 = ('42', '7', '2026', '123', '1024')
POP, S2C, S2QC = 'rd_pop_lif_memd', 'rd_pop_lif_memd_dend', 'rd_pop_lif_memd_dendq'
REAL_BASE = {
    POP: 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx',
    S2C: 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_ndg_nresms_nalif_psi0.5_nromemd_wdx',
    S2QC: 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_ndl_nresms_nalif_psi0.5_nromemd_wdx'}
REAL_PARAMS = {POP: '1083264', S2C: '1673088', S2QC: '1673088'}
DD = {POP: 'none', S2C: 'graded', S2QC: 'lif'}
REAL_RUN = ('261224+{c}_lr0.01_v0_wdx+seed{s}+model+myModel+keep_ratio+0.15+patch_size+32+time_num_layers+2+embed_dim+384+num_heads+8'
            '+alpha+0.0+mlp_ratios+1.0+epoch+30+lr+0.01+gating+attn')
F_STORED = dict(zip(S5, ('0.919580', '0.916718', '0.915101', '0.918246', '0.909957')))   # flif-v1-mitbih-rd / -qa15t (written out)
F_EN = dict(zip(S5, ('7.71', '7.93', '7.94', '7.86', '7.81')))
Q1_STORED = dict(zip(S5, ('0.914025', '0.912911', '0.913081', '0.915536', '0.918054')))  # flif-v1-mitbih-qa31t Q1 (written out)
Q1_EN = dict(zip(S5, ('37.52', '37.63', '37.71', '37.70', '37.58')))
SITES = ('encoding_neo.emb_lif', 'time_block.Mem.0.lif', 'time_block.Mem.1.lif')
QL = 'data_block.0.ssa.q_lif.neuron'
NEM = ['encoding.emb_lif.neuron', 'encoding_neo.emb_lif', 'data_block.0.ssa.k_lif.neuron', 'data_block.0.ssa.v_lif.neuron',
       'data_block.0.ssa.attn_lif.neuron', 'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron',
       'data_block.0.mlp.fc2.lif.neuron', 'time_block.Mem.0.lif', 'time_block.Mem.1.lif']     # the S2 smoke file (S2q: + QL at 2)
NEMQ = NEM[:2] + [QL] + NEM[2:]
NEHEAD = 'module,kind,path,T,neurons_per_sample,rho,rho_syops,alpha,E_lif_J,E_fft_J,E_direct_J'
EN = {S2C: '37.80', S2QC: '37.80'}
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
    d['f1'] = f1
    d['syn_energy_uJ'] = energy
    d['dir'] = os.path.normpath(os.path.join(os.path.abspath(cls), '..', 'log', suite, 'MITBIH', '261224', REAL_RUN.format(c=cond, s=seed),
                                             REAL_BASE[cond].format(s=seed)))
    return d


FR_HEAD = ('shuffle_replay, loss, overall_acc, average_acc, f1, precision, sensitivity, total_op, ACop, MACop, capacity, firing_rate, '
           'energy, acc0, acc1, acc2, acc3, acc4, f1_0, f1_1, f1_2, f1_3, f1_4, neuron_lif_uJ, neuron_model_fft_uJ, '
           'neuron_model_direct_uJ, total_fft_uJ, total_direct_uJ, rho_neo, rho_hippo, n_spiking_layers, kappa, n_test')
BL_HEAD = 'epoch,train_loss,train_ce,train_mse,val_loss,val_ce,val_mse,val_tot_acc,val_acc,val_f1,val_pre'


def weights(cond, share=None):
    import torch
    sd = {'encoding.emb_linear.weight': torch.zeros(384, 32), 'data_block.0.ssa.k_lif.neuron.tau': torch.tensor([2.0]),
          'data_block.0.ssa.k_lif.neuron.b': torch.ones(4)}
    if cond != POP:
        W = torch.ones(384, 1536, dtype=torch.float64)
        if share:
            for j, v in enumerate(share):
                W[:, j * 384:(j + 1) * 384] = v ** 0.5
        sd['data_block.0.ssa.q_linear.weight'] = W.float()
        sd.update({f'{m}.tau': torch.tensor([4.0, 8.0, 16.0, 32.0]) for m in SITES})
    if cond == S2QC:
        sd['data_block.0.ssa.q_lif.neuron.tau'] = torch.tensor([2.0]); sd['data_block.0.ssa.q_lif.neuron.b'] = torch.ones(4)
    return sd


def sig(sd):                                               # hand copy of the signature formula (the fixture's own models)
    import hashlib
    return hashlib.sha256('\n'.join(k + ':' + str(tuple(v.shape)) + ':' + str(v.dtype) for k, v in sorted(sd.items())).encode()).hexdigest()


REAL_KEYSIG = dict(J.KEYSIG)
J.KEYSIG = {c: sig(weights(c)) for c in (POP, S2C, S2QC)}


def materialize(d, cond, seed, epochs=30, cfg_mut=None, fr_mut=None, share=None, wmut=None, act=None, ne_mut=None):
    """the run folder of a planted row: model_state/{config.pt, best+model.pt}, log/{best_log_0.csv, final+result.csv, neuron_energy.csv};
    act: {module: rho} for the soma-free sites / the query LIF (default 0.012 / 0.07)"""
    import torch
    ms, lg = os.path.join(d['dir'], 'model_state'), os.path.join(d['dir'], 'log')
    os.makedirs(ms)
    os.makedirs(lg)
    if cond != POP:                                        # the row's rho_neo / rho_hippo = the means of the planted file (Codex BX-05)
        a = {m_: 0.012 for m_ in SITES}
        a[QL] = 0.07
        a.update(act or {})
        mods = NEMQ if cond == S2QC else NEM
        d['rho_neo'] = f'{sum(a[m_] for m_ in SITES) / 3:.6f}'
        hip = [a.get(m_, 0.08) for m_ in mods if m_ not in SITES]
        d['rho_hippo'] = f'{sum(hip) / len(hip):.6f}'
    m = json.load(open(J.MANIFEST))
    c = {k: (torch.device(v['__device__']) if isinstance(v, dict) and '__device__' in v else v) for k, v in m['base'].items()}
    c.update(seed=int(seed), neo_dend=DD[cond], date=d['dir'].split('/')[-3], model_params=int(d['params']),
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
    v = dict(shuffle_replay='False', loss='0.069545', total_op='52.99 M Ops', ACop='2.75 M Ops', MACop='7.46 M Ops',
             capacity=f"{int(d['params']) / 1e6:.4f} M", firing_rate=f"{d['firing_rate']} %", energy=f"{d['syn_energy_uJ']} uJ",
             n_spiking_layers='10', kappa='5.111111')
    v.update({k: d[k] for k in J.FR_SAME})
    if fr_mut:
        fr_mut(v)
    hd = [x.strip() for x in FR_HEAD.split(',')]
    open(os.path.join(lg, 'final+result.csv'), 'w').write(FR_HEAD + '\n' + ', '.join(v[k] for k in hd) + '\n')
    if cond != POP:
        rows = [NEHEAD] + [f"{m_},lif,{'neo,11,1536.0' if m_ in SITES else 'hippo,4,4224.0'},{a.get(m_, 0.08)},{a.get(m_, 0.08)},1.0,2e-07,2e-07,2e-07"
                           for m_ in mods]
        if ne_mut:
            rows = ne_mut(rows)
        open(os.path.join(lg, 'neuron_energy.csv'), 'w').write('\n'.join(rows) + '\n')


def tree(s2, s2q, mutate=None, gate=None, files=False, fmut=None, energy=None):
    """a fake result tree: the real stored raw files + the planted gate and new rows; s2 / s2q = macro-F1 strings per seed"""
    root = tempfile.mkdtemp(prefix='qa35test_')
    cls = os.path.join(root, 'classification', 'results')
    for su in ('flif-v1-mitbih-rd', 'flif-v1-mitbih-qa15t', 'flif-v1-mitbih-qa31t'):
        os.makedirs(os.path.join(cls, su))
        shutil.copy(os.path.join(REAL_CLS, su, 'raw.txt'), os.path.join(cls, su, 'raw.txt'))
    g = dict(stored_row('flif-v1-mitbih-rd', POP, '42'))
    g.update(sha=SHA, time_s='999')
    g['dir'] = new_row(cls, J.GM, POP, '42', '0.919580', '7.71', g)['dir']
    g['f1'], g['params'] = '0.919580', REAL_PARAMS[POP]
    if gate:
        gate(g)
    if files and not (fmut and fmut.get('gate_nodir')):
        materialize(g, POP, '42', **(fmut or {}).get('gate', {}))
    os.makedirs(os.path.join(cls, J.GM))
    open(os.path.join(cls, J.GM, 'raw.txt'), 'w').write(fmt(g) + '\n')
    tq = stored_row('flif-v1-mitbih-rd', POP, '42')
    E = dict(EN, **(energy or {}))
    rows = []
    for s in S5:
        for c, v in ((S2C, s2), (S2QC, s2q)):
            rows.append(new_row(cls, J.ST, c, s, v[s], E[c][s] if isinstance(E[c], dict) else E[c], tq))
    if files:
        for r in rows:
            kw = dict((fmut or {}).get((r['cond'], r['seed']), {}))
            kw.setdefault('share', (0.4, 0.3, 0.2, 0.1))
            materialize(r, r['cond'], r['seed'], **kw)
    if mutate:
        rows = mutate(rows)
    os.makedirs(os.path.join(cls, J.ST))
    open(os.path.join(cls, J.ST, 'raw.txt'), 'w').write(''.join((r if isinstance(r, str) else fmt(r)) + '\n' for r in rows))
    J._RAW.clear()
    return root, cls


def judge(cls, art=False, code=False):
    real = J.registered_code
    if code:
        J.registered_code = lambda s: True             # the git check is replaced by a stub (a registered reading in these tests)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return J.build(cls, SHA, check_code=code, check_art=art)
    finally:
        J.registered_code = real


def stops(cls, art=False):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            J.build(cls, SHA, check_code=False, check_art=art)
    except J.Stop:
        return buf.getvalue().strip()
    return None


def shift(base, dd):
    """per-seed 6-decimal strings base[s] + dd[i] %p (exact)"""
    return {s: f'{float(Fr(base[s]) + Fr(x) / 100):.6f}' for s, x in zip(S5, dd)}


def gaps(a, b):
    return [100 * (Fr(a[s]) - Fr(b[s])) for s in S5]


def main():
    # ---- case A (files, registered stub): S2 = Q1 + 0.6 (G1 shown), S2q = S2 - 0.7 (G3 shown); G2 = (Q1 - F) + 0.6 (by hand below)
    s2 = shift(Q1_STORED, ['0.6'] * 5)
    s2q = shift(s2, ['-0.7'] * 5)
    root, cls = tree(s2, s2q, files=True)
    o = judge(cls, art=True, code=True)
    C, Rd, Lb = o['comparisons'], o['readings'], o['labels']
    ok('A registered (stub code check + artifacts)', o['registration']['registered'] is True and o['registration']['artifacts'] == 11,
       o['registration'])
    ok('A G1 S2 - Q1 = +0.6 x 5: better / shown', C['G1']['verdict'] == 'better' and Rd['G1'] == 'shown' and C['G1']['mean_exact'] == '3/5',
       (C['G1']['verdict'], C['G1']['mean_exact']))
    ok('A G1 energy 37.80 / mean(Q1 stored) exact, bar A pass', C['G1']['energy_exact'] == str(Fr('37.80') / (sum(Fr(x) for x in Q1_EN.values()) / 5))
       and C['G1']['bar'] == 'pass', (C['G1']['energy_exact'], C['G1']['bar']))
    g2 = [x + Fr(6, 10) for x in gaps(Q1_STORED, F_STORED)]
    g2m = sum(g2) / 5
    ok('A G2 S2 - F by hand: per-seed gaps, mean +0.4801 (< 0.5) -> no clear difference; energy x4.8 -> not shown',
       C['G2']['mean_exact'] == str(g2m) and g2m == Fr('0.4801') and C['G2']['verdict'] == 'no clear difference' and Rd['G2'] == 'not shown'
       and C['G2']['bar'] == 'below', (C['G2']['mean_exact'], C['G2']['verdict'], Rd['G2']))
    ok('A G3 S2 - S2q = +0.7: shown', Rd['G3'] == 'shown' and C['G3']['mean_exact'] == '7/10', (Rd['G3'], C['G3']['mean_exact']))
    ok('A soma label: shown text, same parameter count, not a single-factor test, activity pass',
       Lb['soma_label'].startswith('MIT-BIH, 11 tokens, relative position bias off: the soma-free Neocortex with self-firing branches (S2) is '
                                   'clearly better than the soma-kept branch-state readout (Q1)')
       and 'same parameter count (1,673,088)' in Lb['soma_label'] and 'not a single-factor test' in Lb['soma_label']
       and 'activity S2 pass' in Lb['soma_label'], Lb['soma_label'])
    ok('A reference label: no clear difference text, +589,824 parameters', 'no clear difference between the soma-free Neocortex (S2) and '
       'the reference F' in Lb['reference_label'] and '+589,824 parameters vs F' in Lb['reference_label'], Lb['reference_label'])
    ok('A spike label: graded clearly better', 'the graded query (S2) is clearly better than the same query through a query LIF (S2q)'
       in Lb['spike_label'] and 'activity S2 pass, S2q pass' in Lb['spike_label'], Lb['spike_label'])
    ok('A activity pass both; per seed the 3 sites (S2) and + the query LIF (S2q)', o['activity']['S2']['result'] == 'pass'
       and o['activity']['S2q']['result'] == 'pass' and sorted(o['activity']['S2']['per_seed']['7']) == sorted(SITES)
       and sorted(o['activity']['S2q']['per_seed']['7']) == sorted(SITES + (QL,)), o['activity']['S2']['result'])
    bs = o['branch_share']
    ok('A branch shares of W_q = the planted 0.4 / 0.3 / 0.2 / 0.1 (S2 and S2q, every seed)',
       all(abs(x - y) < 1e-6 for k in ('S2', 'S2q') for s in S5 for x, y in zip(bs[k][s], (0.4, 0.3, 0.2, 0.1))), bs['S2']['42'])
    ok('A gate passes, 1 row, 39 fields compared', len(o['gates']) == 1 and o['gates'][0]['fields'] == 39, o['gates'])
    ok('A report only: 5 rows, no verdict / bar / reading / rounding keys', sorted(o['report_only']) == sorted(
       ['S2 - Q0', 'S2q - Q2', 'S2q - F', 'S2q - Q1', 'Q1 - F']) and all(not ({'verdict', 'bar', 'bar_rev', 'status', 'rounding'} & set(v))
                                                                          for v in o['report_only'].values()), sorted(o['report_only']))
    ok('A report only Q1 - F = the stored gaps', o['report_only']['Q1 - F']['mean_exact'] == str(sum(gaps(Q1_STORED, F_STORED)) / 5))
    ok('A report only S2q - Q1 = -0.1 every seed', o['report_only']['S2q - Q1']['mean_exact'] == '-1/10')
    ok('A no rounding flags', o['rounding_flags'] == [], o['rounding_flags'])
    # Codex BX (report only): (S2 - S2q) - (Q1 - Q2), by hand from the cells (exact 6-decimal values) and from the report rows
    I_, ce = o['interaction'], o['cells']
    want = [100 * ((Fr(f"{ce['S2'][s]['f1']:.6f}") - Fr(f"{ce['S2q'][s]['f1']:.6f}"))
                   - (Fr(f"{ce['Q1'][s]['f1']:.6f}") - Fr(f"{ce['Q2'][s]['f1']:.6f}"))) for s in S5]
    ok('A interaction (S2 - S2q) - (Q1 - Q2) per seed = by hand from the cells', I_['d_exact'] == [str(x) for x in want]
       and I_['name'] == '(S2 - S2q) - (Q1 - Q2)' and I_['n'] == 5, (I_['d_exact'], [str(x) for x in want]))
    ok('A interaction mean = G3 - ((S2q - Q2) - (S2q - Q1))', Fr(I_['mean_exact']) == Fr(C['G3']['mean_exact']) - (
       Fr(o['report_only']['S2q - Q2']['mean_exact']) - Fr(o['report_only']['S2q - Q1']['mean_exact'])), I_['mean_exact'])
    ok('A interaction: no verdict / bar / reading / rounding keys', not ({'verdict', 'bar', 'bar_rev', 'status', 'rounding'} & set(I_)))
    md = J.markdown(o)
    ok('A markdown: the interaction line', 'Report-only interaction (S2 - S2q) - (Q1 - Q2)' in md and f"mean {I_['mean_d']:+.4f} %p" in md)
    ok('A markdown: three labels, three registered rows, activity lines', all(k in md for k in ('soma label (G1)', 'reference label (G2)',
       'spike label (G3)', '| G1 ', '| G3 ', 'activity S2 ', 'activity S2q ')))
    shutil.rmtree(root)
    # ---- the same values without the code check / without artifacts: no label
    root, cls = tree(s2, s2q)
    o = judge(cls)
    ok('A2 rows only: not registered, no label, activity not checked', o['registration']['registered'] is False and o['activity'] is None
       and set(o['labels'].values()) == {J.NOT_REG} and o['readings'] == dict(G1='shown', G2='not shown', G3='shown'), o['labels'])
    shutil.rmtree(root)
    # ---- case B: G1 reversed (-1.0 x 4, +0.1); G3 S2 - S2q -0.8 x 5 -> reversed (spike better)
    s2 = shift(Q1_STORED, ['-1.0'] * 4 + ['0.1'])
    s2q = shift(s2, ['0.8'] * 5)
    root, cls = tree(s2, s2q, files=True)
    o = judge(cls, art=True, code=True)
    ok('B G1 reversed; soma label reversed text', o['readings']['G1'] == 'reversed'
       and 'the soma-kept branch-state readout (Q1) is clearly better than the soma-free Neocortex (S2)' in o['labels']['soma_label'],
       o['labels']['soma_label'])
    ok('B G3 reversed; spike label spike better', o['readings']['G3'] == 'reversed'
       and 'the spike query (S2q) is clearly better than the graded query (S2)' in o['labels']['spike_label'], o['labels']['spike_label'])
    ok('B G2 S2 - F: worse (Q1 - F - 1.0 in 4 seeds) -> reversed; reference label F better', o['readings']['G2'] == 'reversed'
       and 'the reference F is clearly better than the soma-free Neocortex (S2)' in o['labels']['reference_label'], o['readings']['G2'])
    shutil.rmtree(root)
    # ---- case C: G1 -0.3 x 5 (energy 37.80 / 37.63 -> 1 / E <= 1.5) -> reverse bar only; G3 +0.3, equal energy -> bar only
    s2 = shift(Q1_STORED, ['-0.3'] * 5)
    s2q = shift(s2, ['-0.3'] * 5)
    root, cls = tree(s2, s2q)
    o = judge(cls)
    ok('C G1 reverse bar only, G3 bar only', o['readings']['G1'] == 'reverse bar only' and o['readings']['G3'] == 'bar only', o['readings'])
    shutil.rmtree(root)
    # ---- case D: mean +0.52 but 3 / 5 seeds -> no clear difference; case D2: 4 / 5 with mean 0.5 + -> better
    root, cls = tree(shift(Q1_STORED, ['1.0', '1.0', '1.0', '-0.2', '-0.2']), shift(Q1_STORED, ['0'] * 5))
    o = judge(cls)
    ok('D G1 mean 0.52 with 3 / 5 seeds: no clear difference (bar A -> bar only)', o['comparisons']['G1']['verdict'] == 'no clear difference'
       and o['comparisons']['G1']['pos'] == 3 and o['readings']['G1'] == 'bar only', o['comparisons']['G1']['verdict'])
    shutil.rmtree(root)
    root, cls = tree(shift(Q1_STORED, ['0.7', '0.7', '0.7', '0.7', '-0.2']), shift(Q1_STORED, ['0'] * 5))
    o = judge(cls)
    ok('D2 G1 mean 0.52 with 4 / 5 seeds: better', o['comparisons']['G1']['verdict'] == 'better', o['comparisons']['G1']['verdict'])
    shutil.rmtree(root)
    # ---- case E: rounding boundary: S2 - Q1 = +0.5000 every seed -> withheld (status, reading, label)
    root, cls = tree(shift(Q1_STORED, ['0.5'] * 5), shift(Q1_STORED, ['0'] * 5), files=True)
    o = judge(cls, art=True, code=True)
    ok('E G1 withheld at the rounding boundary (status, reading, label)', o['readings']['G1'] == 'withheld'
       and o['comparisons']['G1']['status'] == 'withheld' and o['labels']['soma_label'].startswith('withheld (rounding boundary)')
       and 'clearly better' not in o['labels']['soma_label'] and any(f.startswith('G1') for f in o['rounding_flags']),
       (o['readings']['G1'], o['labels']['soma_label'][:60]))
    shutil.rmtree(root)
    # ---- case F: activity (files): S2 embedding site 0.0005 in seed 7 -> S2 fail: G1 / G2 / G3 withheld; readings stand
    s2 = shift(Q1_STORED, ['0.6'] * 5)
    s2q = shift(s2, ['-0.7'] * 5)
    for name, fm, want_s2, want_q, wl in (
            ('S2 site 0.05 % in seed 7', {(S2C, '7'): dict(act={'encoding_neo.emb_lif': 0.0005})}, 'fail', 'pass', ('G1', 'G2', 'G3')),
            ('S2 last site 60 % in seed 1024', {(S2C, '1024'): dict(act={'time_block.Mem.1.lif': 0.6})}, 'fail', 'pass', ('G1', 'G2', 'G3')),
            ('S2q query LIF 60 % in seed 2026', {(S2QC, '2026'): dict(act={QL: 0.6})}, 'pass', 'fail', ('G3',)),
            ('S2q site 0.0 in seed 42', {(S2QC, '42'): dict(act={'time_block.Mem.0.lif': 0.0})}, 'pass', 'fail', ('G3',)),
            ('activity exactly at the bounds 0.001 / 0.5', {(S2C, '7'): dict(act={'encoding_neo.emb_lif': 0.001, 'time_block.Mem.1.lif': 0.5}),
                                                            (S2QC, '7'): dict(act={QL: 0.5})}, 'pass', 'pass', ())):
        root, cls = tree(s2, s2q, files=True, fmut=fm)
        o = judge(cls, art=True, code=True)
        lab = {'G1': o['labels']['soma_label'], 'G2': o['labels']['reference_label'], 'G3': o['labels']['spike_label']}
        ok(f'F {name}: S2 {want_s2}, S2q {want_q}; withheld labels {wl}; readings stand',
           o['activity']['S2']['result'] == want_s2 and o['activity']['S2q']['result'] == want_q
           and all(lab[k].startswith(f'{k} label withheld') == (k in wl) for k in lab)
           and o['readings'] == dict(G1='shown', G2='not shown', G3='shown'), (o['activity']['S2']['outside'], o['activity']['S2q']['outside']))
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
    ok('H energy ratio exactly 1.5: bar A pass at the printed values, withheld', c['bar'] == 'pass' and J.reading(c) == 'withheld'
       and c['energy_exact'] == '3/2', (c['bar'], c['rounding']))
    ok('H (Codex BX-07) accuracy +1.0 %p in every seed (better at every corner) but energy at 1.5: the comparison status is withheld '
       '(a bar flip withholds the whole comparison, so the joint G1 input is withheld too)',
       c['verdict'] == 'better' and c.get('status') == 'withheld' and 'bar' in c['rounding'], (c['verdict'], c.get('status'), c['rounding']))
    ok('H (Codex BX2-13) the energy ratio interval for the P7 scoring: 11.995 / 8.005 .. 12.005 / 7.995 (exact, by hand)',
       c['energy_x_interval_exact'] == [str(Fr('11.995') / Fr('8.005')), str(Fr('12.005') / Fr('7.995'))]
       and c['energy_x_interval'][0] < 1.5 < c['energy_x_interval'][1], c['energy_x_interval'])
    # ---- fail-closed: run files
    import torch
    ok('CSV_HEAD = the smoke / stored headers (independent copy)', J.CSV_HEAD == {'best_log_0.csv': BL_HEAD.split(','),
       'final+result.csv': [x.strip() for x in FR_HEAD.split(',')]})
    FCASES = [('gate folder absent', dict(gate_nodir=True), 'not a real folder'),
              ('gate config.pt neo_dend graded', dict(gate=dict(cfg_mut=lambda c: c.update(neo_dend='graded'))), 'config.pt differs'),
              ('S2 config.pt neo_dend lif', {(S2C, '7'): dict(cfg_mut=lambda c: c.update(neo_dend='lif'))}, 'config.pt differs'),
              ('S2q config.pt neo_dend none', {(S2QC, '7'): dict(cfg_mut=lambda c: c.update(neo_dend='none'))}, 'config.pt differs'),
              ('S2 config.pt neo_qform branch_proj', {(S2C, '42'): dict(cfg_mut=lambda c: c.update(neo_qform='branch_proj'))}, 'config.pt differs'),
              ('S2 config.pt neo_linrec 1', {(S2C, '42'): dict(cfg_mut=lambda c: c.update(neo_linrec=1))}, 'config.pt differs'),
              ('S2q config.pt extra key', {(S2QC, '123'): dict(cfg_mut=lambda c: c.update(neo_new=1))}, 'config.pt differs'),
              ('S2 config.pt without neo_dend', {(S2C, '123'): dict(cfg_mut=lambda c: c.pop('neo_dend'))}, 'config.pt differs'),
              ('S2 best_log_0.csv 29 epochs', {(S2C, '7'): dict(epochs=29)}, 'best_log_0.csv epochs'),
              ('S2q final+result f1 differs', {(S2QC, '2026'): dict(fr_mut=lambda v: v.update(f1='0.900000'))}, 'final+result.csv != RESULT'),
              ('S2 final+result.csv with an extra field (Codex BX-14)', {(S2C, '2026'): dict(fr_mut=lambda v: v.update(kappa='5.111111, 9'))},
               'final+result.csv header / line widths'),
              ('S2 folder holding an S2q state dict', {(S2C, '7'): dict(wmut=lambda w: w.update(weights(S2QC)))}, 'not the registered rd_pop_lif_memd_dend model'),
              ('S2q folder without the query-LIF buffers', {(S2QC, '7'): dict(wmut=lambda w: [w.pop(k) for k in list(w) if 'q_lif' in k])},
               'not the registered rd_pop_lif_memd_dendq model'),
              ('S2 folder without a site tau', {(S2C, '7'): dict(wmut=lambda w: w.pop('time_block.Mem.1.lif.tau'))}, 'not the registered'),
              ('S2q query-LIF b 2 (same signature)', {(S2QC, '1024'): dict(wmut=lambda w: w.update({'data_block.0.ssa.q_lif.neuron.b': torch.ones(4) * 2}))},
               "query-LIF buffers are not the key LIF's"),
              ('S2 site tau 32 -> 31 (same signature)', {(S2C, '1024'): dict(wmut=lambda w: w.update({'time_block.Mem.0.lif.tau': torch.tensor([4., 8., 16., 31.])}))},
               'site tau buffers'),
              ('gate weights of S2 (not F)', dict(gate=dict(wmut=lambda w: w.update(weights(S2C)))), 'not the registered rd_pop_lif_memd model'),
              ('NaN in W_q', {(S2C, '123'): dict(wmut=lambda w: w['data_block.0.ssa.q_linear.weight'].__setitem__((0, 0), float('nan')))}, 'non-finite'),
              ('W_q all zero', {(S2QC, '123'): dict(wmut=lambda w: w['data_block.0.ssa.q_linear.weight'].zero_())}, 'squared sum'),
              ('S2 neuron_energy with a query-LIF row', {(S2C, '42'): dict(ne_mut=lambda r: r[:3] + [r[2].replace('data_block.0.ssa.k_lif.neuron', QL)] + r[3:])},
               'neuron_energy.csv modules'),
              ('S2 neuron_energy with the F site names', {(S2C, '42'): dict(ne_mut=lambda r: [x.replace('time_block.Mem.0.lif,', 'time_block.Mem.0.lif.neuron,') for x in r])},
               'neuron_energy.csv modules'),
              ('S2q neuron_energy rho 1.5', {(S2QC, '42'): dict(act={QL: 1.5})}, 'outside [0, 1]'),
              ('S2 neuron_energy header', {(S2C, '2026'): dict(ne_mut=lambda r: [r[0].replace('rho_syops', 'rho2')] + r[1:])}, 'header'),
              ('S2 neuron_energy NaN', {(S2C, '2026'): dict(ne_mut=lambda r: r[:2] + [r[2].replace(',1.0,', ',nan,', 1)] + r[3:])}, 'not finite'),
              # Codex BX-05: the file is bound to its RESULT row (kind / path / T / neurons per path; neo / hippo means = rho_neo / rho_hippo)
              ('S2 neuron_energy a site with path hippo', {(S2C, '7'): dict(ne_mut=lambda r: [x.replace('time_block.Mem.1.lif,lif,neo,11,1536.0',
                                                                                                  'time_block.Mem.1.lif,lif,hippo,11,1536.0') for x in r])},
               'path hippo'),
              ('S2 neuron_energy a site with T 4', {(S2C, '7'): dict(ne_mut=lambda r: [x.replace('encoding_neo.emb_lif,lif,neo,11,', 'encoding_neo.emb_lif,lif,neo,4,')
                                                                                         for x in r])}, 'T 4'),
              ('S2q neuron_energy the query LIF with 1536 neurons', {(S2QC, '7'): dict(ne_mut=lambda r: [x.replace(QL + ',lif,hippo,4,4224.0', QL + ',lif,hippo,4,1536.0')
                                                                                                          for x in r])}, 'neurons 1536.0'),
              ('S2 neuron_energy kind fft', {(S2C, '123'): dict(ne_mut=lambda r: [x.replace('time_block.Mem.0.lif,lif,', 'time_block.Mem.0.lif,fft,') for x in r])},
               'kind fft'),
              ('S2 neuron_energy a site rho changed (the row rho_neo kept)', {(S2C, '123'): dict(ne_mut=lambda r: [x.replace('time_block.Mem.0.lif,lif,neo,11,1536.0,0.012,',
                                                                                                                           'time_block.Mem.0.lif,lif,neo,11,1536.0,0.0125,') for x in r])},
               'is not the RESULT rho_neo'),
              ('S2q neuron_energy the query LIF rho changed (the row rho_hippo kept)', {(S2QC, '123'): dict(ne_mut=lambda r: [x.replace(QL + ',lif,hippo,4,4224.0,0.07,',
                                                                                                                                QL + ',lif,hippo,4,4224.0,0.071,') for x in r])},
               'is not the RESULT rho_hippo')]
    for name, fm, want in FCASES:
        root, cls = tree(s2, s2q, files=True, fmut=fm)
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
        return rows + ['SKIP(rc=1, no result) cond=rd_pop_lif_memd_dend seed=42 lr=0.01 val=0 out=x']

    def other(rows):
        r = dict(rows[0]); r['cond'] = POP
        return rows + [r]
    CASES = [('missing seed', drop(3), None, 'seeds'), ('duplicate row', dup, None, 'duplicate seed'),
             ('wrong sha', setf(1, 'sha', '1234567'), None, 'training sha'),
             ('S2q with the F parameter count', setf(1, 'params', '1083264'), None, 'params='),
             ('S2 row in the S2q folder name (_ndl)', lambda rows: setf(0, 'dir', rows[0]['dir'].replace('_ndg_', '_ndl_'))(rows), None, 'run folder'),
             ('S2 folder with the qa31 tag (_nqf1)', lambda rows: setf(0, 'dir', rows[0]['dir'].replace('_ndg_', '_nqf1_'))(rows), None, 'run folder'),
             ('a SKIP line', skip, None, 'not a RESULT line'), ('NaN f1', setf(0, 'f1', 'nan'), None, 'not finite'),
             ('a row of another condition (F) in the new suite', other, None, 'unexpected row'),
             ('extra field patch', setf(0, 'patch', '16'), None, 'unexpected row'), ('aux 0.1', setf(0, 'aux', '0.1'), None, 'aux=0.1'),
             ('epochs_run 29', setf(0, 'epochs_run', '29'), None, 'unexpected row'),
             ('gate f1 differs', None, lambda g: g.update(f1='0.919581'), 'differs from the stored row'),
             ('gate seed 7', None, lambda g: g.update(seed='7'), 'want 1, seed 42'),
             ('gate wrong sha', None, lambda g: g.update(sha='1234567'), 'registering commit'),
             ('new seed 99', setf(0, 'seed', '99'), None, 'unexpected seed'),
             ('f1 with 5 decimals', setf(0, 'f1', '0.92002'), None, 'not a plain decimal')]
    for name, mut, gm, want in CASES:
        root, cls = tree(s2, s2q, mutate=mut, gate=gm)
        msg = stops(cls)
        ok(f'stop: {name}', msg is not None and want in msg, msg)
        shutil.rmtree(root)
    # stored rows tampered -> hash stop (Q1 / Q0 of qa31t, F of rd / qa15t)
    for su, a_, sd_ in (('flif-v1-mitbih-qa31t', ' cond=rd_pop_lif_memd_q1 dataset', '1024'), ('flif-v1-mitbih-qa31t', ' cond=rd_pop_lif_memd_q0 dataset', '7'),
                        ('flif-v1-mitbih-qa15t', ' cond=rd_pop_lif_memd dataset', '1024'), ('flif-v1-mitbih-rd', ' cond=rd_pop_lif_memd dataset', '7')):
        root, cls = tree(s2, s2q)
        p = os.path.join(cls, su, 'raw.txt')
        L = open(p).read().split('\n')
        i = next(k for k, ln in enumerate(L) if a_ in ln and ' val=0 ' in ln and ' pe=0 ' in ln and ' patch=' not in ln
                 and f' seed={sd_} ' in ln and ' epochs=30 ' in ln)
        L[i] = L[i].replace(' time_s=', ' time_s=1', 1)
        open(p, 'w').write('\n'.join(L))
        J._RAW.clear()
        msg = stops(cls)
        ok(f'stop: a stored row of {su}{a_.split()[0]} changed (content hash)', msg is not None and 'content fixed at registration' in msg, msg)
        shutil.rmtree(root)
    # ---- config.pt checks (manifest + switch + run-specific keys)
    m = json.load(open(J.MANIFEST))
    d_dir = '/x/flif-v1-mitbih-qa35t/MITBIH/261224/261224+rest/seed42_y'
    for cond in (S2C, S2QC, POP):
        c = {k: (torch.device(v['__device__']) if isinstance(v, dict) and '__device__' in v else v) for k, v in m['base'].items()}
        c.update(seed=42, neo_dend=DD[cond], date='261224', model_params=int(REAL_PARAMS[cond]), save_result_path=d_dir,
                 save_log_path=d_dir + '/log', save_model_state_path=d_dir + '/model_state')
        d = dict(dir=d_dir, params=REAL_PARAMS[cond])
        x = J.sp(cond)
        ok(f'cfg {cond}: the registered config passes', J.cfg_problems(c, d, x, '42') == {}, J.cfg_problems(c, d, x, '42'))
        c2 = dict(c); c2['neo_dend'] = 'lif' if DD[cond] != 'lif' else 'graded'
        ok(f'cfg {cond}: the wrong neo_dend is flagged', 'neo_dend' in J.cfg_problems(c2, d, x, '42'))
        c3 = dict(c); c3['neo_dend'] = 0
        ok(f'cfg {cond}: neo_dend of the wrong type is flagged', 'neo_dend' in J.cfg_problems(c3, d, x, '42'))
        c4 = dict(c); c4['neo_key_mem'] = 'graded'
        ok(f'cfg {cond}: a qa32 key option is flagged', 'neo_key_mem' in J.cfg_problems(c4, d, x, '42'))
    q31 = json.load(open(os.path.join(HERE, 'qa31_config_manifest.json')))['base']
    ok('manifest: 156 base keys, delta seed / neo_dend, neo_dend not in the base; = the qa31 base + neo_qform / neo_key_mem none + '
       'attn_causal 0 (qa33, the base f543121da)',
       len(m['base']) == 156 and set(m['delta']) == {'seed', 'neo_dend'} and 'neo_dend' not in m['base']
       and set(m['base']) == set(q31) | {'neo_qform', 'neo_key_mem', 'attn_causal'} and m['base']['neo_qform'] == 'none'
       and m['base']['neo_key_mem'] == 'none' and type(m['base']['attn_causal']) is int and m['base']['attn_causal'] == 0
       and all(type(m['base'][k]) is type(v) and m['base'][k] == v for k, v in q31.items()), len(m['base']))
    # ---- code check helpers
    T = 'NSMT/nsmt_flif_v1/classification/'
    ok('outside_change: an executable file below results/ is outside the registered change',
       J.outside_change([T + 'results/flif-v1-qa35/run.py', T + 'qa_20261224/x.sh']) == [T + 'results/flif-v1-qa35/run.py', T + 'qa_20261224/x.sh'])
    ok('outside_change: text results and the registered files are allowed', J.outside_change([T + 'results/flif-v1-qa35-mitbih/summary.md',
       T + 'neurons.py', T + 'scripts/run_mitbih4.sh', T + 'qa35_efficiency.py', T + 'scripts/check_qa35_cmd.sh']) == [])
    ok('outside_change: train.py / energy.py / an older judge are outside', J.outside_change([T + 'train.py', T + 'energy.py', T + 'summarize_qa31.py'])
       == [T + 'train.py', T + 'energy.py', T + 'summarize_qa31.py'])
    real_blobs = dict(J.TRAIN_BLOBS)                         # planted 40-hex values (independent of the registration fill)
    J.TRAIN_BLOBS = {f: f'{i + 1:040x}' for i, f in enumerate(sorted(J.TRAIN_CHANGED))}
    try:
        ok('blob_problems: the reviewed contents pass', J.blob_problems(lambda f: J.TRAIN_BLOBS[f]) == [])
        ok('blob_problems: one training file with other contents is rejected', J.blob_problems(
           lambda f: '0' * 40 if f.endswith('/neurons.py') else J.TRAIN_BLOBS[f]) == [T + 'neurons.py'])
        ok('blob_problems: a failed lookup (None) is a problem (Codex BX-09)', len(J.blob_problems(
           lambda f: None if f.endswith('/model.py') else J.TRAIN_BLOBS[f])) == 1)
        ok('blob_problems: a lookup that is not 40-hex is a problem', len(J.blob_problems(
           lambda f: 'HEAD' if f.endswith('/model.py') else J.TRAIN_BLOBS[f])) == 1)
        J.TRAIN_BLOBS[T + 'layers.py'] = None
        ok('blob_problems: a None registered value with a None lookup is a problem, never a match (Codex BX-09)', len(J.blob_problems(
           lambda f: None if f.endswith('/layers.py') else J.TRAIN_BLOBS[f])) == 2)
        J.TRAIN_BLOBS[T + 'layers.py'] = 'A' * 40
        ok('blob_problems: an upper-case registered value is a problem', len(J.blob_problems(lambda f: J.TRAIN_BLOBS[f])) >= 1)
    finally:
        J.TRAIN_BLOBS = real_blobs
    ok('TRAIN_BLOBS filled (40-hex)', all(isinstance(v, str) and len(v) == 40 for v in J.TRAIN_BLOBS.values()), J.TRAIN_BLOBS)
    ok('real KEYSIG: F = the stored signature, S2 / S2q = the smoke checkpoints (written out)', REAL_KEYSIG == {
       POP: '7507cb5d5febaa53bec169db8dd753151b7929cca7160de45209bd99e5a8153b',
       S2C: 'd876ff106559b76b273f0910d9b01c6b64dc4c5940d93a6f5bc23594616c17ac',
       S2QC: 'f9a7ab80ec1925fd04eb3466b7716aa3fc937a4d306c5444ba4f22a589220c8a'}, REAL_KEYSIG)
    ok('registered parameter counts = the smoke rows (independent copy)', all(str(J.PARAMS[c]) == REAL_PARAMS[c] for c in REAL_PARAMS))
    ok('registered folder names = the smoke folders (independent copy)', all(J.base_name(J.sp(c), '42') == REAL_BASE[c].format(s='42')
                                                                             for c in REAL_BASE))
    ok('neuron-energy modules = the smoke files', J.NE_MODS[S2C] == NEM and J.NE_MODS[S2QC] == NEMQ)
    ok('activity bounds 0.001 / 0.5', (J.ACT_LO, J.ACT_HI) == (0.001, 0.5))
    print(f'{NPASS[0]} PASS, {len(FAILS)} FAIL')
    print('ALL PASS' if not FAILS else f'FAILED {len(FAILS)}: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
