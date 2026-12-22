"""MODI 2026-12-23 (qa29 X1): tests of summarize_qa29.py on a fake result tree with planted answers (nothing trained). The stored
rows are the real committed raw.txt files (copied); the gate and the new rows are planted. Every registered reading / label branch
is checked against planted values, and every fail-closed stop is triggered once. Codex BB: the exact rounding counterexamples (P1-2),
the reverse bar (P2-1), the run files of the gate and the new runs (P1-1, fake folders with config.pt / weights / CSV files), the key
count read from the manifest and a never-registered path for the code check (P1-3).
usage (forecasting folder): python test_summarize_qa29.py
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
import summarize_qa29 as J  # noqa: E402

SHA = 'abcdef123'
REAL_CLS = os.path.join(HERE, '..', 'classification', 'results')
S5 = ('42', '7', '2026', '123', '1024')
# real run folder names (copied from the smoke run folders the code wrote, scratch-qa29-smoke-e1, seed 42; written out here
# independently of summarize_qa29.base_name)
REAL_BASE = {
    'rd_pop_lif_spk': 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_wdx',
    'rd_pop_lif_spk_nqk': 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nkey_nresms_nalif_psi0.5_wdx',
    'rd_pop_lif_memd': 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx'}
REAL_RUN = ('261223+{c}_lr0.01_v0_wdx+seed{s}+model+myModel+keep_ratio+0.15+patch_size+32+time_num_layers+2+embed_dim+384+num_heads+8'
            '+alpha+0.0+mlp_ratios+1.0+epoch+30+lr+0.01+gating+attn')
F_STORED = dict(zip(S5, (0.919580, 0.916718, 0.915101, 0.918246, 0.909957)))    # flif-v1-mitbih-rd / -qa15t (written out here)
FAILS, NPASS = [], [0]


def ok(name, cond, msg=''):
    if cond:
        NPASS[0] += 1
    else:
        print(f'FAIL {name}  {msg}')
        FAILS.append(name)


def strict_rows(path):
    J._RAW.clear()
    return J.strict_raw(path)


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
    d.update(cond=cond, seed=seed, sha=SHA, time_s='2500', params='1230720' if cond != 'rd_pop_lif_memd' else '1083264')
    d['f1'] = f'{f1:.6f}'
    d['syn_energy_uJ'] = f'{energy:.2f}'
    d['dir'] = os.path.join(os.path.abspath(cls), '..', 'log', suite, 'MITBIH', '261223', REAL_RUN.format(c=cond, s=seed),
                            REAL_BASE[cond].format(s=seed))
    d['dir'] = os.path.normpath(d['dir'])
    return d


FR_HEAD = ('shuffle_replay, loss, overall_acc, average_acc, f1, precision, sensitivity, total_op, ACop, MACop, capacity, firing_rate, '
           'energy, acc0, acc1, acc2, acc3, acc4, f1_0, f1_1, f1_2, f1_3, f1_4, neuron_lif_uJ, neuron_model_fft_uJ, '
           'neuron_model_direct_uJ, total_fft_uJ, total_direct_uJ, rho_neo, rho_hippo, n_spiking_layers, kappa, n_test')
BL_HEAD = 'epoch,train_loss,train_ce,train_mse,val_loss,val_ce,val_mse,val_tot_acc,val_acc,val_f1,val_pre'


def materialize(d, cond, seed, epochs=30, cfg_mut=None, fr_mut=None):
    """the run folder of a planted row: model_state/{config.pt, best+model.pt}, log/{best_log_0.csv, final+result.csv}"""
    import torch
    ms, lg = os.path.join(d['dir'], 'model_state'), os.path.join(d['dir'], 'log')
    os.makedirs(ms)
    os.makedirs(lg)
    m = json.load(open(J.MANIFEST))
    c = {k: (torch.device(v['__device__']) if isinstance(v, dict) and '__device__' in v else v) for k, v in m['base'].items()}
    c.update(seed=int(seed), neo_key_neo=int(cond == J.QK), date=d['dir'].split('/')[-3], model_params=int(d['params']),
             save_result_path=d['dir'], save_log_path=d['dir'] + '/log', save_model_state_path=d['dir'] + '/model_state')
    c.update(J.MANIFEST_EXC[cond])
    if cfg_mut:
        cfg_mut(c)
    torch.save(c, os.path.join(ms, 'config.pt'))
    open(os.path.join(ms, 'best+model.pt'), 'wb').write(b'weights ' + d['dir'].encode())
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


def tree(qs, qk, mutate=None, gate=None, qs_copy=False, files=False, fmut=None):
    """a fake result tree: the real stored raw files + the planted gate and new rows; qs / qk = macro-F1 per seed (fractions)"""
    root = tempfile.mkdtemp(prefix='qa29test_')
    cls = os.path.join(root, 'classification', 'results')
    for su in ('flif-v1-mitbih-rd', 'flif-v1-mitbih-qa15t', 'flif-v1-mitbih-r1', 'flif-v1-mitbih-rdo'):
        os.makedirs(os.path.join(cls, su))
        shutil.copy(os.path.join(REAL_CLS, su, 'raw.txt'), os.path.join(cls, su, 'raw.txt'))
    g = dict(stored_row('flif-v1-mitbih-rd', 'rd_pop_lif_memd', '42'))
    g.update(sha=SHA, time_s='999')
    g['dir'] = new_row(cls, J.GM, 'rd_pop_lif_memd', '42', 0.919580, 7.71, g)['dir']
    g['f1'] = '0.919580'
    if gate:
        gate(g)
    if files and not (fmut and fmut.get('gate_nodir')):
        materialize(g, J.POP, '42', **(fmut or {}).get('gate', {}))
    os.makedirs(os.path.join(cls, J.GM))
    open(os.path.join(cls, J.GM, 'raw.txt'), 'w').write(fmt(g) + '\n')
    tq = stored_row('flif-v1-mitbih-r1', 'nsmt4q_pop_lif_msn_sde', '42')
    rows = []
    for s in S5:
        if qs_copy and s in ('42', '7', '2026'):
            d = dict(stored_row('flif-v1-mitbih-r1', 'nsmt4q_pop_lif_msn_sde', s))
            r = new_row(cls, J.ST, 'rd_pop_lif_spk', s, float(d['f1']), float(d['syn_energy_uJ']), d)
        else:
            r = new_row(cls, J.ST, 'rd_pop_lif_spk', s, qs[s], 8.80, tq)
        rows.append(r)
        rows.append(new_row(cls, J.ST, 'rd_pop_lif_spk_nqk', s, qk[s], 8.70, tq))
    if files:
        for r in rows:
            kw = (fmut or {}).get((r['cond'], r['seed']), {})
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


def per(base, dd):
    """per-seed values base[s] + dd[i] (%p) as fractions"""
    return {s: base[s] - x / 100. for s, x in zip(S5, dd)}


def main():
    # ---- case A: F - Qs +0.60 every seed (shown); Qs - QKs -0.02 (not shown); F - QKs +0.58 (shown)
    qs = per(F_STORED, [0.60] * 5)
    qk = per(qs, [-0.02] * 5)
    root, cls = tree(qs, qk)
    o = judge(cls)
    ok('A C1 verdict better / shown', o['C1']['verdict'] == 'better' and o['readings']['C1'] == 'shown', str(o['C1']['verdict']))
    ok('A C1 mean +0.60', abs(o['C1']['mean_d'] - 0.60) < 1e-9, o['C1']['mean_d'])
    ok('A C1 per seed', all(abs(x - 0.6) < 1e-9 for x in o['C1']['d']))
    ok('A C1 energy F / Qs', abs(o['C1']['energy_x'] - (sum(F_E.values()) / 5) / 8.80) < 1e-9, o['C1']['energy_x'])
    ok('A readout label: graded better, setting, parameter note, no necessity claim',
       o['readout_label'].startswith('MIT-BIH, 11 tokens, relative position bias off: the graded direct membrane query (BN only) is clearly better')
       and '147,456' in o['readout_label'] and 'no claim that graded membranes are necessary' in o['readout_label'], o['readout_label'])
    ok('A C2 not shown', o['C2']['verdict'] == 'no clear difference' and o['readings']['C2'] == 'not shown', o['readings']['C2'])
    ok('A routing label: the replacement stated, no clear difference, no bar note, unseparated effects listed',
       'keeps the Hippocampus keys (Qs) was compared with the model whose keys are replaced by keys from the Neocortex spikes (QKs) -> no '
       'clear difference (not an equivalence)' in o['routing_label'] and 'adoption bar' not in o['routing_label']
       and 'removing the Hippocampus content' in o['routing_label'] and 'gradient path' in o['routing_label'], o['routing_label'])
    ok('A C3 shown', o['readings']['C3'] == 'shown' and abs(o['C3']['mean_d'] - 0.58) < 1e-9, o['C3']['mean_d'])
    ok('A topology label (C3 = C1 + C2 noted, parameter note)', 'the graded direct Q-only routing is clearly better' in o['topology_label']
       and 'not a SpikeWeave reproduction' in o['topology_label'] and 'C3 = C1 + C2 seed by seed' in o['topology_label']
       and '147,456' in o['topology_label'], o['topology_label'])
    ok('A bars: C1 bar A pass, bar B below; status = verdict', o['C1']['bar'] == 'pass' and o['C1']['bar_rev'] == 'below'
       and o['C1']['status'] == 'better' and o['C1']['mean_exact'] == '3/5', (o['C1']['bar'], o['C1']['bar_rev'], o['C1']['mean_exact']))
    ok('A gate passes, 1 row, 39 fields compared', len(o['gates']) == 1 and o['gates'][0]['fields'] == 39, o['gates'])
    ok('A rows 10', o['rows'] == 10)
    ok('A report-only 3-seed F - B uses N50 rows', o['REF3']['F_B']['n'] == 3
       and abs(o['REF3']['F_B']['mean_d'] - 100 * ((0.919580 + 0.916718 + 0.915101) - (0.915166 + 0.918885 + 0.914832)) / 3) < 1e-9,
       o['REF3']['F_B']['mean_d'])
    ok('A Qs reproduction note: 0 / 3 equal (planted f1 differ)', o['qs_repro']['n_equal'] == 0 and 'f1' in str(o['qs_repro']['per_seed']['42']['diff']))
    ok('A no rounding flags', o['rounding_flags'] == [], o['rounding_flags'])
    md = J.markdown(o)
    ok('A markdown has the three labels', all(k in md for k in ('readout label (C1)', 'routing label (C2)', 'topology label (C3)')))
    shutil.rmtree(root)
    # ---- case B: Qs - QKs -1.0 in 4 seeds, +0.1 in one: reversed (QKs better); F - QKs -0.8 x 4, +0.3 -> mean -0.58
    qs = per(F_STORED, [0.2] * 5)
    qk = {s: qs[s] + x / 100. for s, x in zip(S5, [1.0, 1.0, 1.0, 1.0, -0.1])}
    root, cls = tree(qs, qk)
    o = judge(cls)
    ok('B C2 worse / reversed', o['C2']['verdict'] == 'worse' and o['readings']['C2'] == 'reversed', o['C2'])
    ok('B routing label: the replacement is clearly better, reverse bar B reported', 'replacing the keys by Neocortex-spike keys is clearly '
       'better in this configuration (reverse bar B pass' in o['routing_label'] and o['C2']['bar_rev'] == 'pass', o['routing_label'])
    ok('B C1 +0.2 not shown? (bar: energy F/Qs < 1.5 and mean >= 0.1 -> bar only)', o['readings']['C1'] == 'bar only', o['readings']['C1'])
    ok('B C3 F - QKs = +0.2 - 1.0 in 4 seeds (+0.3 in one), mean -0.58: reversed, topology label', o['readings']['C3'] == 'reversed'
       and o['C3']['neg'] == 4 and abs(o['C3']['mean_d'] + 0.58) < 1e-9 and 'the SpikeWeave-inspired spike Q/K routing is clearly better' in o['topology_label']
       and 'not a SpikeWeave reproduction' in o['topology_label'], (o['readings']['C3'], o['C3']))
    ok('B readout label: no clear difference + bar A note', 'no clear difference between the graded direct' in o['readout_label']
       and '(adoption bar A passed only; no accuracy claim)' in o['readout_label'], o['readout_label'])
    shutil.rmtree(root)
    # ---- case C: Qs - QKs +0.3 every seed -> bar only; F - Qs -0.7 every seed -> reversed
    qs = per(F_STORED, [-0.7] * 5)
    qk = per(qs, [0.3] * 5)
    root, cls = tree(qs, qk)
    o = judge(cls)
    ok('C C2 bar only', o['readings']['C2'] == 'bar only', o['readings']['C2'])
    ok('C routing label with the bar A note', '(adoption bar A passed only; no accuracy claim)' in o['routing_label'])
    ok('C C1 reversed and label (reverse bar B pass)', o['readings']['C1'] == 'reversed' and o['C1']['bar_rev'] == 'pass'
       and 'the spike-projected query is clearly better than the graded direct membrane query' in o['readout_label']
       and 'reverse bar B pass' in o['readout_label'], o['readout_label'])
    ok('C C3 F - QKs = -0.7 + 0.3 = -0.4: no clear difference, reverse bar B passed only (QKs / F energy <= 1.5)',
       o['readings']['C3'] == 'reverse bar only' and abs(o['C3']['mean_d'] + 0.4) < 1e-9
       and 'no clear difference between the graded direct Q-only' in o['topology_label']
       and '(reverse adoption bar B passed only; no accuracy claim)' in o['topology_label'],
       (o['readings']['C3'], o['C3']['mean_d']))
    shutil.rmtree(root)
    # ---- case D: direction rule: mean +0.52 but 3 / 5 seeds -> no clear difference
    qs = per(F_STORED, [1.0, 1.0, 1.0, -0.2, -0.2])
    qk = per(qs, [0.0] * 5)
    root, cls = tree(qs, qk)
    o = judge(cls)
    ok('D C1 mean >= 0.5 with 3 / 5 seeds: no clear difference', o['C1']['verdict'] == 'no clear difference' and o['C1']['mean_d'] > 0.5
       and o['C1']['pos'] == 3, o['C1'])
    shutil.rmtree(root)
    # ---- case E: rounding boundary: F - Qs = +0.5000 every seed -> withheld
    qs = per(F_STORED, [0.5] * 5)
    qk = per(qs, [0.0] * 5)
    root, cls = tree(qs, qk)
    o = judge(cls)
    ok('E C1 withheld at the rounding boundary (status, reading, label; no clearly-better text)', o['readings']['C1'] == 'withheld'
       and o['C1']['status'] == 'withheld' and o['C1']['verdict'] == 'better'
       and o['readout_label'].startswith('withheld (rounding boundary): no registered label is drawn')
       and 'clearly better' not in o['readout_label'], (o['readings']['C1'], o['readout_label'][:90]))
    md = J.markdown(o)
    row = [ln for ln in md.splitlines() if ln.startswith('| C1 ')][0]
    cols = [x.strip() for x in row.strip('|').split('|')]
    ok('E markdown C1 row: verdict, bar A, bar B and reading columns all withheld', [cols[i] for i in (4, 6, 7, 8)] == ['withheld'] * 4, cols)
    ok('E rounding flag recorded', any(f.startswith('C1') for f in o['rounding_flags']), o['rounding_flags'])
    shutil.rmtree(root)
    # ---- case F: the new Qs rows equal the stored Qs rows (seeds 42 / 7 / 2026) -> reproduction note 3 / 3
    qs = per(F_STORED, [0.3] * 5)
    qk = per(qs, [0.0] * 5)
    root, cls = tree(qs, qk, qs_copy=True)
    o = judge(cls)
    ok('F Qs reproduction note 3 / 3', o['qs_repro']['n_equal'] == 3 and o['qs_repro']['text'].endswith('for 3 / 3 seeds'), o['qs_repro']['text'])
    ok('F 3-seed F - Qs report = the N10 value (+0.33)', abs(o['REF3']['F_Qs3']['mean_d'] - 0.3277) < 1e-3, o['REF3']['F_Qs3']['mean_d'])
    shutil.rmtree(root)
    # ---- case G (Codex BB P2-1): Qs - QKs -0.3 every seed -> no clear difference, reverse bar B passed only
    qs = per(F_STORED, [0.3] * 5)
    qk = {s: qs[s] + 0.003 for s in S5}
    root, cls = tree(qs, qk)
    o = judge(cls)
    ok('G C2 -0.3: reverse bar only (bar A below, bar B pass)', o['readings']['C2'] == 'reverse bar only' and o['C2']['bar'] == 'below'
       and o['C2']['bar_rev'] == 'pass', (o['readings']['C2'], o['C2']['bar'], o['C2']['bar_rev']))
    ok('G routing label with the reverse bar note', '(reverse adoption bar B passed only; no accuracy claim)' in o['routing_label'])
    shutil.rmtree(root)
    # ---- case H (Codex BB P1-2): the exact rounding counterexamples of the audit (5 pairs, equal energy)
    B = {s: dict(f1='0.900000', syn_energy_uJ='8.00') for s in S5}
    for fa, want_v, want_bar, want_r in (('0.905001', 'better', 'pass', 'shown'), ('0.901001', 'no clear difference', 'pass', 'bar only'),
                                         ('0.905000', 'better', 'pass', 'withheld'), ('0.901000', 'no clear difference', 'pass', 'withheld'),
                                         ('0.899000', 'no clear difference', 'below', 'withheld'), ('0.898999', 'no clear difference', 'below',
                                                                                                    'reverse bar only')):
        A = {s: dict(f1=fa, syn_energy_uJ='8.00') for s in S5}
        with contextlib.redirect_stdout(io.StringIO()):
            c = J.cmp(A, B, S5, 'f1', 'H')
        ok(f'H {fa} / 0.900000 x 5: {want_v}, bar A {want_bar}, reading {want_r}', c['verdict'] == want_v and c['bar'] == want_bar
           and J.reading(c) == want_r, (c['verdict'], c['bar'], c['bar_rev'], J.reading(c), c['rounding']))
    A = {s: dict(f1='0.910000', syn_energy_uJ='12.00') for s in S5}
    Bx = {s: dict(f1='0.900000', syn_energy_uJ='8.00') for s in S5}
    with contextlib.redirect_stdout(io.StringIO()):
        c = J.cmp(A, Bx, S5, 'f1', 'H')
    ok('H energy ratio exactly 1.5 (12.00 / 8.00): bar A pass at the printed values, withheld (a corner exceeds 1.5)',
       c['bar'] == 'pass' and J.reading(c) == 'withheld' and c['energy_exact'] == '3/2', (c['bar'], c['rounding'], c['energy_exact']))
    for bad_f1, msg in (('0.91358', '6 decimals'), ('9.1358e-01', '6 decimals')):
        A = {s: dict(f1=bad_f1, syn_energy_uJ='8.00') for s in S5}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                J.cmp(A, B, S5, 'f1', 'H')
            ok(f'H f1={bad_f1} stops (not 6 decimals)', False)
        except J.Stop:
            ok(f'H f1={bad_f1} stops (not 6 decimals)', True)
    A = {s: dict(f1='0.910000', syn_energy_uJ='8.0') for s in S5}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            J.cmp(A, B, S5, 'f1', 'H')
        ok('H syn_energy_uJ=8.0 stops (not 2 decimals)', False)
    except J.Stop:
        ok('H syn_energy_uJ=8.0 stops (not 2 decimals)', True)
    # ---- case J (Codex BB P1-1): run files of the gate and the 10 new runs
    qs = per(F_STORED, [0.3] * 5)
    qk = per(qs, [0.0] * 5)
    root, cls = tree(qs, qk, files=True)
    o = judge(cls, art=True)
    ok('J run files: gate + 10 new run folders checked (config.pt, weights, best_log 0..29, final+result)', len(o['weights_sha256']) == 11,
       len(o['weights_sha256']))
    shutil.rmtree(root)
    FCASES = [('gate folder absent', dict(gate_nodir=True), 'not a real folder'),
              ('gate config.pt neo_readout spike (no F exception)', dict(gate=dict(cfg_mut=lambda c: c.update(neo_readout='spike'))),
               'config.pt differs'),
              ('QKs config.pt neo_key_neo 0', {(J.QK, '7'): dict(cfg_mut=lambda c: c.update(neo_key_neo=0))}, 'config.pt differs'),
              ('QKs best_log_0.csv 29 epochs', {(J.QK, '7'): dict(epochs=29)}, 'best_log_0.csv epochs'),
              ('Qs final+result f1 differs', {(J.QS, '2026'): dict(fr_mut=lambda v: v.update(f1='0.900000'))}, 'final+result.csv != RESULT'),
              ('Qs final+result energy differs', {(J.QS, '123'): dict(fr_mut=lambda v: v.update(energy='9.99 uJ'))}, 'final+result.csv'),
              ('QKs final+result n_test differs', {(J.QK, '1024'): dict(fr_mut=lambda v: v.update(n_test='32832'))}, 'final+result.csv'),
              ('gate final+result total_fft differs', dict(gate=dict(fr_mut=lambda v: v.update(total_fft_uJ='1.000000'))), 'final+result.csv')]
    for name, fm, want in FCASES:
        root, cls = tree(qs, qk, files=True, fmut=fm)
        msg = stops(cls, art=True)
        ok(f'stop (run files): {name}', msg is not None and want in msg, msg)
        shutil.rmtree(root)
    root, cls = tree(qs, qk, files=True)
    d7 = [d for d in strict_rows(os.path.join(cls, J.ST, 'raw.txt')) if d['cond'] == J.QS and d['seed'] == '7'][0]
    bl = os.path.join(d7['dir'], 'log', 'best_log_0.csv')
    t = open(bl).read().rstrip('\n').split('\n')
    t[-1] = t[-1].rsplit(',', 2)[0] + ',0.700000,' + t[-1].rsplit(',', 1)[1]
    open(bl, 'w').write('\n'.join(t) + '\n')
    msg = stops(cls, art=True)
    ok('stop (run files): Qs best_log_0.csv last val_f1 != RESULT f1', msg is not None and 'best_log_0.csv last epoch' in msg, msg)
    shutil.rmtree(root)
    # ---- fail-closed stops
    base_qs = per(F_STORED, [0.3] * 5)
    base_qk = per(base_qs, [0.0] * 5)

    def drop(i):
        return lambda rows: rows[:i] + rows[i + 1:]

    def dup(rows):
        return rows + [rows[0]]

    def setf(i, k, v):
        def f(rows):
            rows[i] = dict(rows[i]); rows[i][k] = v
            return rows
        return f

    def add(i, k, v):
        def f(rows):
            rows[i] = dict(rows[i]); rows[i][k] = v
            return rows
        return f

    def skip(rows):
        return rows + ['SKIP(rc=1, no result) cond=rd_pop_lif_spk seed=42 lr=0.01 val=0 out=x']

    def other(rows):
        r = dict(rows[0]); r['cond'] = 'rd_pop_lif_memd'
        return rows + [r]
    CASES = [('missing seed', drop(3), None, 'seeds'), ('duplicate row', dup, None, 'duplicate seed'),
             ('wrong sha', setf(1, 'sha', '1234567'), None, 'training sha'), ('wrong params', setf(1, 'params', '1083264'), None, 'params='),
             ('QKs folder with _nromemd', setf(1, 'dir', base_dir_bad()), None, 'run folder'), ('a SKIP line', skip, None, 'not a RESULT line'),
             ('NaN f1', setf(0, 'f1', 'nan'), None, 'not finite'), ('a row of another condition', other, None, 'unexpected row'),
             ('extra field', add(0, 'patch', '16'), None, 'unexpected row'), ('rho_neo None', setf(0, 'rho_neo', 'None'), None, 'not a number'),
             ('aux 0.1', setf(0, 'aux', '0.1'), None, 'aux=0.1'), ('epochs_run 29', setf(0, 'epochs_run', '29'), None, 'unexpected row'),
             ('gate f1 differs', None, lambda g: g.update(f1='0.919581'), 'differs from the stored row'),
             ('gate seed 7', None, lambda g: g.update(seed='7'), 'want 1, seed 42'),
             ('gate wrong sha', None, lambda g: g.update(sha='1234567'), 'registering commit'),
             ('new seed 99', setf(0, 'seed', '99'), None, 'unexpected seed')]
    for name, mut, gm, want in CASES:
        root, cls = tree(base_qs, base_qk, mutate=mut, gate=gm)
        msg = stops(cls)
        ok(f'stop: {name}', msg is not None and want in msg, msg)
        shutil.rmtree(root)
    # stored rows tampered -> hash stop
    root, cls = tree(base_qs, base_qk)
    p = os.path.join(cls, 'flif-v1-mitbih-r1', 'raw.txt')
    txt = open(p).read().replace('f1=0.914846', 'f1=0.914847', 1)
    open(p, 'w').write(txt)
    J._RAW.clear()
    msg = stops(cls)
    ok('stop: a stored row changed (content hash)', msg is not None and 'content fixed at registration' in msg, msg)
    shutil.rmtree(root)
    # ---- config.pt checks (manifest + switches + run-specific keys)
    import torch
    m = json.load(open(J.MANIFEST))
    d_dir = '/x/flif-v1-mitbih-qa29t/MITBIH/261223/261223+rest/seed42_y'
    for cond, key in (('rd_pop_lif_spk_nqk', 1), ('rd_pop_lif_spk', 0)):
        c = {k: (torch.device(v['__device__']) if isinstance(v, dict) and '__device__' in v else v) for k, v in m['base'].items()}
        c.update(seed=42, neo_key_neo=key, date='261223', model_params=1230720, save_result_path=d_dir, save_log_path=d_dir + '/log',
                 save_model_state_path=d_dir + '/model_state')
        d = dict(dir=d_dir, params='1230720')
        x = J.sp(cond)
        ok(f'cfg {cond}: the registered config passes', J.cfg_problems(c, d, x, '42') == {}, J.cfg_problems(c, d, x, '42'))
        c2 = dict(c); c2['neo_key_neo'] = 1 - key
        ok(f'cfg {cond}: the wrong switch is flagged', 'neo_key_neo' in J.cfg_problems(c2, d, x, '42'))
        c3 = dict(c); c3['neo_key_neo'] = bool(key)
        ok(f'cfg {cond}: a bool switch (type) is flagged', 'neo_key_neo' in J.cfg_problems(c3, d, x, '42'))
        c4 = dict(c); c4['neo_readout'] = 'memd'
        ok(f'cfg {cond}: neo_readout memd is flagged', 'neo_readout' in J.cfg_problems(c4, d, x, '42'))
        c5 = dict(c); c5['epoch'] = 1
        ok(f'cfg {cond}: epoch 1 is flagged', 'epoch' in J.cfg_problems(c5, d, x, '42'))
        c6 = dict(c); c6['extra_new_key'] = 0
        ok(f'cfg {cond}: an unknown key is flagged', '<keys>' in J.cfg_problems(c6, d, x, '42'))
    ok(f"manifest: {len(m['base'])} base keys (count read from the manifest; Codex BB P1-3), epoch 30, spike readout, no delta / runspec key",
       m['base']['epoch'] == 30 and m['base']['neo_readout'] == 'spike' and m['base']['neo_mtq'] == 'none'
       and not set(m['base']) & (set(m['delta']) | set(m['runspec'])), len(m['base']))
    # ---- code check helper
    never = 'NSMT/nsmt_flif_v1/classification/__never_registered_qa29__.py'
    ok('outside_change: results and every registered file pass, a never-registered path is flagged',
       J.outside_change(['NSMT/nsmt_flif_v1/classification/results/x/raw.txt'] + sorted(J.TRAIN_CHANGED) + sorted(J.NONTRAIN)) == []
       and J.outside_change([never]) == [never])
    ok('blob_problems: the reviewed contents pass, one changed training file is flagged',
       J.blob_problems(J.TRAIN_BLOBS.get) == []
       and J.blob_problems(lambda f: 'x' if f.endswith('/model.py') else J.TRAIN_BLOBS[f]) == ['NSMT/nsmt_flif_v1/classification/model.py'])
    import subprocess
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True).stdout.strip()
    wb = {f: subprocess.run(['git', '-C', top, 'hash-object', f], capture_output=True, text=True).stdout.strip() for f in J.TRAIN_CHANGED}
    ok('the working-tree training files = TRAIN_BLOBS (git hash-object; re-computed on the integrated tree)',
       J.blob_problems(wb.get) == [], J.blob_problems(wb.get))
    # ---- integration (prereg_draft section 10 step 1): other streams' files between BASE_SHA and INT_SHA, exact list
    r = subprocess.run(['git', '-C', top, 'diff', '--name-status', J.BASE_SHA, J.INT_SHA, '--', 'NSMT/nsmt_flif_v1', 'NSMT/scripts'],
                       capture_output=True, text=True)
    ns = [ln.split('\t') for ln in r.stdout.splitlines() if ln.strip()]
    ok(f'OTHER_NONTRAIN = git diff --name-status {J.BASE_SHA} {J.INT_SHA} (code scope), every entry added (A), none a qa29 file',
       r.returncode == 0 and {p for _, p in ns} == J.OTHER_NONTRAIN and all(s == 'A' for s, _ in ns)
       and not J.OTHER_NONTRAIN & (J.TRAIN_CHANGED | J.NONTRAIN_QA29), f'{len(ns)} entries, status {sorted({s for s, _ in ns})}')
    rp = lambda s, f: subprocess.run(['git', '-C', top, 'rev-parse', f'{s}:{f}'], capture_output=True, text=True).stdout.strip()
    ib = {f: rp(J.BASE_SHA, f) for f in J.TRAIN_CHANGED}
    ii = {f: rp(J.INT_SHA, f) for f in J.TRAIN_CHANGED}
    ok(f'every TRAIN_CHANGED file has the same blob at {J.BASE_SHA} and {J.INT_SHA} (the integration changed no training file)',
       all(ib[f] and ib[f] == ii[f] for f in J.TRAIN_CHANGED), {f.rsplit('/', 1)[-1]: (ib[f][:9], ii[f][:9]) for f in sorted(J.TRAIN_CHANGED)})
    tr = [f'NSMT/nsmt_flif_v1/classification/{f}' for f in ('train.py', 'utils.py', 'neurons.py', 'energy.py')]
    ok('outside_change: the other streams\' files pass; base training files outside TRAIN_CHANGED (train.py, utils.py, neurons.py, '
       'energy.py) are flagged', J.outside_change(sorted(J.OTHER_NONTRAIN)) == [] and J.outside_change(tr) == tr)
    print(f'{NPASS[0]} PASS, {len(FAILS)} FAIL')
    print('ALL PASS' if not FAILS else f'FAILED {FAILS}')
    sys.exit(1 if FAILS else 0)


def base_dir_bad():
    return ('/x/classification/log/flif-v1-mitbih-qa29t/MITBIH/261223/' + REAL_RUN.format(c='rd_pop_lif_spk_nqk', s='7') + '/'
            + REAL_BASE['rd_pop_lif_spk_nqk'].format(s='7').replace('_wdx', '_nromemd_wdx'))


F_E = dict(zip(S5, (7.71, 7.93, 7.94, 7.86, 7.81)))                                # stored F energies (written out here)

if __name__ == '__main__':
    main()
