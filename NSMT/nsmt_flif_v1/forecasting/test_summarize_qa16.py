"""MODI 2026-12-15: tests of summarize_qa16.py on a fake result tree with planted answers (nothing trained). Every reading the judge
prints is checked against values planted here, and every fail-closed stop is triggered once.
usage (forecasting folder): python test_summarize_qa16.py
"""
import copy
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa16 as J  # noqa: E402

SHA = 'abcdef123'
FIX = dict(overall_acc='0.983675', average_acc='0.905990', precision='0.923757', sensitivity='0.905990', f1_0='0.991458', f1_1='0.821832',
           f1_2='0.959852', f1_3='0.811716', f1_4='0.987767', acc0='0.993009', acc1='0.786315', acc2='0.958084', acc3='0.804979',
           acc4='0.987562', neuron_lif_uJ='1.636784', neuron_model_fft_uJ='1.636784', neuron_model_direct_uJ='1.636784',
           total_fft_uJ='9.074874', total_direct_uJ='9.074874', rho_neo='0.070160', rho_hippo='0.109827', n_test='32833')
S5 = J.S5
# planted test macro-F1 per key, the same in every seed unless a tuple
V = dict(F0=.9170, M0=.9140, U0=.9110, D0=.9100, L0=.9100, LM0=.9085, P0=.9165,
         F1=.9170, M1=.9185, U1=.9175, D1=.9210, L1=.9240, LM1=.9232, P1=.9110)
COND = dict(F=J.POP, M=J.NML, U=J.NQU, D=J.SF, L=J.LF, LM=J.LFN, P=J.NPOS)


# real run folder names, copied from the folders the registering code wrote (build check b7 and the smoke; seed 42), written out here
# independently of summarize_qa16.base_name (Codex U P2-6)
_R = 'seed42_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4'
REAL_BASE = {
    ('rd_pop_lif_memd', '0'): _R + '_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd', '1'): _R + '_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd_nml', '0'): _R + '_nope_xaquery_ng1_nomem_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd_nml', '1'): _R + '_xaquery_ng1_nomem_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd_nqu', '0'): _R + '_nope_xaquery_ng1_nqu_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd_nqu', '1'): _R + '_xaquery_ng1_nqu_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd_lf', '0'): _R + '_nope_xaquery_ng1_nlf_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd_lf', '1'): _R + '_xaquery_ng1_nlf_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd_lfnml', '0'): _R + '_nope_xaquery_ng1_nomem_nlf_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd_lfnml', '1'): _R + '_xaquery_ng1_nomem_nlf_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd_npos', '0'): _R + '_nope_xaquery_ng1_nomem_nqpos_nresms_nalif_psi0.5_nromemd_wdx',
    ('rd_pop_lif_memd_npos', '1'): _R + '_xaquery_ng1_nomem_nqpos_nresms_nalif_psi0.5_nromemd_wdx'}
# the parent folder of a stored 30-epoch run (flif-v1-mitbih-qa15t, rd_pop_lif_memd, seed 123), the tag and seed made generic
REAL_RUN = ('261215+{tag}+seed{s}+model+myModel+keep_ratio+0.15+patch_size+32+time_num_layers+2+embed_dim+384+num_heads+8+alpha+0.0'
            '+mlp_ratios+1.0+epoch+30+lr+0.01+gating+attn')
# parameter counts of the smoke rows (written out independently of summarize_qa16.PARAMS)
REAL_PARAMS = {('rd_pop_lif_memd_lf', '0'): '1084032', ('rd_pop_lif_memd_lf', '1'): '1084200', ('rd_pop_lif_memd_lfnml', '0'): '1084032',
               ('rd_pop_lif_memd_lfnml', '1'): '1084200', ('rd_pop_lif_memd_npos', '0'): '1087488', ('rd_pop_lif_memd_npos', '1'): '1087656'}


MAN_PATH = os.path.join(HERE, 'qa16_config_manifest.json')
LFS, NPS = ('rd_pop_lif_memd_lf', 'rd_pop_lif_memd_lfnml'), 'rd_pop_lif_memd_npos'


def full_cfg(x, s, d_dir, params):
    """config.pt of a new run as the runner writes it: the manifest base (read here with json, not through the judge), the switches
    written out here, and the run-specific keys"""
    import torch
    m = json.load(open(MAN_PATH))
    c = {k: (torch.device(v['__device__']) if isinstance(v, dict) else v) for k, v in m['base'].items()}
    cd = x['cond']
    c.update(seed=int(s), ssa_pe=int(x['pe']), neo_late_fuse=1 if cd in LFS else 0, neo_memoryless=cd in (LFS[1], NPS),
             neo_qpos=1 if cd == NPS else 0, date='261215', model_params=int(params), save_result_path=d_dir,
             save_log_path=d_dir + '/log', save_model_state_path=d_dir + '/model_state')
    return c


# the registered stored parts and gates, written out independently of summarize_qa16.STORED / GATES (Codex U P2-6)
_P = 'rd_pop_lif_memd'
_S3, _N2 = ('42', '7', '2026'), ('123', '1024')
STORED_T = {
    ('F0', 'flif-v1-mitbih-rd', _P, '0', 'ebcf18399', _S3), ('F0', 'flif-v1-mitbih-qa15t', _P, '0', '6de61f99b', _N2),
    ('M0', 'flif-v1-mitbih-ctl', _P + '_nml', '0', 'c75bce3a9', _S3), ('M0', 'flif-v1-mitbih-qa15t', _P + '_nml', '0', '6de61f99b', _N2),
    ('U0', 'flif-v1-mitbih-nqu', _P + '_nqu', '0', '486de068d', _S3), ('U0', 'flif-v1-mitbih-qa15t', _P + '_nqu', '0', '6de61f99b', _N2),
    ('D0', 'flif-v1-mitbih-r1', 'spkall_lif', '0', '546d16ba5', _S3), ('D0', 'flif-v1-mitbih-qa15t', 'spkall_lif', '0', '6de61f99b', _N2),
    ('F1', 'flif-v1-mitbih-pe1', _P, '1', '6ea4f79c1', _S3), ('F1', 'flif-v1-mitbih-qa15tb', _P, '1', '6de61f99b', _N2),
    ('M1', 'flif-v1-mitbih-pe1', _P + '_nml', '1', '6ea4f79c1', _S3), ('M1', 'flif-v1-mitbih-qa15tb', _P + '_nml', '1', '6de61f99b', _N2),
    ('U1', 'flif-v1-mitbih-pe1', _P + '_nqu', '1', '6ea4f79c1', _S3), ('U1', 'flif-v1-mitbih-qa15tb', _P + '_nqu', '1', '6de61f99b', _N2),
    ('D1', 'flif-v1-mitbih-pe1sf', 'spkall_lif', '1', '6ea4f79c1', _S3), ('D1', 'flif-v1-mitbih-qa15tb', 'spkall_lif', '1', '6de61f99b', _N2)}
GATES_T = {(_P, '0', 'F0', 'flif-v1-mitbih-qa16-repro'), (_P + '_nml', '0', 'M0', 'flif-v1-mitbih-qa16-repro'),
           (_P + '_nqu', '0', 'U0', 'flif-v1-mitbih-qa16-repro'), (_P, '1', 'F1', 'flif-v1-mitbih-qa16-repro1')}


def folder(root, suite, x, s):
    if x['cond'] == J.SF:
        base = f'seed{s}_rec0' + ''.join('_' + m.strip('_') for m in J.need_of(x)) + '_wdx'
        return f'{root}/log/{suite}/MITBIH/261215/261215+{J.tag_of(x)}+seed{s}+model+myModel/{base}'
    base = REAL_BASE[(x['cond'], x['pe'])].replace('seed42_', f'seed{s}_', 1)
    return f"{root}/log/{suite}/MITBIH/261215/{REAL_RUN.format(tag=J.tag_of(x), s=s)}/{base}"


def line(root, suite, x, s, f1, sha, e='7.90', t='1000'):
    d = dict(exp='nsmt_flif_v1_cls', cond=x['cond'], dataset='MITBIH', seed=s, lr='0.01', val='0')
    d.update(FIX)
    d.update(f1=f'{f1:.6f}', syn_energy_uJ=e, firing_rate='0.4389', epochs='30', epochs_run='30', lr_final='0', params='1083264', time_s=t,
             pe=x['pe'], wdx='1')
    if x['cond'] in (J.NQU, J.SF):                     # as the runner writes them: no Neocortex neurons run
        d['rho_neo'] = 'None'
    d.update(sha=sha, alpha='0.5', aux='0.1' if x['cond'] == J.SF else '0', dir=folder(root, suite, x, s))
    if (x['cond'], x['pe']) in REAL_PARAMS:
        d['params'] = REAL_PARAMS[(x['cond'], x['pe'])]
    return d


def val(key, s):
    v = V[key]
    return v[S5.index(s)] if isinstance(v, tuple) else v


def rehash(rows):
    J.STORED_HASH = {}
    for key, parts in J.STORED.items():
        for suite, x, _, seeds in parts:
            sel = {d['seed']: d for d in rows[suite] if not isinstance(d, str) and J.match(d, x)}
            J.STORED_HASH[(key, suite)] = J.row_hash(sel, seeds)
    return rows


BASE = []
OWN = '__own_hash__'


def manifest():
    """the registered conditions written out independently of the judge's tables: (suite, cond, pe, seed)"""
    P = 'rd_pop_lif_memd'
    m = set()
    for sd in ('42', '7', '2026', '123', '1024'):
        for c in (P + '_lf', P + '_lfnml', P + '_npos'):
            m.add(('flif-v1-mitbih-qa16t', c, '0', sd))
            m.add(('flif-v1-mitbih-qa16tb', c, '1', sd))
    return m


def gate_rows(rows, root):
    for su in (J.GM, J.GMB):
        rows[su] = []
    for x, key, su in J.GATES:
        st_suite, sx, _, _ = J.STORED[key][0]
        r = next(d for d in rows[st_suite] if not isinstance(d, str) and J.match(d, sx) and d['seed'] == '42')
        g = dict(r)
        g.update(time_s='777', sha=SHA, dir=folder(root, su, x, '42'))
        rows[su].append(g)
    return rows


def tree(root):
    rows = {}
    for key, parts in J.STORED.items():
        for suite, x, sha, seeds in parts:
            for s in seeds:
                rows.setdefault(suite, []).append(line(root, suite, x, s, val(key, s), sha))
    for suite, specs in J.NEW.items():
        for key, (x, seeds) in specs.items():
            for s in seeds:
                rows.setdefault(suite, []).append(line(root, suite, x, s, val(key, s), SHA))
    return rehash(gate_rows(rows, root))


def write(root, rows):
    J._RAW.clear()
    rehash(rows if rows.get(OWN) or not BASE else BASE[0])
    shutil.rmtree(os.path.join(root, 'res'), ignore_errors=True)
    for suite, rs in rows.items():
        if suite == OWN:
            continue
        os.makedirs(os.path.join(root, 'res', suite), exist_ok=True)
        with open(os.path.join(root, 'res', suite, 'raw.txt'), 'w') as f:
            for d in rs:
                f.write(d if isinstance(d, str) else 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items()))
                f.write('\n')
    return os.path.join(root, 'res')


N = [0, 0]


def ok(name, cond, msg=''):
    N[0 if cond else 1] += 1
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg and not cond else ''))


def stops(name, root, rows, art=False, needle=None):
    cls = write(root, rows)
    import io
    import contextlib
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            J.build(cls, SHA, check_code=False, check_art=art)
    except J.Stop:
        out = buf.getvalue()
        ok(f'stop: {name}', needle is None or needle in out, out.strip()[:200])
        return
    ok(f'stop: {name}', False, 'no stop')


def find(rows, suite, cond, seed, **kw):
    return next(d for d in rows[suite] if not isinstance(d, str) and d['cond'] == cond and d['seed'] == seed
                and all(d.get(k) == v for k, v in kw.items()))


def where(key, s):
    """the suite holding stored key's seed s"""
    return next(su for su, _, _, seeds in J.STORED[key] if s in seeds)


def plant(base, root, ch):
    """ch: {key: value or 5-tuple} -> rebuilt tree (stored rows re-hashed, gates re-copied)"""
    r = copy.deepcopy(base)
    for key, v in ch.items():
        m, pe = key[:-1], key[-1]
        for i, s in enumerate(S5):
            su = where(key, s) if key in J.STORED else (J.ST if pe == '0' else J.STB)
            find(r, su, COND[m], s, pe=pe)['f1'] = f'{(v[i] if isinstance(v, tuple) else v):.6f}'
    gate_rows(r, root)
    r[OWN] = True
    return r


def main():
    root = tempfile.mkdtemp(prefix='qa16test_')
    close = lambda a, b: abs(a - b) < 1e-6    # noqa: E731
    try:
        base = tree(root)
        BASE.append(base)
        cls = write(root, base)
        o = J.build(cls, SHA, check_code=False, check_art=False)
        ok('rows 30', o['rows'] == 30, str(o['rows']))
        ok('gates 4 (3 + 1 in its own suite), 39 compared fields (42 in the fixture minus time_s / sha / dir)',
           len(o['gates']) == 4 and all(g['fields'] == 39 for g in o['gates'])
           and [g['pe'] for g in o['gates']] == ['0', '0', '0', '1'], str([(g['fields'], g['pe']) for g in o['gates']]))
        G1, G2, G4, P1, P2 = o['G1'], o['G2'], o['G4'], o['P1'], o['P2']
        ok('G1 bias off: F - L = +0.70 better (shown)', close(G1['0']['mean_d'], 0.7) and o['readings']['0']['G1'] == 'shown')
        ok('G1 bias on: F - L = -0.70 worse (reversed)', close(G1['1']['mean_d'], -0.7) and o['readings']['1']['G1'] == 'reversed')
        ok('G2 bias off: F - M +0.30 bar only, L - LM +0.15 bar only',
           close(G2['0']['direct']['mean_d'], 0.3) and o['readings']['0']['F_M'] == 'bar only' and close(G2['0']['late']['mean_d'], 0.15)
           and o['readings']['0']['L_LM'] == 'bar only')
        ok('G2 bias on: F - M -0.15 not shown, L - LM +0.08 not shown',
           o['readings']['1']['F_M'] == 'not shown' and close(G2['1']['late']['mean_d'], 0.08) and o['readings']['1']['L_LM'] == 'not shown')
        ok('G3 bias off: (F - M) - (L - LM) = +0.15 no clear interaction', close(o['G3']['0']['mean'], 0.15) and o['G3']['0']['verdict'] == 'no clear interaction')
        ok('G4 bias off: L - U -0.10, LM - U -0.25, F - U +0.60 shown',
           close(G4['0']['L_U']['mean_d'], -0.1) and close(G4['0']['LM_U']['mean_d'], -0.25) and o['readings']['0']['F_U'] == 'shown')
        ok('G5 bias off: M - LM = +0.55 better', close(o['G5']['0']['mean_d'], 0.55) and o['G5']['0']['verdict'] == 'better')
        ok('P1: F - P +0.05 not shown (off), +0.60 shown (on)', close(P1['0']['mean_d'], 0.05) and o['readings']['0']['F_P'] == 'not shown'
           and close(P1['1']['mean_d'], 0.6) and o['readings']['1']['F_P'] == 'shown')
        ok('P2: P - M +0.25 bar only (off), -0.75 reversed (on)', o['readings']['0']['P_M'] == 'bar only' and close(P2['1']['mean_d'], -0.75)
           and o['readings']['1']['P_M'] == 'reversed')
        ok('references: F - D +0.70 / -0.40, L - D 0.00 / +0.30, P - D +0.65 / -1.00',
           close(o['REF']['0']['F_D']['mean_d'], 0.7) and close(o['REF']['1']['F_D']['mean_d'], -0.4) and close(o['REF']['1']['L_D']['mean_d'], 0.3)
           and close(o['REF']['1']['P_D']['mean_d'], -1.0))
        b = o['bias']
        ok('bias effects: F 0.00, L +1.40 better, LM +1.47 better, P -0.55 worse, M +0.45 ncd, U +0.65 better',
           close(b['F']['mean_d'], 0) and b['L']['verdict'] == 'better' and close(b['LM']['mean_d'], 1.47) and b['P']['verdict'] == 'worse'
           and b['M']['verdict'] == 'no clear difference' and b['U']['verdict'] == 'better')
        ok('bias interactions: G1 -1.40 smaller with the bias, P1 +0.55 larger with the bias',
           close(o['bias_inter']['G1']['mean'], -1.4) and o['bias_inter']['G1']['verdict'] == 'direct advantage smaller with the bias'
           and close(o['bias_inter']['P1']['mean'], 0.55) and o['bias_inter']['P1']['verdict'] == 'history advantage larger with the bias')
        ok('coupling label: reversed with the bias -> late fusion candidate', o['coupling_label'].startswith('late additive fusion is clearly better')
           and '(with the position bias)' in o['coupling_label'], o['coupling_label'])
        ok('memory note: F - M bar only (off) / not shown (on) -> not shown in either setting',
           o['memory_note'].startswith('the gap to the memoryless control F - M is not shown in either setting'), o['memory_note'])
        ok('position label: off no clear difference (not shown), on shown as an observation (no content claim), F - M / P - M beside',
           o['position_label'].startswith('without the position bias: no clear difference between the state-carrying model and the memoryless'
                                          ' + learned-position control [F - P +0.05; F - M bar only +0.30; P - M bar only +0.25 %p]')
           and 'with the position bias: the state-carrying model is clearly better than the memoryless + learned-position control [F - P +0.60'
           in o['position_label'] and 'history adds' not in o['position_label']
           and o['position_label'].endswith('(not a claim that past content adds beyond position: state carrying, Neocortex activity and the '
                                            'position table differ together)'), o['position_label'])
        ok('no rounding flags in the planted tree', o['rounding_flags'] == [], str(o['rounding_flags']))
        md = J.markdown(o)
        ok('markdown builds: tables, labels, cell table of 14 models', md.count('| on | ') == 12 and md.count('| off | ') == 12
           and 'coupling label: late additive fusion' in md and '| L0 late additive fusion, bias off |' in md and md.count('\n| ') >= 14 + 24)
        # ---- other coupling labels
        lab = lambda ch: J.build(write(root, plant(base, root, ch)), SHA, check_code=False, check_art=False)['coupling_label']   # noqa: E731
        d = lab({'L1': .9100})
        ok('coupling: shown with and without the bias', d.startswith('the direct membrane query is clearly better than late additive fusion with and without'), d)
        d = lab({'L1': .9150})
        ok('coupling: shown only without the bias', d.startswith('the direct membrane query is clearly better than late additive fusion only without'), d)
        d = lab({'L1': .9150, 'L0': .9150})
        ok('coupling: no clear difference in both', d.startswith('no clear difference between the direct membrane query'), d)
        d = lab({'L1': .9150, 'L0': .9230})
        ok('coupling: reversed without the bias', d.startswith('late additive fusion is clearly better') and '(without the position bias)' in d, d)
        d = lab({'L1': .9150, 'L0': .9120})
        ok('coupling: F - L = +0.50 exactly -> withheld', d.startswith('withheld'), d)
        # 5-seed sign rule
        o2 = J.build(write(root, plant(base, root, {'L0': (.9100, .9100, .9100, .9100, .9200)})), SHA, check_code=False, check_art=False)
        ok('5-seed rule: +0.70 x4, -0.30 -> mean +0.50 boundary withheld / or better with 4 of 5',
           o2['G1']['0']['pos'] == 4 and close(o2['G1']['0']['mean_d'], 0.5) and o2['G1']['0']['rounding'] != 'stable')
        o2 = J.build(write(root, plant(base, root, {'L0': (.9100, .9100, .9100, .9100, .9180)})), SHA, check_code=False, check_art=False)
        ok('5-seed rule: +0.70 x4, -0.10 -> +0.54, 4 of 5 positive is better', o2['G1']['0']['verdict'] == 'better' and close(o2['G1']['0']['mean_d'], 0.54))
        o2 = J.build(write(root, plant(base, root, {'L0': (.9100, .9100, .9100, .9180, .9180)})), SHA, check_code=False, check_art=False)
        ok('5-seed rule: +0.70 x3, -0.10 x2 -> +0.38, 3 of 5 is no clear difference', o2['G1']['0']['verdict'] == 'no clear difference')
        o2 = J.build(write(root, plant(base, root, {'F0': (.9200, .9200, .9200, .9200, .9050), 'M0': (.9140,) * 5})), SHA, check_code=False,
                     check_art=False)
        ok('stored rows edited (and re-registered): F - M +0.36 with 4 of 5 positive is no clear difference, bar pass',
           o2['G2']['0']['direct']['verdict'] == 'no clear difference' and o2['G2']['0']['direct']['pos'] == 4)
        # energy bar
        r = copy.deepcopy(base)
        for s in S5:
            find(r, J.ST, J.LFN, s, pe='0')['syn_energy_uJ'] = '5.20'    # L - LM energy ratio 7.90 / 5.20 = 1.52
        o2 = J.build(write(root, r), SHA, check_code=False, check_art=False)
        ok('adoption bar fails above 1.5x energy (L - LM)', o2['G2']['0']['late']['bar'] == 'below' and o2['readings']['0']['L_LM'] == 'not shown')
        # the registered table against the independent manifest
        got = {(su, x['cond'], x['pe'], sd) for su, sp in J.NEW.items() for x, seeds in sp.values() for sd in seeds}
        ok('registered table = the independent manifest (30 lines)', got == manifest() and len(got) == 30, str(sorted(got ^ manifest())[:4]))
        ok('fixture rows as the runner writes them: Spikformer(DE) aux 0.1 / rho_neo None, Neocortex removed rho_neo None, late fusion numeric',
           find(base, 'flif-v1-mitbih-r1', J.SF, '42')['aux'] == '0.1' and find(base, 'flif-v1-mitbih-nqu', J.NQU, '7')['rho_neo'] == 'None'
           and find(base, J.ST, J.LF, '42')['rho_neo'] == '0.070160')
        ok('markers: L _nope_ _nlf_, LM _nope_ _nomem_ _nlf_, P(on) _nomem_ _nqpos_',
           J.need_of(J.sp(J.LF)) == ['_nope_', '_nlf_'] and J.need_of(J.sp(J.LFN)) == ['_nope_', '_nomem_', '_nlf_']
           and J.need_of(J.sp(J.NPOS, '1')) == ['_nomem_', '_nqpos_'])
        # ---- Codex U additions: labels, rule, independent tables, strict types, code paths
        d = J.build(write(root, plant(base, root, {'M0': .9120})), SHA, check_code=False, check_art=False)['memory_note']
        ok('memory note: F - M +0.50 exactly without the bias -> withheld, not merged into "not shown"',
           d.startswith('the gap to the memoryless control F - M is withheld (rounding boundary) without the position bias and not shown '
                        'otherwise -> undetermined'), d)
        d = J.build(write(root, plant(base, root, {'M0': .9100})), SHA, check_code=False, check_art=False)['memory_note']
        ok('memory note: F - M +0.70 shown -> named as an effect of this memoryless manipulation',
           d.startswith('the gap to the memoryless control F - M is shown without the position bias (an effect of this memoryless '
                        'manipulation, which also silences the Neocortex spikes'), d)
        pl = lambda ch: J.build(write(root, plant(base, root, ch)), SHA, check_code=False, check_art=False)['position_label']   # noqa: E731
        d = pl({'P0': .9230})
        ok('position label: reversed', d.startswith('without the position bias: the memoryless + learned-position control is clearly better'), d)
        d = pl({'P0': .9150})
        ok('position label: bar only', d.startswith('without the position bias: no clear difference between the state-carrying model and the '
                                                    'memoryless + learned-position control (adoption bar passed only)'), d)
        d = pl({'P0': .9120})
        ok('position label: F - P +0.50 exactly -> withheld for that setting only',
           d.startswith('withheld (rounding boundary): without the position bias') and '; with the position bias: the state-carrying' in d, d)
        o2 = J.build(write(root, plant(base, root, {'L0': (.9050, .9050, .9050, .9180, .9180)})), SHA, check_code=False, check_art=False)
        ok('5-seed rule: [+1.2, +1.2, +1.2, -0.1, -0.1] -> mean +0.68 but 3 of 5 -> no clear difference',
           close(o2['G1']['0']['mean_d'], 0.68) and o2['G1']['0']['pos'] == 3 and o2['G1']['0']['verdict'] == 'no clear difference')
        got_s = {(k, su, x['cond'], x['pe'], sha, tuple(seeds)) for k, parts in J.STORED.items() for su, x, sha, seeds in parts}
        ok('stored parts = the independent table (16 parts: key, suite, condition, bias, sha, seeds)', got_s == STORED_T, str(sorted(got_s ^ STORED_T)[:3]))
        got_g = {(x['cond'], x['pe'], k, su) for x, k, su in J.GATES}
        ok('gates = the independent table (4: condition, bias, stored key, suite)', got_g == GATES_T, str(sorted(got_g ^ GATES_T)))
        ok('stored hashes registered for every part (16)', set(J.STORED_HASH) == {(k, su) for k, su, *_ in STORED_T})
        bn = {k: J.base_name(J.sp(*k), '42') for k in REAL_BASE}
        ok('base_name = the real folder names written by the registering code (12)', bn == REAL_BASE, str({k: v for k, v in bn.items() if v != REAL_BASE[k]}))
        ok('registered parameter counts = the smoke rows (6)', {k: str(v) for k, v in J.PARAMS.items()} == REAL_PARAMS)
        ok('same(): strict types (1.0 is not 1, True is not 1, lists element by element)',
           not J.same(1.0, 1) and not J.same(1, 1.0) and not J.same(True, 1) and not J.same(1, True) and J.same([1], [1])
           and not J.same([1.0], [1]) and J.same(None, None) and not J.same(0, None) and J.same('a', 'a'))
        mb = json.load(open(MAN_PATH))['base']
        want_m = dict(neo_grad=1.0, neo_reset='spikede', pop_soma_init=0.5, neo_tau=2.0, tau=2.0, epoch=30, lr=0.01, batch_size=512,
                      patch_size=32, hippo_T=4, time_num_layers=2, num_layers=1, embed_dim=384, pop_taus='4,8,16,32', neo_res='ms',
                      neo_readout='memd', res_mode='iand', connect_f='IAND', scheduler='cosine', mitbih_val=False, neo_neuron='pop_lif',
                      hippo_xattn_mode='query', attn_scale_mult=1.0, neo_learn_tau=0, neo_trep=0, neo_shuffle=False, token_step=0,
                      token_lpad=0, neo_query_u0=0, alpha=0.0, weight_decay=0.0001, wd_exclude_1d=1, max_lr=0.005, warm_up_epoch=0)
        ok('manifest: 145 base keys; key settings as registered (values and types, written out here)',
           len(mb) == 145 and all(k in mb and type(mb[k]) is type(v) and mb[k] == v for k, v in want_m.items())
           and mb['device'] == {'__device__': 'cuda:0'}, str({k: mb.get(k) for k, v in want_m.items() if mb.get(k) != v}))
        ok('code paths: registered files, results and analysis records are allowed',
           J.outside_change(['NSMT/nsmt_flif_v1/classification/model.py', 'NSMT/nsmt_flif_v1/classification/layers.py',
                             'NSMT/nsmt_flif_v1/forecasting/summarize_qa16.py', 'NSMT/nsmt_flif_v1/forecasting/qa16_config_manifest.json',
                             'NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-qa16t/raw.txt',
                             'NSMT/nsmt_flif_v1/forecasting/qa_20261215/codex/out_plan_U.md']) == [])
        bad_p = ['NSMT/nsmt_flif_v1/classification/neurons.py', 'NSMT/nsmt_flif_v1/classification/train.py',
                 'NSMT/nsmt_flif_v1/classification/energy.py', 'NSMT/scripts/gpu_pool2.sh', 'NSMT/nsmt_flif_v1/classification/utils.py']
        ok('code paths: training code outside the registered change is refused', J.outside_change(bad_p) == bad_p)
        # ---- stops
        r = copy.deepcopy(base); del r[J.STB]
        stops('new suite missing', root, r, needle='missing')
        r = copy.deepcopy(base); r[J.ST].append('SKIP(rc=1, no result) cond=x seed=42')
        stops('SKIP line', root, r, needle='not a RESULT line')
        r = copy.deepcopy(base); r[J.ST].append(dict(r[J.ST][0]))
        stops('duplicate seed', root, r, needle='duplicate seed')
        r = copy.deepcopy(base); x = dict(r[J.ST][0]); x['patch'] = '16'; r[J.ST].append(x)
        stops('unexpected row (patch 16)', root, r, needle='unexpected row')
        r = copy.deepcopy(base); x = dict(r[J.ST][0]); x['cond'] = J.POP + '_nshuf'; r[J.ST].append(x)
        stops('unexpected row (another condition)', root, r, needle='unexpected row')
        r = copy.deepcopy(base); x = dict(r[J.ST][0]); x['pe'] = '1'; r[J.ST][0] = x
        stops('bias-on row in the bias-off suite', root, r, needle='unexpected row')
        r = copy.deepcopy(base); r[J.ST][0]['sha'] = '000000000'
        stops('wrong sha in a new row', root, r, needle='training sha')
        r = copy.deepcopy(base); r[J.STB][0]['f1'] = 'nan'
        stops('nan f1', root, r, needle='not finite')
        r = copy.deepcopy(base); r[J.STB] = r[J.STB][1:]
        stops('seed missing', root, r, needle='seeds')
        r = copy.deepcopy(base); r[J.ST][0]['seed'] = '3'
        stops('unregistered seed in a new suite', root, r, needle='unexpected seed')
        r = copy.deepcopy(base); r[J.GM][0]['f1'] = '0.900001'
        stops('gate differs in f1', root, r, needle='differs from the stored')
        r = copy.deepcopy(base); r[J.GMB][0]['syn_energy_uJ'] = '7.91'
        stops('bias-on gate differs in energy', root, r, needle='differs from the stored')
        r = copy.deepcopy(base); r[J.GM] = r[J.GM][1:]
        stops('gate row missing', root, r, needle='rows, want 3')
        r = copy.deepcopy(base); r[J.GMB].append(dict(r[J.GMB][0]))
        stops('extra row in the bias-on gate suite', root, r, needle='rows, want 1')
        r = copy.deepcopy(base); r[J.GM][2]['sha'] = '000000000'
        stops('gate sha', root, r, needle='want the registering commit')
        r = copy.deepcopy(base); r[J.GM][1]['extra_field'] = '1'
        stops('gate field set differs', root, r, needle='fields differ')
        r = copy.deepcopy(base); r[J.GMB][0]['dir'] = r[J.GMB][0]['dir'].replace(f'/{J.GMB}/', f'/{J.GM}/')
        stops('bias-on gate run folder in the bias-off gate suite', root, r, needle='run folder')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-rd', J.POP, '7')['sha'] = '000000000'
        stops('stored sha', root, r, needle='training sha')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-qa15t', J.POP, '123', pe='0')['sha'] = 'ebcf18399'
        stops('stored 2-seed part with the sha of the 3-seed part', root, r, needle='training sha')
        r = copy.deepcopy(base); r['flif-v1-mitbih-nqu'] = [d for d in r['flif-v1-mitbih-nqu'] if d['seed'] != '2026']
        stops('stored seed missing', root, r, needle='seeds')
        r = copy.deepcopy(base); r['flif-v1-mitbih-qa15tb'] = [d for d in r['flif-v1-mitbih-qa15tb'] if not (d['cond'] == J.NML and d['seed'] == '1024')]
        stops('stored new-seed row missing', root, r, needle='seeds')
        r = copy.deepcopy(base); x = dict(find(r, 'flif-v1-mitbih-ctl', J.NML, '7')); x['seed'] = '123'; r['flif-v1-mitbih-ctl'].append(x)
        stops('stored row of a seed outside its part', root, r, needle='unexpected seed')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-ctl', J.NML, '2026')['time_s'] = '1234'
        stops('stored row edited after registration (content hash)', root, r, needle='content fixed at registration')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-qa15tb', J.SF, '123', pe='1')['f1'] = '0.930000'
        stops('stored new-seed row edited after registration (content hash)', root, r, needle='content fixed at registration')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-ctl', J.NML, '2026')['dir'] = '/wrong/suite/seed2026'
        stops('stored row with a run folder of another suite', root, r, needle='run folder name')
        r = copy.deepcopy(base); x = r[J.ST][0]; x['dir'] = x['dir'].replace(f'/{J.ST}/', '/other-suite/')
        stops('run folder outside its suite', root, r, needle='run folder')
        r = copy.deepcopy(base); x = find(r, J.ST, J.LF, '7', pe='0'); x['dir'] = x['dir'].replace('_nlf', '')
        stops('marker missing (_nlf_ on a late-fusion run)', root, r, needle='run folder')
        r = copy.deepcopy(base); x = find(r, J.ST, J.LF, '7', pe='0'); x['dir'] = x['dir'].replace('_nlf', '_nlf_nomem')
        stops('marker too many (_nomem_ on the carrying late-fusion run)', root, r, needle='run folder')
        r = copy.deepcopy(base); x = find(r, J.STB, J.NPOS, '7', pe='1'); x['dir'] = x['dir'].replace('_nqpos', '')
        stops('marker missing (_nqpos_ on a position-only run)', root, r, needle='run folder')
        r = copy.deepcopy(base); x = find(r, J.STB, J.LF, '7', pe='1'); x['dir'] = x['dir'].replace('_rec0', '_rec0_nope')
        stops('marker too many (_nope_ on a bias-on run)', root, r, needle='run folder')
        r = copy.deepcopy(base); x = find(r, J.STB, J.LF, '7', pe='1'); x['dir'] = x['dir'].replace('_rec0', '_rec0_ntrep4')
        stops('marker of an option this pool never sets (_ntrep)', root, r, needle='run folder')
        r = copy.deepcopy(base); r[J.ST][0]['val_f1'] = '0.910000'
        stops('val_f1 on a val=0 row', root, r, needle='val_f1 on a val=0 row')
        r = copy.deepcopy(base); r[J.ST].append('RESULT cond=a cond=b')
        stops('duplicate key in a line', root, r, needle='duplicate key')
        r = copy.deepcopy(base); r[J.ST][0]['dir'] = r[J.ST][1]['dir']
        stops('run folder of another condition', root, r, needle='run folder')
        r = copy.deepcopy(base); r[J.ST][0]['syn_energy_uJ'] = '0'
        stops('energy 0', root, r, needle='energy')
        r = copy.deepcopy(base); r[J.ST][0]['epochs_run'] = '29'
        stops('epochs_run 29', root, r, needle='unexpected row')
        r = copy.deepcopy(base); r[J.ST][0]['unknown_option'] = '1'
        stops('unregistered field in a new row', root, r, needle='fields differ')
        r = copy.deepcopy(base); del r[J.ST][0]['precision']
        stops('field missing in a new row', root, r, needle='fields differ')
        r = copy.deepcopy(base); find(r, J.ST, J.LF, '42', pe='0')['aux'] = '0.1'
        stops('aux 0.1 on a model row', root, r, needle='aux=0.1')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-r1', J.SF, '7')['aux'] = '0'
        stops('stored Spikformer(DE) row with aux 0', root, r, needle='aux=0')
        r = copy.deepcopy(base); find(r, J.STB, J.LF, '7', pe='1')['exp'] = 'other_exp'
        stops('another exp', root, r, needle='exp=other_exp')
        r = copy.deepcopy(base); find(r, J.STB, J.LF, '7', pe='1')['overall_acc'] = '99'
        stops('accuracy 99', root, r, needle='outside [0, 1]')
        r = copy.deepcopy(base); find(r, J.STB, J.LF, '7', pe='1')['rho_neo'] = 'None'
        stops('rho_neo None on a late-fusion row', root, r, needle='not a number')
        r = copy.deepcopy(base); find(r, J.STB, J.NPOS, '7', pe='1')['rho_neo'] = 'nan'
        stops('rho_neo nan on a position-only row', root, r, needle='not finite')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-qa15t', J.NQU, '123', pe='0')['rho_neo'] = '0.07'
        stops('rho_neo a number on a Neocortex-removed row', root, r, needle='want None')
        r = copy.deepcopy(base); find(r, J.ST, J.LF, '123', pe='0')['params'] = '1083264.5'
        stops('params not a whole number', root, r, needle='whole number')
        r = copy.deepcopy(base); find(r, J.ST, J.LF, '123', pe='0')['firing_rate'] = '143.0'
        stops('firing rate above 100 %', root, r, needle='firing_rate')
        r = copy.deepcopy(base); x = r[J.ST][0]; x['dir'] = x['dir'].replace(f'/{J.ST}/MITBIH/', f'/{J.ST}/MITBIH/../MITBIH/')
        stops("'..' in the run folder", root, r, needle='run folder')
        for nm, a, b in (('_ng0 (no Neocortex gradient)', '_ng1', '_ng0'), ('_psi1 (soma init)', '_psi0.5', '_psi1'),
                         ('_tau99', '_tau2.0', '_tau99'), ('_rstzero inserted', '_ng1', '_ng1_rstzero')):
            r = copy.deepcopy(base); x = find(r, J.ST, J.LFN, '2026', pe='0'); x['dir'] = x['dir'][:x['dir'].rfind('/')] + '/' + os.path.basename(x['dir']).replace(a, b)
            stops(f'run folder with an unregistered option {nm}', root, r, needle='not the registered name')
        r = copy.deepcopy(base); x = find(r, J.STB, J.NPOS, '42', pe='1'); x['dir'] = x['dir'].replace('+epoch+30+', '+epoch+29+')
        stops('run folder of another epoch count (parent folder)', root, r, needle='not the registered name')
        r = copy.deepcopy(base); x = find(r, J.STB, J.NPOS, '42', pe='1'); x['dir'] = x['dir'].replace('/MITBIH/261215/', '/MITBIH/261216/')
        stops('date folder and run folder disagree', root, r, needle='not the registered name')
        r = copy.deepcopy(base); x = r[J.GM][1]; x['dir'] = x['dir'].replace('_psi0.5', '_psi1')
        stops('gate run folder with an unregistered option', root, r, needle='not the registered name')
        r = copy.deepcopy(base); find(r, J.ST, J.LF, '7', pe='0')['params'] = '1083264'
        stops('params of another model in a new row', root, r, needle='registered 1084032')
        r = copy.deepcopy(base); x = find(r, 'flif-v1-mitbih-qa15tb', J.POP, '123', pe='1'); x['pe'] = '0'
        stops('stored part with a row of the other bias setting', root, r, needle='seeds')
        r = copy.deepcopy(base); x = find(r, 'flif-v1-mitbih-pe1', J.NML, '7', pe='1'); x['cond'] = J.NQU
        stops('stored part with a row of another condition', root, r, needle=None)
        # ---- artifacts (config.pt / weight file)
        import torch
        cls = write(root, base)
        for suite, specs in J.NEW.items():
            for key, (x, seeds) in specs.items():
                for s in seeds:
                    dd = folder(root, suite, x, s)
                    p = os.path.join(dd, 'model_state')
                    os.makedirs(p, exist_ok=True)
                    torch.save(full_cfg(x, s, dd, REAL_PARAMS[(x['cond'], x['pe'])]), os.path.join(p, 'config.pt'))
                    open(os.path.join(p, 'best+model.pt'), 'wb').write(b'w' + s.encode())
        o3 = J.build(cls, SHA, check_code=False, check_art=True)
        ok('artifacts: 30 run folders pass (full config), sha256 kept', len(o3['weights_sha256']) == 30
           and all(len(h) == 64 for h in o3['weights_sha256'].values()))
        x, _ = J.NEW[J.ST]['L0']
        dd = folder(root, J.ST, x, '7')
        p = os.path.join(dd, 'model_state')
        good = lambda: full_cfg(x, '7', dd, REAL_PARAMS[(x['cond'], x['pe'])])   # noqa: E731
        for nm, k, v in (('late fusion off in a late-fusion run', 'neo_late_fuse', 0), ('memoryless in the carrying late-fusion run', 'neo_memoryless', True),
                         ('bias on in a bias-off run', 'ssa_pe', 1), ('switch of another type (True, not 1)', 'neo_late_fuse', True),
                         ('neo_grad 0 (Codex U)', 'neo_grad', 0.0), ("neo_reset 'zero' (Codex U)", 'neo_reset', 'zero'),
                         ('pop_soma_init 1 (Codex U)', 'pop_soma_init', 1.0), ('neo_tau 99 (Codex U)', 'neo_tau', 99.0),
                         ('epoch 30.0 (float, not int)', 'epoch', 30.0), ('another device', 'device', torch.device('cuda:1')),
                         ('date not the folder date', 'date', '261216'), ('model_params of another model', 'model_params', 1083264),
                         ('log path of another run', 'save_log_path', dd + '/logx'), ('extra key', 'foo', 1)):
            c = good(); c[k] = v; torch.save(c, os.path.join(p, 'config.pt'))
            stops(f'config.pt: {nm}', root, base, art=True, needle='config.pt differs')
        c = good(); del c['neo_qpos']; torch.save(c, os.path.join(p, 'config.pt'))
        stops('config.pt: switch key absent', root, base, art=True, needle='config.pt differs')
        c = good(); del c['stride']; torch.save(c, os.path.join(p, 'config.pt'))
        stops('config.pt: base key absent', root, base, art=True, needle='config.pt differs')
        torch.save(good(), os.path.join(p, 'config.pt'))
        open(os.path.join(p, 'best+model.pt'), 'wb').close()
        stops('weight file empty', root, base, art=True, needle='missing / empty')
        os.remove(os.path.join(p, 'best+model.pt'))
        stops('weight file missing', root, base, art=True, needle='missing / empty')
        open(os.path.join(p, 'best+model.pt'), 'wb').write(b'w7')
        real = os.path.dirname(p)
        os.rename(real, real + '.moved'); os.symlink(real + '.moved', real)
        stops('run folder is a link to another place', root, base, art=True, needle='not a real folder below')
        os.remove(real); os.rename(real + '.moved', real)
        o3 = J.build(write(root, base), SHA, check_code=False, check_art=True)
        ok('artifacts pass again after the link is removed', len(o3['weights_sha256']) == 30)
        ok('expect_cfg: P = memoryless + qpos, LM = memoryless + late fusion, L = late fusion only',
           J.expect_cfg(J.sp(J.NPOS), '42')['neo_memoryless'] is True and J.expect_cfg(J.sp(J.NPOS), '42')['neo_qpos'] == 1
           and J.expect_cfg(J.sp(J.LFN), '42')['neo_late_fuse'] == 1 and J.expect_cfg(J.sp(J.LFN), '42')['neo_memoryless'] is True
           and J.expect_cfg(J.sp(J.LF), '42')['neo_memoryless'] is False and J.expect_cfg(J.sp(J.LF), '42')['neo_qpos'] == 0)
        ok('half(): 6 decimals', abs(J.half('0.919580') - 5e-7 * J.OUTWARD) < 1e-15 and abs(J.half('7.90') - 0.005 * J.OUTWARD) < 1e-12)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f'{N[0]} PASS, {N[1]} FAIL')
    sys.exit(1 if N[1] else 0)


if __name__ == '__main__':
    main()
