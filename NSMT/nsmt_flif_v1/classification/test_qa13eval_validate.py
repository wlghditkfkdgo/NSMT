"""MODI 2026-12-13 (Codex re-audit G P1): qa13eval_validate's deep checks accept the real rows of the registered evaluation and refuse
the counterexamples of the re-audit (and a few more). Needs the evaluation rows in this checkout's results folders (MIT-BIH; no GPU).
usage (classification folder): python test_qa13eval_validate.py
"""
import copy
import sys

import qa13eval_validate as QV

NPASS = NFAIL = 0


def expect(name, fn, should_pass):
    global NPASS, NFAIL
    try:
        fn()
        okk = should_pass
    except RuntimeError:
        okk = not should_pass
    if okk:
        NPASS += 1
    else:
        NFAIL += 1
        print(f'FAIL ({"should pass" if should_pass else "should refuse"}) {name}')


def main():
    QV.C.EVAL_SHA = QV.REG
    import fillpos_eval as F
    import causal_eval as CE
    # ---------------------------------------------------------------- fillpos (MIT-BIH, all keys)
    rows = F.load('mb')
    for r in rows:
        nl = r['n_layers']
        expect(f'fillpos {r["key"]}', lambda r=r, nl=nl: QV.deep_fillpos(F, 'mb', r, dict(base=nl, fill=nl)), True)
    r = rows[0]
    L = dict(base=r['n_layers'], fill=r['n_layers'])

    def fbad(name, mut, layers=None):
        r2 = copy.deepcopy(r)
        mut(r2)
        expect(f'fillpos: {name}', lambda: QV.deep_fillpos(F, 'mb', r2, layers or L), False)
    fbad('every branch {}', lambda x: x['decomp']['base']['n0'].__setitem__('branches', [{}] * F.K))
    fbad('negative V_pos', lambda x: x['cells']['base/zero']['memd'].__setitem__('v_pos', -1.))
    fbad('negative norm', lambda x: x['cells']['fill/first']['query'].__setitem__('norm', -1.))
    fbad('share not V_pos / (V_pos + V_within)', lambda x: x['cells']['fill/zero']['memd'].__setitem__('share', 0.9))
    fbad('first-token R^2 = 2', lambda x: x['cells']['base/first']['residue_raw'].__setitem__(3, 2.))
    fbad('zero-token share 7', lambda x: x['cells']['base/zero']['token_zero_share'].__setitem__(0, 7.))
    fbad('position decoding 1.5', lambda x: x['cells']['base/zero']['memd'].__setitem__('pos_acc', 1.5))
    fbad('n_layers vs config', lambda x: None, layers=dict(base=r['n_layers'] + 1, fill=r['n_layers'] + 1))
    fbad('decay factor not 1 - 1 / tau', lambda x: x['decomp']['fill']['n1']['branches'][2].__setitem__('a', 0.5))
    fbad('tau set', lambda x: x['decomp']['fill']['n1']['branches'][2].__setitem__('tau', 20.))
    fbad('common part with within variance', lambda x: x['decomp']['base']['n0']['branches'][0]['common'].__setitem__('v_within', 5.))
    fbad('identity gate', lambda x: x['decomp']['base']['n0'].__setitem__('identity_rel', 1.))
    fbad('stored-row gate', lambda x: x['gate']['base'].__setitem__('share', 1e-3))
    fbad('rate 1.5', lambda x: x['cells']['base/zero'].__setitem__('n0.rate', 1.5))
    fbad('position list short', lambda x: x['cells']['base/zero'].__setitem__('residue', [0.5] * 3))
    # Codex results audit H (P2): the decomposition variance sums
    fbad('cross term + 1e6 (Codex H counterexample)', lambda x: x['decomp']['fill']['n2']['branches'][3].__setitem__(
        'cross_within', x['decomp']['fill']['n2']['branches'][3]['cross_within'] + 1e6))
    fbad('first within variance off the sum', lambda x: x['decomp']['base']['n1']['branches'][1]['first'].update(
        v_within=x['decomp']['base']['n1']['branches'][1]['first']['v_within'] * 1.01,
        share=x['decomp']['base']['n1']['branches'][1]['first']['v_pos'] / (x['decomp']['base']['n1']['branches'][1]['first']['v_pos']
                                                                         + x['decomp']['base']['n1']['branches'][1]['first']['v_within'] * 1.01)))
    fbad('term V_pos != common V_pos', lambda x: x['decomp']['base']['n2']['branches'][0]['term'].update(
        v_pos=x['decomp']['base']['n2']['branches'][0]['term']['v_pos'] * 1.5,
        share=1.5 * x['decomp']['base']['n2']['branches'][0]['term']['v_pos'] / (1.5 * x['decomp']['base']['n2']['branches'][0]['term']['v_pos']
                                                                              + x['decomp']['base']['n2']['branches'][0]['term']['v_within'])))
    fbad('first V_pos beyond the bound', lambda x: x['decomp']['fill']['n0']['branches'][2]['first'].update(
        v_pos=1e4, share=1e4 / (1e4 + x['decomp']['fill']['n0']['branches'][2]['first']['v_within'])))
    # ---------------------------------------------------------------- causal (MIT-BIH, all keys)
    rows = CE.load('mb')
    for r in rows:
        expect(f'causal {r["key"]}', lambda r=r: QV.deep_causal(CE, 'mb', r), True)
    r = rows[0]
    fk = CE.fk_of(*CE.PRIMARY)

    def cbad(name, mut):
        r2 = copy.deepcopy(r)
        mut(r2)
        expect(f'causal: {name}', lambda: QV.deep_causal(CE, 'mb', r2), False)

    def setp(x, c, f, v, k='1'):
        x['fam'][fk][k]['P'][c][f] = v
    cbad('n_flip 5000 with flip 0', lambda x: (setp(x, 'later', 'n_flip', 5000), setp(x, 'later', 'flip', 0.)))
    cbad('flip != n_flip / n', lambda x: setp(x, 'later', 'flip', 0.5))
    cbad('negative standard error', lambda x: setp(x, 'later', 'dmargin_se', -0.1))
    cbad('negative dz', lambda x: setp(x, 'src', 'dz', -0.1))
    cbad('dz_rel inconsistent with the row logit spread', lambda x: setp(x, 'all', 'dz_rel', 0.9))
    cbad('F1 change 300', lambda x: setp(x, 'other', 'df1', 300.))
    cbad('empty untrained d_rel', lambda x: x['untrained']['3'].__setitem__('d_rel', []))
    cbad('all d zero with carried 1', lambda x: x['fam'][fk]['2'].update(d=[0.] * CE.NTOK['mb'], d_rel=[0.] * CE.NTOK['mb'], carried=1.))
    cbad('d_rel != d / spread', lambda x: x['fam'][fk]['4']['d_rel'].__setitem__(7, 5.))
    cbad('carried not the mean after r', lambda x: x['fam'][fk]['5'].__setitem__('carried', 0.9))
    cbad('at_S not the mean on S', lambda x: x['fam'][fk]['5'].__setitem__('at_S', 0.9))
    cbad('change before the source', lambda x: x['fam'][fk]['6']['d'].__setitem__(0, 0.1))
    cbad('zero spread', lambda x: x['spread'].__setitem__(4, 0.))
    cbad('negative influence', lambda x: x['infl']['trained'][3].__setitem__(5, -0.1))
    cbad('untrained carried wrong', lambda x: x['untrained']['1'].__setitem__('carried', 0.9))
    cbad('no-change share on a bump family', lambda x: x['fam'][fk]['1'].__setitem__('no_change_share', 0.1))
    cbad('negative additivity', lambda x: x['fam'][fk]['1']['P'].__setitem__('additivity_rel', -1.))
    print(f'{NPASS} passed, {NFAIL} failed')
    return 1 if NFAIL else 0


if __name__ == '__main__':
    sys.exit(main())
