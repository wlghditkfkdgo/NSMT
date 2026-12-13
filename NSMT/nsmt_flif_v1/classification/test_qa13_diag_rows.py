"""MODI 2026-12-13 (Codex re-audit G P1 / P2 and audit I P1 / P2 on qa13_diag.py): qa13_diag.check_row accepts complete rows and
refuses broken ones. Rows = the part outputs of the smokes re-run after the Codex I fixes (forecasting/qa_20261213/fixtures/; readout,
kd MIT-BIH / ETT, tok seed 42; relative-position-bias / time-constant smokes on qa13 pool runs, ETTm1 H720: pe U1 / M1 / D1 seed 42,
teps seed 7, tauh seed 42), each with '_cfg' (the run's stored config keys check_row reads) and '_result' (its RESULT row fields), and
hand-made pe / teps parts, wrapped with the common fields of run(). qa13_diag.run_cfg is replaced by the fixture's config and
qa13_diag.expected by '_exp' (Codex J: the module / neuron / parameter names of the run's model rebuilt from its config and weights,
written by the fixture builder, not taken from the row). No GPU, no checkpoint.
usage (classification folder): python test_qa13_diag_rows.py
"""
import copy
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa13_diag as Q  # noqa: E402

FIX = os.path.join(HERE, '..', 'forecasting', 'qa_20261213', 'fixtures')
SHA, EVAL = 'abc123456', 'def987654'
Q.C.EVAL_SHA = EVAL
NPASS = NFAIL = 0


CFGS = {}
EXPS = {}
Q.run_cfg = lambda p: CFGS[p]                                         # Codex I: the stored config of the fixture's run
Q.expected = lambda part, task, p: EXPS[p]                            # Codex J: the rebuilt model's names


def fx(name):
    """(body, config, RESULT fields, rebuilt-model names) of a fixture."""
    b = json.load(open(os.path.join(FIX, name)))
    return b, b.pop('_cfg'), b.pop('_result'), b.pop('_exp')


def make(part, task, cond, body, res=None, ds=None, cfg=None, tag='', exp=None):
    d = dict(sha=SHA, dir=f'/runs/{part}/{task}/{cond}{tag}', seed='42', cond='x')
    if res:
        d.update({k: str(v) for k, v in res.items()})
    if task == 'ett':
        d['ds'] = ds
    p = d['dir']
    Q.MANS[p] = {'model_state/x.pt': 'f' * 64}
    CFGS[p] = dict(cfg or {})
    EXPS[p] = copy.deepcopy(exp)
    r = dict(part=part, task=task, suite='s', cond=cond, ds=ds, seed=42, dir=p, ckpt_sha=SHA, eval_sha=EVAL, result_row=dict(d),
             weights_sha256=Q.MANS[p], source_clean=True, time_s=1.0, peak_gpu_GB=1.0, **copy.deepcopy(body))
    if res and part in Q.RES_KEYS:
        r['result'] = {k: float(v) for k, v in res.items()}
    return r, (task, 's', cond, ds, 42, p, d)


def ok(name, r, sel):
    global NPASS, NFAIL
    try:
        Q.check_row(r['part'], r, sel)
        NPASS += 1
    except Exception as e:                                            # noqa: BLE001
        NFAIL += 1
        print(f'FAIL (should pass) {name}: {e}')


def bad(name, r, sel, mutate):
    global NPASS, NFAIL
    r2 = copy.deepcopy(r)
    mutate(r2)
    try:
        Q.check_row(r2['part'], r2, sel)
        NFAIL += 1
        print(f'FAIL (should refuse) {name}')
    except RuntimeError:
        NPASS += 1


RO_RES = dict(f1=0.9196, f1_0=0.99, f1_1=0.85, f1_2=0.95, f1_3=0.79, f1_4=0.98, syn_energy_uJ=7.8, firing_rate=0.1, rho_neo=0.2)
TOK_RES = dict(val_f1=0.91, f1=0.90, syn_energy_uJ=30.0, firing_rate=0.1)


def pe_body(task):
    if task == 'mit':
        learned = dict(f1=91.9)
        var = {nm: dict(f1=91.9 + dv, d_f1=dv) for nm, dv in (('const', -0.5), ('pos', -0.1), ('zero', -0.7))}
        restore = dict(table_equal=True, metric_dev=0.0, predictions_equal=True)
    else:
        learned = dict(mse=0.40, mae=0.42)
        var = {nm: dict(mse=0.40 * (1 + dv / 100), mae=0.42 * (1 + dv / 200), d_mse_pct=dv, d_mae_pct=dv / 2)
               for nm, dv in (('const', 1.0), ('pos', 0.2), ('zero', 1.5))}
        restore = dict(table_equal=True, metric_dev=0.0, predictions_equal=None)
    N = 11 if task == 'mit' else 24
    mods = [dict(name='inner.blocks.0.attn', N=N, heads=2, const=[0.1, -0.2], pos_std=[0.05, 0.07], pos_absmax=[0.2, 0.3])]
    return dict(learned=learned, gate_result=0.0, modules=mods, variants=var, restore=restore)


PE_RES = dict(mit=dict(f1=0.919), ett=dict(mse=0.40, mae=0.42))      # RESULT rows matching pe_body's learned metric (gate 0)
PE_CFG = dict(num_layers=1, num_heads=2, ssa_pe=1)
TEPS_CFG = dict(time_num_layers=2)
NEO_NAMES = ['inner.encoding_neo.emb_lif.neuron', 'inner.time_block.Mem.0.lif.neuron', 'inner.time_block.Mem.1.lif.neuron']
PE_EXP = dict(names=['inner.blocks.0.attn'])
TEPS_EXP = dict(names=NEO_NAMES)


def teps_body(eps):
    n = []
    for i in range(3):
        r = dict(neuron=NEO_NAMES[i], tau=[2., 4., 8., 16.])
        if eps:
            e = [0.1 * (i + 1), -0.2, 1.6, 0.0]
            r.update(eps=e, tau_eff=[t + math.tanh(x) for t, x in zip(r['tau'], e)], n_sat=sum(abs(math.tanh(x)) > 0.9 for x in e),
                     max_abs_eps=max(abs(x) for x in e))
        n.append(r)
    return dict(neurons=n, n_neurons=3)


def main():
    # ---------------------------------------------------------------- readout
    b, cf, res, ex = fx('diag_readout_mit_base_s42.json')
    r, s = make('readout', 'mit', 'base', b, res, cfg=cf, exp=ex)
    ok('readout', r, s)
    bad('readout: pre.dist deleted', r, s, lambda x: x['readouts']['pre'].pop('dist'))
    bad('readout: class F1 150', r, s, lambda x: x['readouts']['post'].__setitem__('class_f1', 150.))
    bad('readout: recall R^2 > 1', r, s, lambda x: x['readouts']['spk']['recall'].__setitem__('3', 1.5))
    bad('readout: gate error above tolerance', r, s, lambda x: x['gate_fit']['own'].__setitem__('err', 1.))
    bad('readout: tolerance not from the rule', r, s, lambda x: x['gate_score']['own'].__setitem__('tol', 10.))
    bad('readout: lag missing', r, s, lambda x: x['token']['recall'].pop('4'))
    bad('readout: spike rate 1.5', r, s, lambda x: x['readouts']['spk']['dist'].__setitem__('rate', 1.5))
    bad('readout: attention adds inconsistent', r, s, lambda x: x['attn'].__setitem__('adds_per_sample', 1.))
    bad('readout: own source wrong', r, s, lambda x: x['own_query'].__setitem__('source', 'memr'))
    bad('readout: part mislabelled', r, s, lambda x: x.__setitem__('part', 'tok'))
    bad('readout: training sha', r, s, lambda x: x.__setitem__('ckpt_sha', 'zzz'))
    bad('readout: weight sha', r, s, lambda x: x.__setitem__('weights_sha256', {'a': 'b'}))
    bad('readout: RESULT payload', r, s, lambda x: x['result'].__setitem__('f1', 0.5))
    bad('readout: extra key', r, s, lambda x: x.__setitem__('extra', 1))
    bad('readout: eval sha', r, s, lambda x: x.__setitem__('eval_sha', 'other'))
    bad('readout: source not clean', r, s, lambda x: x.__setitem__('source_clean', False))
    bad('readout: n_fit', r, s, lambda x: x.__setitem__('n_fit', 100))
    # Codex I P2: spike / distribution statistics consistent with each other
    bad('readout: spikes with every channel never firing', r, s, lambda x: x['readouts']['spk']['dist'].__setitem__('never_share', 1.))
    bad('readout: no spike but channels firing', r, s, lambda x: x['readouts']['spk']['dist'].update(rate=0., abs_mean=0.))
    bad('readout: channel std far above the max |x|', r, s, lambda x: x['readouts']['pre']['dist'].__setitem__('chan_std_mean', 1e6))
    bad('readout: spike channel std above 0.5', r, s, lambda x: x['readouts']['spk']['dist'].__setitem__('chan_std_mean', 0.7))
    bad('readout: never-firing share above constant share', r, s,
        lambda x: x['readouts']['spk']['dist'].update(const_share=0., never_share=0.5))
    # zero attention count is valid (Codex G P2)
    r0 = copy.deepcopy(r)
    r0['attn'] = dict(qk_per_sample=0., av_per_sample=0., adds_per_sample=0., attn_uJ=0.)
    ok('readout: zero attention count', r0, s)
    # ---------------------------------------------------------------- kd
    for task, f in (('mit', 'diag_kd_mit_s42.json'), ('ett', 'diag_kd_ett_etth1_s42.json')):
        b, cf, res, ex = fx(f)
        r, s = make('kd', task, 'kd', b, None, 'ETTh1' if task == 'ett' else None, cfg=cf, exp=ex)
        r['result_row']['kdw'] = res['kdw']; s[6]['kdw'] = res['kdw']
        nb = r['train']['batches']
        ok(f'kd {task}', r, s)
        bad(f'kd {task}: negative task loss', r, s, lambda x: x['train'].__setitem__('task_loss', -1.))
        bad(f'kd {task}: negative gradient norm', r, s, lambda x: x['train'].__setitem__('grad_task', -1.))
        bad(f'kd {task}: loss ratio not recomputable', r, s, lambda x: x['train'].__setitem__('ratio', 99.))
        bad(f'kd {task}: gradient ratio not recomputable', r, s, lambda x: x['train'].__setitem__('grad_ratio', 99.))
        bad(f'kd {task}: cosine 2', r, s, lambda x: x['train'].__setitem__('grad_cos', 2.))
        bad(f'kd {task}: baselines out of order', r, s, lambda x: x['train'].__setitem__('kd_posmean_baseline', 10.))
        bad(f'kd {task}: lambda vs RESULT', r, s, lambda x: x['train'].__setitem__('lam', 3.3))
        bad(f'kd {task}: batches', r, s, lambda x: x['eval'].__setitem__('batches', 3))
        bad(f'kd {task}: kd recomputation', r, s, lambda x: x['train'].__setitem__('kd_check_rel', 1e-3))
        bad(f'kd {task}: field missing', r, s, lambda x: x['train'].pop('n_params'))
        bad(f'kd {task}: permutation policy on a non-shuffle model', r, s, lambda x: x.__setitem__('perm_policy', Q.PERM_POLICY))
        # Codex I P2: zero-gradient counts, defined cosines, norms and parameter names consistent
        bad(f'kd {task}: no defined cosine although no zero gradient', r, s, lambda x: x['train'].update(grad_cos=None, n_cos_batches=0))
        bad(f'kd {task}: either-zero count below the task count', r, s,
            lambda x: x['train'].update(n_zero_grad_task=1, n_zero_grad_either=0))
        bad(f'kd {task}: every task gradient zero but a mean norm', r, s,
            lambda x: x['train'].update(n_zero_grad_task=nb, n_zero_grad_either=nb, n_cos_batches=0, grad_cos=None))
        bad(f'kd {task}: zero mean task norm but no zero batch', r, s, lambda x: x['train'].update(grad_task=0., grad_ratio=None))
        bad(f'kd {task}: all parameters unused but a gradient', r, s, lambda x: x['train'].__setitem__('n_unused_task', x['train']['n_params']))
        bad(f'kd {task}: parameter count vs names', r, s, lambda x: x['train'].__setitem__('n_params', x['train']['n_params'] + 1))
        bad(f'kd {task}: duplicate parameter name', r, s, lambda x: x['param_names'].__setitem__(1, x['param_names'][0]))
        bad(f'kd {task}: parameter outside the Neocortex', r, s, lambda x: x['param_names'].__setitem__(0, 'head.weight'))
        bad(f'kd {task}: parameter deleted, count adjusted (Codex J)', r, s,
            lambda x: (x['param_names'].pop(), x['train'].__setitem__('n_params', x['train']['n_params'] - 1)))
        bad(f'kd {task}: nonexistent parameter (Codex J)', r, s, lambda x: x['param_names'].__setitem__(0, 'encoding_neo.nonexistent_parameter'))
        bad(f'kd {task}: loss ratio None with a task loss', r, s, lambda x: x['train'].__setitem__('ratio', None))
        bad(f'kd {task}: loss ratio with a zero task loss', r, s, lambda x: x['train'].update(task_loss=0., task_loss_unweighted=0.))
        if task == 'mit':
            bad('kd mit: empty class weights', r, s, lambda x: x.__setitem__('class_weights', []))
            bad('kd mit: class weight below 1', r, s, lambda x: x['class_weights'].__setitem__(0, 0.5))
            bad('kd mit: class weight 999 (Codex I)', r, s, lambda x: x['class_weights'].__setitem__(1, 999.))
            bad('kd mit: class counts missing', r, s, lambda x: x.__setitem__('class_counts', None))
            bad('kd mit: class count not an integer', r, s, lambda x: x['class_counts'].__setitem__(0, 1.5))
            bad('kd mit: class counts changed', r, s, lambda x: x['class_counts'].__setitem__(1, x['class_counts'][1] * 3))
        else:
            bad('kd ett: class weights present', r, s, lambda x: x.__setitem__('class_weights', [1.] * 5))
            bad('kd ett: class counts present', r, s, lambda x: x.__setitem__('class_counts', [1] * 5))
        # undefined cosine (Codex G P2), consistent with every kd gradient being zero (Codex I P2)
        rz = copy.deepcopy(r)
        rz['train'].update(grad_cos=None, n_cos_batches=0, n_zero_grad_kd=nb, n_zero_grad_either=nb, grad_kd=0., grad_ratio=0.)
        ok(f'kd {task}: zero kd gradient, undefined cosine recorded as None', rz, s)
        bad(f'kd {task}: cosine None with defined batches', r, s, lambda x: x['train'].__setitem__('grad_cos', None))
        # zero task loss: ratio None (Codex I P2)
        rz = copy.deepcopy(r)
        rz['train'].update(task_loss=0., task_loss_unweighted=0., ratio=None)
        ok(f'kd {task}: zero task loss, ratio None', rz, s)
    # ---------------------------------------------------------------- tok
    b, cf, res, ex = fx('diag_tok_mit_lpn_s42.json')
    r, s = make('tok', 'mit', 'lpn', b, res, cfg=cf, exp=ex)
    ok('tok', r, s)
    bad('tok: token count 11 on a 46-token model', r, s, lambda x: x.__setitem__('n_tokens', 11))
    bad('tok: module count', r, s, lambda x: x.__setitem__('n_modules', 5))
    bad('tok: zero share 7', r, s, lambda x: x['modules'][0]['lif_in'].__setitem__('zero_share', 7.))
    bad('tok: rate 1.2', r, s, lambda x: x['modules'][0].__setitem__('lif_rate', 1.2))
    bad('tok: negative std', r, s, lambda x: x['modules'][0]['lif_in'].__setitem__('std', -1.))
    bad('tok: RESULT payload', r, s, lambda x: x['result'].__setitem__('val_f1', 0.1))
    # Codex I P2: module set and element counts from the stored config
    bad('tok: module duplicated', r, s, lambda x: (x['modules'].append(copy.deepcopy(x['modules'][0])), x.__setitem__('n_modules', 2)))
    bad('tok: module name missing', r, s, lambda x: x['modules'][0].pop('name'))
    bad('tok: module name not the model (Codex J)', r, s, lambda x: x['modules'][0].__setitem__('name', 'head.fake_attention'))
    r1, s1 = make('tok', 'mit', 'lpn', b, res, cfg=cf, tag='_th8', exp=dict(ex, T_h=8))
    bad('tok: element count with T_h 8 (repeat axis from the rebuilt model)', r1, s1, lambda x: None)
    bad('tok: element count 1.5', r, s, lambda x: x['modules'][0]['lif_in'].__setitem__('n', 1.5))
    bad('tok: element count not samples x tokens x dim x steps', r, s, lambda x: x['modules'][0]['lif_in'].__setitem__('n', 1000.))
    bad('tok: std far above the max |x|', r, s, lambda x: x['modules'][0]['lif_in'].__setitem__('std', 1e6))
    bad('tok: attn_bn input on a model without attn_bn', r, s,
        lambda x: x['modules'][0].__setitem__('bn_in', copy.deepcopy(x['modules'][0]['lif_in'])))
    cf2 = dict(cf, attn_bn=not cf['attn_bn'])
    r2, s2 = make('tok', 'mit', 'lpn', b, res, cfg=cf2, tag='_bn', exp=ex)
    if r2['modules'][0]['bn_in'] is None:
        bad('tok: config with attn_bn but no attn_bn input', r2, s2, lambda x: None)
    # ---------------------------------------------------------------- pe (hand-made)
    for task in ('mit', 'ett'):
        r, s = make('pe', task, 'F1', pe_body(task), PE_RES[task], 'ETTh1' if task == 'ett' else None, cfg=PE_CFG, exp=PE_EXP)
        ok(f'pe {task}', r, s)
        bad(f'pe {task}: metric_dev deleted', r, s, lambda x: x['restore'].pop('metric_dev'))
        bad(f'pe {task}: restore deviation large', r, s, lambda x: x['restore'].__setitem__('metric_dev', 1e-3))
        bad(f'pe {task}: table not restored', r, s, lambda x: x['restore'].__setitem__('table_equal', False))
        bad(f'pe {task}: gate', r, s, lambda x: x.__setitem__('gate_result', 1e-3))
        bad(f'pe {task}: module N', r, s, lambda x: x['modules'][0].__setitem__('N', 5))
        bad(f'pe {task}: head count', r, s, lambda x: x['modules'][0].__setitem__('const', [0.1]))
        # Codex I P1: the gate recomputed against the RESULT row; P2: module set from the config
        if task == 'mit':
            bad('pe mit: learned F1 not the RESULT F1 (stored gate 0)', r, s, lambda x: x['learned'].__setitem__('f1', 92.5))
        else:
            bad('pe ett: learned MSE not the RESULT MSE (stored gate 0)', r, s, lambda x: x['learned'].__setitem__('mse', 0.41))
        bad(f'pe {task}: stored gate differs from the recomputed one', r, s, lambda x: x.__setitem__('gate_result', 5e-7))
        bad(f'pe {task}: module duplicated', r, s, lambda x: x['modules'].append(copy.deepcopy(x['modules'][0])))
        bad(f'pe {task}: module missing', r, s, lambda x: x.__setitem__('modules', []))
        bad(f'pe {task}: heads vs config', r, s, lambda x: x['modules'][0].update(heads=1, const=[0.1], pos_std=[0.05], pos_absmax=[0.2]))
        bad(f'pe {task}: module name missing', r, s, lambda x: x['modules'][0].pop('name'))
        if task == 'mit':
            bad('pe mit: F1 change not recomputable', r, s, lambda x: x['variants']['const'].__setitem__('d_f1', 3.))
            bad('pe mit: F1 150', r, s, lambda x: x['learned'].__setitem__('f1', 150.))
            bad('pe mit: predictions not restored', r, s, lambda x: x['restore'].__setitem__('predictions_equal', False))
        else:
            bad('pe ett: MAE change not recomputable', r, s, lambda x: x['variants']['pos'].__setitem__('d_mae_pct', 9.))
            bad('pe ett: negative MSE', r, s, lambda x: x['variants']['zero'].__setitem__('mse', -0.1))
        r2, s2 = make('pe', task, 'F1', pe_body(task), PE_RES[task], 'ETTh1' if task == 'ett' else None, cfg=dict(PE_CFG, num_layers=2), tag='_2l', exp=PE_EXP)
        bad(f'pe {task}: one module on a two-layer config', r2, s2, lambda x: None)
    # ---------------------------------------------------------------- teps (hand-made)
    for task in ('mit', 'ett'):
        r, s = make('teps', task, 'teps', teps_body(True), None, 'ETTh1' if task == 'ett' else None, cfg=dict(TEPS_CFG, neo_tau_eps='layer'), exp=TEPS_EXP)
        ok(f'teps {task}', r, s)
        bad(f'teps {task}: effective tau wrong', r, s, lambda x: x['neurons'][0]['tau_eff'].__setitem__(1, 9.))
        bad(f'teps {task}: saturation count wrong', r, s, lambda x: x['neurons'][1].__setitem__('n_sat', 3))
        bad(f'teps {task}: max |eps| wrong', r, s, lambda x: x['neurons'][2].__setitem__('max_abs_eps', 0.))
        bad(f'teps {task}: fixed taus wrong', r, s, lambda x: x['neurons'][0].__setitem__('tau', [4., 8., 16., 32.]))
        bad(f'teps {task}: neuron count', r, s, lambda x: x.__setitem__('n_neurons', 4))
        # Codex I P2: expected neuron set from the config
        bad(f'teps {task}: neuron deleted (count adjusted)', r, s, lambda x: (x['neurons'].pop(), x.__setitem__('n_neurons', 2)))
        bad(f'teps {task}: duplicate neuron name', r, s, lambda x: x['neurons'][2].__setitem__('neuron', x['neurons'][1]['neuron']))
        bad(f'teps {task}: unexpected neuron name', r, s, lambda x: x['neurons'][0].__setitem__('neuron', 'inner.head.neuron'))
        bad(f'teps {task}: name with the right suffix but not the model (Codex J)', r, s,
            lambda x: x['neurons'][0].__setitem__('neuron', 'not_a_model.encoding_neo.emb_lif.neuron'))
        # one Neocortex layer (ETTh2 runs, Codex J): two neurons pass
        t2 = teps_body(True)
        t2['neurons'].pop(); t2['n_neurons'] = 2
        r1, s1 = make('teps', task, 'teps', t2, None, 'ETTh2' if task == 'ett' else None, cfg=dict(TEPS_CFG, time_num_layers=1, neo_tau_eps='layer'),
                      tag='_1l', exp=dict(names=NEO_NAMES[:2]))
        ok(f'teps {task}: one Neocortex layer, two neurons', r1, s1)
        r2, s2 = make('teps', task, 'teps', teps_body(True), None, 'ETTh1' if task == 'ett' else None, cfg=dict(TEPS_CFG, neo_tau_eps='none'),
                      tag='_noeps', exp=TEPS_EXP)
        bad(f'teps {task}: config without learned offsets', r2, s2, lambda x: None)
        r, s = make('teps', task, 'ht', teps_body(False), None, 'ETTh1' if task == 'ett' else None, cfg=dict(TEPS_CFG, neo_tau_eps='none'), exp=TEPS_EXP)
        ok(f'tauh {task}', r, s)
        bad(f'tauh {task}: eps present', r, s, lambda x: x['neurons'][0].__setitem__('eps', [0.] * 4))
    # ---------------------------------------------------------------- real ETT pe / teps / tauh smokes (pool runs ETTm1 H720, 6ea4f79c1)
    for cond in ('U1', 'M1', 'D1'):
        b, cf, res, ex = fx(f'diag_pe_ett_{cond}_ETTm1_s42.json')
        r, s = make('pe', 'ett', cond, b, res, 'ETTm1', cfg=cf, exp=ex)
        ok(f'pe ett {cond} real smoke', r, s)
        bad(f'pe ett {cond} real: gate above 2e-6', r, s, lambda x: x.__setitem__('gate_result', 3e-6))
        bad(f'pe ett {cond} real: module name not the model (Codex J)', r, s, lambda x: x['modules'][0].__setitem__('name', 'head.fake_attention'))
        bad(f'pe ett {cond} real: MSE change not recomputable', r, s, lambda x: x['variants']['const'].__setitem__('d_mse_pct', 50.))
        bad(f'pe ett {cond} real: learned MSE moved by 1e-5 (gate kept)', r, s,
            lambda x: x['learned'].__setitem__('mse', x['learned']['mse'] + 1e-5))
        bad(f'pe ett {cond} real: heads vs config', r, s, lambda x: x['modules'][0].update(heads=4, const=x['modules'][0]['const'][:4],
                                                                                          pos_std=x['modules'][0]['pos_std'][:4],
                                                                                          pos_absmax=x['modules'][0]['pos_absmax'][:4]))
    b, cf, res, ex = fx('diag_teps_ett_ETTm1_s7.json')
    r, s = make('teps', 'ett', 'teps', b, res, 'ETTm1', cfg=cf, exp=ex)
    ok('teps ett real smoke', r, s)
    bad('teps ett real: effective tau wrong', r, s, lambda x: x['neurons'][1]['tau_eff'].__setitem__(0, 2.5))
    bad('teps ett real: neuron deleted', r, s, lambda x: (x['neurons'].pop(0), x.__setitem__('n_neurons', len(x['neurons']))))
    b, cf, res, ex = fx('diag_ht_ett_ETTm1_s42.json')
    r, s = make('teps', 'ett', 'ht', b, res, 'ETTm1', cfg=cf, exp=ex)
    ok('tauh ett real smoke', r, s)
    bad('tauh ett real: eps present', r, s, lambda x: x['neurons'][2].__setitem__('eps', [0.] * 4))
    print(f'{NPASS} passed, {NFAIL} failed')
    return 1 if NFAIL else 0


if __name__ == '__main__':
    sys.exit(main())
