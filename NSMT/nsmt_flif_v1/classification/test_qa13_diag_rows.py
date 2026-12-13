"""MODI 2026-12-13 (Codex re-audit G P1 / P2 on qa13_diag.py): qa13_diag.check_row accepts complete rows and refuses broken ones.
Rows = the part outputs of the seed-42 smokes (forecasting/qa_20261213/fixtures/; readout, kd MIT-BIH / ETT, tok) and hand-made
relative-position-bias / time-constant parts, wrapped with the common fields of run(). No GPU, no checkpoint.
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


def fx(name):
    return json.load(open(os.path.join(FIX, name)))


def make(part, task, cond, body, res=None, ds=None):
    d = dict(sha=SHA, dir=f'/runs/{part}/{task}/{cond}', seed='42', cond='x')
    if res:
        d.update({k: str(v) for k, v in res.items()})
    if task == 'ett':
        d['ds'] = ds
    p = d['dir']
    Q.MANS[p] = {'model_state/x.pt': 'f' * 64}
    r = dict(part=part, task=task, suite='s', cond=cond, ds=ds, seed=42, dir=p, ckpt_sha=SHA, eval_sha=EVAL, result_row=dict(d),
             weights_sha256=Q.MANS[p], source_clean=True, time_s=1.0, peak_gpu_GB=1.0, **copy.deepcopy(body))
    if res:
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
    mods = [dict(N=N, heads=2, const=[0.1, -0.2], pos_std=[0.05, 0.07], pos_absmax=[0.2, 0.3])]
    return dict(learned=learned, gate_result=0.0, modules=mods, variants=var, restore=restore)


def teps_body(eps):
    n = []
    for i in range(3):
        r = dict(neuron=f'n{i}', tau=[2., 4., 8., 16.])
        if eps:
            e = [0.1 * (i + 1), -0.2, 1.6, 0.0]
            r.update(eps=e, tau_eff=[t + math.tanh(x) for t, x in zip(r['tau'], e)], n_sat=sum(abs(math.tanh(x)) > 0.9 for x in e),
                     max_abs_eps=max(abs(x) for x in e))
        n.append(r)
    return dict(neurons=n, n_neurons=3)


def main():
    # ---------------------------------------------------------------- readout
    r, s = make('readout', 'mit', 'base', fx('diag_readout_mit_base_s42.json'), RO_RES)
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
    # zero attention count is valid (Codex G P2)
    r0 = copy.deepcopy(r)
    r0['attn'] = dict(qk_per_sample=0., av_per_sample=0., adds_per_sample=0., attn_uJ=0.)
    ok('readout: zero attention count', r0, s)
    # ---------------------------------------------------------------- kd
    for task, f in (('mit', 'diag_kd_mit_s42.json'), ('ett', 'diag_kd_ett_etth1_s42.json')):
        res = dict(kdw=fx(f)['train']['lam'])
        r, s = make('kd', task, 'kd', fx(f), None, 'ETTh1' if task == 'ett' else None)
        r['result_row']['kdw'] = str(res['kdw']); s[6]['kdw'] = str(res['kdw'])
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
        if task == 'mit':
            bad('kd mit: empty class weights', r, s, lambda x: x.__setitem__('class_weights', []))
            bad('kd mit: class weight below 1', r, s, lambda x: x['class_weights'].__setitem__(0, 0.5))
        else:
            bad('kd ett: class weights present', r, s, lambda x: x.__setitem__('class_weights', [1.] * 5))
        # undefined cosine / ratio (Codex G P2)
        rz = copy.deepcopy(r)
        rz['train'].update(grad_cos=None, n_cos_batches=0)
        ok(f'kd {task}: undefined cosine recorded as None', rz, s)
        bad(f'kd {task}: cosine None with defined batches', r, s, lambda x: x['train'].__setitem__('grad_cos', None))
    # ---------------------------------------------------------------- tok
    r, s = make('tok', 'mit', 'lpn', fx('diag_tok_mit_lpn_s42.json'), TOK_RES)
    ok('tok', r, s)
    bad('tok: token count 11 on a 46-token model', r, s, lambda x: x.__setitem__('n_tokens', 11))
    bad('tok: module count', r, s, lambda x: x.__setitem__('n_modules', 5))
    bad('tok: zero share 7', r, s, lambda x: x['modules'][0]['lif_in'].__setitem__('zero_share', 7.))
    bad('tok: rate 1.2', r, s, lambda x: x['modules'][0].__setitem__('lif_rate', 1.2))
    bad('tok: negative std', r, s, lambda x: x['modules'][0]['lif_in'].__setitem__('std', -1.))
    bad('tok: RESULT payload', r, s, lambda x: x['result'].__setitem__('val_f1', 0.1))
    # ---------------------------------------------------------------- pe
    for task in ('mit', 'ett'):
        r, s = make('pe', task, 'F1', pe_body(task), None, 'ETTh1' if task == 'ett' else None)
        ok(f'pe {task}', r, s)
        bad(f'pe {task}: metric_dev deleted', r, s, lambda x: x['restore'].pop('metric_dev'))
        bad(f'pe {task}: restore deviation large', r, s, lambda x: x['restore'].__setitem__('metric_dev', 1e-3))
        bad(f'pe {task}: table not restored', r, s, lambda x: x['restore'].__setitem__('table_equal', False))
        bad(f'pe {task}: gate', r, s, lambda x: x.__setitem__('gate_result', 1e-3))
        bad(f'pe {task}: module N', r, s, lambda x: x['modules'][0].__setitem__('N', 5))
        bad(f'pe {task}: head count', r, s, lambda x: x['modules'][0].__setitem__('const', [0.1]))
        if task == 'mit':
            bad('pe mit: F1 change not recomputable', r, s, lambda x: x['variants']['const'].__setitem__('d_f1', 3.))
            bad('pe mit: F1 150', r, s, lambda x: x['learned'].__setitem__('f1', 150.))
            bad('pe mit: predictions not restored', r, s, lambda x: x['restore'].__setitem__('predictions_equal', False))
        else:
            bad('pe ett: MAE change not recomputable', r, s, lambda x: x['variants']['pos'].__setitem__('d_mae_pct', 9.))
            bad('pe ett: negative MSE', r, s, lambda x: x['variants']['zero'].__setitem__('mse', -0.1))
    # ---------------------------------------------------------------- teps
    for task in ('mit', 'ett'):
        r, s = make('teps', task, 'teps', teps_body(True), None, 'ETTh1' if task == 'ett' else None)
        ok(f'teps {task}', r, s)
        bad(f'teps {task}: effective tau wrong', r, s, lambda x: x['neurons'][0]['tau_eff'].__setitem__(1, 9.))
        bad(f'teps {task}: saturation count wrong', r, s, lambda x: x['neurons'][1].__setitem__('n_sat', 3))
        bad(f'teps {task}: max |eps| wrong', r, s, lambda x: x['neurons'][2].__setitem__('max_abs_eps', 0.))
        bad(f'teps {task}: fixed taus wrong', r, s, lambda x: x['neurons'][0].__setitem__('tau', [4., 8., 16., 32.]))
        bad(f'teps {task}: neuron count', r, s, lambda x: x.__setitem__('n_neurons', 4))
        r, s = make('teps', task, 'ht', teps_body(False), None, 'ETTh1' if task == 'ett' else None)
        ok(f'tauh {task}', r, s)
        bad(f'tauh {task}: eps present', r, s, lambda x: x['neurons'][0].__setitem__('eps', [0.] * 4))
    print(f'{NPASS} passed, {NFAIL} failed')
    return 1 if NFAIL else 0


if __name__ == '__main__':
    sys.exit(main())
