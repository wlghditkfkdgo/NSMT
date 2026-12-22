"""MODI 2026-12-23 (qa27 M_cal; revised after Codex plan audit BE P1-1 / P1-2 / P1-3 / P1-4 / P2-6): tests of summarize_qa27.py on fake
result trees (nothing trained). Expected values and label texts are written here, not taken from the judge's constants.
  L  logic (check_art False): the stored F0 / M0 raw files are the real committed ones (content hashes of summarize_qa16); the new rows
     are the stored rows rewritten the way the runner writes them (cond, sha, dir, f1, rho_neo); the two gates (qa27 M, qa29 F) are the
     stored seed 42 rows with sha / time_s / dir changed. All 7 labels, the activation classes and their rounding withholding, the
     forbidden claims, fail-closed stops (missing / wrong gates, stage-2-only sha error, seeds, NaN, SKIP lines)
  A  artifacts (check_art True): every run folder built from real files -- the gate and the 5 runs from the stored M0 run folders of
     each seed (final+result.csv, confusion_matrix.csv, neuron_energy.csv, best_log_0.csv, read only; the gate also the stored M0
     seed 42 checkpoint), the M_cal files from a 1-epoch scratch smoke (--smoke: best+model.pt, mcal_calib.json, the mcal_train.csv
     row repeated for 30 epochs), config.pt from the manifest; the driver records written after the files. One good tree passes;
     each injection (replaced / tampered / missing / linked files, NaN, duplicate keys, wrong counts, wrong bracket, ...) stops
  C  code range (check_code True with summarize_qa27.changed_files replaced): the registered files pass; any other changed file
     stops; a failing git stops
  O  output rules of main(): skipped checks only to a temporary folder outside forecasting/results; official output only at the tag;
     the manifest generator accepts only a 1-epoch scratch smoke of rd_pop_lif_memd_nmlcal seed 42
usage (forecasting folder): python -B test_summarize_qa27.py --smoke <M_cal 1-epoch smoke run folder> --tmp <existing scratch parent>
       python -B test_summarize_qa27.py --logic-only          (L, C, O only; says so, exit 2)
"""
import argparse
import contextlib
import copy
import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa16 as J      # noqa: E402
import summarize_qa27 as Q      # noqa: E402

CLS = os.path.join(HERE, '..', 'classification', 'results')
SEEDS = ('42', '7', '2026', '123', '1024')
F1_F = {'42': 0.919580, '7': 0.916718, '2026': 0.915101, '123': 0.918246, '1024': 0.909957}   # stored F0 (qa16 F0 rows)
F1_M = {'42': 0.912847, '7': 0.915086, '2026': 0.912866, '123': 0.912720, '1024': 0.912041}   # stored M0
SHA = 'abc1234'
COMMIT = 'abc1234' + '0' * 33
Q29 = 'a29b29c' + '1' * 33                       # a stand-in for the qa29 tag's commit (the qa29 F gate row carries Q29[:9])
DATE = '261223'
RUN = ('{d}+{c}_lr0.01_v0_wdx+seed{s}+model+myModel+keep_ratio+0.15+patch_size+32+time_num_layers+2+embed_dim+384+num_heads+8+alpha+0.0'
       '+mlp_ratios+1.0+epoch+30+lr+0.01+gating+attn')
NCAL = 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nomem_ncal_nresms_nalif_psi0.5_nromemd_wdx'
NML = 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nomem_nresms_nalif_psi0.5_nromemd_wdx'
NF = 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_wdx'
KO = {1: '반올림 경계로 종합 판정 보류',                                         # Codex BE P1-1 table
      2: '학습 종료 후 대조군 발화율이 낮아 활성 보정의 해석을 제한한다',
      3: '초기 발화 수를 보정한 M_cal보다 F의 macro-F1이 뚜렷하게 높았다',
      4: 'F보다 M_cal의 macro-F1이 뚜렷하게 높았다',
      5: 'M_cal이 M보다 뚜렷하게 높았다. A1은 기준 미충족이다',
      6: 'M_cal이 M보다 뚜렷하게 낮았다. A1은 기준 미충족이다',
      7: '두 비교 모두 뚜렷한 차이 기준을 충족하지 못했다'}
N = [0, 0]
TMP = [None]


def ok(name, c, m=''):
    print(('PASS ' if c else 'FAIL ') + name + (f'  {m}' if (m and not c) else ''), flush=True)
    N[0 if c else 1] += 1


def line(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items()) + '\n'


def mkt(prefix):
    return os.path.realpath(tempfile.mkdtemp(prefix=prefix, dir=TMP[0]))


def stored():
    J._RAW.clear()
    F, M = J.load_stored(CLS, 'F0'), J.load_stored(CLS, 'M0')
    J._RAW.clear()
    return F, M


def gate_rows(F, M, sha=SHA, gate_f1=None, gate_seed='42', fgate=True, f_sha=None, f_f1=None, f_cond=None, root='/x/log'):
    g = dict(M['42'])
    g.update(sha=sha, time_s='433', seed=gate_seed,
             dir=f'{root}/{Q.GM}/MITBIH/{DATE}/' + RUN.format(d=DATE, c=J.NML, s=gate_seed) + '/' + NML.format(s=gate_seed))
    if gate_f1 is not None:
        g['f1'] = gate_f1
    fg = None
    if fgate:
        fg = dict(F['42'])
        c = f_cond or J.POP
        fg.update(cond=c, sha=f_sha or Q29[:9], time_s='512',
                  dir=f'/x/log/{Q.QA29_GM}/MITBIH/{DATE}/' + RUN.format(d=DATE, c=c, s='42') + '/' + NF.format(s='42'))
        if f_f1 is not None:
            fg['f1'] = f_f1
    return g, fg


def tree(f1=None, rho='0.050000', gate_f1=None, extra=(), drop=(), dup=(), sha=SHA, st_sha=None, params=None, cond=None, nan=None,
         gate_seed='42', fgate=True, f_sha=None, f_f1=None, f_cond=None):
    t = mkt('qa27test_')
    for su in ('flif-v1-mitbih-rd', 'flif-v1-mitbih-ctl', 'flif-v1-mitbih-qa15t'):
        os.makedirs(os.path.join(t, su))
        shutil.copy(os.path.join(CLS, su, 'raw.txt'), os.path.join(t, su, 'raw.txt'))
    F, M = stored()
    g, fg = gate_rows(F, M, sha, gate_f1, gate_seed, fgate, f_sha, f_f1, f_cond)
    os.makedirs(os.path.join(t, Q.GM))
    open(os.path.join(t, Q.GM, 'raw.txt'), 'w').write(line(g))
    if fg is not None:
        os.makedirs(os.path.join(t, Q.QA29_GM))
        open(os.path.join(t, Q.QA29_GM, 'raw.txt'), 'w').write(line(fg))
    os.makedirs(os.path.join(t, Q.ST))
    with open(os.path.join(t, Q.ST, 'raw.txt'), 'w') as fh:
        for s in SEEDS:
            if s in drop:
                continue
            d = dict(M[s])
            c = cond or Q.NMLCAL
            d.update(cond=c, sha=st_sha or sha, time_s='600', rho_neo=rho[s] if isinstance(rho, dict) else rho,
                     dir=f'/x/log/{Q.ST}/MITBIH/{DATE}/' + RUN.format(d=DATE, c=c, s=s) + '/' + NCAL.format(s=s))
            if f1 is not None:
                d['f1'] = f'{f1[s]:.6f}'
            if params:
                d['params'] = params
            if nan and s == '7':
                d['f1'] = 'nan'
            fh.write(line(d))
            if s in dup:
                fh.write(line(d))
        for e in extra:
            fh.write(e)
    return t


def judge(t, check_code=False, check_art=False, records=None, keep=False):
    J._RAW.clear()
    try:
        with contextlib.redirect_stdout(io.StringIO()) as so:
            o = Q.build(t, SHA, check_code=check_code, check_art=check_art, records=records, qa29=Q29)
        return o, None
    except SystemExit:
        return None, so.getvalue().strip().splitlines()[-1] if so.getvalue().strip() else 'stop'
    finally:
        if not keep:
            shutil.rmtree(t if not check_art else os.path.dirname(t), ignore_errors=True)


def stops(name, want=None, **kw):
    o, e = judge(tree(**kw))
    ok(f'L stop: {name}', o is None and (want is None or (e and want in e)), str(e))


# ---------------------------------------------------------------- L
def logic():
    print('# L logic', flush=True)
    ok('L label texts = the Codex BE P1-1 table', {c: Q.LABELS[c][0] for c in range(1, 8)} == KO, str(Q.LABELS))
    for c in range(1, 8):
        ok(f'L label {c} text claims neither forbidden sentence', '정확도를 올린다' not in KO[c] and '발화 부족' not in KO[c])
    F_M = {s: (F1_F[s] - F1_M[s]) * 100 for s in SEEDS}
    # code 3: F - Mcal shown
    o, e = judge(tree(f1={s: F1_F[s] - 0.006 for s in SEEDS}))
    ok('L3 judge runs', o is not None, str(e))
    if o:
        ok('L3 A1 F - Mcal +0.600, 5 / 0, better, shown', abs(o['A1']['mean_d'] - 0.6) < 1e-9 and o['A1']['pos'] == 5
           and o['A1']['verdict'] == 'better' and o['readings']['A1'] == 'shown', str(o['A1']['mean_d']))
        ok('L3 A2 Mcal - M -0.31916 (= stored F - M +0.28084 - 0.6), no clear difference',
           abs(o['A2']['mean_d'] - (-0.31916)) < 1e-6 and o['A2']['verdict'] == 'no clear difference', str(o['A2']['mean_d']))
        ok('L3 R F - M +0.28084 (stored qa16 value), bar only', abs(o['R_F_M']['mean_d'] - 0.28084) < 1e-6
           and o['readings']['R_F_M'] == 'bar only', str(o['R_F_M']['mean_d']))
        ok('L3 per seed A1 + A2 = R', all(abs(x + y - z) < 1e-9 for x, y, z in zip(o['A1']['d'], o['A2']['d'], o['R_F_M']['d'])))
        ok('L3 activation kept (0.05 >= F mean 0.0851574 / 3)', o['activation']['verdict'] == 'kept'
           and abs(o['activation']['kept_bound'] - 0.0851574 / 3) < 1e-9 and abs(o['activation']['low_bound'] - 3 * 0.0028444) < 1e-9,
           str(o['activation']))
        ok('L3 label 3, its registered text, no caveat', o['label']['code'] == 3 and o['label']['ko'] == KO[3] and not o['label']['caveats'],
           str(o['label']))
        ok('L3 forbidden claims listed', len(o['forbidden_claims']) == 2 and '상태를 이어 가는 것이 정확도를 올린다' in o['forbidden_claims'][0]
           and '기존 F − M 차이는 발화 부족 때문에 생겼다' in o['forbidden_claims'][1], str(o['forbidden_claims']))
        ok('L3 gates: M 39 fields, qa29 F gate read', o['gate']['fields'] == 39 and o['gate_F_qa29']['cond'] == J.POP
           and o['gate_F_qa29']['f1'] == '0.919580', str(o['gate']) + str(o['gate_F_qa29']))
        ok('L3 extra gain multiplications 12,672 per sample', o['extra_mults_per_sample'] == 12672)
    # code 5 / 6 / 4 / 7 / 1 / 2
    o, e = judge(tree(f1={s: F1_M[s] + 0.006 for s in SEEDS}))
    ok('L5 Mcal = M + 0.6: A2 shown, A1 not shown -> label 5', o is not None and o['readings']['A2'] == 'shown'
       and o['readings']['A1'] == 'not shown' and o['label']['code'] == 5 and o['label']['ko'] == KO[5], str(o and o['label']))
    a2 = {'42': 1.0, '7': -1.5, '2026': -1.5, '123': -1.5, '1024': -0.1}
    o, e = judge(tree(f1={s: F1_M[s] + a2[s] / 100 for s in SEEDS}))
    want_a1 = {s: F_M[s] - a2[s] for s in SEEDS}
    ok('L6 A2 -0.72 (4 / 5 negative) reversed; A1 = R - A2 positive in 3 / 5 only -> label 6', o is not None
       and o['readings']['A2'] == 'reversed' and o['A1']['verdict'] == 'no clear difference' and o['A1']['pos'] == 3
       and abs(o['A1']['mean_d'] - sum(want_a1.values()) / 5) < 1e-6 and o['label']['code'] == 6 and o['label']['ko'] == KO[6],
       str(o and (o['readings'], o['A1']['mean_d'], o['label'])))
    o, e = judge(tree(f1={s: F1_F[s] + 0.006 for s in SEEDS}))
    ok('L4 Mcal = F + 0.6: A1 reversed -> label 4', o is not None and o['readings']['A1'] == 'reversed' and o['label']['code'] == 4
       and o['label']['ko'] == KO[4], str(o and o['label']))
    o, e = judge(tree(f1={s: F1_M[s] + 0.0014 for s in SEEDS}))
    ok('L7 Mcal = M + 0.14: neither comparison clear -> label 7', o is not None and o['A1']['verdict'] == 'no clear difference'
       and o['A2']['verdict'] == 'no clear difference' and o['label']['code'] == 7 and o['label']['ko'] == KO[7], str(o and o['label']))
    o, e = judge(tree(f1={s: F1_F[s] - 0.005 for s in SEEDS}))
    ok('L1 A1 +0.500 x 5: withheld (rounding boundary) -> label 1', o is not None and o['readings']['A1'].startswith('withheld')
       and o['label']['code'] == 1 and o['label']['ko'] == KO[1], str(o and o['readings']))
    o, e = judge(tree(f1={s: F1_F[s] - 0.006 for s in SEEDS}, rho='0.003000'))
    ok('L2 rho 0.003 <= 3 x 0.0028444: low_at_end -> label 2 (before A1 shown)', o is not None and o['activation']['verdict'] == 'low_at_end'
       and o['label']['code'] == 2 and o['label']['ko'] == KO[2] and o['readings']['A1'] == 'shown', str(o and o['label']))
    o, e = judge(tree(f1={s: F1_F[s] - 0.005 for s in SEEDS}, rho='0.003000'))
    ok('L1 withheld reading and low_at_end: label 1 first', o is not None and o['label']['code'] == 1, str(o and o['label']))
    o, e = judge(tree(f1={s: F1_F[s] - 0.006 for s in SEEDS}, rho='0.020000'))
    ok('L partial (0.0085332 < 0.02 < 0.0283858): label 3 with the partial caveat', o is not None and o['activation']['verdict'] == 'partial'
       and o['label']['code'] == 3 and any('일부 유지' in c for c in o['label']['caveats']), str(o and o['label']))
    o, e = judge(tree(f1={s: F1_F[s] - 0.006 for s in SEEDS}, rho='0.008533'))
    ok('L activation 0.008533 at the low_at_end bound 0.0085332: withheld with low_at_end among the corners -> label 1', o is not None
       and o['activation']['rounding'] != 'stable' and 'low_at_end' in o['activation']['corners'] and o['label']['code'] == 1,
       str(o and (o['activation'], o['label'])))
    o, e = judge(tree(f1={s: F1_F[s] - 0.006 for s in SEEDS}, rho='0.028386'))
    ok('L activation 0.028386 at the kept bound 0.0283858: class withheld (kept / partial) -> label 3 with the withheld caveat',
       o is not None and o['activation']['corners'] == ['kept', 'partial'] and o['label']['code'] == 3
       and any('반올림 경계' in c for c in o['label']['caveats']), str(o and (o['activation'], o['label'])))
    o, e = judge(tree(f1={s: F1_F[s] - 0.006 for s in SEEDS}, rho={'42': '0.000000', '7': '0.000000', '2026': '0.000000', '123': '0.100000',
                                                                  '1024': '0.100000'}))
    ok('L a mean of 0.04 over seeds with 3 dead seeds is still "kept" (per-site / per-seed report needed: A part)', o is not None
       and o['activation']['verdict'] == 'kept', str(o and o['activation']))
    # stops
    good = {s: F1_F[s] - 0.006 for s in SEEDS}
    stops('missing seed 1024', f1=good, drop=('1024',))
    stops('duplicate seed 7', f1=good, dup=('7',))
    stops('wrong training sha everywhere', f1=good, sha='fff0000')
    stops('stage-2-only sha error (gates right)', want='registering commit', f1=good, st_sha='fff0000')
    stops('params differ', f1=good, params='1083265')
    stops('another condition in the suite', f1=good, cond=Q.NML)
    stops('NaN f1', f1=good, nan=True)
    stops('M gate f1 differs from the stored row', f1=good, gate_f1='0.912848')
    stops('M gate row with seed 7', f1=good, gate_seed='7')
    stops('qa29 F gate missing', want=Q.QA29_GM, f1=good, fgate=False)
    stops('qa29 F gate f1 differs from the stored F0 row', f1=good, f_f1='0.919581')
    stops('qa29 F gate at another commit', f1=good, f_sha='fff0000')
    stops('qa29 F gate at the qa27 commit instead of the qa29 tag commit', want='registering commit', f1=good, f_sha=SHA)
    stops('qa29 F gate sha abbreviated below 7', want='registering commit', f1=good, f_sha=Q29[:6])
    o, e = judge(tree(f1=good, f_sha=Q29[:12]))
    ok('L qa29 F gate sha: any abbreviation (>= 7) of the qa29 commit passes', o is not None and o['gate_F_qa29']['qa29_commit'] == Q29,
       str(e))
    ok('L sha_ok: exact short sha for the qa27 rows, prefix of the full commit for the qa29 gate',
       Q.sha_ok(SHA, SHA) and not Q.sha_ok(SHA + '0', SHA) and Q.sha_ok(Q29[:7], Q29) and not Q.sha_ok(Q29[:7].upper(), Q29)
       and not Q.sha_ok(None, Q29) and not Q.sha_ok(Q29 + '0', Q29))
    stops('qa29 F gate of another condition', f1=good, f_cond=J.NML)
    stops('a SKIP line', f1=good, extra=('SKIP(rc=1, no result) cond=x seed=7\n',))


# ---------------------------------------------------------------- A
def torch_load(p):
    import torch
    return torch.load(p, map_location='cpu')


def cfg_of(d, s, mcal):
    import torch
    m = Q.manifest()
    c = {}
    for k, v in m['base'].items():
        c[k] = torch.device(v['__device__']) if isinstance(v, dict) and set(v) == {'__device__'} else copy.deepcopy(v)
    c.update(m['delta'])
    c['neo_mcal'] = mcal
    c.update(save_result_path=d, save_log_path=d + '/log', save_model_state_path=d + '/model_state', date=DATE, model_params=1083264,
             seed=int(s))
    return c


def wjson(p, obj, text=None):
    with open(p, 'w') as f:
        if text is None:
            json.dump(obj, f, indent=1, sort_keys=True, allow_nan=False)
        else:
            f.write(text)


def art_tree(smoke, inj=None):
    """a full fake run tree; returns (cls, records). inj: one injection name (see artifacts())"""
    import torch
    t = mkt('qa27art_')
    cls = os.path.join(t, 'results')
    for su in ('flif-v1-mitbih-rd', 'flif-v1-mitbih-ctl', 'flif-v1-mitbih-qa15t'):
        os.makedirs(os.path.join(cls, su))
        shutil.copy(os.path.join(CLS, su, 'raw.txt'), os.path.join(cls, su, 'raw.txt'))
    F, M = stored()
    root = os.path.join(t, 'log')
    g, fg = gate_rows(F, M, root=root)
    sm_w = torch_load(os.path.join(smoke, 'model_state', 'best+model.pt'))
    sm_j = json.load(open(os.path.join(smoke, 'log', 'mcal_calib.json')))
    sm_rows = list(csv.reader(open(os.path.join(smoke, 'log', 'mcal_train.csv'))))
    recs = {1: [], 2: []}

    def files_from(src, dst):
        for f in ('log/final+result.csv', 'log/confusion_matrix.csv', 'log/neuron_energy.csv', 'log/best_log_0.csv'):
            os.makedirs(os.path.dirname(os.path.join(dst, f)), exist_ok=True)
            shutil.copyfile(os.path.join(src, f), os.path.join(dst, f))
        os.makedirs(os.path.join(dst, 'model_state'), exist_ok=True)

    # gate (stage 1)
    gd = g['dir']
    files_from(M['42']['dir'], gd)
    shutil.copyfile(os.path.join(M['42']['dir'], 'model_state', 'best+model.pt'), os.path.join(gd, 'model_state', 'best+model.pt'))
    gc = cfg_of(gd, '42', 0)
    if inj == 'gate_cfg':
        gc['neo_mcal'] = 1
    torch.save(gc, os.path.join(gd, 'model_state', 'config.pt'))
    if inj == 'gate_gain':
        w = torch_load(os.path.join(gd, 'model_state', 'best+model.pt'))
        w['encoding_neo.emb_lif.cal_gain'] = torch.tensor(2.0)
        torch.save(w, os.path.join(gd, 'model_state', 'best+model.pt'))
    if inj == 'gate_json':
        shutil.copyfile(os.path.join(smoke, 'log', 'mcal_calib.json'), os.path.join(gd, 'log', 'mcal_calib.json'))
    rows = {}
    for s in SEEDS:
        d = dict(M[s])
        rd = os.path.join(root, Q.ST, 'MITBIH', DATE, RUN.format(d=DATE, c=Q.NMLCAL, s=s), NCAL.format(s=s))
        d.update(cond=Q.NMLCAL, sha=SHA, time_s='600', dir=rd)
        rows[s] = d
        files_from(M[s]['dir'], rd)
        c = cfg_of(rd, s, 1)
        if inj == 'cfg_seed' and s == '7':
            c['seed'] = 8
        torch.save(c, os.path.join(rd, 'model_state', 'config.pt'))
        w = {k: v.clone() for k, v in sm_w.items()}
        if s == '7':
            if inj == 'gain_w':
                w['encoding_neo.emb_lif.cal_gain'] = w['encoding_neo.emb_lif.cal_gain'] * 1.01
            if inj == 'w_nan':
                w['data_block.0.ssa.q_bn.weight'][0] = float('nan')
            if inj == 'w_extra':
                w['extra.cal_gain'] = torch.tensor(1.0)
        torch.save(w, os.path.join(rd, 'model_state', 'best+model.pt'))
        js = copy.deepcopy(sm_j)
        js['run'].update(seed=int(s), folder='/'.join(rd.split('/')[-2:]), commit=COMMIT)
        if s == '7':
            if inj == 'elems':
                js['target']['emb']['elems'] -= 1
            if inj == 'rate':
                js['target']['emb']['rate'] += 1e-9
            if inj == 'below':
                js['search']['emb']['gain_below'] = js['gains']['emb']
            if inj == 'commit':
                js['run']['commit'] = 'f' * 40
            if inj == 'zero_neo':
                js['init_grad']['Mcal']['zero_neo'] = js['init_grad']['M']['zero_neo']
            if inj == 'excess':
                js['search']['L0']['excess'] += 1
        jp = os.path.join(rd, 'log', 'mcal_calib.json')
        text = None
        if s == '7' and inj == 'json_nan':
            text = json.dumps(js, indent=1, sort_keys=True).replace('"loss": ', '"loss": NaN, "x_loss": ', 1)
        if s == '7' and inj == 'json_dup':
            text = json.dumps(js, indent=1, sort_keys=True).replace('{', '{"version": "qa27-mcal-2", ', 1)
        wjson(jp, js, text)
        hdr, r0 = sm_rows[0], sm_rows[1]
        cols = list(hdr)
        out = []
        for e in range(30):
            r = list(r0)
            r[0] = str(e)
            if s == '7' and inj == 'batches' and e == 5:
                r[cols.index('batches')] = '149'
            if s == '7' and inj == 'csv_nan' and e == 3:
                r[cols.index('L0_rate')] = 'nan'
            out.append(r)
        if s == '7' and inj == 'epochs29':
            out = out[:29]
        if s == '7' and inj == 'csv_col':
            k = cols.index('qbn_b_dw')
            cols = cols[:k] + cols[k + 1:]
            out = [r[:k] + r[k + 1:] for r in out]
        with open(os.path.join(rd, 'log', 'mcal_train.csv'), 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(cols)
            wr.writerows(out)
        if s == '7' and inj == 'conf':
            p = os.path.join(rd, 'log', 'confusion_matrix.csv')
            L = [l.rstrip('\n').split(',') for l in open(p)]
            L[1][1], L[1][2] = str(int(L[1][1]) - 1), str(int(L[1][2]) + 1)
            open(p, 'w').write('\n'.join(','.join(x) for x in L) + '\n')
        if s == '7' and inj == 'final':
            p = os.path.join(rd, 'log', 'final+result.csv')
            L = open(p).readlines()
            if d['f1'] not in L[1]:
                raise SystemExit('test fixture: f1 not in final+result.csv')
            open(p, 'w').write(L[0] + L[1].replace(d['f1'], '0.900000', 1) + ''.join(L[2:]))
        if s == '7' and inj == 'energy':
            p = os.path.join(rd, 'log', 'neuron_energy.csv')
            L = list(csv.reader(open(p)))
            i = [r[0] for r in L].index('time_block.Mem.0.lif.neuron')
            L[i][5] = f'{float(L[i][5]) + 0.001:.6f}'
            with open(p, 'w', newline='') as f:
                csv.writer(f).writerows(L)
        rj = dict(version=Q.CAL['version'], calib_json_sha256=Q.file_sha256(jp),
                  train_csv_sha256=Q.file_sha256(os.path.join(rd, 'log', 'mcal_train.csv')),
                  weights_file_sha256=Q.file_sha256(os.path.join(rd, 'model_state', 'best+model.pt')),
                  final_state_sha256=Q.state_sha256(w), gains={n: float(w[Q.GAIN_KEYS[n]]) for n in Q.CAL['sites']})
        wjson(os.path.join(rd, 'log', 'mcal_run.json'), rj)
        if s == '7' and inj == 'w_after':           # weights replaced after mcal_run.json (before the driver record)
            w2 = dict(w)
            w2['data_block.0.ssa.q_bn.weight'] = w2['data_block.0.ssa.q_bn.weight'] + 1e-3
            torch.save(w2, os.path.join(rd, 'model_state', 'best+model.pt'))
    if inj == 'json_swap':
        shutil.copyfile(os.path.join(rows['42']['dir'], 'log', 'mcal_calib.json'), os.path.join(rows['7']['dir'], 'log', 'mcal_calib.json'))
    # raw files
    os.makedirs(os.path.join(cls, Q.GM))
    open(os.path.join(cls, Q.GM, 'raw.txt'), 'w').write(line(g))
    os.makedirs(os.path.join(cls, Q.QA29_GM))
    open(os.path.join(cls, Q.QA29_GM, 'raw.txt'), 'w').write(line(fg))
    os.makedirs(os.path.join(cls, Q.ST))
    open(os.path.join(cls, Q.ST, 'raw.txt'), 'w').write(''.join(line(rows[s]) for s in SEEDS))
    # driver records (after the stage)
    for st_, su, rr, mc in ((1, Q.GM, {'42': g}, False), (2, Q.ST, rows, True)):
        for s, d in rr.items():
            for f in Q.RUN_FILES + (Q.MCAL_FILES if mc else ()):
                p = os.path.join(d['dir'], f)
                if os.path.isfile(p):
                    recs[st_].append(f"suite={su} seed={s} cond={d['cond']} sha={d['sha']} file={f} sha256={Q.file_sha256(p)}\n")
    rp = [os.path.join(t, f'stage{i}-record.txt') for i in (1, 2)]
    for i in (1, 2):
        if not (inj == 'no_rec2' and i == 2):
            open(rp[i - 1], 'w').write(''.join(recs[i]))
    if inj == 'record':                             # a run file changed after the record
        open(os.path.join(rows['7']['dir'], 'log', 'best_log_0.csv'), 'a').write('\n')
    if inj == 'link':                               # the run folder of seed 7 is a link to a copy elsewhere
        src = rows['7']['dir']
        far = os.path.join(t, 'elsewhere')
        shutil.move(src, far)
        os.symlink(far, src)
    return cls, rp


INJ = [('gain_w', 'seed 7 weight gain differs from its mcal_calib.json'),
       ('json_swap', 'seed 7 mcal_calib.json replaced by the seed 42 one'),
       ('csv_col', 'mcal_train.csv without the qbn_b_dw column'),
       ('elems', 'mcal_calib.json element count 8,650,751'),
       ('rate', 'mcal_calib.json rate != spikes / elements'),
       ('below', 'gain_below = gain (not the adjacent float32)'),
       ('excess', 'excess != spikes - target'),
       ('commit', 'mcal_calib.json commit not the registering sha'),
       ('zero_neo', 'init_grad zero_neo list not the recomputed one'),
       ('batches', 'mcal_train.csv epoch 5 with 149 batches'),
       ('csv_nan', 'mcal_train.csv NaN rate'),
       ('epochs29', 'mcal_train.csv 29 epochs'),
       ('json_nan', 'mcal_calib.json with NaN'),
       ('json_dup', 'mcal_calib.json with a duplicate key'),
       ('conf', 'confusion_matrix.csv tampered (one count moved)'),
       ('final', 'final+result.csv f1 differs from the raw row'),
       ('energy', 'neuron_energy.csv L0 rho changed'),
       ('record', 'a run file changed after the driver record'),
       ('no_rec2', 'stage 2 driver record missing'),
       ('link', 'run folder of seed 7 is a link'),
       ('w_nan', 'NaN in a weight'),
       ('w_extra', 'an extra weight key'),
       ('w_after', 'weights replaced after mcal_run.json'),
       ('cfg_seed', 'config.pt seed 8 in the seed 7 folder'),
       ('gate_gain', 'gate weights with a cal_gain buffer'),
       ('gate_cfg', 'gate config.pt neo_mcal 1'),
       ('gate_json', 'gate folder with mcal_calib.json')]


def artifacts(smoke):
    print('# A artifacts', flush=True)
    cls, rp = art_tree(smoke)
    o, e = judge(cls, check_art=True, records=rp)
    ok('A good tree: every artifact check passes (gate + 5 runs + records)', o is not None, str(e))
    if o:
        ok('A outputs: calibration table for 5 seeds, weight hashes for gate + 5, low-activity sites named (Mcal rows = M rows here)',
           sorted(o['calibration']) == sorted(SEEDS) and len(o['weights_sha256']) == 6 and o['low_sites'] == ['emb', 'L0', 'L1']
           and o['activation']['verdict'] == 'low_at_end' and o['label']['code'] == 2, str((o['low_sites'], o['label'])))
        ok('A calibration table carries the smoke gains and 30 training rates per site',
           all(len(o['calibration'][s]['train_rate'][n]) == 30 for s in SEEDS for n in ('emb', 'L0', 'L1')))
    for inj, name in INJ:
        cls, rp = art_tree(smoke, inj)
        o, e = judge(cls, check_art=True, records=rp)
        ok(f'A stop: {name}', o is None, 'judge passed')
        if o is None:
            print(f'    ({e})', flush=True)


# ---------------------------------------------------------------- C
def code():
    print('# C code range', flush=True)
    good = {s: F1_F[s] - 0.006 for s in SEEDS}
    keep, keepb = Q.changed_files, Q.blob_at
    try:
        Q.blob_at = lambda sha, f: Q.TRAIN_BLOBS.get(f)            # the registered contents
        Q.changed_files = lambda sha: sorted(Q.TRAIN_CHANGED | Q.NONTRAIN) + ['NSMT/nsmt_flif_v1/classification/results/x/raw.txt']
        o, e = judge(tree(f1=good), check_code=True)
        ok('C the registered files (+ results) with the registered contents pass', o is not None, str(e))
        for extra in ('NSMT/nsmt_flif_v1/classification/neurons.py', 'NSMT/scripts/gpu_pool2.sh', 'NSMT/nsmt_flif_v1/forecasting/summarize_qa16.py',
                      'NSMT/nsmt_flif_v1/classification/new_module.py'):
            Q.changed_files = lambda sha, x=extra: sorted(Q.TRAIN_CHANGED) + [x]
            o, e = judge(tree(f1=good), check_code=True)
            ok(f'C another changed file stops: {extra}', o is None and e and 'outside the registered change' in e, str(e))
        Q.changed_files = lambda sha: sorted(Q.TRAIN_CHANGED)
        for f in ('NSMT/nsmt_flif_v1/classification/model.py', 'NSMT/nsmt_flif_v1/classification/mcal.py'):
            Q.blob_at = lambda sha, g, f=f: '0' * 40 if g == f else Q.TRAIN_BLOBS.get(g)
            o, e = judge(tree(f1=good), check_code=True)
            ok(f'C a registered training file with other contents stops: {f.split("/")[-1]}', o is None and e and 'TRAIN_BLOBS' in e, str(e))
        Q.blob_at = lambda sha, f: None if f.endswith('train.py') else Q.TRAIN_BLOBS.get(f)
        o, e = judge(tree(f1=good), check_code=True)
        ok('C a registered training file missing at the commit stops', o is None and e and 'TRAIN_BLOBS' in e, str(e))
    finally:
        Q.changed_files, Q.blob_at = keep, keepb
    # the integration lists against this repository (read only)
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    ns = [ln.split('\t') for ln in subprocess.run(['git', '-C', top, 'diff', '--name-status', Q.BASE_SHA, Q.INT_SHA, '--',
                                                    'NSMT/nsmt_flif_v1', 'NSMT/scripts'], capture_output=True, text=True,
                                                   check=True).stdout.splitlines()]
    added = {p for st_, p in ns if st_ == 'A' and '/results/' not in p}
    changed = {p for st_, p in ns if st_ != 'A'}
    ok(f'C OTHER_NONTRAIN = the files added between {Q.BASE_SHA} and {Q.INT_SHA} outside /results/ ({len(added)})',
       Q.OTHER_NONTRAIN == added, str(sorted(Q.OTHER_NONTRAIN ^ added)[:6]))
    ok(f'C the files changed (not added) between {Q.BASE_SHA} and {Q.INT_SHA} are registered training files',
       changed <= Q.TRAIN_CHANGED and all(st_ in ('A', 'M') for st_, p in ns), str(sorted(changed - Q.TRAIN_CHANGED)))
    ok('C TRAIN_BLOBS keys = TRAIN_CHANGED; NONTRAIN and TRAIN_CHANGED disjoint', set(Q.TRAIN_BLOBS) == Q.TRAIN_CHANGED
       and not (Q.NONTRAIN & Q.TRAIN_CHANGED))
    # dry run on this working tree (before the commit): tracked changes against the base + the qa27 files
    wt = subprocess.run(['git', '-C', top, 'diff', '--name-only', Q.BASE_SHA, '--', 'NSMT/nsmt_flif_v1', 'NSMT/scripts'],
                        capture_output=True, text=True, check=True).stdout.split()
    mine = sorted(Q.NONTRAIN_QA27 | Q.TRAIN_CHANGED)
    ok('C dry run: this working tree differs from the base only in registered files (tracked diff + the qa27 files)',
       not Q.outside_change(sorted(set(wt) | set(mine))), str(Q.outside_change(sorted(set(wt) | set(mine)))[:6]))
    hb = {f: subprocess.run(['git', '-C', top, 'hash-object', f], capture_output=True, text=True, check=True).stdout.strip()
          for f in sorted(Q.TRAIN_CHANGED)}
    ok('C dry run: TRAIN_BLOBS = git hash-object of the training files of this working tree', hb == Q.TRAIN_BLOBS,
       str([f for f in hb if hb[f] != Q.TRAIN_BLOBS.get(f)]))
    real = Q.subprocess.run
    try:
        Q.subprocess.run = lambda *a, **k: subprocess.CompletedProcess(a, 128, '', 'fatal: not a git repository')
        o, e = judge(tree(f1=good), check_code=True)
        ok('C a failing git stops', o is None and e and 'failed' in e, str(e))
    finally:
        Q.subprocess.run = real
    # the qa29 tag in this repository (read only): the commit of the qa29 F gate, an ancestor check against a given commit
    def runs(f, *a):
        try:
            with contextlib.redirect_stdout(io.StringIO()) as so:
                return f(*a), None
        except SystemExit:
            return None, so.getvalue().strip().splitlines()[-1] if so.getvalue().strip() else 'stop'
    q, e = runs(Q.qa29_commit)
    ok('C qa29 tag resolves to a full commit', q is not None and len(q) == 40, str(e))
    if q:
        r, e = runs(Q.qa29_before, q)
        ok('C qa29_before: the qa29 commit itself passes', e is None, str(e))
        r, e = runs(Q.qa29_before, Q.BASE_SHA)
        ok(f'C qa29_before: {Q.BASE_SHA} (older than the qa29 commit) stops', e is not None and 'not an ancestor' in e, str(e))
        r, e = runs(Q.qa29_before, Q.INT_SHA)
        ok(f'C qa29_before: the integration base {Q.INT_SHA} passes (the qa29 commit is its ancestor)', e is None, str(e))


# ---------------------------------------------------------------- O
def main_stops(argv, want):
    J._RAW.clear()
    try:
        with contextlib.redirect_stdout(io.StringIO()) as so:
            Q.main(argv)
        return False, so.getvalue()
    except SystemExit:
        return want in so.getvalue(), so.getvalue().strip().splitlines()[-1] if so.getvalue().strip() else ''


def output(smoke):
    print('# O output rules', flush=True)
    existed = os.path.exists(Q.OFFICIAL_OUT)
    for argv, want, name in (
            (['--no-artifacts'], 'temporary folder', 'a skipped check without --out'),
            (['--sha', 'abc1234', '--out', Q.OFFICIAL_OUT], 'temporary folder', 'a skipped check into the official folder'),
            (['--no-code-check', '--out', os.path.join(HERE, 'results', 'qa27tmp')], 'temporary folder', 'a skipped check below results/'),
            (['--out', os.path.join(TMP[0], 'x')], 'official output goes to', 'an official run with another --out'),
            ([], 'pre-registration tag', 'an official run when HEAD is not the tag (or the tag is missing)')):
        s, m = main_stops(argv, want)
        ok(f'O main() stops: {name}', s, m)
    ok('O nothing written to the official folder', os.path.exists(Q.OFFICIAL_OUT) == existed)
    J._RAW.clear()
    with contextlib.redirect_stdout(io.StringIO()) as so:
        Q.main(['--precheck', '--no-code-check', '--sha', Q.BASE_SHA])
    ok('O precheck with skipped checks says NOT valid for registration', 'PRECHECK PASS' in so.getvalue()
       and 'NOT valid for registration' in so.getvalue(), so.getvalue())
    if smoke:
        import torch
        c = torch_load(os.path.join(smoke, 'model_state', 'config.pt'))
        for name, mut in (('epoch 30', dict(epoch=30)), ('seed 7', dict(seed=7)),
                          ('a registered suite folder', dict(save_result_path=c['save_result_path'].replace('/MITBIH/', f'/{Q.ST}/MITBIH/', 1)))):
            p = os.path.join(mkt('qa27man_'), 'config.pt')
            torch.save(dict(c, **mut), p)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    Q.make_manifest(p, os.path.join(os.path.dirname(p), 'm.json'))
                ok(f'O manifest generator refuses {name}', False)
            except SystemExit:
                ok(f'O manifest generator refuses {name}', not os.path.exists(os.path.join(os.path.dirname(p), 'm.json')))
        out = os.path.join(mkt('qa27man_'), 'm.json')
        Q.make_manifest(os.path.join(smoke, 'model_state', 'config.pt'), out)
        m, cur = json.load(open(out)), Q.manifest()
        diff = sorted(k for k in set(m['base']) | set(cur['base']) if m['base'].get(k, '<absent>') != cur['base'].get(k, '<absent>'))
        ok('O the smoke config.pt gives the committed manifest (base and switches)', not diff and m['delta'] == cur['delta'], str(diff[:8]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', default=None)
    ap.add_argument('--tmp', default=None)
    ap.add_argument('--logic-only', action='store_true')
    a = ap.parse_args()
    if a.tmp and not os.path.isdir(a.tmp):
        raise SystemExit(f'--tmp {a.tmp}: an existing scratch parent')
    TMP[0] = os.path.realpath(tempfile.mkdtemp(prefix='qa27tests.', dir=a.tmp))
    print(f'scratch: {TMP[0]}', flush=True)
    if not a.logic_only and not a.smoke:
        raise SystemExit('--smoke <M_cal smoke run folder> (or --logic-only)')
    logic()
    code()
    output(None if a.logic_only else a.smoke)
    if not a.logic_only:
        artifacts(a.smoke)
    print(f'{N[0]} PASS, {N[1]} FAIL' + ('  (artifact tests NOT run: --logic-only)' if a.logic_only else ''))
    sys.exit(1 if N[1] else (2 if a.logic_only else 0))


if __name__ == '__main__':
    main()
