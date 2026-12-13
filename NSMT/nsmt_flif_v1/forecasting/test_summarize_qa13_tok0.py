"""MODI 2026-12-14: summarize_qa13_tok0.py on planted trees (the qa13 judge's planted tree of test_summarize_qa13_judge.py, with lp as the
item-6 retrain, plus a planted flif-v1-mitbih-tok0 suite and its reproduction gate): the registered readings T1-T4 and labels from planted
seed-specific values, and a STOP for every fail-closed case (Codex audit K: independent rounding corners, the stored protocol in
config.pt, the weight manifest, the gate). Codex re-audit M1 (2026-12-14, after the run): the exact rounding-interval ends (F1 0.904999 /
0.900000 and 0.500999 / 0.500000 must be withheld), strict parsing of the gate raw.txt (duplicate key, malformed token, 'RESULTjunk'),
the stored protocol fixed here independently of K.PROTO (and compared with the real stored configs when they are on disk), weight files
of the new suite (missing / empty / link), code_same at the registering commit, validation-stage verdicts carried with their rounding
status. No GPU; no real checkpoint is loaded except the optional config.pt comparison.
usage (forecasting folder): python test_summarize_qa13_tok0.py
"""
import hashlib
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_summarize_qa13_judge as TJ  # noqa: E402
import summarize_qa13_tok0 as K  # noqa: E402

Z = K.Z
SEEDS = Z.SEEDS
ok = TJ.ok
VF0 = dict(TJ.VF)
# validation-stage values for this test: lp above e90 (retrain = lp); gaps nml46 +1.5 better, nqu46 +0.1 ncd, nml11 +0.3 ncd,
# nqu11 +1.2 better; interactions memoryless +1.2 'larger', removed -1.1 'smaller'; lp - b11 -0.3 ncd
VF_T = dict(lp=-0.003, lpu=-0.004, u11=-0.012)
# planted test macro-F1 of the tok0 rows minus the stored base b = 0.92 + 0.001 i (stored nml = b - 0.0035, nqu = b - 0.007), per seed
TF = dict(lp0=(0.003, -0.002, 0.001), lpn0=(-0.002, -0.006, 0.0), lpu0=(-0.012, -0.020, -0.010))


def plant0(tf=TF, sha='TOK0', vf=VF_T, mut=None, energy=None, gate=True, gmut=None):
    TJ.VF.update(vf)
    try:
        T = TJ.plant()
    finally:
        TJ.VF.clear()
        TJ.VF.update(VF0)
    for i, s in enumerate(SEEDS):
        b = 0.92 + 0.001 * i
        for k, x in K.SPEC.items():
            r = TJ.cls_row(K.SUITE, x['cond'], s, b + tf[k][i], sha, ''.join(Z.need_of(x, 'MITBIH')), extra=dict(x['extra']), tag=Z.mit_tag(x),
                           e=(energy or {}).get(k, 30.0))
            r['_cfg'] = ('mit', x, 'MITBIH', s)
            if mut:
                mut(k, s, r)
            if not r.get('_drop'):
                T.setdefault(('cls', K.SUITE), []).append(r)
    if gate:
        src = [x for x in T[('cls', Z.STM['base'][0])] if x['cond'] == Z.POP and x['seed'] == '42' and x['sha'] == Z.STM['base'][2]][0]
        g = dict(src)
        g.pop('_cfg', None)
        g.update(sha=sha, time_s='655', dir=src['dir'].replace(f'/clog/{Z.STM["base"][0]}/', f'/clog/{K.GM0}/'))
        if gmut:
            gmut(g)
        T.setdefault(('cls', K.GM0), []).append(g)
    return T


def cfg_edit(cls, suite, pred, upd, missing_only=False):
    import torch
    for d in Z.Q.parse_cls(os.path.join(cls, suite, 'raw.txt')):
        if pred(d):
            q = os.path.join(d['dir'], 'model_state', 'config.pt')
            c = torch.load(q)
            for x, v in upd.items():
                if missing_only:
                    c.setdefault(x, v)
                elif v is None and x == 'crop_tokens':
                    c.pop(x, None)
                else:
                    c[x] = v
            torch.save(c, q)


# the stored MIT-BIH protocol + the 46-anchor token setting, written here independently of K.PROTO (Codex M1 P2-4): from the
# pre-registration (30 epochs, lr 0.01, batch 512, cosine, weight decay 1e-4 without 1-dimensional parameters, no head regularisation,
# 187 samples, embedding 384, 8 heads, 1 hippocampus layer, 2 Neocortex layers, T_h 4, no bias, patch 32 / stride 4 / pad 1 / left pad
# 24, no shuffle, no crop, no validation fold, attention scale 1) and the stored configs (max_lr 0.005, warm-up 0 / -1)
PROTO_T = {'lr': 0.01, 'max_lr': 0.005, 'batch_size': 512, 'epoch': 30, 'scheduler': 'cosine', 'warm_up_epoch': 0, 'lr_warmup': -1.0,
           'weight_decay': 0.0001, 'wd_exclude_1d': 1, 'cls_head_dropout': 0.0, 'head_wd': None, 'seq_len': 187, 'embed_dim': 384,
           'num_heads': 8, 'num_layers': 1, 'time_num_layers': 2, 'hippo_T': 4, 'ssa_pe': 0, 'patch_size': 32, 'token_step': 4,
           'token_pad': 1, 'token_lpad': 24, 'token_shuffle': False, 'crop_tokens': 0, 'mitbih_val': False, 'attn_scale_mult': 1.0}


def add_proto(cls):
    """the stored-protocol keys that the judge's expect_cfg does not write, on the tok0 configs and their validation-stage pairs (values
    from PROTO_T, not from K.PROTO)"""
    p = {x: v for x, v in PROTO_T.items() if x != 'mitbih_val'}
    cfg_edit(cls, K.SUITE, lambda d: True, p, missing_only=True)          # keys the judge's expect_cfg wrote keep their planted values
    cfg_edit(cls, 'flif-v1-mitbih-tok', lambda d: d.get('lpad') == '24', p, missing_only=True)


def man_of(cls):
    out = {}
    for su in (Z.STM['base'][0], Z.STM['nml'][0], Z.STM['nqu'][0]):
        for d in Z.Q.parse_cls(os.path.join(cls, su, 'raw.txt')):
            f = os.path.join(d['dir'], 'model_state', 'best+model.pt')
            if os.path.isfile(f):
                out[d['dir']] = {'best+model.pt': hashlib.sha256(open(f, 'rb').read()).hexdigest()}
    return out


def run(T, sha='TOK0', prep=None, man=None):
    root = os.path.realpath(tempfile.mkdtemp(prefix='ttok0_', dir='/dev/shm' if os.path.isdir('/dev/shm') else None))
    try:
        res, cls = TJ.write(T, root)
        add_proto(cls)
        if prep:
            prep(cls)
        ref = man_of(cls)
        if man:
            ref = man(ref)
        try:
            return K.build(res, cls, sha, check_code=False, ref=ref), None
        except SystemExit as e:
            return None, str(e)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def expect_stop(name, T, frag, **kw):
    t, err = run(T, **kw)
    ok(f'stop: {name}', err is not None and err.startswith('STOP') and frag in err, (err or 'no STOP')[:240])


def near(a, b, tol=1e-6):
    return a is not None and abs(a - b) < tol


def nearl(a, b, tol=1e-6):
    return len(a) == len(b) and all(near(x, y, tol) for x, y in zip(a, b))


def run_gate(T, prep):
    """write the planted tree and call the gate function alone (the --gate-only path calls the same function)"""
    root = os.path.realpath(tempfile.mkdtemp(prefix='ttok0g_', dir='/dev/shm' if os.path.isdir('/dev/shm') else None))
    try:
        res, cls = TJ.write(T, root)
        if prep:
            prep(cls)
        try:
            return K.gate(cls), None
        except SystemExit as e:
            return None, str(e)
    finally:
        shutil.rmtree(root, ignore_errors=True)


REAL_ABSENT = []


def real_proto_check():
    """K.PROTO against the real stored configs when they are on disk: the 11-token stored base seed 42 (protocol keys; its token keys
    are the 11-token ones) and the validation-stage lp seed 42 (token keys; mitbih_val True there). None = files not here"""
    import json
    import torch
    try:
        man = json.load(open(K.MANIFEST))['weights_sha256']
    except OSError:
        return None
    base = [p for p in man if f'+{Z.POP}_lr0.01_v0_wdx+seed42+' in p and '/flif-v1-mitbih-rd/' in p]
    lpv = [p for p in man if '/flif-v1-mitbih-tok/' in p and f'+{Z.POP}_lr0.01_v1_wdx_p32_s4_lp24+seed42+' in p]
    if len(base) != 1 or len(lpv) != 1:
        return None
    try:
        a, b = (torch.load(os.path.join(p, 'model_state', 'config.pt'), map_location='cpu') for p in (base[0], lpv[0]))
    except (OSError, RuntimeError):
        return None
    # the validation-stage lp config (same code as the tok0 runs) must hold every PROTO key (mitbih_val True there); the 11-token stored
    # base (11-28 code) is checked on the protocol keys it has (options added later, e.g. cls_head_dropout / head_wd / attn_scale_mult,
    # are absent there and run at their defaults)
    tok = {'patch_size', 'token_step', 'token_pad', 'token_lpad', 'mitbih_val'}
    bad = {f'{x} (validation-stage lp)': (b.get(x, '<absent>'), v) for x, v in K.PROTO.items() if x != 'mitbih_val' and not K.proto_ok(b, x, v)}
    if b.get('mitbih_val') is not True:
        bad['mitbih_val (validation-stage lp)'] = b.get('mitbih_val', '<absent>')
    bad.update({f'{x} (stored base)': (a[x], v) for x, v in K.PROTO.items() if x not in tok and x in a and not K.proto_ok(a, x, v)})
    REAL_ABSENT[:] = sorted(x for x in K.PROTO if x not in tok and x not in a)
    return bad


def main():
    t, err = run(plant0())
    ok('planted tree builds', t is not None, err or '')
    if t is None:
        print(f'FAILED {len(TJ.FAIL)}')
        raise SystemExit(1)
    c = t['T1']
    ok('T1 per seed +0.30 / -0.20 / +0.10: no clear difference, bar below (energy 30 / 9)', nearl(c['d'], [0.3, -0.2, 0.1])
       and c['verdict'] == 'no clear difference' and c['bar'] == 'below' and near(c['energy_x'], 30 / 9, 1e-9) and c['rounding'] == 'stable')
    ok('T2 nml46 +0.50 / +0.40 / +0.10: no clear difference', nearl(t['T2']['nml46']['d'], [0.5, 0.4, 0.1])
       and t['T2']['nml46']['verdict'] == 'no clear difference')
    ok('T2 nqu46 +1.50 / +1.80 / +1.10: better', nearl(t['T2']['nqu46']['d'], [1.5, 1.8, 1.1]) and t['T2']['nqu46']['verdict'] == 'better')
    ok('T2 11: stored gaps +0.35 / +0.70 per seed', nearl(t['T2']['nml11']['d'], [0.35] * 3) and nearl(t['T2']['nqu11']['d'], [0.7] * 3)
       and t['T2']['nqu11']['verdict'] == 'better' and t['T2']['nml11']['verdict'] == 'no clear difference')
    ok('T3 memoryless +0.15 / +0.05 / -0.25: no clear interaction', nearl(t['T3']['nml']['d'], [0.15, 0.05, -0.25])
       and t['T3']['nml']['verdict'] == 'no clear interaction')
    ok('T3 removed +0.80 / +1.10 / +0.40: larger at 46 anchors', nearl(t['T3']['nqu']['d'], [0.8, 1.1, 0.4])
       and t['T3']['nqu']['verdict'] == 'larger at 46 anchors')
    ok('T4 lpn0 - nml +0.15 / -0.25 / +0.35 ncd; lpu0 - nqu -0.50 / -1.30 / -0.30 worse',
       nearl(t['T4']['nml_46_11']['d'], [0.15, -0.25, 0.35]) and t['T4']['nml_46_11']['verdict'] == 'no clear difference'
       and nearl(t['T4']['nqu_46_11']['d'], [-0.5, -1.3, -0.3]) and t['T4']['nqu_46_11']['verdict'] == 'worse')
    v = t['T4']['val_stage']
    vv = dict(lp_vs_b11=v['lp_vs_b11']['verdict'], gaps={k: x['verdict'] for k, x in v['gaps'].items()}, I_nml=v['I_nml']['verdict'],
              I_nqu=v['I_nqu']['verdict'])
    vs = [v['lp_vs_b11'], v['I_nml'], v['I_nqu']] + [x for k, x in v['gaps'].items() if k != 'nqu46']
    # the planted nqu46 validation gap is +0.1 %p exactly (lp -0.003, lpu -0.004): an adoption-bar tie that the qa13 judge flags as a
    # rounding boundary (before and after Codex M1 P1); before Codex M1 P2-5 this stage dropped that status and printed the bare verdict
    ok('T4 validation-stage verdicts carried, each in place, with their rounding status (nqu46 = planted +0.1 %p bar tie, withheld)',
       vv == dict(lp_vs_b11='no clear difference', gaps=dict(nml46='better', nqu46='no clear difference', nml11='no clear difference',
       nqu11='better'), I_nml='larger at 46 anchors', I_nqu='smaller at 46 anchors') and all(x['rounding'] == 'stable' for x in vs)
       and v['gaps']['nqu46']['rounding'].startswith('rounding boundary: bar'), str(v))
    ok('labels: no clear difference / larger (protocol-limited wording)', t['label_solution'].startswith('the 46-anchor model shows no clear')
       and 'adoption bar below' in t['label_solution'] and t['label_neocortex'].startswith('in this MIT-BIH protocol, the Neocortex-removal gap')
       and 'larger' in t['label_neocortex'] and 'more tokens' not in t['label_neocortex'])
    ok('gate, rows, config checks, weights', t['gate']['fields'] > 30 and t['gate']['sha'] == 'TOK0' and t['rows'] == 18
       and t['cfg_checked'] == 9 and len(t['weights_sha256']) == 18 and not t['rounding_flags'], str((t['gate'], t['rows'], t['cfg_checked'])))
    md = K.markdown(t)
    ok('markdown renders the tables', 'T1 46 anchors - 11 tokens' in md and 'T3 gap(Neocortex removed) 46 - 11' in md and 'Gate PASS' in md
       and '- none' in md)
    # other label branches
    t2, err = run(plant0(dict(TF, lp0=(-0.008, -0.009, -0.006))))
    ok('T1 -0.80 / -0.90 / -0.60: worse label', t2 is not None and t2['T1']['verdict'] == 'worse'
       and t2['label_solution'].startswith('the 46-anchor model stays'), err or '')
    t3, err = run(plant0(dict(lp0=(0.008, 0.006, 0.009), lpn0=(0.004, 0.002, 0.005), lpu0=(0.001, -0.001, 0.002))))
    ok('T1 better; removed gap +0.70 at 46 and 11: no clear interaction, not shown', t3 is not None and t3['T1']['verdict'] == 'better'
       and t3['T3']['nqu']['verdict'] == 'no clear interaction' and 'not shown' in t3['label_neocortex'], err or '')
    # Codex K P1: a bar that flips only when F1 and energy move independently within their rounding (since Codex M2 P1 the common judge's
    # vc() checks the independent corners itself and flags it first; this stage's own 4-corner check then adds nothing)
    t5, err = run(plant0(dict(TF, lp0=(0.001, 0.001, 0.001)), energy=dict(lp0=13.51)))
    ok('rounding corner (F1 +0.1 %p, energy 13.51 / 9.00): bar withheld', t5 is not None and t5['T1']['bar'] == 'below'
       and t5['T1']['rounding'].startswith('rounding boundary') and 'bar' in t5['T1']['rounding']
       and t5['label_solution'].startswith('withheld') and any(f.startswith('tok0 T1 lp0-base') for f in t5['rounding_flags']),
       err or (t5 and str((t5['T1'], t5['rounding_flags']))))
    # fail-closed cases
    expect_stop('qa13 retrain is not lp (e90 above lp on validation)', plant0(vf=dict(lp=-0.008, lpu=-0.004, u11=-0.012)), 'retrain = e90')
    expect_stop('sha is not the registering commit', plant0(), 'registering commit', sha='OTHER')
    expect_stop('a seed missing', plant0(mut=lambda k, s, r: r.__setitem__('_drop', k == 'lpu0' and s == '7')), 'seeds')
    dup = plant0()
    dup[('cls', K.SUITE)].append(dict(dup[('cls', K.SUITE)][0]))
    expect_stop('a duplicate row', dup, 'duplicate')
    expect_stop('a VAL=1 row in the suite', plant0(mut=lambda k, s, r: (r.update(val='1', val_f1='0.9', val_tot_acc='0.9') if k == 'lp0' and s == '42' else None)),
                'unexpected row')
    expect_stop('left pad 16 instead of 24', plant0(mut=lambda k, s, r: r.__setitem__('lpad', '16') if k == 'lpn0' and s == '2026' else None),
                'unexpected row')
    expect_stop('run folder without the _lpad24_ marker', plant0(mut=lambda k, s, r: r.__setitem__('dir', r['dir'].replace('_lpad24_', '_'))
                if k == 'lp0' and s == '7' else None), 'markers')
    expect_stop('two training shas', plant0(mut=lambda k, s, r: r.__setitem__('sha', 'TOK1') if k == 'lpu0' and s == '42' else None),
                'code versions')
    expect_stop('config.pt of another stride (judge audit)', plant0(mut=lambda k, s, r: r.__setitem__(
        '_cfg', ('mit', Z.sp(Z.POP, need=K.L0, extra=dict(K.EX, stride='8')), 'MITBIH', s)) if k == 'lp0' and s == '42' else None),
                'config.pt differs')
    expect_stop('an extra RESULT field', plant0(mut=lambda k, s, r: r.__setitem__('wu', '6') if k == 'lpn0' and s == '42' else None),
                'unexpected row')
    expect_stop('epochs 90', plant0(mut=lambda k, s, r: r.update(epochs='90', epochs_run='90') if k == 'lp0' and s == '2026' else None),
                'unexpected row')
    one = lambda d: d['cond'] == 'rd_pop_lif_memd_nqu' and d['seed'] == '7'
    for key, val in (('lr', 0.02), ('batch_size', 256), ('token_pad', 0), ('cls_head_dropout', 0.3), ('weight_decay', 0.001),
                     ('scheduler', 'step'), ('crop_tokens', None)):
        def both(cls, key=key, val=val):
            cfg_edit(cls, K.SUITE, one, {key: val})
            cfg_edit(cls, 'flif-v1-mitbih-tok', lambda d: one(d) and d.get('lpad') == '24', {key: val})
        expect_stop(f'config.pt {key}={val} in the run and its validation pair (PROTO)', plant0(), 'stored protocol (PROTO)', prep=both)
    expect_stop('config.pt lr 0.02 in the run only', plant0(), 'stored protocol (PROTO)',
                prep=lambda cls: cfg_edit(cls, K.SUITE, one, {'lr': 0.02}))
    expect_stop('config.pt with an extra key (pair check)', plant0(), 'differs from the validation-stage run',
                prep=lambda cls: cfg_edit(cls, K.SUITE, one, {'neo_extra': 1}))
    expect_stop('config.pt mitbih_val True (judge audit first)', plant0(), "config.pt differs from the registered condition: {'mitbih_val'",
                prep=lambda cls: cfg_edit(cls, K.SUITE, one, {'mitbih_val': True}))
    t4, err = run(plant0(), prep=lambda cls: cfg_edit(cls, K.SUITE, one, {'date': '261299'}))
    ok('config.pt date differs: allowed', t4 is not None and t4['cfg_checked'] == 9, err or '')
    expect_stop('stored weight differs from the qa13 manifest', plant0(), 'differs from the qa13 manifest',
                man=lambda ref: {p: ({'best+model.pt': '0' * 64} if i == 0 else h) for i, (p, h) in enumerate(sorted(ref.items()))})
    expect_stop('stored run missing from the qa13 manifest', plant0(), 'not in the qa13 manifest',
                man=lambda ref: dict(sorted(ref.items())[1:]))
    # the reproduction gate
    expect_stop('no gate row (no gate raw.txt)', plant0(gate=False), K.GM0)
    expect_stop('gate row differs from the stored row (f1)', plant0(gmut=lambda g: g.__setitem__('f1', '0.919999')), 'differs from the stored run')
    expect_stop('gate row of another sha', plant0(gmut=lambda g: g.__setitem__('sha', 'TOK9')), 'gate sha TOK9')
    # training code identity (git): 6ea4f79c1 itself passes, an older commit with other runner code stops
    ok('code_same(6ea4f79c1)', K.code_same('6ea4f79c1') is True)
    try:
        K.code_same('3f5d6ffe4')
        ok('code_same(3f5d6ffe4) stops', False, 'no STOP')
    except SystemExit as e:
        ok('code_same(3f5d6ffe4) stops', str(e).startswith('STOP') and 'differs from 6ea4f79c1' in str(e), str(e)[:160])
    # ---------------------------------------------------------------- Codex re-audit M1 (2026-12-14)
    ok('M1 P2-4: K.PROTO equals the independently written PROTO_T', K.PROTO == PROTO_T,
       str({x: (K.PROTO.get(x, '<absent>'), PROTO_T.get(x, '<absent>')) for x in set(K.PROTO) | set(PROTO_T) if K.PROTO.get(x) != PROTO_T.get(x)}))
    real = real_proto_check()
    if real is None:
        print('NOT RUN  M1 P2-4: real stored config.pt comparison (files not on disk here)')
    else:
        ok('M1 P2-4: K.PROTO matches the real configs (validation-stage lp seed 42: every key; 11-token stored base seed 42: the protocol '
           'keys it has)', not real, str(real))
        print(f'NOTE  keys absent from the 11-28 stored base config (added later, defaults): {REAL_ABSENT}')
    # P1: exact rounding-interval ends (Codex M1 counterexamples), on T1 = lp0 - base with equal energy 9.00
    tP, err = run(plant0(dict(TF, lp0=(0.004999,) * 3), energy=dict(lp0=9.0)))
    ok('M1 P1: F1 +0.4999 %p per seed (interval end +0.5 exactly): verdict withheld', tP is not None
       and tP['T1']['verdict'] == 'no clear difference' and tP['T1']['rounding'].startswith('rounding boundary') and 'verdict' in tP['T1']['rounding']
       and tP['label_solution'].startswith('withheld'), err or (tP and str(tP['T1'])))
    tP, err = run(plant0(dict(TF, lp0=(0.000999,) * 3), energy=dict(lp0=9.0)))
    ok('M1 P1: F1 +0.0999 %p per seed (interval end +0.1 exactly): bar withheld', tP is not None and tP['T1']['bar'] == 'below'
       and tP['T1']['rounding'].startswith('rounding boundary') and 'bar' in tP['T1']['rounding'], err or (tP and str(tP['T1'])))
    tP, err = run(plant0(dict(TF, lp0=(0.004998,) * 3), energy=dict(lp0=9.0)))
    ok('M1 P1: F1 +0.4998 %p per seed (interval end +0.4999): stable', tP is not None and tP['T1']['rounding'] == 'stable',
       err or (tP and str(tP['T1'])))
    # P2-5: a withheld validation-stage verdict stays withheld (lp - b11 at +0.5 %p exactly on validation; lp is still the retrain)
    tV, err = run(plant0(vf=dict(VF_T, lp=0.005)))
    ok('M1 P2-5: validation-stage lp - b11 at the rounding boundary is carried as withheld', tV is not None
       and tV['T4']['val_stage']['lp_vs_b11']['rounding'].startswith('rounding boundary')
       and 'withheld (rounding boundary)' in K.markdown(tV).split('validation stage (qa13 item 6): lp - b11 ')[1].split(';')[0],
       err or (tV and str(tV['T4']['val_stage'])))
    # P2-2: the gate raw.txt is parsed strictly before the gate compares fields (build path and the gate function used by --gate-only)
    for name, how, frag in (('a wrong f1 before the right one (duplicate key)', lambda ln: ln.replace('RESULT ', 'RESULT f1=0.500000 ', 1), 'duplicate key'),
                            ('a token without = (GARBAGE)', lambda ln: ln.rstrip('\n') + ' GARBAGE\n', 'not key=value'),
                            ("'RESULTjunk' line start", lambda ln: ln.replace('RESULT ', 'RESULTjunk ', 1), 'not a RESULT line')):
        def graw(cls, how=how):
            q = os.path.join(cls, K.GM0, 'raw.txt')
            ls = open(q).readlines()
            open(q, 'w').writelines([how(ls[0])] + ls[1:])
        expect_stop(f'M1 P2-2 gate raw.txt: {name} (build)', plant0(), frag, prep=graw)
        t_, err = run_gate(plant0(), graw)
        ok(f'M1 P2-2 gate raw.txt: {name} (gate function of --gate-only)', err is not None and err.startswith('STOP') and frag in err,
           (err or 'no STOP')[:200])
    t_, err = run_gate(plant0(), None)
    ok('M1 P2-2: the clean gate raw.txt passes the gate function', err is None and t_ is not None and t_['fields'] > 30, err or '')
    # P2-4: weight files of the new suite
    for how in ('rm', 'empty', 'link'):
        def wnew(cls, how=how):
            d = [x for x in Z.Q.parse_cls(os.path.join(cls, K.SUITE, 'raw.txt')) if x['cond'] == Z.NQU and x['seed'] == '2026'][0]
            q = os.path.join(d['dir'], 'model_state', 'best+model.pt')
            if how == 'rm':
                os.remove(q)
            elif how == 'empty':
                open(q, 'wb').close()
            else:
                os.remove(q); os.symlink('/dev/null', q)
        expect_stop(f'M1 P2-4: new-suite best+model.pt {how}', plant0(), 'missing, empty or a link', prep=wnew)
    # P2-4: training code identity at the registering commit of this run
    ok('M1 P2-4: code_same(1dc0255c7) (the registering commit)', K.code_same('1dc0255c7') is True)
    print(f'{"ALL PASS" if not TJ.FAIL else f"FAILED {len(TJ.FAIL)}"}')
    return 1 if TJ.FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
