"""MODI 2026-12-13: tests of summarize_qa13_judge.py on a planted tree (temporary folders; nothing in results/ is read or written).
Planted answers (ETT MSE x factor of the stored base; MIT-BIH macro-F1 offsets):
  item 1  ETT tauh = base x 0.985 (better, R -1.5), teps = tauh (R 0); MIT-BIH tauh +0.6 %p (better), teps = tauh - 0.2 (teps - base +0.4,
          no clear difference, bar pass)
  item 3  memr -0.3 %p (no clear difference, below), spkd -0.8 (worse) -> keep the pre-reset readout
  item 5  ETT: full gain 0, removed path nqu x 0.97 (gain 3.046, better) -> I_U +3.046 positive -> 'partially overlapping'; memoryless
          gain 0 -> I_M 0. MIT-BIH: removed gain +0.6, full 0 -> I_U +0.6 positive; memoryless +0.1
  item 6  (val_f1; the test f1 of these rows is 0.5 garbage, so reading it would break the answers) base 90.0 / 90.1 / 90.2, patch 8 -2.0
          (worse: drop holds); lp +1.2 over patch 8 (r 0.6: partial), asm +0.6 (r 0.3: none), e90 +1.5 (r 0.75: partial) -> retrain e90;
          gap memoryless 46 +1.0 vs 11 +0.3 -> +0.7 larger at 46; gap removed 46 +0.6 vs 11 +0.5 -> +0.1 no clear
  item 7  ETT order: nshuf = base x 1.01, kd_nshuf = kd x 1.03 -> I -1.961 'kd gap larger'; memory / T=N I 0; Neocortex I = 100 ln 1.003.
          MIT-BIH order: base gap +0.4, kd gap +1.0 -> +0.6 'kd gap larger' -> mechanistic variant kept
Then label5 unit cases (Codex 12-13 P1-2), a rounding-boundary case (MIT-BIH tauh = base + 0.5 %p exactly), and the STOP cases,
including the Codex 12-13 P2-7 / P2-8 audit: full runner key sets, model_state/config.pt (written from expect_cfg, then broken on
purpose), weight files, strict RESULT parsing, value ranges.
usage (forecasting folder): python test_summarize_qa13_judge.py"""
import copy
import math

import torch
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa13_judge as Z  # noqa: E402

FAIL = []
SEEDS, DSS = Z.SEEDS, Z.DSS
BASE = {'ETTh1': 0.46, 'ETTh2': 0.40, 'ETTm1': 0.45, 'ETTm2': 0.35}
SJ = {'42': 1.0, '7': 1.002, '2026': 0.998}
EF = dict(base=1.0, D=1.04, nml=1.01, nshuf=1.01, nqu=1.05, kd=1.003, ht=0.985, teps=0.985, F1=1.0, U1=1.05 * 0.97, M1=1.01,
          D1=1.04 * 0.99, kd_nml=1.003 * 1.01, kd_nshuf=1.003 * 1.03, kd_ntrep=1.003 * 1.02, ntrep=1.02, nshuf_b=1.01)
MF = dict(base=0.0, D=-0.005, nml=-0.0035, nshuf=-0.004, nqu=-0.007, kd=-0.002, ht=0.006, teps=0.004, memr=-0.003, spkd=-0.008,
          F1=0.0, U1=-0.001, M1=-0.0025, D1=-0.003, kd_nml=-0.0055, kd_nshuf=-0.012, kd_ntrep=-0.006, ntrep=-0.005)
VF = dict(b11=0.0, n11=-0.003, u11=-0.005, p8=-0.020, asm=-0.014, e90=-0.005, lp=-0.008, lpn=-0.018, lpu=-0.014)


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


def ett_row(suite, cond, ds, s, mse, sha, base_dir, tag=None, pe='0', extra=None, e=20.0):
    tag = tag or f'{cond}_hwd10'
    d = os.path.join('@ROOT@', 'flog', suite, ds, 'p720', '261213', f'261213+{tag}+seed{s}+model+x', f'seed{s}_x{base_dir}nresms_wdx_hwd10_vpe4')
    r = dict(exp='x', ds=ds, pl='720', cond=cond, seed=s, mse=f'{mse:.6f}', mae=f'{mse * 0.95:.6f}', val_loss_best='0.8', n='2785',
             total_op_M='10', AC_op_M='9', MAC_op_M='1', params_M='0.5', syops_firing_rate='0.1', syn_energy_uJ=f'{e:.4f}',
             neuron_lif_uJ='0.1', neuron_model_fft_uJ='0.1', neuron_model_direct_uJ='0.1', total_fft_uJ='20.1', total_direct_uJ='20.1',
             rho_neo='0.05', rho_hippo='0.1', n_spiking_layers='6', kappa='1', last_mse=f'{mse:.6f}', last_mae=f'{mse * 0.95:.6f}',
             best_epoch_val_epochs='3:0.800000:13:396/528', params='1', time_s='99', seq_len='96',
             wdx='1', vpe='4', hwd='10', drop='0.1', pe=pe, sha=sha, dir=d)
    r.update(extra or {})
    return r


def cls_row(suite, cond, s, f1, sha, base_dir, nx='', val='0', pe='0', extra=None, val_f1=None, epochs='30', e=9.0, tag=None):
    tag = tag or f'{cond}_lr0.01_v{val}_wdx{nx}'
    d = os.path.join('@ROOT@', 'clog', suite, 'MITBIH', '261213', f'261213+{tag}+seed{s}+model+x', f'seed{s}_x{base_dir}nresms_wdx')
    r = dict(exp='x', cond=cond, dataset='MITBIH', seed=s, lr='0.01', val=val, overall_acc='0.98', average_acc='0.9', f1=f'{f1:.6f}',
             precision='0.9', sensitivity='0.9', neuron_lif_uJ='0.1', neuron_model_fft_uJ='0.1', neuron_model_direct_uJ='0.1',
             total_fft_uJ='9.1', total_direct_uJ='9.1', rho_neo='0.07', rho_hippo='0.1', n_test='21892', syn_energy_uJ=f'{e:.2f}',
             firing_rate='0.1', epochs=epochs, epochs_run=epochs, lr_final='0', params='1083264', time_s='600',
             pe=pe, wdx='1', sha=sha, alpha='0.5', aux=Z.mit_aux(cond), dir=d)
    if val_f1 is not None:
        r['val_f1'] = f'{val_f1:.6f}'
        r['val_tot_acc'] = '0.97'
    r.update({f'acc{i}': '0.9' for i in range(5)})
    r.update({f'f1_{i}': '0.9' for i in range(5)})
    r.update(extra or {})
    return r


def plant():
    T = {}

    def add(kind, suite, r, x=None):
        if x is not None:      # the registered condition -> model_state/config.pt written by write() (P2-7)
            r['_cfg'] = ('ett' if kind == 'ett' else 'mit', x, r.get('ds', 'MITBIH'), r['seed'])
        T.setdefault((kind, suite), []).append(r)
    for ds in DSS:
        kdx = f'_kd{Z.KDW[ds]}-r0-d0.1-wd1_'
        for s in SEEDS:
            b = BASE[ds] * SJ[s]
            for k in ('base', 'D', 'nqu'):
                su, cond, sha, _ = Z.STE[k]
                add('ett', su, ett_row(su, cond, ds, s, b * EF[k], sha, '_'), Z.STSP[k])
            for k, su in (('nml', 'flif-v1-ett-ordctl' if ds in Z.D1 else 'flif-v1-ett-nml96b'),):
                sha = 'dabcd397f' if ds in Z.D1 else '486de068d'
                add('ett', su, ett_row(su, Z.NML, ds, s, b * EF['nml'], sha, '_nomem_'), Z.STSP['nml'])
            if ds in Z.D1:
                add('ett', 'flif-v1-ett-ordctl', ett_row('flif-v1-ett-ordctl', Z.NSHUF, ds, s, b * EF['nshuf'], 'dabcd397f', '_nshuf_'),
                    Z.STSP['nshuf'])
                add('ett', 'flif-v1-ett-ordctl', ett_row('flif-v1-ett-ordctl', Z.WO, ds, s, b, 'dabcd397f', '_') | dict(pl='96'))   # skipped
            add('ett', 'flif-v1-ett-kd', ett_row('flif-v1-ett-kd', Z.KD, ds, s, b * EF['kd'], '91e8bdc45', kdx,
                                                 tag=f'{Z.KD}_hwd10_kdw{Z.KDW[ds]}', extra=dict(kdw=Z.KDW[ds])), Z.STSP['kd'])
            for su, specs in Z.ETT_NEW.items():
                for k, x in specs.items():
                    if ds not in x['dss']:
                        continue
                    tag = x['cond'] + (Z.HTM[:-1] if x['pt'] else '') + '_hwd10' + (f'_kdw{Z.KDW[ds]}' if x['kd'] else '')
                    ex = ({'pt': Z.HT} if x['pt'] else {}) | ({'kdw': Z.KDW[ds]} if x['kd'] else {})
                    add('ett', su, ett_row(su, x['cond'], ds, s, b * EF[k], 'NEW', ''.join(Z.need_of(x, ds)) or '_', tag=tag, pe=x['pe'], extra=ex),
                        x)
    for i, s in enumerate(SEEDS):
        b = 0.92 + 0.001 * i
        for k in ('base', 'D', 'nml', 'nshuf', 'nqu'):
            su, cond, sha = Z.STM[k]
            add('cls', su, cls_row(su, cond, s, b + MF[k], sha, '_'), Z.STSP[k])
        add('cls', 'flif-v1-mitbih-kd', cls_row('flif-v1-mitbih-kd', Z.KD, s, b + MF['kd'], '91e8bdc45', '_kd5-r0-d0.1-wd1_', nx='_kdw5',
                                                extra=dict(kdw='5')), Z.STSP['kd'])
        for su, specs in Z.MIT_NEW.items():
            for k, x in specs.items():
                ex = dict(x['extra']) | ({'pt': Z.HT} if x['pt'] else {}) | ({'kdw': '5'} if x['kd'] else {})
                if x['val'] == '1':
                    add('cls', su, cls_row(su, x['cond'], s, 0.5, 'NEW', ''.join(Z.need_of(x, 'MITBIH')), val='1', pe=x['pe'], extra=ex,
                                           val_f1=0.90 + 0.001 * i + VF[k], epochs=x['ep'], tag=Z.mit_tag(x)), x)
                else:
                    add('cls', su, cls_row(su, x['cond'], s, b + MF[k], 'NEW', ''.join(Z.need_of(x, 'MITBIH')), pe=x['pe'], extra=ex,
                                           tag=Z.mit_tag(x)), x)
    add('cls', Z.STM['base'][0], cls_row(Z.STM['base'][0], 'rd_lif_memd', '42', 0.93, Z.STM['base'][2], '_'))      # other cond (skipped)
    add('cls', 'flif-v1-mitbih-ctl', cls_row('flif-v1-mitbih-ctl', Z.POP, '42', 0.93, 'c75bce3a9', '_'))            # other cond (skipped)
    src = [x for x in T[('ett', Z.STE['base'][0])] if x['ds'] == 'ETTh1' and x['seed'] == '42'][0]
    g = dict(src); g['sha'] = 'NEW'; g['time_s'] = '101'; g['dir'] = src['dir'].replace(f'/flog/{Z.STE["base"][0]}/', f'/flog/{Z.G.GE}/')
    add('ett', Z.G.GE, g)
    src = [x for x in T[('cls', Z.STM['base'][0])] if x['cond'] == Z.POP and x['seed'] == '42'][0]
    g = dict(src); g['sha'] = 'NEW'; g['time_s'] = '700'; g['dir'] = src['dir'].replace(f'/clog/{Z.STM["base"][0]}/', f'/clog/{Z.G.GM}/')
    add('cls', Z.G.GM, g)
    return T


def write(T, root):
    res, cls = os.path.join(root, 'res'), os.path.join(root, 'cls')
    for (kind, suite), rs in T.items():
        d = os.path.join(res if kind == 'ett' else cls, suite)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'raw.txt'), 'w') as f:
            for r in rs:
                if r.get('_skip'):
                    f.write(r['_skip'] + '\n')
                    continue
                r = {k: (v.replace('@ROOT@', root) if isinstance(v, str) else v) for k, v in r.items()}
                cf = r.pop('_cfg', None)
                f.write('RESULT ' + ' '.join(f'{k}={v}' for k, v in r.items()) + '\n')
                os.makedirs(r['dir'], exist_ok=True)
                if cf is not None:
                    ms = os.path.join(r['dir'], 'model_state')
                    os.makedirs(ms, exist_ok=True)
                    torch.save(Z.expect_cfg(*cf), os.path.join(ms, 'config.pt'))
                    for w in (('checkpoint.pth', 'best+model.pt') if cf[0] == 'ett' else ('best+model.pt',)):
                        open(os.path.join(ms, w), 'wb').write(r['dir'].encode())
    return res, cls


def run(T, prep=None):
    root = os.path.realpath(tempfile.mkdtemp(prefix='tqa13_', dir='/dev/shm' if os.path.isdir('/dev/shm') else None))
    try:
        res, cls = write(T, root)
        if prep:
            prep(root)
        try:
            return Z.build(res, cls), None
        except SystemExit as e:
            return None, str(e)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def expect_stop(name, T, frag, prep=None):
    o, err = run(T, prep)
    ok(f'stop: {name}', err is not None and err.startswith('STOP') and frag in err, (err or 'no STOP')[:220])


def near(a, b, t=1e-3):
    return a is not None and abs(a - b) < t


def main():
    T0 = plant()
    o, err = run(T0)
    ok('planted tree builds', o is not None, err or '')
    if o is None:
        print(f'FAILED {len(FAIL)}'); raise SystemExit(1)
    E, M = o['ett'], o['mit']
    ok('gate: sha NEW', o['gate']['sha'] == 'NEW')
    c = E['item1']
    ok('item 1 ETT: tauh better R -1.5, teps - tauh R 0, teps - base better', c['tauh_base']['verdict'] == 'better' and near(c['tauh_base']['R'], -1.5)
       and near(c['teps_tauh']['R'], 0) and c['teps_tauh']['verdict'] == 'no clear difference' and c['teps_base']['verdict'] == 'better')
    c = M['item1']
    ok('item 1 MIT-BIH: tauh +0.6 better, teps - tauh -0.2, teps - base +0.4 no clear difference, bar pass',
       c['tauh_base']['verdict'] == 'better' and near(c['tauh_base']['mean_d'], 0.6, 1e-6) and near(c['teps_tauh']['mean_d'], -0.2, 1e-6)
       and c['teps_base']['verdict'] == 'no clear difference' and c['teps_base']['bar'] == 'pass')
    c = M['item3']
    ok('item 3: memr -0.3 no clear / below, spkd -0.8 worse, keep pre-reset', near(c['memr_memd']['mean_d'], -0.3, 1e-6)
       and c['memr_memd']['verdict'] == 'no clear difference' and c['spkd_memd']['verdict'] == 'worse' and c['decision'].startswith('keep'))
    c = E['item5']
    g = -100 * math.log(0.97)
    ok('item 5 ETT: gain full 0, removed 3.046 (better), I_U positive 12 / 12, I_M 0, label partial overlap',
       near(c['full']['gain_mean'], 0) and near(c['removed']['gain_mean'], g) and c['removed']['on_vs_off']['verdict'] == 'better'
       and c['I_U']['verdict'] == 'positive' and c['I_U']['positive'] == 12 and near(c['I_U']['mean'], g)
       and near(c['I_M']['mean'], 0) and c['I_M']['verdict'] == 'no clear interaction' and c['label'].startswith('consistent with partially'),
       f'I_U {c["I_U"]["mean"]:.4f} label {c["label"][:40]}')
    ok('item 5 ETT: leave-one-out and per-dataset I_U all = 3.046', all(near(v, g) for v in c['I_U']['leave_one_out'].values())
       and all(near(v, g) for v in c['I_U']['per_ds'].values()))
    ok('item 5 ETT: Spikformer(DE) PE=1 gain 100 ln(1 / 0.99); base - Spikformer(DE) PE=1 R = 100 (1 / (1.04 x 0.99) - 1)',
       near(c['Spikformer(DE)']['gain_mean'], -100 * math.log(0.99)) and near(c['base_vs_D_pe1']['R'], 100 * (1 / (1.04 * 0.99) - 1)))
    c = M['item5']
    ok('item 5 MIT-BIH: I_U +0.6 positive, I_M +0.1 no clear, label partial overlap', near(c['I_U']['mean'], 0.6, 1e-6)
       and c['I_U']['verdict'] == 'positive' and near(c['I_M']['mean'], 0.1, 1e-6) and c['I_M']['verdict'] == 'no clear interaction'
       and c['label'].startswith('consistent with partially'))
    c = M['item6']
    ok('item 6: drop -2.0 worse (holds)', c['drop_holds'] and near(c['drop']['mean_d'], -2.0, 1e-6))
    r = c['recovery']
    ok('item 6: lp r 0.6 partial, asm r 0.3 none, e90 r 0.75 partial; retrain e90',
       near(r['lp']['r_pooled'], 0.6, 1e-6) and r['lp']['partial_recovery'] and near(r['asm']['r_pooled'], 0.3, 1e-6)
       and not r['asm']['partial_recovery'] and near(r['e90']['r_pooled'], 0.75, 1e-6) and r['e90']['partial_recovery'] and c['retrain'] == 'e90',
       f'{[(k, r[k]["r_pooled"]) for k in r]} retrain {c["retrain"]}')
    ok('item 6: I memoryless +0.7 larger at 46, I removed +0.1 no clear', near(c['I_nml']['mean'], 0.7, 1e-6)
       and c['I_nml']['verdict'] == 'larger at 46 anchors' and near(c['I_nqu']['mean'], 0.1, 1e-6) and c['I_nqu']['verdict'] == 'no clear interaction')
    ok('item 6: val_f1 read (the planted test f1 0.5 would give a 0 drop)', c['drop']['key'] == 'val_f1')
    c = E['item7']
    io = 100 * (math.log(1 / 1.03) - math.log(1 / 1.01))
    ok('item 7 ETT: order I -1.961 kd gap larger (12 / 12), memory / T=N 0, Neocortex 100 ln 1.003', near(c['order']['I']['mean'], io)
       and c['order']['I']['verdict'] == 'kd gap larger' and c['order']['I']['negative'] == 12 and near(c['memory']['I']['mean'], 0)
       and near(c['T=N']['I']['mean'], 0) and near(c['Neocortex']['I']['mean'], 100 * math.log(1.003)), f'{c["order"]["I"]["mean"]:.4f}')
    ok('item 7 ETT: base order gap R = 100 (1 / 1.01 - 1) no clear; kd order gap better', near(c['order']['base_gap']['R'], 100 * (1 / 1.01 - 1))
       and c['order']['base_gap']['verdict'] == 'no clear difference' and c['order']['kd_gap']['verdict'] == 'better')
    c = M['item7']
    ok('item 7 MIT-BIH: order I +0.6 kd gap larger; memory 0; T=N -0.1; Neocortex = kd - base -0.2', near(c['order']['I']['mean'], 0.6, 1e-6)
       and c['order']['I']['verdict'] == 'kd gap larger' and near(c['memory']['I']['mean'], 0, 1e-6) and near(c['T=N']['I']['mean'], -0.1, 1e-6)
       and near(c['Neocortex']['I']['mean'], -0.2, 1e-6))
    ok('item 7: idea B not adopted on performance; a candidate mechanistic variant (Codex 12-13: candidate level only)',
       o['item7']['performance'].startswith('not adopted') and o['item7']['mechanistic'].startswith('candidate'), o['item7']['mechanistic'][:80])
    ok('planted tree: every selected row audited (weights hashed)', len(o['weights_sha256']) == len(Z.SEL['ett']) + len(Z.SEL['mit']) == 273,
       f'{len(o["weights_sha256"])} hashed')
    # planted differences that sit exactly on a threshold (MIT-BIH +-0.5 %p clear difference / +0.1 %p bar, ETT R -1 %): the judge must
    # flag exactly these and nothing else
    edges = {'MIT item3 spkd-memr: verdict',            # -0.8 - (-0.3) = -0.5
             'ETT item5 Spikformer(DE) PE on-off: verdict',   # 1.04 x 0.99 / 1.04 - 1 = -1 %
             'MIT item5 memoryless PE on-off: bar',     # -0.25 - (-0.35) = +0.1
             'MIT item5 Neocortex at PE 1: bar',        # 0 - (-0.1) = +0.1
             'MIT item6 e90-base: verdict',             # -0.5 - 0
             'MIT item6 gap nqu11: verdict', 'MIT item6 nqu11: verdict',   # 0 - (-0.5)
             'MIT item7 T=N base gap: verdict',         # 0 - (-0.5)
             'MIT item7 Neocortex kd gap: verdict'}     # -0.2 - (-0.7)
    ok('planted tree: rounding boundaries = exactly the 9 planted threshold ties', set(o['rounding_boundaries']) == edges,
       f'extra {sorted(set(o["rounding_boundaries"]) - edges)} missing {sorted(edges - set(o["rounding_boundaries"]))}')
    md = Z.markdown(o)
    ok('markdown renders', 'item 6' in md and 'I_U' in md and 'kd - base (stored)' in md)
    L = Z.label5
    ok('label5: negative I with both single effects worse is not synergy (Codex P1-2 counterexample)',
       L('worse', 'worse', 'better', 'negative').startswith('negative interaction without both') and 'super-additive' not in L('worse', 'worse', 'better', 'negative'))
    ok('label5: negative I with both single benefits -> synergy', 'super-additive' in L('better', 'better', 'no clear difference', 'negative'))
    ok('label5: positive I with both benefits and gF not worse -> partial overlap',
       L('better', 'better', 'better', 'positive').startswith('consistent with partially')
       and L('better', 'better', 'no clear difference', 'positive').startswith('consistent with partially'))
    ok('label5: positive I without both benefits, or gF worse -> not identified as overlap',
       'not identified as overlap' in L('better', 'worse', 'better', 'positive') and 'not identified as overlap' in L('no clear difference', 'better', 'better', 'positive')
       and 'not identified as overlap' in L('better', 'better', 'worse', 'positive'))
    ok('label5: no interaction, no benefit -> not identified', L('no clear difference', 'no clear difference', 'no clear difference',
                                                                 'no clear interaction').startswith('no clear task benefit'))
    ok('label5: no interaction, both help in both paths -> complementary', L('better', 'better', 'better', 'no clear interaction').startswith('both help'))

    def mod(f):
        T = copy.deepcopy(T0); f(T); return T
    E_ = lambda x: ('ett', f'flif-v1-ett-{x}')
    M_ = lambda x: ('cls', f'flif-v1-mitbih-{x}')
    expect_stop('SKIP line in a new suite', mod(lambda T: T[E_('pe1')].append({'_skip': 'SKIP x'})), 'SKIP')
    expect_stop('missing ETT row (pe1)', mod(lambda T: T[E_('pe1')].pop()), 'missing')
    expect_stop('missing MIT-BIH seed (tok)', mod(lambda T: T[M_('tok')].pop()), 'seeds')
    expect_stop('NaN val_f1', mod(lambda T: T[M_('tok')][0].update(val_f1='nan')), 'not finite')
    expect_stop('NaN in an unjudged column', mod(lambda T: T[E_('kdabl')][0].update(rho_neo='nan')), 'not finite')
    expect_stop('foreign row in a new suite (tauh row in teps)', mod(lambda T: T[E_('teps')].append(copy.deepcopy(T[E_('tauh')][0]))), 'unexpected row')
    expect_stop('tok row with an extra stride', mod(lambda T: [r.update(stride='4') for r in T[M_('tok')] if r.get('patch') == '8' and 'asm' not in r
                                                               and 'wu' not in r][:1]), 'unexpected row')
    expect_stop('tok row at val 0', mod(lambda T: T[M_('tok')][0].update(val='0')), 'unexpected row')
    expect_stop('90-epoch row at 30 epochs', mod(lambda T: [r.update(epochs='30', epochs_run='30') for r in T[M_('tok')] if r.get('wu') == '6'][:1]),
                'unexpected row')
    expect_stop('kd ablation row with another kd weight', mod(lambda T: T[E_('kdabl')][0].update(kdw='3')), 'unexpected row')
    expect_stop('PE=1 row whose folder says PE 0 (_nope)', mod(lambda T: T[E_('pe1')][0].update(dir=T[E_('pe1')][0]['dir'].replace('seed', 'seed', 1)
                                                                                                .replace('_x', '_x_nope_'))), 'markers')
    expect_stop('teps folder without _tepslayer', mod(lambda T: T[M_('teps')][0].update(dir=T[M_('teps')][0]['dir'].replace('_tepslayer_', '_'))),
                'markers')
    expect_stop('asm folder with the env string, not the :g value the code writes', mod(lambda T: [r.update(dir=r['dir'].replace(Z.ASMF, '_asm0.2391304_'))
                                                                                          for r in T[M_('tok')] if r.get('asm')][:1]), 'markers')
    expect_stop('90-epoch folder without _wu6', mod(lambda T: [r.update(dir=r['dir'].replace('_wu6_', '_')) for r in T[M_('tok')] if r.get('wu')][:1]),
                'markers')
    expect_stop('LPAD folder without the stride marker _ts4', mod(lambda T: [r.update(dir=r['dir'].replace('_ts4_', '_')) for r in T[M_('tok')]
                                                                             if r.get('lpad')][:1]), 'markers')
    expect_stop('MIT-BIH tag without _e90', mod(lambda T: [r.update(dir=r['dir'].replace('_p8_e90+', '_p8+')) for r in T[M_('tok')] if r.get('wu')][:1]),
                'without its tag')
    expect_stop('val_f1 on a val=0 row', mod(lambda T: T[M_('rdo')][0].update(val_f1='0.9')), 'val_f1 on a val=0 row')
    expect_stop('new suite at another sha than the gate', mod(lambda T: [r.update(sha='OTHER') for r in T[M_('pe1sf')]]), 'gate sha')
    expect_stop('two shas inside a new suite', mod(lambda T: T[E_('kdabl')][0].update(sha='OTHER')), 'code versions')
    expect_stop('stored Neocortex-removed suite at another sha', mod(lambda T: [r.update(sha='xxx') for r in T[('ett', 'flif-v1-ett-nqu96')]]),
                'training sha')
    expect_stop('stored kd suite at another sha', mod(lambda T: [r.update(sha='xxx') for r in T[('cls', 'flif-v1-mitbih-kd')]]), 'training sha')
    expect_stop('stored order control at another sha', mod(lambda T: [r.update(sha='xxx') for r in T[('cls', 'flif-v1-mitbih-ctl')]
                                                                      if r['cond'] == Z.NSHUF]), 'training sha')
    expect_stop('duplicate cell', mod(lambda T: T[E_('tauh')].append(dict(T[E_('tauh')][0]))), 'duplicate')
    expect_stop('gate MIT-BIH f1 differs', mod(lambda T: T[('cls', Z.G.GM)][0].update(f1='0.900000')), 'gate G2')

    def missing_prep(root):
        shutil.rmtree(T0[M_('tok')][0]['dir'].replace('@ROOT@', root))
    expect_stop('run folder missing on disk', T0, 'missing on disk', prep=missing_prep)

    # rounding boundary (Codex 12-13 P2-9): MIT-BIH tauh = base + 0.5 %p exactly (the 'better' threshold) -> flagged, verdict withheld
    def edge(T):
        for r in T[M_('tauh')]:
            r['f1'] = f'{0.92 + 0.001 * SEEDS.index(r["seed"]) + 0.005:.6f}'
    o2, err = run(mod(edge))
    ok('rounding boundary: MIT tauh at +0.5 %p flagged', o2 is not None and any('MIT item1 tauh-base' in f for f in o2['rounding_boundaries'])
       and o2['mit']['item1']['tauh_base'].get('rounding', '').startswith('rounding boundary'), err or str(o2 and o2['rounding_boundaries'])[:200])

    # Codex re-audit M1 P1 (2026-12-14): the exact ends of the rounding interval must be withheld (float error hid them before)
    def mk(a, b, ea='9.00', eb='9.00'):
        A = {s: dict(f1=a, syn_energy_uJ=ea, dir=f'/m1/A{s}') for s in SEEDS}
        B = {s: dict(f1=b, syn_energy_uJ=eb, dir=f'/m1/B{s}') for s in SEEDS}
        for X in (A, B):
            for d in X.values():
                Z.HALF[d['dir']] = {k: Z.half(d[k]) for k in ('f1', 'syn_energy_uJ')}
        return A, B
    for name, (a, b, ea, eb), lab in (('F1 0.904999 / 0.900000 (verdict interval end +0.5 exactly)', ('0.904999', '0.900000', '9.00', '9.00'), 'verdict'),
                                      ('F1 0.500999 / 0.500000 (bar interval end +0.1 exactly)', ('0.500999', '0.500000', '9.00', '9.00'), 'bar'),
                                      ('energy 13.49 / 9.00 (ratio interval end above 1.5)', ('0.910000', '0.900000', '13.49', '9.00'), 'bar')):
        r = Z.vc(*mk(a, b, ea, eb), where='M1 unit')
        ok(f'M1 P1 unit: {name} withheld ({lab})', r['rounding'].startswith('rounding boundary') and lab in r['rounding'], str(r))
    for name, (a, b, ea, eb) in (('F1 0.904998 / 0.900000', ('0.904998', '0.900000', '9.00', '9.00')),
                                 ('energy 13.495 / 9.000', ('0.910000', '0.900000', '13.495', '9.000'))):
        r = Z.vc(*mk(a, b, ea, eb), where='M1 unit')
        ok(f'M1 P1 unit: {name} stays stable', r['rounding'] == 'stable', str(r))
    ok('M1 P1 unit: half() widens outward by 1e-6', abs(Z.half('0.904999') / 5e-7 - 1 - 1e-6) < 1e-12 and abs(Z.half('9.00') / 0.005 - 1 - 1e-6) < 1e-12)
    # Codex M2 P1 (2026-12-14): F1 and energy moved independently (F1 for A with energy for A); both keys (test f1, validation val_f1)
    def mkk(a, b, ea, eb, key):
        A = {s: {key: a, 'syn_energy_uJ': ea, 'dir': f'/m2/{key}A{s}'} for s in SEEDS}
        B = {s: {key: b, 'syn_energy_uJ': eb, 'dir': f'/m2/{key}B{s}'} for s in SEEDS}
        for X in (A, B):
            for d in X.values():
                Z.HALF[d['dir']] = {k: Z.half(d[k]) for k in (key, 'syn_energy_uJ')}
        return A, B
    for key in ('f1', 'val_f1'):
        r = Z.vc(*mkk('0.901000', '0.900000', '13.51', '9.00', key), key=key, where='M1 unit')
        ok(f'M2 P1 unit ({key}): F1 +0.1 %p, energy 13.51 / 9.00 -> bar withheld (independent corners)', r['bar'] == 'below'
           and r['rounding'].startswith('rounding boundary') and 'bar' in r['rounding'], str(r))
        r = Z.vc(*mkk('0.901000', '0.900000', '13.49', '9.00', key), key=key, where='M1 unit')
        ok(f'M2 P1 unit ({key}): F1 +0.1 %p, energy 13.49 / 9.00 -> bar withheld (F1 end)', r['rounding'].startswith('rounding boundary'), str(r))
        r = Z.vc(*mkk('0.902000', '0.900000', '13.40', '9.00', key), key=key, where='M1 unit')
        ok(f'M2 P1 unit ({key}): F1 +0.2 %p, energy 13.40 / 9.00 -> pass, stable', r['bar'] == 'pass' and r['rounding'] == 'stable', str(r))
    Z.FLAGS[:] = [f for f in Z.FLAGS if not f.startswith('M1 unit')]

    # strict RESULT parsing, key sets, ranges (P2-7 / P2-8)
    expect_stop('duplicate key in a RESULT line', mod(lambda T: T[E_('pe1')].append({'_skip': 'RESULT seed=42 seed=42'})), 'duplicate key')
    expect_stop('junk line in raw.txt', mod(lambda T: T[M_('rdo')].append({'_skip': 'Traceback (most recent call last):'})), 'not a RESULT line')
    expect_stop('token without =', mod(lambda T: T[M_('rdo')].append({'_skip': 'RESULT cond=x uJ'})), 'not key=value')
    expect_stop('extra RESULT key (scale=2)', mod(lambda T: T[E_('pe1')][0].update(scale='2')), 'runner schema')
    expect_stop('missing RESULT key (firing_rate)', mod(lambda T: T[M_('pe1')][0].pop('firing_rate')), 'runner schema')
    expect_stop('negative energy', mod(lambda T: T[E_('tauh')][0].update(syn_energy_uJ='-1.0')), 'outside (0, inf)')
    expect_stop('F1 above 1', mod(lambda T: T[M_('rdo')][0].update(f1='91.2')), 'outside (0, 1]')
    expect_stop('rho_neo above 1', mod(lambda T: T[E_('teps')][0].update(rho_neo='1.5')), 'outside [0, 1]')
    expect_stop('ETT best-epoch field broken', mod(lambda T: T[E_('pe1sf')][0].update(best_epoch_val_epochs='x')), 'best_epoch_val_epochs')
    expect_stop('new row: epochs_run short of epochs (the condition match catches it first)', mod(lambda T: T[M_('pe1sf')][0].update(epochs_run='29')),
                'unexpected row')
    expect_stop('stored row: epochs_run short of epochs', mod(lambda T: [r.update(epochs_run='29') for r in T[('cls', Z.STM['base'][0])]
                                                                       if r['cond'] == Z.POP and r['seed'] == '7']), 'epochs_run=29')
    expect_stop('stored MIT-BIH row with aux 1', mod(lambda T: [r.update(aux='1') for r in T[('cls', Z.STM['base'][0])] if r['cond'] == Z.POP][:1]),
                'STOP')
    expect_stop('stored ETT base row carrying pt', mod(lambda T: T[('ett', Z.STE['base'][0])][0].update(pt=Z.HT)), 'STOP')

    # model_state artifacts (P2-7)
    def one_dir(root, key):
        return T0[key][0]['dir'].replace('@ROOT@', root)

    def cfg_edit(key, **kw):
        def prep(root):
            q = os.path.join(one_dir(root, key), 'model_state', 'config.pt')
            c = torch.load(q); c.update(kw); torch.save(c, q)
        return prep

    def cfg_drop(key, name):
        def prep(root):
            q = os.path.join(one_dir(root, key), 'model_state', 'config.pt')
            c = torch.load(q); c.pop(name); torch.save(c, q)
        return prep
    expect_stop('config.pt readout differs (MIT rdo memr -> memd)', T0, 'config.pt differs', prep=cfg_edit(M_('rdo'), neo_readout='memd'))
    expect_stop('config.pt pop_taus differs (ETT tauh)', T0, 'config.pt differs', prep=cfg_edit(E_('tauh'), pop_taus='4,8,16,32'))
    expect_stop('config.pt ssa_pe differs (ETT pe1)', T0, 'config.pt differs', prep=cfg_edit(E_('pe1'), ssa_pe=0))
    expect_stop('config.pt kd weight differs (stored MIT kd)', T0, 'config.pt differs', prep=cfg_edit(('cls', 'flif-v1-mitbih-kd'), neo_kd_w=1.0))
    expect_stop('config.pt seed differs (MIT tok)', T0, 'config.pt differs', prep=cfg_edit(M_('tok'), seed=1))
    expect_stop('config.pt without a non-default argument (ETT teps neo_tau_eps)', T0, 'config.pt differs', prep=cfg_drop(E_('teps'), 'neo_tau_eps'))
    o3, err = run(T0, prep=cfg_drop(E_('tauh'), 'neo_init'))
    ok('config.pt without an argument whose default is the registered value (neo_init) passes', o3 is not None, err or '')

    def wprep(key, f, how):
        def prep(root):
            q = os.path.join(one_dir(root, key), 'model_state', f)
            if how == 'rm':
                os.remove(q)
            elif how == 'empty':
                open(q, 'wb').close()
            else:
                os.remove(q); os.symlink('/dev/null', q)
        return prep
    expect_stop('MIT best+model.pt missing', T0, 'missing, empty or a link', prep=wprep(M_('teps'), 'best+model.pt', 'rm'))
    expect_stop('ETT checkpoint.pth empty', T0, 'missing, empty or a link', prep=wprep(E_('kdabl'), 'checkpoint.pth', 'empty'))
    expect_stop('ETT best+model.pt a link', T0, 'missing, empty or a link', prep=wprep(('ett', Z.STE['base'][0]), 'best+model.pt', 'link'))
    expect_stop('config.pt missing', T0, 'missing, empty or a link', prep=wprep(M_('pe1'), 'config.pt', 'rm'))
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
