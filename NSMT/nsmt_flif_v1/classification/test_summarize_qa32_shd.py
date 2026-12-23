"""MODI 2026-12-24 (qa32 / E34): tests of summarize_qa32_shd.py (adapted from test_summarize_qa31_shd.py) on synthetic Km / Kms rows
and run folders (nothing trained) against the real committed qa30 rows (F / L / D / S) and qa31 rows (Q0 / Q1 / Q2), read through
--stored / --stored31 with the file hashes checked. The fixture is self-consistent: syn energy = 0.9 AC + 4.6 MAC of the printed op
counts, totals = syn + neuron energy, Km has 9 spiking layers (its key LIF is never run) and Kms 10, every accuracy / macro-F1 comes from
the predictions written to test_probs.npz, the folders, config.pt values and types are an independent hand copy of the runner's
options, the attention counts / headers and neuron_energy.csv modules are the smoke files' (written out here). Expected verdicts and
labels are written by hand from the rule (not computed with the judge's functions). The SHD test labels / speakers are read from the
local npz (read only) into a small npz whose hash replaces the registered one for these tests. The registered code check (git: --sha =
tag = HEAD, clean tree, code_same) is replaced by a stub for the registered-reading tests (labels are made only there; Codex BQ P1-3);
--no-code-check readings are tested to give no label; the code-check rules are tested on hand-made path lists and blob tables, and
registered_code itself on a commit that is not the tag. Codex BQ updates: the run hash record (log/run_hashes.sha256) in every run
and the gate run, a real F gate folder, fixed key-LIF buffers, attention bounds from the key / value firing, the MAC count of the cost
label, exact energy ratios, per-seed stored qa31 Q1 counts.
usage (classification folder): python test_summarize_qa32_shd.py    (TMPDIR decides where the temporary fixture goes)
"""
import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from fractions import Fraction

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa32_shd as J  # noqa: E402

SEEDS = ('42', '7', '2026', '123', '1024')
PAR = {'Km': (390144, 300544), 'Kms': (390144, 300544)}                # = F's (the smoke rows, written out here)
NL = {'Km': '9', 'Kms': '10'}
KM = {'Km': 'graded', 'Kms': 'lif'}
FK = dict(zip(SEEDS, (1894, 1893, 1915, 1744, 1696)))                # stored qa30 F correct counts (written out here)
DK = (1558, 1659, 1753, 1723, 1610)                                   # stored qa30 D correct counts
Q1K = dict(zip(SEEDS, (1872, 1876, 1897, 1851, 1864)))              # stored qa31 Q1 correct counts by seed 42 / 7 / 2026 / 123 / 1024
#                                                                      (Codex BQ P3-3: the file order is 123, 7, 42, 1024, 2026)
FE = dict(zip(SEEDS, (('7.8527', '45.5270', '216.491779'), ('7.7247', '45.5270', '216.376628'), ('7.8473', '45.5270', '216.486943'),
                      ('7.4538', '45.5270', '216.132842'), ('7.0615', '45.5270', '215.779739'))))   # stored F AC / MAC / syn
FMEAN = (216.491779 + 216.376628 + 216.486943 + 216.132842 + 215.779739) / 5
N, NU, NS, NV = 2264, 1840, 381, 43
SHA = 'abc1234'
PASS, FAIL = [], []
TMP = tempfile.mkdtemp(prefix='qa32judge_')
z = np.load(os.path.join(HERE, 'dataset', 'shd', 'shd_bin10ms_1s.npz'))
YTE, KTE = np.asarray(z['y_test']), np.asarray(z['spk_test'])
MINI = os.path.join(TMP, 'mini.npz')
np.savez(MINI, y_test=YTE, spk_test=KTE)
J.NPZ_SHA = hashlib.sha256(open(MINI, 'rb').read()).hexdigest()
SUB = dict(unseen45=np.isin(KTE, (4, 5)), seen_train=~np.isin(KTE, (4, 5, 9)), val_spk=KTE == 9)
assert {k: int(v.sum()) for k, v in SUB.items()} == dict(unseen45=NU, seen_train=NS, val_spk=NV)
assert [round(float(x) * N) for x in ('0.826855', '0.828622', '0.837898', '0.817580', '0.823322')] == [Q1K[s] for s in SEEDS]
MACR = '47.0886'                                                      # the registered Km / Kms MAC count (smoke rows, written out here)
EDEF = 0.9 * 7.1 + 4.6 * 47.0886                                      # default new-run energy 222.99756 uJ > the stored F mean 216.25


def f1m(y, p, k=20):
    c = np.zeros((k, k), int)
    np.add.at(c, (y, p), 1)
    tp = np.diag(c).astype(float)
    den = 2 * tp + (c.sum(0) - tp) + (c.sum(1) - tp)
    return float(np.where(tp > 0, 2 * tp / np.maximum(den, 1), 0.).mean())


def preds(k):
    """k correct; the unseen / seen / speaker-9 shares fixed; the first k_sub samples of each subset are right"""
    ku = min(NU, k * NU // N); kv = min(NV, (k - ku) * NV // (NS + NV)); ks = k - ku - kv
    assert 0 <= ks <= NS
    p = (YTE + 1) % 20
    for m, kk in ((SUB['unseen45'], ku), (SUB['seen_train'], ks), (SUB['val_spk'], kv)):
        idx = np.where(m)[0][:kk]
        p[idx] = YTE[idx]
    return p, ku, ks, kv


def probs(p):
    P = np.full((N, 20), 0.01)
    P[np.arange(N), p] = 0.81
    return P


BASE_PARENT = ('261224+{c}_pe0+seed{s}+model+myModel+keep_ratio+0.0+patch_size+1+time_num_layers+2+embed_dim+128+num_heads+8+alpha+0.0'
               '+mlp_ratios+1.0+epoch+50+lr+0.001+gating+attn')
BASE_DIR = {c: 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_' + t + '_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx'
            for c, t in (('Km', 'nkm'), ('Kms', 'nkms'))}   # the smoke folders (written out here)
MAN = json.load(open(os.path.join(HERE, 'qa32_shd_config_manifest.json')))


def dec(v):
    return torch.device(v['__device__']) if isinstance(v, dict) and set(v) == {'__device__'} else v


def config(c, s, best, vbest=700, d=None):
    """a full config.pt: the manifest base + delta + run-specific keys of the run folder d; the hand-written subset must agree"""
    cfg = {k: dec(v) for k, v in MAN['base'].items()}
    cfg.update(seed=int(s), cond=c, neo_key_mem=KM[c], model_params=PAR[c][0], model_params_used=PAR[c][1], best_epoch=best,
               best_val_acc=vbest / 827, date='261224')
    if d is not None:
        cfg.update(save_result_path=d, save_log_path=d + '/log', save_model_state_path=d + '/model_state')
    hand = config_hand(c, s, best)
    assert all(k in cfg and type(cfg[k]) is type(v) and cfg[k] == v for k, v in hand.items() if k != 'best_val_acc'), \
        [k for k, v in hand.items() if cfg.get(k) != v]
    return cfg


def config_hand(c, s, best):
    return dict(data='SHD', patch_size=1, token_step=1, token_pad=0, embed_dim=128, num_heads=8, mlp_ratios=1.0, keep_ratio=0.0, alpha=0.0,
                tau=2.0, bias=False, scheduler='cosine', batch_size=32, eval_bs=32, lr=0.001, weight_decay=0.0001, wd_exclude_1d=1, epoch=50,
                hippo_T=4, neuron_all='lif', gating='attn', warm_up_epoch=0, pos_emb=False, model='myModel', ssa_pe=0, num_classes=20,
                num_channels=700, seq_len=100, time_num_layers=2, neo_memoryless=False, neo_shuffle=False, neo_qpos=0, neo_late_fuse=0,
                seed=int(s), cond=c, model_params=PAR[c][0], model_params_used=PAR[c][1], best_epoch=best, max_lr=0.005, best_val_acc=0.85,
                neo_mtq='none', neo_key_neo=0, neo_mcal=0, neo_qform='none', neo_key_mem=KM[c], neo_neuron='pop_lif', neo_where='both',
                pop_soma_init=0.5, hippo_xattn=True, hippo_xattn_mode='query', neo_grad=1.0, neo_res='ms', neo_readout='memd', neo_linrec=1,
                hippo_ssa=False)


def row_vals(c, s, k, ac=7.1, mac=47.0886, rho=0.18, best=40, vbest=700, root=None, copy_f=False):
    """values of one run; the default energy: 0.9 x 7.1 + 4.6 x 47.0886 = 222.99756 uJ (above the stored F mean 216.25; the registered
    MAC count); copy_f: the stored F row's AC / MAC / syn strings of the same seed"""
    p, ku, ks, kv = preds(k)
    if copy_f:
        acs, macs, syns = FE[s]
    else:
        acs, macs = f'{ac:.4f}', f'{mac:.4f}'
        syns = f'{0.9 * float(acs) + 4.6 * float(macs):.6f}'
    nm = 7.1
    u = SUB['unseen45']
    d = dict(exp='nsmt_flif_v1_shd_qa30', dataset='SHD', cond=c, pe='0', seed=s, epochs='50', epochs_run='50', acc=f'{k / N:.6f}',
             macro_f1=f'{f1m(YTE, p):.6f}', n=str(N), total_op_M=f'{float(acs) + float(macs) + 30:.4f}', AC_op_M=acs, MAC_op_M=macs,
             params_M=f'{PAR[c][0] / 1e6:.6f}', syops_firing_rate='0.500000', syn_energy_uJ=syns, neuron_lif_uJ='4.700000',
             neuron_model_fft_uJ=f'{nm:.6f}', neuron_model_direct_uJ=f'{nm:.6f}', total_fft_uJ=f'{float(syns) + nm:.6f}',
             total_direct_uJ=f'{float(syns) + nm:.6f}', rho_neo=f'{rho:.6f}', rho_hippo='0.090000',
             n_spiking_layers=NL[c], acc_unseen45=f'{ku / NU:.6f}', macro_f1_unseen45=f'{f1m(YTE[u], p[u]):.6f}',
             n_unseen45=str(NU), acc_seen_train=f'{ks / NS:.6f}', n_seen_train=str(NS), acc_val_spk=f'{kv / NV:.6f}', n_val_spk=str(NV),
             best_epoch=str(best), val_acc_best=f'{vbest / 827:.6f}', params=str(PAR[c][0]), params_used=str(PAR[c][1]), time_s='2700',
             sha=SHA, dir='/x')
    if root:
        d['dir'] = os.path.join(root, 'SHD', '261224', BASE_PARENT.format(c=c, s=s), BASE_DIR[c].format(s=s))
    return d, p


def line(d):
    return 'RESULT ' + ' '.join(f'{a}={b}' for a, b in d.items())


def state(s, extra=None):
    """a small state dict with F's key-LIF buffers (Km / Kms reuse every F tensor)"""
    w = {'head.weight': torch.ones(20, 128) * int(s), 'encoding.emb_bn.weight': torch.ones(128),
         'data_block.0.ssa.k_lif.neuron.tau': torch.tensor([2.0]), 'data_block.0.ssa.k_lif.neuron.b': torch.ones(4)}
    w.update(extra or {})
    return w


def sig(sd):                                                         # hand copy of the signature formula
    return hashlib.sha256('\n'.join(k + ':' + str(tuple(v.shape)) + ':' + str(v.dtype) for k, v in sorted(sd.items())).encode()).hexdigest()


SMOKE_SIG = '5ef976a8229846ec49b7579af6c1c16d7c9cc859c1198df331800ba859010f1b'   # the Km / Kms smoke checkpoints (written out here)
J.KEYSIG = {c: sig(state('42')) for c in ('F', 'Km', 'Kms')}
AO = {'Km': (['n', 'qk_mac_per_sample', 'qk_mac_once_per_sample', 'av_adds_per_sample', 'attn_uJ', 'attn_uJ_once'],
             ['5120000.000000', '1280000.000000', '200000.000000', '23.732000', '6.068000']),    # 5.12e6 x 4.6e-6 + 2e5 x 0.9e-6
      'Kms': (['n', 'qk_adds_per_sample', 'av_adds_per_sample', 'attn_uJ'], ['500000.000000', '200000.000000', '0.630000'])}
NEM = ['encoding.emb_lif.neuron', 'encoding_neo.emb_lif.neuron', 'data_block.0.ssa.k_lif.neuron', 'data_block.0.ssa.v_lif.neuron',
       'data_block.0.ssa.attn_lif.neuron', 'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron',
       'data_block.0.mlp.fc2.lif.neuron', 'time_block.Mem.0.lif.neuron', 'time_block.Mem.1.lif.neuron']   # the Kms smoke file
KL = 'data_block.0.ssa.k_lif.neuron'
KLC = 'fr:data_block.0.ssa.k_lif.neuron'


RHF = ('model_state/checkpoint.pth', 'model_state/best+model.pt', 'model_state/config.pt', 'logargs.txt', 'log/best_log_0.csv',
       'log/best_epoch.txt', 'log/diag.csv', 'log/final+result.csv', 'log/test_probs.npz', 'log/speaker_result.csv', 'log/attn_ops.csv',
       'log/neuron_energy.csv')                                       # train_shd_qa30.RUN_HASH_FILES (written out here)


def fsha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def write_hashes(rd):
    open(os.path.join(rd, 'log', 'run_hashes.sha256'), 'w').write(''.join(f'{fsha(os.path.join(rd, f))}  {f}\n' for f in RHF))


def write_run(d, p, best=40, vbest=700, kfire=0.08, ktest=0.1, attn=None):
    rd = d['dir']; ms = os.path.join(rd, 'model_state'); lg = os.path.join(rd, 'log')
    os.makedirs(ms); os.makedirs(lg)
    c, s = d['cond'], d['seed']
    open(os.path.join(rd, 'logargs.txt'), 'w').write(f'cond {c} seed {s}\n')
    torch.save(config(c, s, best, vbest, rd), os.path.join(ms, 'config.pt'))
    torch.save(state(s), os.path.join(ms, 'checkpoint.pth')); torch.save(state(s), os.path.join(ms, 'best+model.pt'))
    fk = ['acc', 'macro_f1', 'n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ', 'neuron_lif_uJ',
          'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers']
    with open(os.path.join(lg, 'final+result.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['weights', 'score', 'acc', 'macro_f1'] + [f'f1_{i}' for i in range(20)] + fk[2:] + ['kappa'])
        wr.writerow(['best', d['acc'], d['acc'], d['macro_f1']] + ['0.500000'] * 20 + [d[k] for k in fk[2:]] + ['5.1'])
    va = [400 + 7 * e if e < best else vbest - 5 for e in range(50)]
    va[best] = vbest
    with open(os.path.join(lg, 'best_log_0.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['epoch', 'train_loss', 'train_ce', 'val_acc', 'val_macro_f1'])
        for e in range(50):
            wr.writerow([e, '1.000000', '1.000000', f'{va[e] / 827:.6f}', '0.500000'])
    open(os.path.join(lg, 'best_epoch.txt'), 'w').write(f'{best} {vbest / 827:.6f}\n')
    np.savez(os.path.join(lg, 'test_probs.npz'), P=probs(p), Y=YTE, units=np.arange(N))
    sp = dict(acc_all=d['acc'], macro_f1_all=d['macro_f1'], n_all=str(N), acc_unseen45=d['acc_unseen45'],
              macro_f1_unseen45=d['macro_f1_unseen45'], n_unseen45=str(NU), acc_seen_train=d['acc_seen_train'], macro_f1_seen_train='0.5',
              n_seen_train=str(NS), acc_val_spk=d['acc_val_spk'], macro_f1_val_spk='0.5', n_val_spk=str(NV))
    for k in range(12):
        m = KTE == k
        sp[f'acc_spk{k}'] = f'{(p[m] == YTE[m]).mean():.6f}'
    with open(os.path.join(lg, 'speaker_result.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(sp)); wr.writerow(list(sp.values()))
    h, v = AO[c]
    with open(os.path.join(lg, 'attn_ops.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(h); wr.writerow([N] + list(attn or v))
    with open(os.path.join(lg, 'neuron_energy.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['module', 'kind', 'path', 'T', 'neurons_per_sample', 'rho', 'rho_syops', 'alpha', 'E_lif_J', 'E_fft_J', 'E_direct_J'])
        for mm in NEM:
            if mm == KL and c == 'Km':
                continue
            r = ktest if mm == KL else 0.12
            wr.writerow([mm, 'lif', 'hippo', 4, 12800.0, r, r, 1.0, 6e-7, 6e-7, 6e-7])
    FRS = ['fr:encoding.emb_lif.neuron', 'fr:encoding_neo.emb_lif.neuron', 'fr:time_block.Mem.0.lif.neuron', 'fr:time_block.Mem.1.lif.neuron'] \
        + ([KLC] if c == 'Kms' else []) + ['fr:data_block.0.ssa.v_lif.neuron', 'fr:data_block.0.ssa.attn_lif.neuron',
                                           'fr:data_block.0.ssa.proj_linear.lif.neuron', 'fr:data_block.0.mlp.fc1.lif.neuron',
                                           'fr:data_block.0.mlp.fc2.lif.neuron']        # the smoke headers (written out here)
    SIL = ['silent:encoding_neo.emb_lif.neuron', 'silent:time_block.Mem.0.lif.neuron', 'silent:time_block.Mem.1.lif.neuron']
    cols = FRS + SIL + ['q_norm', 'gnorm_neo', 'gnorm_hippo', 'gnorm_head', 'epoch_s', 'val_acc']
    with open(os.path.join(lg, 'diag.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['epoch'] + cols)
        for e in range(-1, 50):
            r = {k: '0.1' for k in FRS}
            r.update({k: '0.2' for k in SIL}, **{KLC: f'{kfire:.6f}'}, q_norm='3.0',
                     gnorm_neo='nan' if e < 0 else '0.5', gnorm_hippo='nan' if e < 0 else '0.5', gnorm_head='nan' if e < 0 else '0.5',
                     epoch_s='' if e < 0 else '50.0', val_acc='' if e < 0 else f'{va[e] / 827:.6g}')
            wr.writerow([e] + [r[k] for k in cols])
    write_hashes(rd)


REF = os.path.join(HERE, 'results', 'flif-v1-shd-qa30-smoke', 'raw.txt')
ref = {(x.split()[3], x.split()[4]): x for x in open(REF)}


def gl(cond, pe='pe=0', sha='6dd0070fc', gdir='/new/run'):
    t = ref[(f'cond={cond}', pe)].replace(' sha=6dd0070fc ', f' sha={sha} ')
    return t.replace(' time_s=', ' time_s=1').rsplit(' dir=', 1)[0] + f' dir={gdir}\n'


def build(spec, where, over=None, weights=True):
    """spec: cond -> 5 correct counts (Km / Kms); over: cond -> dict of row_vals / write_run options. Writes raw.txt, the runs, a gate
    run folder (3 weight files) + gate raw, and the weight list (sha256sum format, absolute paths)."""
    root = os.path.join(where, 'log', 'flif-v1-shd-qa32'); os.makedirs(root)
    lines = []
    for c, ks_ in spec.items():
        for s, k in zip(SEEDS, ks_):
            o = dict((over or {}).get(c, {}))
            wr = {x: o.pop(x) for x in ('kfire', 'ktest', 'attn') if x in o}
            for x in ('kfire', 'ktest'):
                if isinstance(wr.get(x), dict):
                    wr[x] = wr[x].get(s, 0.08 if x == 'kfire' else 0.1)
            d, p = row_vals(c, s, k, root=root, **o)
            write_run(d, p, best=o.get('best', 40), vbest=o.get('vbest', 700), **wr)
            lines.append(line(d))
    open(os.path.join(where, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    gd = write_gate(where)
    open(os.path.join(where, 'gate_raw.txt'), 'w').write(gl('F', sha=SHA, gdir=gd))
    if weights:
        write_weights(where)
    return where


GPAR = ('261224+F_pe0+seed42+model+myModel+keep_ratio+0.0+patch_size+1+time_num_layers+2+embed_dim+128+num_heads+8+alpha+0.0'
        '+mlp_ratios+1.0+epoch+1+lr+0.001+gating+attn')
GBASE = 'seed42_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx'   # the F smoke


def gate_cfg(gd, **kw):
    cfg = {k: dec(v) for k, v in MAN['base'].items()}
    cfg.update(epoch=1, seed=42, cond='F', neo_key_mem='none', model_params=390144, model_params_used=300544, best_epoch=0,
               best_val_acc=0.1, date='261224', save_result_path=gd, save_log_path=gd + '/log', save_model_state_path=gd + '/model_state')
    cfg.update(kw)
    return cfg


def write_gate(where):
    """the gate run folder (F seed 42, 1 epoch): its row is the committed smoke F row (gl('F')), files consistent with it"""
    gd = os.path.join(where, 'log', 'flif-v1-shd-qa32-gate', 'SHD', '261224', GPAR, GBASE)
    ms, lg = os.path.join(gd, 'model_state'), os.path.join(gd, 'log')
    os.makedirs(ms); os.makedirs(lg)
    g = dict(x.split('=', 1) for x in gl('F', sha=SHA, gdir=gd).split()[1:])
    open(os.path.join(gd, 'logargs.txt'), 'w').write('cond F seed 42\n')
    torch.save(gate_cfg(gd), os.path.join(ms, 'config.pt'))
    torch.save(state('42'), os.path.join(ms, 'checkpoint.pth')); torch.save(state('42'), os.path.join(ms, 'best+model.pt'))
    fk = ['acc', 'macro_f1', 'n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ', 'neuron_lif_uJ',
          'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers']
    with open(os.path.join(lg, 'final+result.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['weights', 'score', 'acc', 'macro_f1'] + [f'f1_{i}' for i in range(20)] + fk[2:] + ['kappa'])
        wr.writerow(['best', g['acc'], g['acc'], g['macro_f1']] + ['0.300000'] * 20 + [g[k] for k in fk[2:]] + ['0.3'])
    with open(os.path.join(lg, 'best_log_0.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['epoch', 'train_loss', 'train_ce', 'val_acc', 'val_macro_f1'])
        wr.writerow([0, '2.000000', '2.000000', g['val_acc_best'], '0.200000'])
    open(os.path.join(lg, 'best_epoch.txt'), 'w').write(f"0 {g['val_acc_best']}\n")
    np.savez(os.path.join(lg, 'test_probs.npz'), P=probs((YTE + 1) % 20), Y=YTE, units=np.arange(N))
    open(os.path.join(lg, 'speaker_result.csv'), 'w').write('acc_all\n0.3\n')
    with open(os.path.join(lg, 'attn_ops.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['n', 'qk_adds_per_sample', 'av_adds_per_sample', 'attn_uJ']); wr.writerow([N, '500000.000000', '200000.000000', '0.630000'])
    with open(os.path.join(lg, 'neuron_energy.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['module', 'kind', 'path', 'T', 'neurons_per_sample', 'rho', 'rho_syops', 'alpha', 'E_lif_J', 'E_fft_J', 'E_direct_J'])
        for mm in NEM:
            wr.writerow([mm, 'lif', 'hippo', 4, 12800.0, 0.12, 0.12, 1.0, 6e-7, 6e-7, 6e-7])
    FRS = ['fr:encoding.emb_lif.neuron', 'fr:encoding_neo.emb_lif.neuron', 'fr:time_block.Mem.0.lif.neuron', 'fr:time_block.Mem.1.lif.neuron',
           KLC, 'fr:data_block.0.ssa.v_lif.neuron', 'fr:data_block.0.ssa.attn_lif.neuron', 'fr:data_block.0.ssa.proj_linear.lif.neuron',
           'fr:data_block.0.mlp.fc1.lif.neuron', 'fr:data_block.0.mlp.fc2.lif.neuron']
    SIL = ['silent:encoding_neo.emb_lif.neuron', 'silent:time_block.Mem.0.lif.neuron', 'silent:time_block.Mem.1.lif.neuron']
    cols = FRS + SIL + ['q_norm', 'gnorm_neo', 'gnorm_hippo', 'gnorm_head', 'epoch_s', 'val_acc']
    with open(os.path.join(lg, 'diag.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['epoch'] + cols)
        for e in (-1, 0):
            wr.writerow([e] + ['0.1'] * len(FRS) + ['0.2'] * len(SIL) + ['3.0'] + (['nan'] * 3 + ['', ''] if e < 0 else ['0.5'] * 3 + ['50.0', '0.1']))
    write_hashes(gd)
    return gd


def write_weights(where, path=None):
    fs = []
    for r in (os.path.join(where, 'log', 'flif-v1-shd-qa32'), os.path.join(where, 'log', 'flif-v1-shd-qa32-gate')):
        for dp, _, ff in os.walk(r):
            fs += [os.path.join(dp, f) for f in ff if f.endswith(('.pt', '.pth')) or f == 'run_hashes.sha256']
    open(path or os.path.join(where, 'weights.sha256'), 'w').write(
        ''.join(f'{hashlib.sha256(open(f, "rb").read()).hexdigest()}  {f}\n' for f in sorted(fs)))


NOUT = [0]
REAL_CODE = J.registered_code


def judge(where, sha=SHA, rows_only=False, extra=(), expect_stop=None, name='', gate_raw=None, weights=None, registered=True, out=None):
    """registered=True: the git code check is replaced by a stub (a registered reading in these tests); False: --no-code-check. Every
    call writes to a new output folder unless out is given"""
    NOUT[0] += 1
    out = out or os.path.join(where, f'o{NOUT[0]}')
    argv = ['--raw', os.path.join(where, 'raw.txt'), '--sha', sha, '--out', out] + ([] if registered else ['--no-code-check'])
    J.registered_code = (lambda s: True) if registered else REAL_CODE
    argv += ['--rows-only'] if rows_only else ['--npz', MINI, '--log_root', os.path.join(where, 'log', 'flif-v1-shd-qa32'),
                                               '--gate_raw', os.path.join(where, 'gate_raw.txt') if gate_raw is None else gate_raw,
                                               '--weights', os.path.join(where, 'weights.sha256') if weights is None else weights]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            out = J.main(argv + list(extra))
    except J.Stop as e:
        ok = expect_stop is not None and expect_stop in str(e)
        (PASS if ok else FAIL).append(f'{name}: stop "{e}"' + ('' if ok else f' (want {expect_stop!r})'))
        return None
    finally:
        J.registered_code = REAL_CODE
    if expect_stop is not None:
        FAIL.append(f'{name}: no stop (want {expect_stop!r})')
        return None
    out['_out'] = argv[argv.index('--out') + 1]
    return out


def eq(name, got, want):
    (PASS if got == want else FAIL).append(f'{name}: {got!r}' + ('' if got == want else f' (want {want!r})'))


@contextlib.contextmanager
def mutate(path, fn):
    keep = path + '.keep'
    shutil.copyfile(path, keep)
    try:
        fn(path)
        yield
    finally:
        shutil.move(keep, path)


def edit_text(old, new, count=1):
    def f(p):
        t = open(p).read()
        assert old in t, (p, old)
        open(p, 'w').write(t.replace(old, new, count))
    return f


def ks(add):
    """correct counts F_s + add_s"""
    return [FK[s] + a for s, a in zip(SEEDS, add)]


# hand-made gaps (1 count = 100 / 2264 = 0.0442 %p; 12 counts = 0.530 %p); default new-run energy 222.99756 uJ > the stored F mean 216.25
KMk = ks([-3] * 5)                                 # H1 F - Km = +3 counts (0.133 %p) every seed: no clear difference; F / Km 0.970
KMSk = [k - 12 for k in KMk]                       # H2 Km - Kms = +12 counts every seed: better; H3 F - Kms = +15: better
SPEC = {'Km': KMk, 'Kms': KMSk}

# ------------------------------------------------------------------------------------------------- 1. full path with artifacts
W = build(SPEC, os.path.join(TMP, 'base'))
o = judge(W, name='base full')
C, R = o['comparisons'], o['readings']
eq('registered reading (code-check stub)', (o['registered_reading'], o['registration']['code_checked'][:6]), (True, '--sha '))
eq('registration record: gate re-checked with its folder, 10 rows, 10 run folders, 44 listed files', (o['registration']['gate_passed'],
   o['registration']['rows'], o['registration']['artifacts'], o['registration']['gate']['fields'], o['registration']['gate']['artifacts']['files'],
   o['registration']['weights']['files']), (True, 10, 10, 35, 12, 44))
eq('decision.json has no NaN (allow_nan=False)', 'NaN' not in open(os.path.join(o['_out'], 'decision.json')).read(), True)
eq('manifest records weight / diag / run-hash records', all(set(v) >= {'diag_sha256', 'best_model_sha256', 'checkpoint_sha256', 'config_sha256',
   'run_hashes_sha256', 'run_hashes'} for v in json.load(open(os.path.join(o['_out'], 'manifest.json')))['runs'].values()), True)
eq('no internal Fraction keys in the output', any(k.startswith('_') for c in C.values() for k in c), False)
eq('cost structure recorded: MAC counts registered, K_m MAC-only energy 216.60756 > F mean', (o['cost']['mac_ok'],
   round(o['cost']['structure']['km_mac_only_uJ'], 6), o['cost']['structure']['km_mac_only_uJ'] > o['cost']['structure']['f_mean_syn_uJ']),
   (True, 216.60756, True))
ou = judge(W, name='base full, no code check', registered=False)
eq('--no-code-check: not a registered reading, no label (numbers and verdicts kept)', (ou['registered_reading'], ou['cost']['result'],
   ou['labels']['cost_label'], ou['labels']['key_label'], ou['readings']), (False, 'none (not a registered reading)',
   'not a registered reading: no label', 'not a registered reading: no label', o['readings']))
judge(W, name='a second reading into the same folder', out=o['_out'], expect_stop='already holds a decision.json')
judge(W, name='unregistered reading into the registered output folder', registered=False, out=J.REG_OUT, expect_stop='registered output folder')
try:
    J.registered_code('abc1234')
    FAIL.append('registered_code at a commit that is not the tag: no stop')
except J.Stop as e:
    (PASS if 'are not the same commit' in str(e) else FAIL).append(f'registered_code at a non-tag commit: stop "{e}"')
eq('H1 +3 counts: no clear difference, bar A pass (0.133 >= 0.1, F / Km 0.97) -> bar only', (C['H1']['accuracy_verdict'], R['H1']),
   ('no clear difference', 'bar only'))
eq('H1 mean exact 3 counts', C['H1']['mean_exact'], str(Fraction(300, 2264)))
eq('H1 energy F / Km = stored F mean / 222.99756 (exact ratio)', (round(C['H1']['energy_x'], 9), C['H1']['energy_x_exact']),
   (round(FMEAN / EDEF, 9), str(Fraction('1081.267931') / Fraction('1114.9878'))))
eq('H2 +12 counts: better / shown', (C['H2']['accuracy_verdict'], R['H2']), ('better', 'shown'))
eq('H3 +15 counts: better / shown', (C['H3']['accuracy_verdict'], R['H3']), ('better', 'shown'))
eq('cost label supported (H1 not worse, F cheaper at every corner)', (o['cost']['result'], o['cost']['accuracy_part'], o['cost']['cost_part']),
   ('supported', 'no clear accuracy loss', 'F cheaper'))
eq('cost label text: cheaper without a clear accuracy loss, with the gap, signs and reading; not an equivalence', 'is cheaper than K_m'
   in o['labels']['cost_label'] and 'without a clear accuracy loss (H1 F - K_m +0.133 %p (F higher in 5, lower in 0 of 5 seeds), verdict '
   'no clear difference, reading bar only; not an equivalence, non-inferiority or significance claim' in o['labels']['cost_label']
   and 'single fixed test set' in o['labels']['cost_label'], True)
eq('K_ms activity pass (0.08)', o['kms_activity']['result'], 'pass')
eq('K_ms test firing recorded (neuron_energy.csv rho 0.1)', o['kms_activity']['test_firing'], {s: 0.1 for s in SEEDS})
eq('key label: graded clearly better than the same current through the key LIF; same parameter count, trained separately',
   'the graded membrane key (K_m) is clearly better than the same key current passed through the key LIF (K_ms)' in o['labels']['key_label']
   and 'same parameter count and initial values, trained separately' in o['labels']['key_label'], True)
eq('reference label: F clearly better than K_ms; H3 = H1 + H2 noted', 'F (spike keys from the hippocampus) is clearly better than K_ms'
   in o['labels']['reference_label'] and 'H3 = H1 + H2' in o['labels']['reference_label'], True)
eq('H3 = H1 + H2 per seed (exact)', [Fraction(x) for x in C['H3']['d_exact']],
   [Fraction(a) + Fraction(b) for a, b in zip(C['H1']['d_exact'], C['H2']['d_exact'])])
eq('report only: 12 rows Km / Kms - Q0 / Q1 / Q2 / L / D / S', sorted(o['report_only']),
   sorted(f'{x} - {y}' for x in ('Km', 'Kms') for y in ('Q0', 'Q1', 'Q2', 'L', 'D', 'S')))
eq('report only: no verdict / bar / reading', all(not ({'accuracy_verdict', 'bar', 'bar_rev', 'reading'} & set(v))
   for v in list(o['report_only'].values()) + o['report_only_subsets']), True)
eq('Km - D mean (stored D counts)', round(o['report_only']['Km - D']['mean_d'], 6), round(100 * (sum(KMk) - sum(DK)) / 5 / 2264, 6))
eq('Kms - Q1 per seed (stored qa31 Q1 counts by seed)', [round(x, 9) for x in o['report_only']['Kms - Q1']['d']],
   [round(100 * (k - Q1K[s]) / 2264, 9) for s, k in zip(SEEDS, KMSk)])
eq('Kms - Q1 signs by seed', (o['report_only']['Kms - Q1']['pos'], o['report_only']['Kms - Q1']['neg']),
   (sum(k > Q1K[s] for s, k in zip(SEEDS, KMSk)), sum(k < Q1K[s] for s, k in zip(SEEDS, KMSk))))
eq('cells: F, Km, Kms + stored Q0 / Q1 / Q2 / L / D / S', sorted(o['cells']), sorted(['F', 'Km', 'Kms', 'Q0', 'Q1', 'Q2', 'L', 'D', 'S']))
eq('F cell = stored qa30 F accuracy', round(o['cells']['F']['acc'], 4), round(100 * sum(FK.values()) / 5 / 2264, 4))
eq('F attention (stored qa30 decision, report only)', o['cells']['F']['attn_uJ_aux'], 0.7238832)
eq('Km attention MACs as run / once (report only)', (o['cells']['Km']['attn_uJ_aux'], o['cells']['Km']['attn_uJ_once_aux']), (23.732, 6.068))
eq('attention-inclusive ratio Km as run = (222.99756 + 23.732) / (F mean + 0.7238832)', round(o['attention_inclusive_ratio']['Km']['as_run'], 9),
   round((EDEF + 23.732) / (FMEAN + 0.7238832), 9))
eq('Kms has no once value (its key spikes differ between steps)', (o['cells']['Kms']['attn_uJ_once_aux'], o['attention_inclusive_ratio']['Kms']['once']),
   (None, None))
eq('flags none', o['flags'], [])

# ---------------------------------------------------------------------------------------- 2. artifact fail-closed
RAW = os.path.join(W, 'raw.txt')
LR = os.path.join(W, 'log', 'flif-v1-shd-qa32')
rd = lambda c, s: os.path.join(LR, 'SHD', '261224', BASE_PARENT.format(c=c, s=s), BASE_DIR[c].format(s=s))
KD, KSD = rd('Km', '42'), rd('Kms', '42')
l1 = [x for x in open(RAW) if ' cond=Km pe=0 seed=42 ' in x][0]


def rew(fn):
    """apply fn to a file, then re-write the weight list (so that the artifact check, not the list, is what is tested)"""
    def f(p):
        fn(p)
        write_weights(W)
    return f


with mutate(RAW, edit_text(l1, l1.replace(KD, KSD))):
    judge(W, expect_stop='differ from the registered ones', name='Km row pointing at the Kms folder')
CK = lambda **kw: rew(lambda p: torch.save(dict(config('Km', '42', 40, 700, KD), **kw), p))
WL = os.path.join(W, 'weights.sha256')
with mutate(WL, lambda p: None):
    with mutate(os.path.join(KD, 'model_state', 'config.pt'), CK(neo_key_mem='lif')):
        judge(W, expect_stop='neo_key_mem', name='Km config with the Kms key')
    with mutate(os.path.join(KD, 'model_state', 'config.pt'), CK(neo_key_mem='none')):
        judge(W, expect_stop='neo_key_mem', name='Km config with no key change (an F run in the Km folder)')
    with mutate(os.path.join(KD, 'model_state', 'config.pt'), rew(lambda p: torch.save(
            {k: v for k, v in config('Km', '42', 40, 700, KD).items() if k != 'neo_key_mem'}, p))):
        judge(W, expect_stop='neo_key_mem', name='config without neo_key_mem')
    with mutate(os.path.join(KD, 'model_state', 'config.pt'), CK(neo_qform='soma_proj')):
        judge(W, expect_stop='neo_qform', name='config with a qa31 query readout')
    with mutate(os.path.join(KD, 'model_state', 'config.pt'), CK(neo_linrec=0)):
        judge(W, expect_stop='neo_linrec', name='config linrec off')
    for k_, v_ in (('pop_taus', '2,8,16,32'), ('neo_reset', 'zero'), ('num_layers', 2), ('head_pool', 'max'), ('time_steps', 8),
                   ('neo_key_neo', 1), ('neo_mcal', 1)):
        with mutate(os.path.join(KD, 'model_state', 'config.pt'), CK(**{k_: v_})):
            judge(W, expect_stop=k_, name=f'config {k_} changed')
    with mutate(os.path.join(KD, 'model_state', 'config.pt'), CK(best_val_acc=0.5)):
        judge(W, expect_stop='best_val_acc', name='config best_val_acc != the row')
    with mutate(os.path.join(KD, 'model_state', 'config.pt'), CK(extra_key=1)):
        judge(W, expect_stop='<keys>', name='config with an extra key')
    with mutate(os.path.join(KD, 'model_state', 'config.pt'), CK(num_heads=8.0)):
        judge(W, expect_stop='num_heads', name='config num_heads 8.0 (type)')
    with mutate(os.path.join(KD, 'model_state', 'config.pt'), CK(save_log_path='/elsewhere/log')):
        judge(W, expect_stop='save_log_path', name='config save path elsewhere')
    with mutate(os.path.join(KD, 'model_state', 'checkpoint.pth'), rew(lambda p: torch.save({'x': torch.zeros(1)}, p))):
        judge(W, expect_stop='not the registered Km model', name='checkpoint of another model')
    with mutate(os.path.join(KD, 'model_state', 'checkpoint.pth'),
                rew(lambda p: torch.save(state('42', {'data_block.0.ssa.q_linear.weight': torch.ones(128, 128)}), p))):
        judge(W, expect_stop='not the registered Km model', name='Km folder holding a Q0 checkpoint (q_linear)')
    J_SIG = dict(J.KEYSIG)
    J.KEYSIG['Km'] = sig(state('42', {'data_block.0.ssa.q_lif.neuron.tau': torch.tensor([2.0])}))
    with mutate(os.path.join(rd('Km', '1024'), 'model_state', 'checkpoint.pth'),      # the first run the judge reads
                rew(lambda p: torch.save(state('42', {'data_block.0.ssa.q_lif.neuron.tau': torch.tensor([2.0])}), p))):
        judge(W, expect_stop="query tensors are not F's", name='a query-LIF tensor (the signature alone would pass)')
    J.KEYSIG.update(J_SIG)
    with mutate(os.path.join(KSD, 'model_state', 'best+model.pt'), rew(lambda p: torch.save({}, p))):
        judge(W, expect_stop='best+model.pt is not a state dict', name='empty best+model.pt')

    def nan_w(p):
        w = state('42'); w['head.weight'][0, 0] = float('nan'); torch.save(w, p); write_weights(W)
    with mutate(os.path.join(KD, 'model_state', 'checkpoint.pth'), nan_w):
        judge(W, expect_stop='non-finite', name='NaN in the head')
dgk, dgs = os.path.join(KD, 'log', 'diag.csv'), os.path.join(KSD, 'log', 'diag.csv')
with mutate(dgk, lambda p: open(p, 'w').write(open(p + '.keep').read().replace('fr:time_block.Mem.1.lif.neuron,', 'fr:time_block.Mem.1.lif.neuron,'
                                                                                + KLC + ',', 1))):
    judge(W, expect_stop='diag.csv columns differ', name='Km diag with a key-LIF column (its key LIF must not run)')
with mutate(dgs, lambda p: open(p, 'w').write(open(p + '.keep').read().replace(',' + KLC, ',fr:other'))):
    judge(W, expect_stop='diag.csv columns differ', name='Kms diag without the key-LIF column')
with mutate(dgs, lambda p: open(p, 'w').write(open(p + '.keep').read().replace(',fr:data_block.0.ssa.v_lif.neuron', ',' + KLC))):
    judge(W, expect_stop='repeats a column', name='Kms diag with the key-LIF column twice')


def fire12(p):
    L_ = open(p + '.keep').read().split('\n'); h = L_[0].split(','); i = h.index(KLC)
    for j in range(1, len(L_)):
        if L_[j]:
            r = L_[j].split(','); r[i] = '1.2'; L_[j] = ','.join(r)
    open(p, 'w').write('\n'.join(L_))


with mutate(dgs, fire12):
    judge(W, expect_stop='outside [0, 1]', name='Kms key firing 1.2')


def val_off(p):
    L_ = open(p + '.keep').read().split('\n'); r = L_[11].split(','); r[-1] = '0.999'; L_[11] = ','.join(r)
    open(p, 'w').write('\n'.join(L_))


with mutate(dgk, val_off):
    judge(W, expect_stop='differs from best_log_0.csv', name='diag validation accuracy != the epoch log')
nek, nes = os.path.join(KD, 'log', 'neuron_energy.csv'), os.path.join(KSD, 'log', 'neuron_energy.csv')
with mutate(nek, lambda p: open(p, 'a').write(f'{KL},lif,hippo,4,12800.0,0.1,0.1,1.0,6e-07,6e-07,6e-07\n')):
    judge(W, expect_stop='neuron_energy.csv modules', name='Km neuron energy with a key-LIF row')
with mutate(nes, lambda p: open(p, 'w').write(''.join(x for x in open(p + '.keep') if not x.startswith(KL + ',')))):
    judge(W, expect_stop='neuron_energy.csv modules', name='Kms neuron energy without the key-LIF row')
with mutate(nes, edit_text(f'{KL},lif,hippo,4,12800.0,0.1,0.1', f'{KL},lif,hippo,4,12800.0,1.5,0.1')):
    judge(W, expect_stop='outside [0, 1]', name='Kms key test firing 1.5')
aok, aos = os.path.join(KD, 'log', 'attn_ops.csv'), os.path.join(KSD, 'log', 'attn_ops.csv')
with mutate(aok, edit_text('23.732000', '23.800000')):
    judge(W, expect_stop='K_m values', name='Km attention uJ != 4.6 pJ x MAC + 0.9 pJ x adds')
with mutate(aok, edit_text('5120000.000000,1280000.000000,200000.000000,23.732000', '5000000.000000,1280000.000000,200000.000000,23.180000')):
    judge(W, expect_stop='K_m values', name='Km MACs as run != T_h x once')
with mutate(aok, edit_text('5120000.000000,1280000.000000,200000.000000,23.732000,6.068000',
                           '5200000.000000,1300000.000000,200000.000000,24.100000,6.160000')):
    judge(W, expect_stop='K_m values', name='Km MACs above T_h heads N^2 d')
with mutate(aok, edit_text('n,qk_mac_per_sample', 'n,qk_adds_per_sample')):
    judge(W, expect_stop='attn_ops.csv columns differ', name='Km attention header with additions (binary-key counter)')
with mutate(aos, edit_text('0.630000', '0.700000')):
    judge(W, expect_stop='Kms values', name='Kms attn_uJ != 0.9 pJ x adds')
with mutate(aos, edit_text('n,qk_adds_per_sample,av_adds_per_sample,attn_uJ',
                           'n,qk_mac_per_sample,qk_mac_once_per_sample,av_adds_per_sample,attn_uJ,attn_uJ_once')):
    judge(W, expect_stop='attn_ops.csv columns differ', name='Kms attention header of the graded counter')
tp = os.path.join(KD, 'log', 'test_probs.npz')


def flip_one(p):
    q = dict(np.load(p)); P = q['P'].copy(); i = int(np.where(P.argmax(1) == YTE)[0][0]); P[i] = 0.01; P[i, (YTE[i] + 1) % 20] = 0.81
    q['P'] = P; np.savez(p, **q)


with mutate(tp, flip_one):
    judge(W, expect_stop='counts', name='probabilities give another count')
bl = os.path.join(KD, 'log', 'best_log_0.csv')
with mutate(bl, lambda p: open(p, 'w').writelines(open(p + '.keep').readlines()[:-1])):
    judge(W, expect_stop='best_log_0.csv has 49 rows', name='49 epochs')
fr = os.path.join(KD, 'log', 'final+result.csv')
with mutate(fr, edit_text(',9,5.1', ',10,5.1')):
    judge(W, expect_stop='final+result.csv differs', name='final+result spiking layers mismatch')
with mutate(fr, edit_text(',kappa', ',n')):
    judge(W, expect_stop='final+result.csv repeats a column', name='final+result repeated column')
# weight list (the driver's record right after stage 2)
with mutate(WL, lambda p: open(p, 'w').writelines(open(p + '.keep').readlines()[1:])):
    judge(W, expect_stop='weight list: 43 files', name='weight list with a file missing')
with mutate(WL, lambda p: open(p, 'w').writelines(open(p + '.keep').readlines() + [open(p + '.keep').readlines()[0]])):
    judge(W, expect_stop='listed twice', name='weight list with a line twice')
with mutate(WL, lambda p: open(p, 'w').write(open(p + '.keep').read().replace('  ', ' ', 1))):
    judge(W, expect_stop='not "<sha256>  <path>"', name='weight list line format')
ckp = os.path.join(KSD, 'model_state', 'checkpoint.pth')
RHK = os.path.join(KSD, 'log', 'run_hashes.sha256')
with mutate(ckp, lambda p: torch.save(state('7'), p)):                  # same signature, other values
    judge(W, expect_stop='files changed since the run recorded them', name='a checkpoint changed after the run recorded it')
    with mutate(RHK, lambda p: write_hashes(KSD)):                      # the run record re-written too: the weight list still catches it
        judge(W, expect_stop='weight files changed', name='a checkpoint and its run record changed after the weight list')
with mutate(RHK, lambda p: os.remove(p)):
    judge(W, expect_stop='run_hashes.sha256 missing', name='no run hash record')
with mutate(RHK, lambda p: open(p, 'w').writelines(open(p + '.keep').readlines()[::-1])):
    judge(W, expect_stop='want the registered 12 files in order', name='run hash record in another order')
with mutate(os.path.join(KSD, 'logargs.txt'), lambda p: open(p, 'a').write('x\n')):
    judge(W, expect_stop='files changed since the run recorded them', name='logargs.txt changed after the run')
with mutate(WL, lambda p: None):
    with mutate(os.path.join(KD, 'model_state', 'checkpoint.pth'), rew(lambda p: torch.save(
            state('42', {'data_block.0.ssa.k_lif.neuron.b': torch.ones(4) * 2}), p))):
        judge(W, expect_stop='not the fixed values', name='key-LIF threshold buffer b 2 (same signature)')
with mutate(aos, edit_text('500000.000000,200000.000000,0.630000', '0.000000,200000.000000,0.180000')):
    judge(W, expect_stop='Kms values', name='Kms q k^T 0 with A v > 0 (impossible without the bias)')
with mutate(nes, edit_text(f'{KL},lif,hippo,4,12800.0,0.1,0.1', f'{KL},lif,hippo,4,12800.0,0.05,0.05')):
    judge(W, expect_stop='Kms values', name='Kms q k^T adds above N x the non-zero keys (key firing 0.05)')
with mutate(nek, edit_text('data_block.0.ssa.v_lif.neuron,lif,hippo,4,12800.0,0.12,0.12', 'data_block.0.ssa.v_lif.neuron,lif,hippo,4,12800.0,0.03,0.03')):
    judge(W, expect_stop='K_m values', name='Km A v adds above N x the non-zero values (value firing 0.03)')
with mutate(fr, edit_text(',9,5.1', ',9,nan')):
    judge(W, expect_stop='not finite', name='final+result kappa NaN')
EXTRA = os.path.join(LR, 'SHD', 'stray.pt')
torch.save({}, EXTRA)
judge(W, expect_stop='only on disk', name='a weight file not in the list')
os.remove(EXTRA)
judge(W, weights=os.path.join(W, 'nolist'), expect_stop='weight list', name='no weight list')
GD = os.path.join(TMP, 'elsewhere', 'SHD', '261224', 'p', 'b'); os.makedirs(GD)
GX = os.path.join(TMP, 'gate_elsewhere.txt'); open(GX, 'w').write(gl('F', sha=SHA, gdir=GD))
judge(W, gate_raw=GX, expect_stop='is not gate_log_root/SHD', name='gate run folder outside the gate suite')
with mutate(MINI, lambda p: np.savez(p, y_test=YTE, spk_test=KTE, extra=np.zeros(1))):
    judge(W, expect_stop='sha256 differs', name='npz hash')
judge(W, extra=['--npz', ''], expect_stop='needs --npz', name='registered reading without npz')
STO = os.path.join(TMP, 'stored_raw.txt')
open(STO, 'w').write(open(J.STORED_RAW).read().replace(' time_s=', ' time_s=1', 1))
judge(W, extra=['--stored', STO], expect_stop='stored rows', name='stored qa30 rows changed (file hash)')
STO31 = os.path.join(TMP, 'stored31_raw.txt')
open(STO31, 'w').write(open(J.STORED31_RAW).read().replace(' time_s=', ' time_s=1', 1))
judge(W, extra=['--stored31', STO31], expect_stop='stored qa31 rows', name='stored qa31 rows changed (file hash)')
SDEC = os.path.join(TMP, 'stored_dec.json')
open(SDEC, 'w').write(open(J.STORED_DEC).read().replace('0.7238832', '0.7238833', 1))
judge(W, extra=['--stored_dec', SDEC], expect_stop='stored qa30 decision', name='stored qa30 decision changed (file hash)')
judge(W, gate_raw='', expect_stop='--gate_raw', name='registered reading without the gate')
GBAD = os.path.join(TMP, 'gate_bad.txt')
open(GBAD, 'w').write(open(os.path.join(W, 'gate_raw.txt')).read().replace(' macro_f1=0.286096 ', ' macro_f1=0.286097 '))
judge(W, gate_raw=GBAD, expect_stop='gate mismatch', name='registered reading with a failed gate')
GSHA = os.path.join(TMP, 'gate_sha.txt'); open(GSHA, 'w').write(open(os.path.join(W, 'gate_raw.txt')).read().replace(f' sha={SHA} ', ' sha=fed4321 '))
judge(W, gate_raw=GSHA, expect_stop='want the registered', name='registered reading with a gate of another commit')
o = judge(W, rows_only=True, name='rows only')
eq('rows-only is not a registered reading', (o['registered_reading'], o['registration']['registered'], o['registration']['gate_passed']),
   (False, False, False))

# --------------------------------------------------------------- 3. labels, activity, bars (full path: the activity needs diag.csv)
o = judge(build({'Km': ks([12] * 5), 'Kms': ks([0] * 5)}, os.path.join(TMP, 'h1worse')), name='H1 worse')
eq('H1 F - Km -12 counts: worse / reversed -> cost label not supported (accuracy), cost part named',
   (o['readings']['H1'], o['cost']['result'], o['cost']['cost_part']), ('reversed', 'not supported (accuracy)', 'F cheaper'))
eq('not-supported label names K_m as clearly more accurate', 'K_m (graded keys from the Neocortex membrane) is clearly more accurate than F'
   in o['labels']['cost_label'], True)
o = judge(build(SPEC, os.path.join(TMP, 'dear'), over={'Km': {'ac': 120., 'mac': 20.}}), name='F not cheaper, MAC count off')
eq('Km MAC 20 (not the registered 47.0886): cost part withheld (MAC count), accuracy part kept', (o['cost']['result'], o['cost']['accuracy_part'],
   o['cost']['cost_part'], o['cost']['mac_ok']), ('withheld (MAC count)', 'no clear accuracy loss', 'MAC count differs from the registered one', False))
eq('H1 +3 counts with F dearer (F / Km 1.08): bar A pass still (<= 1.5) -> bar only', o['readings']['H1'], 'bar only')
o = judge(build(SPEC, os.path.join(TMP, 'mac1'), over={'Km': {'ac': 7.1, 'mac': 47.0887}}), name='MAC one digit off')
eq('Km MAC 47.0887 in every seed: withheld (MAC count), flagged', (o['cost']['result'], any('MAC count' in f for f in o['flags'])),
   ('withheld (MAC count)', True))
h1x = dict(accuracy_verdict='no clear difference', _ex=Fraction(11, 10), _up=[Fraction(12, 10), Fraction(105, 100)], mean_d=0.1, pos=3, neg=2,
           bar='below', bar_rev='below', energy_x=1.1)
eq('cost label unit: F / K_m 1.1 at the ratio and both corners -> not supported (cost)', J.cost_label(h1x)['result'], 'not supported (cost)')
eq('cost label unit: a ratio exactly 1 at the ratio -> within the rounding (exact: not < 1)', J.cost_label(dict(h1x, _ex=Fraction(1),
   _up=[Fraction(1), Fraction(99, 100)]))['result'], 'withheld (cost)')
MR = dict(J.MAC_REG); J.MAC_REG['Km'] = '45.5270'
o = judge(build(SPEC, os.path.join(TMP, 'equal'), over={'Km': {'copy_f': True}}), name='equal energy')
J.MAC_REG.update(MR)
eq('Km energy = F energy seed by seed: ratio 1 crosses 1 within the rounding -> withheld (cost)',
   (o['cost']['result'], o['cost']['cost_part'], o['comparisons']['H1']['energy_x'], o['comparisons']['H1']['energy_x_exact']),
   ('withheld (cost)', 'within the energy rounding', 1.0, '1'))
eq('withheld cost flagged', any('H1 cost label' in f for f in o['flags']), True)
o = judge(build({'Km': ks([-12] * 5), 'Kms': ks([0] * 5)}, os.path.join(TMP, 'h1better')), name='H1 better')
eq('H1 F - Km +12: better / shown and F cheaper -> supported', (o['readings']['H1'], o['cost']['result']), ('shown', 'supported'))
o = judge(build({'Km': ks([2, 2, 2, -1, -1]), 'Kms': ks([0] * 5)}, os.path.join(TMP, 'h1three')), name='H1 3 / 5')
eq('H1 F - Km -2 / -2 / -2 / +1 / +1 counts (mean -0.035 %p): no clear difference, below both bars -> not shown; supported (not worse)',
   (o['readings']['H1'], o['cost']['result']), ('not shown', 'supported'))
o = judge(build({'Km': ks([3] * 5), 'Kms': ks([0] * 5)}, os.path.join(TMP, 'h1revbar')), name='H1 reverse bar')
eq('H1 F - Km -3 counts: no clear difference, reverse bar B pass (Km / F 1.03 <= 1.5) -> still supported (not worse)',
   (o['readings']['H1'], o['cost']['result']), ('reverse bar only', 'supported'))
eq('supported with a reverse bar: the label names it (Codex BQ P2-2)', 'K_m passed the reverse adoption bar B' in o['labels']['cost_label']
   and 'F higher in 0, lower in 5 of 5 seeds' in o['labels']['cost_label'], True)
o = judge(build(SPEC, os.path.join(TMP, 'silent'), over={'Kms': {'kfire': {'7': 0.0005}}}), name='Kms low activity in one seed')
eq('K_ms activity: low activity (0.0005 < 0.001 in seed 7)', o['kms_activity']['result'], 'low activity')
eq('key and reference labels withheld, numbers stand; H1 label unchanged', (o['labels']['key_label'][:17], o['labels']['reference_label'][:17],
   o['readings']['H2'], o['readings']['H3'], o['cost']['result']), ('H2 label withheld', 'H3 label withheld', 'shown', 'shown', 'supported'))
o = judge(build(SPEC, os.path.join(TMP, 'edge'), over={'Kms': {'kfire': {'7': 0.001}}}), name='Kms firing exactly at the threshold')
eq('K_ms activity pass at 0.001', o['kms_activity']['result'], 'pass')
o = judge(build(SPEC, os.path.join(TMP, 'allsilent'), over={'Kms': {'kfire': 0.0, 'ktest': 0.0, 'attn': ('0.000000', '0.000000', '0.000000')}}),
          name='Kms keys completely silent (zero q k^T and A v adds)')
eq('full key silence: H1 read, H2 / H3 labels withheld, zero adds flagged 5x', (o is not None and o['cost']['result'],
   o and o['kms_activity']['result'], o and sum('attention adds' in f for f in o['flags'])), ('supported', 'low activity', 5))
SP2 = {'Km': ks([-3] * 5), 'Kms': ks([9] * 5)}
o = judge(build(SP2, os.path.join(TMP, 'rev')), name='H2 / H3 reversed')
eq('H2 Km - Kms -12: reversed, spike key clearly better', (o['readings']['H2'],
   'passing the membrane key current through the key LIF (K_ms) is clearly better than the graded key (K_m)' in o['labels']['key_label']), ('reversed', True))
eq('H3 F - Kms -9 counts (-0.398): no clear difference, reverse bar B (Kms / F 1.03) -> reverse bar only, label kept',
   (o['readings']['H3'], 'no clear difference between F and K_ms' in o['labels']['reference_label']), ('reverse bar only', True))
o = judge(build({'Km': ks([-3] * 5), 'Kms': ks([-3] * 5)}, os.path.join(TMP, 'bar15'), over={'Km': {'ac': 120., 'mac': 20.},
          'Kms': {'ac': 180., 'mac': 30.}}), name='H2 bar B 1.5')
eq('H2 0 counts: not shown (mean 0 below both bars)', o['readings']['H2'], 'not shown')
o = judge(build({'Km': ks([0] * 5), 'Kms': ks([-3] * 5)}, os.path.join(TMP, 'bar15a'), over={'Km': {'ac': 180., 'mac': 30.},
          'Kms': {'ac': 120., 'mac': 20.}}), name='H2 bar A 1.5')
eq('H2 +3 counts at energy exactly 1.5x: bar A withheld -> bar withheld, verdict kept',
   (o['comparisons']['H2']['bar'], o['readings']['H2'], o['verdicts']['H2']), ('withheld', 'bar withheld', 'no clear difference'))
eq('bar-withheld key label keeps the verdict', 'no clear difference between the graded membrane key (K_m) and the same key current through the key LIF (K_ms)' in o['labels']['key_label']
   and 'bar reading withheld; the accuracy verdict stands' in o['labels']['key_label'], True)


# -------------------------------------------------------------------------- 4. row fail-closed (rows only; consistent fixture)
def rows(spec, over=None):
    out = []
    for c, kk in spec.items():
        for s, k in zip(SEEDS, kk):
            out.append(line(row_vals(c, s, k, **dict((over or {}).get(c, {})))[0]))
    return out


def run_rows(lines, name, expect_stop=None, sha=SHA):
    w = tempfile.mkdtemp(dir=TMP)
    open(os.path.join(w, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    return judge(w, sha=sha, rows_only=True, expect_stop=expect_stop, name=name)


good = rows(SPEC)
o = run_rows(good, 'consistent fixture')
eq('consistent fixture passes', o is not None, True)
last = row_vals('Kms', '1024', SPEC['Kms'][-1])[0]


def withL(**kw):
    return good[:-1] + [line(dict(last, **kw))]


run_rows(good[:-1], '(Kms, seed 1024) missing', expect_stop='(Kms, seed 1024) missing')
run_rows(good + [good[0]], 'duplicate', expect_stop='duplicate')
run_rows(good + ['SKIP(rc=1, no result) cond=Km pe=0 seed=42'], 'skip line', expect_stop='not a RESULT line')
run_rows(good + [''], 'empty line', expect_stop='empty line')
run_rows(good, 'other sha', expect_stop='sha', sha='def5678')
run_rows(withL(sha='def5678'), 'two shas', expect_stop='sha')
run_rows(withL(epochs_run='49'), 'early stop', expect_stop='epochs_run=49')
run_rows(withL(acc='0.883400'), 'not a count ratio', expect_stop='count ratio')
run_rows(withL(params='390145'), 'params', expect_stop='params')
run_rows(withL(n_spiking_layers='9'), 'Kms layers 9 (want 10)', expect_stop='n_spiking_layers=9')
kmr = row_vals('Km', '42', SPEC['Km'][0])[0]
run_rows([line(dict(kmr, n_spiking_layers='10'))] + good[1:], 'Km layers 10 (want 9: its key LIF never runs)', expect_stop='n_spiking_layers=10')
run_rows(withL(syn_energy_uJ='223.100000'), 'syn energy != AC / MAC', expect_stop='syn_energy_uJ')
run_rows(good + [line(dict(kmr, cond='F', n_spiking_layers='10'))], 'a stored condition (F) in the new file', expect_stop='not registered in this file')
run_rows(good + [line(dict(kmr, cond='Q1', n_spiking_layers='10', params='455680', params_used='366080', params_M='0.455680'))],
         'a qa31 condition (Q1) in the new file', expect_stop='not registered in this file')
run_rows(good[:-1] + [line(last).replace('cond=Kms', 'cond=Kmx')], 'cond Kmx', expect_stop='unexpected condition')
run_rows(good[:-1] + [line(last).replace(' pe=0 ', ' pe=1 ')], 'pe 1', expect_stop='pe=1')


# --------------------------------------------------------------------------------------------------------- 5. gate and precheck
def gate(lines, name, expect_stop=None, sha='6dd0070fc', ref_path=REF, glr=None):
    w = tempfile.mkdtemp(dir=TMP)
    open(os.path.join(w, 'g.txt'), 'w').write(''.join(lines))
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            out = J.main(['--gate', '--raw', os.path.join(w, 'g.txt'), '--ref', ref_path, '--sha', sha] + (['--gate_log_root', glr] if glr else []))
    except J.Stop as e:
        ok = expect_stop is not None and expect_stop in str(e)
        (PASS if ok else FAIL).append(f'gate {name}: stop "{e}"' + ('' if ok else f' (want {expect_stop!r})'))
        return None
    (PASS if expect_stop is None else FAIL).append(f'gate {name}: ' + ('pass' if expect_stop is None else f'no stop (want {expect_stop!r})'))
    return out


o = gate([gl('F')], 'F only')
gate([], 'no gate row', expect_stop='gate rows')
eq('gate fields compared', o and o['fields'], 35)
gate([gl('F'), gl('D')], 'F and D (D refused by its parameter count first)', expect_stop='params 192256')
gate([gl('D')], 'D only', expect_stop='params 192256')
gate([gl('F', pe='pe=1')], 'F pe1', expect_stop='pe=1')
gate([gl('F'), gl('F')], 'duplicate F', expect_stop='duplicate')
gate([gl('F'), 'SKIP(rc=1)\n'], 'skip line', expect_stop='not a RESULT line')
gate([gl('F')], 'other registered sha', sha='1234567', expect_stop='want the registered 1234567')
gate([gl('F').replace(' macro_f1=0.286096 ', ' macro_f1=0.286097 ')], 'macro-F1 one digit off', expect_stop='gate mismatch')
gate([gl('F').replace(' epochs=1 epochs_run=1 ', ' epochs=50 epochs_run=50 ')], '50 epochs', expect_stop='epochs=50')
gate([gl('F').replace(' n_spiking_layers=10 ', ' n_spiking_layers=9 ')], 'F gate with 9 layers', expect_stop='n_spiking_layers=9')
bad_ref = os.path.join(TMP, 'ref_bad.txt'); open(bad_ref, 'w').write(open(REF).read().replace('acc=0.339664', 'acc=0.340106'))
gate([gl('F')], 'changed reference', ref_path=bad_ref, expect_stop='gate reference')
# the gate run folder (Codex BQ P1-4; the driver gives --gate_log_root)
GLR = os.path.join(W, 'log', 'flif-v1-shd-qa32-gate')
GROW = open(os.path.join(W, 'gate_raw.txt')).read()
GDIR = os.path.join(GLR, 'SHD', '261224', GPAR, GBASE)
o = gate([GROW], 'gate with its run folder', sha=SHA, glr=GLR)
eq('gate run folder checked: 12 recorded files', o and o['artifacts']['files'], 12)
gate([GROW], 'gate log root not the gate suite', sha=SHA, glr=os.path.join(W, 'log', 'flif-v1-shd-qa32'), expect_stop='is not the gate suite')
with mutate(os.path.join(GDIR, 'model_state', 'config.pt'), lambda p: torch.save(gate_cfg(GDIR, neo_key_mem='graded'), p)):
    gate([GROW], 'gate folder holding a Km config', sha=SHA, glr=GLR, expect_stop='config.pt differs from the registered gate run')
with mutate(os.path.join(GDIR, 'model_state', 'config.pt'), lambda p: torch.save(gate_cfg(GDIR, epoch=50), p)):
    gate([GROW], 'gate config with 50 epochs', sha=SHA, glr=GLR, expect_stop='config.pt differs from the registered gate run')
with mutate(os.path.join(GDIR, 'model_state', 'checkpoint.pth'), lambda p: torch.save({'x': torch.zeros(1)}, p)):
    gate([GROW], 'gate checkpoint of another model', sha=SHA, glr=GLR, expect_stop='not the registered F model')
with mutate(os.path.join(GDIR, 'logargs.txt'), lambda p: open(p, 'a').write('x\n')):
    gate([GROW], 'gate file changed after its run record', sha=SHA, glr=GLR, expect_stop='files changed since the run recorded them')
with mutate(os.path.join(GDIR, 'log', 'run_hashes.sha256'), lambda p: os.remove(p)):
    gate([GROW], 'gate without its run record', sha=SHA, glr=GLR, expect_stop='run_hashes.sha256 missing')
GD2 = os.path.join(GLR, 'SHD', '261224', 'gparent', 'gbase'); os.makedirs(GD2)
gate([GROW.replace(GDIR, GD2)], 'gate row pointing at another folder', sha=SHA, glr=GLR, expect_stop='differ from the registered F gate folder')
shutil.rmtree(os.path.join(GLR, 'SHD', '261224', 'gparent'))
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    o = J.main(['--precheck', '--sha', SHA, '--no-code-check'])
eq('precheck: the 30 stored qa30 rows + 15 qa31 rows', o, dict(stored=45))
eq('the manifest base = the hand-written registered subset (independent copy)', all(
   type(dec(MAN['base'][k])) is type(v) and dec(MAN['base'][k]) == v for k, v in config_hand('Km', '42', 0).items()
   if k not in ('seed', 'cond', 'neo_key_mem', 'model_params', 'model_params_used', 'best_epoch', 'best_val_acc')), True)
eq('manifest: 155 base keys, epoch 50, root_path dataset, neo_qform none, no neo_key_mem in the base',
   (len(MAN['base']), MAN['base']['epoch'], MAN['base']['root_path'], MAN['base']['neo_qform'], 'neo_key_mem' in MAN['base']),
   (155, 50, 'dataset', 'none', False))
q31 = json.load(open(os.path.join(HERE, 'qa31_shd_config_manifest.json')))['base']
eq('manifest base = the qa31 SHD manifest base + neo_qform none (every qa31 key, value and type)',
   set(MAN['base']) == set(q31) | {'neo_qform'} and all(type(MAN['base'][k]) is type(v) and MAN['base'][k] == v for k, v in q31.items()), True)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        J.main(['--precheck', '--sha', SHA, '--no-code-check', '--stored', STO])
    FAIL.append('precheck with a changed stored file: no stop')
except J.Stop as e:
    (PASS if 'stored rows' in str(e) else FAIL).append(f'precheck with a changed stored file: stop "{e}"')
eq('registered parameter counts = the smoke rows = F (independent copy)', all(J.PARAMS[c] == PAR[c] == J.PARAMS['F'] for c in PAR), True)
eq('registered folder names = the smoke folders (independent copy)', all(J.BASE[c] == BASE_DIR[c] for c in PAR), True)
eq('spiking-layer counts = the smoke rows', all(str(J.NLAYERS[c]) == NL[c] for c in NL), True)
eq('state-dict signature of Km / Kms = the smoke checkpoints = F (written out)', __import__('importlib').reload(J).KEYSIG,
   {'F': SMOKE_SIG, 'Km': SMOKE_SIG, 'Kms': SMOKE_SIG})
eq('attention headers = the smoke files', (J.AO_HEAD['Km'], J.AO_HEAD['Kms']), (AO['Km'][0], AO['Kms'][0]))
eq('neuron-energy modules = the smoke file (Km without the key LIF)', (J.ne_mods('Kms'), J.ne_mods('Km')), (NEM, [m for m in NEM if m != KL]))
# code-check rules on hand-made inputs (the git comparison itself runs at the registering commit only)
R_ = 'NSMT/nsmt_flif_v1/classification/'
eq('outside_change: registered training / non-training files and text results pass', J.outside_change(
   [R_ + 'layers.py', R_ + 'summarize_qa32_shd.py', R_ + 'results/flif-v1-shd-qa32/raw.txt', R_ + 'scripts/qa32_driver.sh']), [])
eq('outside_change: neurons.py (not registered in qa32), an executable under results, run_mitbih4.sh are outside',
   J.outside_change([R_ + 'neurons.py', R_ + 'results/x/run.py', R_ + 'scripts/run_mitbih4.sh', R_ + 'summarize_qa31_shd.py']),
   [R_ + 'neurons.py', R_ + 'results/x/run.py', R_ + 'scripts/run_mitbih4.sh', R_ + 'summarize_qa31_shd.py'])
eq('blob_problems: every file at its reviewed blob -> none', J.blob_problems(lambda f: J.TRAIN_BLOBS[f]), [])
eq('blob_problems: one file at another blob -> named', J.blob_problems(lambda f: 'x' if f.endswith('layers.py') else J.TRAIN_BLOBS[f]),
   [R_ + 'layers.py'])
eq('TRAIN_BLOBS filled (40-hex git blob ids)', all(len(v) == 40 and all(ch in '0123456789abcdef' for ch in v) for v in J.TRAIN_BLOBS.values()), True)

shutil.rmtree(TMP)
print('\n'.join(('FAIL ' + x) for x in FAIL))
if os.environ.get('QA32_VERBOSE'):
    print('\n'.join('PASS ' + x for x in PASS))
print(f'{len(PASS)} PASS, {len(FAIL)} FAIL')
sys.exit(1 if FAIL else 0)
