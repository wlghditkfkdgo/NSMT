"""MODI 2026-12-24 (qa35 / E37): tests of summarize_qa35_shd.py (adapted from test_summarize_qa32_shd.py) on synthetic S2 / S2q rows
and run folders (nothing trained) against the real committed qa30 rows (F / L / D / S) and qa31 rows (Q0 / Q1 / Q2), read through
--stored / --stored31 with the file hashes checked. The fixture is self-consistent: syn energy = 0.9 AC + 4.6 MAC of the printed op
counts, totals = syn + neuron energy, S2 has 10 spiking layers and S2q 11 (+ the query LIF), every accuracy / macro-F1 comes from the
predictions written to test_probs.npz, the folders, config.pt values and types are an independent hand copy of the runner's options,
the attention / diag / neuron_energy headers and module orders are the smoke files' (written out here). Expected verdicts, readings
and labels are written by hand from the rule (not computed with the judge's functions). The SHD test labels / speakers are read from
the local npz (read only) into a small npz whose hash replaces the registered one for these tests. The registered code check (git:
--sha = tag = HEAD, clean tree, code_same) is replaced by a stub for the registered-reading tests (labels are made only there);
--no-code-check readings are tested to give no label; the code-check rules are tested on hand-made path lists and blob tables, and
registered_code itself on a commit that is not the tag. Planted answers: G1 S2 - Q1, G2 S2 - F, G3 S2 - S2q gaps in exact counts, the
activity check at its bounds (0.001 / 0.5 pass, 0.0005 / 0.6 fail) with the labels it withholds, the MAC count fail-closed.
usage (classification folder): python test_summarize_qa35_shd.py    (TMPDIR decides where the temporary fixture goes)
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
import summarize_qa35_shd as J  # noqa: E402

SEEDS = ('42', '7', '2026', '123', '1024')
PAR = {'S2': (455680, 366080), 'S2q': (455680, 366080)}              # = Q1's (the smoke rows, written out here)
NL = {'S2': '10', 'S2q': '11'}
DD = {'S2': 'graded', 'S2q': 'lif'}
FK = dict(zip(SEEDS, (1894, 1893, 1915, 1744, 1696)))                # stored qa30 F correct counts (written out here)
DK = (1558, 1659, 1753, 1723, 1610)                                   # stored qa30 D correct counts
Q1K = dict(zip(SEEDS, (1872, 1876, 1897, 1851, 1864)))              # stored qa31 Q1 correct counts by seed 42 / 7 / 2026 / 123 / 1024
Q1E = dict(zip(SEEDS, ('246.105508', '246.141112', '246.424999', '246.046609', '246.194200')))   # stored qa31 Q1 syn energy
FE = dict(zip(SEEDS, ('216.491779', '216.376628', '216.486943', '216.132842', '215.779739')))   # stored qa30 F syn energy
N, NU, NS, NV = 2264, 1840, 381, 43
SHA = 'abc1234'
PASS, FAIL = [], []
TMP = tempfile.mkdtemp(prefix='qa35judge_')
z = np.load(os.path.join(HERE, 'dataset', 'shd', 'shd_bin10ms_1s.npz'))
YTE, KTE = np.asarray(z['y_test']), np.asarray(z['spk_test'])
MINI = os.path.join(TMP, 'mini.npz')
np.savez(MINI, y_test=YTE, spk_test=KTE)
J.NPZ_SHA = hashlib.sha256(open(MINI, 'rb').read()).hexdigest()
SUB = dict(unseen45=np.isin(KTE, (4, 5)), seen_train=~np.isin(KTE, (4, 5, 9)), val_spk=KTE == 9)
assert {k: int(v.sum()) for k, v in SUB.items()} == dict(unseen45=NU, seen_train=NS, val_spk=NV)
MACR = '52.2342'                                                      # the registered S2 / S2q MAC count (smoke rows, written out here)
EDEF = '246.667320'                                                   # default new-run energy 0.9 x 7.1 + 4.6 x 52.2342
SITES = ('encoding_neo.emb_lif', 'time_block.Mem.0.lif', 'time_block.Mem.1.lif')
QL = 'data_block.0.ssa.q_lif.neuron'
KL = 'data_block.0.ssa.k_lif.neuron'
KLC = 'fr:' + KL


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
BASE_DIR = {c: 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_' + t + '_nresms_nalif_psi0.5_nromemd_ts1_f0_wdx'
            for c, t in (('S2', 'ndg'), ('S2q', 'ndl'))}   # the smoke folders (written out here; no _nlr)
MAN = json.load(open(os.path.join(HERE, 'qa35_shd_config_manifest.json')))


def dec(v):
    return torch.device(v['__device__']) if isinstance(v, dict) and set(v) == {'__device__'} else v


def config(c, s, best, vbest=700, d=None):
    """a full config.pt: the manifest base + delta + run-specific keys of the run folder d; the hand-written subset must agree"""
    cfg = {k: dec(v) for k, v in MAN['base'].items()}
    cfg.update(seed=int(s), cond=c, neo_dend=DD[c], model_params=PAR[c][0], model_params_used=PAR[c][1], best_epoch=best,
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
                neo_mtq='none', neo_key_neo=0, neo_mcal=0, neo_qform='none', neo_key_mem='none', neo_dend=DD[c], neo_neuron='pop_lif',
                neo_where='both', pop_soma_init=0.5, hippo_xattn=True, hippo_xattn_mode='query', neo_grad=1.0, neo_res='ms',
                neo_readout='memd', neo_linrec=0, hippo_ssa=False)


def row_vals(c, s, k, ac=7.1, mac=52.2342, rho=0.015, best=40, vbest=700, root=None, syn=None):
    """values of one run; the default energy 0.9 x 7.1 + 4.6 x 52.2342 = 246.66732 uJ (the registered MAC count); syn: (AC, MAC, syn)
    strings to copy"""
    p, ku, ks, kv = preds(k)
    if syn:
        acs, macs, syns = syn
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


def state(s, c='F', extra=None, drop=()):
    """a small state dict: F's key-LIF buffers; S2 / S2q: the site tau buffers and q_linear; S2q: the query-LIF buffers"""
    w = {'head.weight': torch.ones(20, 128) * int(s), 'encoding.emb_bn.weight': torch.ones(128),
         'data_block.0.ssa.k_lif.neuron.tau': torch.tensor([2.0]), 'data_block.0.ssa.k_lif.neuron.b': torch.ones(4)}
    if c != 'F':
        w.update({f'{m}.tau': torch.tensor([4.0, 8.0, 16.0, 32.0]) for m in SITES})
        qw = torch.ones(128, 512, dtype=torch.float64)                # planted branch-block shares 0.4 / 0.3 / 0.2 / 0.1 (Codex BX-15)
        for j_, v_ in enumerate((0.4, 0.3, 0.2, 0.1)):
            qw[:, j_ * 128:(j_ + 1) * 128] = (v_ / (128 * 128)) ** 0.5
        w['data_block.0.ssa.q_linear.weight'] = qw.float()
    if c == 'S2q':
        w.update({'data_block.0.ssa.q_lif.neuron.tau': torch.tensor([2.0]), 'data_block.0.ssa.q_lif.neuron.b': torch.ones(4)})
    w.update(extra or {})
    for k in drop:
        w.pop(k)
    return w


def sig(sd):                                                         # hand copy of the signature formula
    return hashlib.sha256('\n'.join(k + ':' + str(tuple(v.shape)) + ':' + str(v.dtype) for k, v in sorted(sd.items())).encode()).hexdigest()


SMOKE_SIG = {'F': '5ef976a8229846ec49b7579af6c1c16d7c9cc859c1198df331800ba859010f1b',     # the qa30 F / smoke S2 / S2q checkpoints
             'S2': '7acb12f41c2126ce12f40d1928ff2a58914f22a846a0aad2e2a0c20123a55889',     # (written out here)
             'S2q': 'c9f34ded28b6054ce823d66e93477cd4416fb5c5827fb6470c263eab7c397f90'}
J.KEYSIG = {c: sig(state('42', c)) for c in ('F', 'S2', 'S2q')}
AOH = ['n', 'qk_adds_per_sample', 'av_adds_per_sample', 'attn_uJ']
AOV = ['500000.000000', '200000.000000', '0.630000']
NEMF = ['encoding.emb_lif.neuron', 'encoding_neo.emb_lif.neuron', KL, 'data_block.0.ssa.v_lif.neuron',
        'data_block.0.ssa.attn_lif.neuron', 'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron',
        'data_block.0.mlp.fc2.lif.neuron', 'time_block.Mem.0.lif.neuron', 'time_block.Mem.1.lif.neuron']   # the F gate file
NEMQ = ['encoding.emb_lif.neuron', 'encoding_neo.emb_lif', QL, KL, 'data_block.0.ssa.v_lif.neuron', 'data_block.0.ssa.attn_lif.neuron',
        'data_block.0.ssa.proj_linear.lif.neuron', 'data_block.0.mlp.fc1.lif.neuron', 'data_block.0.mlp.fc2.lif.neuron',
        'time_block.Mem.0.lif', 'time_block.Mem.1.lif']                # the S2q smoke file (S2: without the query LIF)
DIAGQ = (['epoch', 'fr:encoding.emb_lif.neuron', 'fr:encoding_neo.emb_lif', 'fr:time_block.Mem.0.lif', 'fr:time_block.Mem.1.lif', KLC,
          'fr:data_block.0.ssa.v_lif.neuron', 'fr:' + QL, 'fr:data_block.0.ssa.attn_lif.neuron', 'fr:data_block.0.ssa.proj_linear.lif.neuron',
          'fr:data_block.0.mlp.fc1.lif.neuron', 'fr:data_block.0.mlp.fc2.lif.neuron', 'silent:encoding_neo.emb_lif',
          'silent:time_block.Mem.0.lif', 'silent:time_block.Mem.1.lif']
         + [f'frk{k}:{m}' for m in SITES for k in range(4)]
         + ['q_norm', 'gnorm_neo', 'gnorm_hippo', 'gnorm_head', 'epoch_s', 'val_acc'])   # the S2q smoke header (S2: without the q_lif column)


def nem(c):
    return [m for m in NEMQ if m != QL or c == 'S2q']


def diagh(c):
    return [h for h in DIAGQ if h != 'fr:' + QL or c == 'S2q']


RHF = ('model_state/checkpoint.pth', 'model_state/best+model.pt', 'model_state/config.pt', 'logargs.txt', 'log/best_log_0.csv',
       'log/best_epoch.txt', 'log/diag.csv', 'log/final+result.csv', 'log/test_probs.npz', 'log/speaker_result.csv', 'log/attn_ops.csv',
       'log/neuron_energy.csv')                                       # train_shd_qa30.RUN_HASH_FILES (written out here)


def fsha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def write_hashes(rd):
    open(os.path.join(rd, 'log', 'run_hashes.sha256'), 'w').write(''.join(f'{fsha(os.path.join(rd, f))}  {f}\n' for f in RHF))


def write_run(d, p, best=40, vbest=700, site=0.012, qrho=0.07, ktest=0.12, frk=0.01, attn=None):
    """site: test firing of every soma-free site (float, or {module: value}); qrho: the S2q query LIF; frk: the diag per-branch rate"""
    rd = d['dir']; ms = os.path.join(rd, 'model_state'); lg = os.path.join(rd, 'log')
    os.makedirs(ms); os.makedirs(lg)
    c, s = d['cond'], d['seed']

    def rho_of(mm):
        return (site.get(mm, 0.012) if isinstance(site, dict) else site) if mm in SITES else qrho if mm == QL else ktest if mm == KL else 0.12
    hip = [rho_of(mm) for mm in nem(c) if mm not in SITES]           # the row's rho_neo / rho_hippo = the file's means (Codex BX-05)
    d['rho_neo'] = f'{sum(rho_of(mm) for mm in SITES) / 3:.6f}'
    d['rho_hippo'] = f'{sum(hip) / len(hip):.6f}'
    open(os.path.join(rd, 'logargs.txt'), 'w').write(f'cond {c} seed {s}\n')
    torch.save(config(c, s, best, vbest, rd), os.path.join(ms, 'config.pt'))
    torch.save(state(s, c), os.path.join(ms, 'checkpoint.pth')); torch.save(state(s, c), os.path.join(ms, 'best+model.pt'))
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
    with open(os.path.join(lg, 'attn_ops.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(AOH); wr.writerow([N] + list(attn or AOV))
    with open(os.path.join(lg, 'neuron_energy.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['module', 'kind', 'path', 'T', 'neurons_per_sample', 'rho', 'rho_syops', 'alpha', 'E_lif_J', 'E_fft_J', 'E_direct_J'])
        for mm in nem(c):
            r = rho_of(mm)
            wr.writerow([mm, 'lif'] + (['neo', 100, 512.0] if mm in SITES else ['hippo', 4, 12800.0]) + [r, r, 1.0, 6e-7, 6e-7, 6e-7])
    cols = diagh(c)[1:]
    with open(os.path.join(lg, 'diag.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['epoch'] + cols)
        for e in range(-1, 50):
            r = {k: '0.1' for k in cols if k.startswith('fr:')}
            r.update({k: '0.2' for k in cols if k.startswith('silent:')}, **{k: f'{frk * (int(k[3]) + 1):.6g}' for k in cols if k.startswith('frk')},
                     q_norm='3.0', gnorm_neo='nan' if e < 0 else '0.5', gnorm_hippo='nan' if e < 0 else '0.5',
                     gnorm_head='nan' if e < 0 else '0.5', epoch_s='' if e < 0 else '50.0', val_acc='' if e < 0 else f'{va[e] / 827:.6g}')
            wr.writerow([e] + [r[k] for k in cols])
    write_hashes(rd)


def build(spec, where, over=None, weights=True):
    """spec: cond -> 5 correct counts (S2 / S2q); over: cond -> dict of row_vals / write_run options (a per-seed dict for site / qrho).
    Writes raw.txt, the runs, a gate run folder (3 weight files) + gate raw, and the weight list (sha256sum format, absolute paths)."""
    root = os.path.join(where, 'log', 'flif-v1-shd-qa35'); os.makedirs(root)
    lines = []
    for c, ks_ in spec.items():
        for s, k in zip(SEEDS, ks_):
            o = dict((over or {}).get(c, {}))
            wr = {x: o.pop(x) for x in ('site', 'qrho', 'ktest', 'attn', 'frk') if x in o}
            for x in ('site', 'qrho'):
                if isinstance(wr.get(x), dict) and set(wr[x]) <= set(SEEDS):
                    wr[x] = wr[x].get(s, 0.012 if x == 'site' else 0.07)
            if isinstance(o.get('syn'), dict):
                o['syn'] = o['syn'][s]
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
    cfg.update(epoch=1, seed=42, cond='F', neo_dend='none', neo_linrec=1, model_params=390144, model_params_used=300544, best_epoch=0,
               best_val_acc=0.1, date='261224', save_result_path=gd, save_log_path=gd + '/log', save_model_state_path=gd + '/model_state')
    cfg.update(kw)
    return cfg


def write_gate(where):
    """the gate run folder (F seed 42, 1 epoch): its row is the committed smoke F row (gl('F')), files consistent with it"""
    gd = os.path.join(where, 'log', 'flif-v1-shd-qa35-gate', 'SHD', '261224', GPAR, GBASE)
    ms, lg = os.path.join(gd, 'model_state'), os.path.join(gd, 'log')
    os.makedirs(ms); os.makedirs(lg)
    g = dict(x.split('=', 1) for x in gl('F', sha=SHA, gdir=gd).split()[1:])
    open(os.path.join(gd, 'logargs.txt'), 'w').write('cond F seed 42\n')
    torch.save(gate_cfg(gd, best_val_acc=float(g['val_acc_best'])), os.path.join(ms, 'config.pt'))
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
    # Codex BX-13: test probabilities whose argmax gives the gate row's correct counts per subset (the first k of each subset right),
    # and a speaker_result.csv = the row (the gate's macro-F1 strings are compared with the committed smoke row, not recomputed)
    pg = (YTE + 1) % 20
    for m_, key, n_ in ((SUB['unseen45'], 'acc_unseen45', NU), (SUB['seen_train'], 'acc_seen_train', NS), (SUB['val_spk'], 'acc_val_spk', NV)):
        idx = np.where(m_)[0][:round(float(g[key]) * n_)]
        pg[idx] = YTE[idx]
    assert int((pg == YTE).sum()) == round(float(g['acc']) * N)
    np.savez(os.path.join(lg, 'test_probs.npz'), P=probs(pg), Y=YTE, units=np.arange(N))
    spg = dict(acc_all=g['acc'], macro_f1_all=g['macro_f1'], n_all=g['n'], acc_unseen45=g['acc_unseen45'], macro_f1_unseen45=g['macro_f1_unseen45'],
               n_unseen45=g['n_unseen45'], acc_seen_train=g['acc_seen_train'], macro_f1_seen_train='0.5', n_seen_train=g['n_seen_train'],
               acc_val_spk=g['acc_val_spk'], macro_f1_val_spk='0.5', n_val_spk=g['n_val_spk'])
    for k_ in range(12):
        mk = KTE == k_
        spg[f'acc_spk{k_}'] = f'{(pg[mk] == YTE[mk]).mean():.6f}'
    with open(os.path.join(lg, 'speaker_result.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(spg)); wr.writerow(list(spg.values()))
    with open(os.path.join(lg, 'attn_ops.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(AOH); wr.writerow([N] + AOV)
    with open(os.path.join(lg, 'neuron_energy.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['module', 'kind', 'path', 'T', 'neurons_per_sample', 'rho', 'rho_syops', 'alpha', 'E_lif_J', 'E_fft_J', 'E_direct_J'])
        for mm in NEMF:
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


REF = os.path.join(HERE, 'results', 'flif-v1-shd-qa30-smoke', 'raw.txt')
ref = {(x.split()[3], x.split()[4]): x for x in open(REF)}


def gl(cond, pe='pe=0', sha='6dd0070fc', gdir='/new/run'):
    t = ref[(f'cond={cond}', pe)].replace(' sha=6dd0070fc ', f' sha={sha} ')
    return t.replace(' time_s=', ' time_s=1').rsplit(' dir=', 1)[0] + f' dir={gdir}\n'



def write_weights(where, path=None):
    fs = []
    for r in (os.path.join(where, 'log', 'flif-v1-shd-qa35'), os.path.join(where, 'log', 'flif-v1-shd-qa35-gate')):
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
    argv += ['--rows-only'] if rows_only else ['--npz', MINI, '--log_root', os.path.join(where, 'log', 'flif-v1-shd-qa35'),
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


def ks(base, add):
    """correct counts base_s + add_s"""
    return [base[s] + a for s, a in zip(SEEDS, add)]


NOLAB = 'not a registered reading: no label'
FMEAN = sum(Fraction(x) for x in FE.values()) / 5
# hand-made gaps (1 count = 100 / 2264 = 0.0442 %p; 12 counts = 0.530 %p); default new-run energy 246.66732 uJ
S2k = ks(Q1K, [3] * 5)                             # G1 S2 - Q1 = +3 counts every seed: no clear difference, bar A (x1.002) -> bar only
S2qk = [k - 12 for k in S2k]                       # G3 S2 - S2q = +12 every seed: better / shown
SPEC = {'S2': S2k, 'S2q': S2qk}
G2D = [k - FK[s] for s, k in zip(SEEDS, S2k)]      # G2 S2 - F: -19 / -14 / -15 / +110 / +171 counts (2 of 5 positive)
assert G2D == [-19, -14, -15, 110, 171]

# ------------------------------------------------------------------------------------------------- 1. full path with artifacts
W = build(SPEC, os.path.join(TMP, 'base'))
o = judge(W, name='base full')
C, R, LB = o['comparisons'], o['readings'], o['labels']
eq('registered reading (code-check stub)', (o['registered_reading'], o['registration']['code_checked'][:6]), (True, '--sha '))
eq('registration record: gate re-checked with its folder, 10 rows, 10 run folders, 44 listed files', (o['registration']['gate_passed'],
   o['registration']['rows'], o['registration']['artifacts'], o['registration']['gate']['fields'], o['registration']['gate']['artifacts']['files'],
   o['registration']['weights']['files']), (True, 10, 10, 35, 12, 44))
eq('decision.json has no NaN (allow_nan=False)', 'NaN' not in open(os.path.join(o['_out'], 'decision.json')).read(), True)
eq('manifest records weight / diag / run-hash records', all(set(v) >= {'diag_sha256', 'best_model_sha256', 'checkpoint_sha256', 'config_sha256',
   'run_hashes_sha256', 'run_hashes'} for v in json.load(open(os.path.join(o['_out'], 'manifest.json')))['runs'].values()), True)
eq('no internal Fraction keys in the output', any(k.startswith('_') for c in C.values() for k in c), False)
eq('MAC counts recorded: every new row and stored F / Q1 at the registered value', (len(o['mac_counts']), set(o['mac_counts'].values())),
   (20, {MACR, '45.5270', '52.0806'}))
eq('W_q branch-block shares (checkpoint.pth, report only; Codex BX-15) = the planted 0.4 / 0.3 / 0.2 / 0.1',
   [round(x, 6) for x in o['cells']['S2q']['branch_share']['1024']], [0.4, 0.3, 0.2, 0.1])
ou = judge(W, name='base full, no code check', registered=False)
eq('--no-code-check: not a registered reading, no label (numbers and readings kept)', (ou['registered_reading'], ou['labels'], ou['readings']),
   (False, dict(soma_label=NOLAB, reference_label=NOLAB, spike_label=NOLAB), o['readings']))
judge(W, name='a second reading into the same folder', out=o['_out'], expect_stop='already holds a decision.json')
judge(W, name='unregistered reading into the registered output folder', registered=False, out=J.REG_OUT, expect_stop='registered output folder')
try:
    J.registered_code('abc1234')
    FAIL.append('registered_code at a commit that is not the tag: no stop')
except J.Stop as e:
    (PASS if 'are not the same commit' in str(e) else FAIL).append(f'registered_code at a non-tag commit: stop "{e}"')
eq('G1 S2 - Q1 +3 counts: no clear difference, bar A pass (0.133 >= 0.1, S2 / Q1 1.002) -> bar only',
   (C['G1']['accuracy_verdict'], C['G1']['bar'], R['G1']), ('no clear difference', 'pass', 'bar only'))
eq('G1 mean exact 3 counts', C['G1']['mean_exact'], str(Fraction(300, 2264)))
eq('G1 energy S2 / Q1 = 5 x 246.66732 / the stored Q1 sum (exact)', C['G1']['energy_x_exact'],
   str(Fraction(EDEF) * 5 / sum(Fraction(x) for x in Q1E.values())))
eq('G2 S2 - F: -19 / -14 / -15 / +110 / +171 counts (2 / 3 signs): no clear difference, bar A (S2 / F 1.14) -> bar only',
   (C['G2']['d_exact'], C['G2']['pos'], C['G2']['neg'], C['G2']['accuracy_verdict'], R['G2']),
   ([str(Fraction(100 * x, 2264)) for x in G2D], 2, 3, 'no clear difference', 'bar only'))
eq('G2 energy S2 / F (exact)', C['G2']['energy_x_exact'], str(Fraction(EDEF) / FMEAN))
eq('G3 S2 - S2q +12 counts: better / shown', (C['G3']['accuracy_verdict'], R['G3']), ('better', 'shown'))
eq('G1 label: no clear difference, bar A only, not an equivalence, not a single-factor test, same parameters',
   ('no clear difference between the soma-free Neocortex (S2) and the soma-kept branch-state readout (Q1) (not an equivalence) (adoption bar '
    'A passed only; no accuracy claim)' in LB['soma_label'], 'not a single-factor test' in LB['soma_label'],
    'same parameter count (455,680 / 366,080 used)' in LB['soma_label'], 'activity S2 pass' in LB['soma_label']), (True, True, True, True))
eq('Codex BX2-11: the soma label says what Q1 is (non-resetting branches and the soma kept, the query reads the last site\'s branch states '
   'only) and does not call S2 and Q1 the same arithmetic', ("reads the last site's branch states only" in LB['soma_label'],
   'non-resetting branches and the soma' in LB['soma_label'], 'same arithmetic up to float' in LB['soma_label']), (True, True, False))
eq('G2 label: no clear difference with F, bar A only; +65,536 parameters named',
   ('no clear difference between the soma-free Neocortex (S2) and the reference F (not an equivalence) (adoption bar A passed only'
    in LB['reference_label'], '+65,536 parameters vs F' in LB['reference_label']), (True, True))
eq('G3 label: the graded query clearly better than the spike query', 'the graded query (S2) is clearly better than the same query through a '
   'query LIF (S2q)' in LB['spike_label'] and 'activity S2 pass, S2q pass' in LB['spike_label'], True)
eq('activity pass (default site 1.2 %, query LIF 7 %)', (o['activity']['S2']['result'], o['activity']['S2q']['result']), ('pass', 'pass'))
eq('activity per seed: the three sites (S2), + the query LIF (S2q)', (sorted(o['activity']['S2']['per_seed']['7']),
   sorted(o['activity']['S2q']['per_seed']['7'])), (sorted(SITES), sorted(SITES + (QL,))))
eq('report only: 7 rows', sorted(o['report_only']), sorted(['S2 - Q0', 'S2q - Q2', 'S2q - F', 'S2q - Q1', 'S2 - D', 'S2 - L', 'Q1 - F']))
eq('report only: no verdict / bar / reading', all(not ({'accuracy_verdict', 'bar', 'bar_rev', 'reading'} & set(v))
   for v in list(o['report_only'].values()) + o['report_only_subsets']), True)
eq('S2 - D mean (stored D counts)', round(o['report_only']['S2 - D']['mean_d'], 6), round(100 * (sum(S2k) - sum(DK)) / 5 / 2264, 6))
eq('Q1 - F per seed (stored counts by seed)', [round(x, 9) for x in o['report_only']['Q1 - F']['d']],
   [round(100 * (Q1K[s] - FK[s]) / 2264, 9) for s in SEEDS])
eq('S2q - Q1 per seed = +3 - 12 = -9 counts', [round(x, 9) for x in o['report_only']['S2q - Q1']['d']], [round(-900 / 2264, 9)] * 5)
# Codex BX (report only): (S2 - S2q) - (Q1 - Q2) = 12 - (Q1 - Q2) counts; Q2 = the stored qa31 counts written out here
Q2K = dict(zip(SEEDS, (1864, 1914, 1907, 1916, 1888)))
eq('interaction (S2 - S2q) - (Q1 - Q2) per seed (exact) = 12 - (Q1 - Q2) counts = 4 / 50 / 22 / 77 / 36',
   o['interaction']['d_exact'], [str(Fraction(100 * (12 - (Q1K[s] - Q2K[s])), 2264)) for s in SEEDS])
eq('interaction: name, mean, signs, no verdict / bar / reading', (o['interaction']['name'], o['interaction']['mean_exact'],
   o['interaction']['pos'], o['interaction']['neg'], bool({'accuracy_verdict', 'bar', 'bar_rev', 'reading'} & set(o['interaction']))),
   ('(S2 - S2q) - (Q1 - Q2)', str(Fraction(100 * (4 + 50 + 22 + 77 + 36), 5 * 2264)), 5, 0, False))
eq('summary.md: the interaction line', 'Report-only interaction (S2 - S2q) - (Q1 - Q2)' in open(os.path.join(o['_out'], 'summary.md')).read(),
   True)
eq('cells: F, Q1, S2, S2q + stored Q0 / Q2 / L / D / S', sorted(o['cells']), sorted(['F', 'Q1', 'S2', 'S2q', 'Q0', 'Q2', 'L', 'D', 'S']))
eq('F cell = stored qa30 F accuracy', round(o['cells']['F']['acc'], 4), round(100 * sum(FK.values()) / 5 / 2264, 4))
eq('Q1 cell = stored qa31 Q1 accuracy', round(o['cells']['Q1']['acc'], 4), round(100 * sum(Q1K.values()) / 5 / 2264, 4))
eq('per-branch firing at the tested epoch (report only): 1 / 2 / 3 / 4 % at every site', o['cells']['S2']['branch_fire_best'],
   {m: [0.01, 0.02, 0.03, 0.04] for m in SITES})
eq('silent fraction at the tested epoch (report only)', o['cells']['S2q']['silent_best'], {m: 0.2 for m in SITES})
eq('F attention (stored qa30 decision, report only)', o['cells']['F']['attn_uJ_aux'], 0.7238832)
eq('attention-inclusive ratio S2 = (246.66732 + 0.63) / (F mean + 0.7238832)', round(o['attention_inclusive_ratio']['S2'], 9),
   round((246.66732 + 0.63) / (float(FMEAN) + 0.7238832), 9))
eq('flags none', o['flags'], [])

# ---------------------------------------------------------------------------------------- 2. artifact fail-closed
RAW = os.path.join(W, 'raw.txt')
LR = os.path.join(W, 'log', 'flif-v1-shd-qa35')
rd = lambda c, s: os.path.join(LR, 'SHD', '261224', BASE_PARENT.format(c=c, s=s), BASE_DIR[c].format(s=s))
SD, SQD = rd('S2', '42'), rd('S2q', '42')
l1 = [x for x in open(RAW) if ' cond=S2 pe=0 seed=42 ' in x][0]


def rew(fn):
    """apply fn to a file, then re-write the weight list (so that the artifact check, not the list, is what is tested)"""
    def f(p):
        fn(p)
        write_weights(W)
    return f


with mutate(RAW, edit_text(l1, l1.replace(SD, SQD))):
    judge(W, expect_stop='differ from the registered ones', name='S2 row pointing at the S2q folder')
CK = lambda **kw: rew(lambda p: torch.save(dict(config('S2', '42', 40, 700, SD), **kw), p))
WL = os.path.join(W, 'weights.sha256')
SCK = os.path.join(SD, 'model_state', 'checkpoint.pth')
with mutate(WL, lambda p: None):
    for k_, v_, nm in (('neo_dend', 'lif', 'S2 config with the S2q query'), ('neo_dend', 'none', 'S2 config without the soma-free network'),
                       ('neo_linrec', 1, 'linear recurrence on'), ('neo_qform', 'branch_proj', 'the stage-1 readout'),
                       ('neo_key_mem', 'graded', 'membrane keys'), ('pop_taus', '2,8,16,32', 'other branch taus'), ('neo_reset', 'zero', 'reset'),
                       ('head_pool', 'max', 'head pool'), ('time_steps', 8, 'time steps'), ('neo_key_neo', 1, 'neo keys'), ('neo_mcal', 1, 'mcal'),
                       ('best_val_acc', 0.5, 'best_val_acc != the row'), ('extra_key', 1, '<keys>'), ('num_heads', 8.0, 'num_heads 8.0 (type)'),
                       ('save_log_path', '/elsewhere/log', 'save path elsewhere')):
        with mutate(os.path.join(SD, 'model_state', 'config.pt'), CK(**{k_: v_})):
            judge(W, expect_stop='<keys>' if k_ == 'extra_key' else k_, name=f'config {nm}')
    with mutate(os.path.join(SD, 'model_state', 'config.pt'), rew(lambda p: torch.save(
            {k: v for k, v in config('S2', '42', 40, 700, SD).items() if k != 'neo_dend'}, p))):
        judge(W, expect_stop='neo_dend', name='config without neo_dend')
    with mutate(SCK, rew(lambda p: torch.save({'x': torch.zeros(1)}, p))):
        judge(W, expect_stop='not the registered S2 model', name='checkpoint of another model')
    with mutate(SCK, rew(lambda p: torch.save(state('42', 'S2q'), p))):
        judge(W, expect_stop='not the registered S2 model', name='S2 folder holding an S2q checkpoint')
    with mutate(SCK, rew(lambda p: torch.save(state('42', 'F'), p))):
        judge(W, expect_stop='not the registered S2 model', name='S2 folder holding an F checkpoint')
    J_SIG = dict(J.KEYSIG)
    for extra, drop, want, nm in (({'time_block.Mem.0.lif.soma.weight': torch.ones(128, 4)}, (), 'soma / population tensor', 'a soma tensor'),
                                  ({'time_block.Mem.0.lif.pops.0.tau': torch.ones(1)}, (), 'soma / population tensor', 'a population tensor'),
                                  ({'data_block.0.ssa.q_lif.neuron.tau': torch.tensor([2.0])}, (), 'query-LIF tensors', 'S2 with a query LIF'),
                                  ({'data_block.0.ssa.q_linear.weight': torch.zeros(128, 128)}, (), 'q_linear', 'q_linear D x D (Q0 shape)'),
                                  ({'data_block.0.ssa.q_linear.bias': torch.zeros(128)}, (), 'q_linear', 'q_linear with a bias'),
                                  ({}, ('time_block.Mem.1.lif.tau',), 'branch time constants', 'a site without its tau buffer')):
        bad = state('42', 'S2', extra, drop)
        J.KEYSIG['S2'] = sig(bad)                                     # the signature alone would pass
        with mutate(os.path.join(rd('S2', '1024'), 'model_state', 'checkpoint.pth'), rew(lambda p: torch.save(bad, p))):
            judge(W, expect_stop=want, name=f'{nm} (signature patched)')
        J.KEYSIG.update(J_SIG)
    for c_, extra, want, nm in (('S2', {'time_block.Mem.1.lif.tau': torch.tensor([4.0, 8.0, 16.0, 31.0])}, 'branch time constants',
                                 'site tau 32 -> 31 (same signature)'),
                                ('S2q', {'data_block.0.ssa.q_lif.neuron.b': torch.ones(4) * 2}, 'query-LIF buffers', 'query-LIF b 2'),
                                ('S2q', {'data_block.0.ssa.k_lif.neuron.b': torch.ones(4) * 2}, 'not the fixed values', 'key-LIF b 2')):
        with mutate(os.path.join(rd(c_, '42'), 'model_state', 'checkpoint.pth'), rew(lambda p: torch.save(state('42', c_, extra), p))):
            judge(W, expect_stop=want, name=nm)
    with mutate(os.path.join(SQD, 'model_state', 'best+model.pt'), rew(lambda p: torch.save({}, p))):
        judge(W, expect_stop='best+model.pt is not a state dict', name='empty best+model.pt')

    def nan_w(p):
        w = state('42', 'S2'); w['data_block.0.ssa.q_linear.weight'][0, 0] = float('nan'); torch.save(w, p); write_weights(W)
    with mutate(SCK, nan_w):
        judge(W, expect_stop='non-finite', name='NaN in q_linear')

    def zero_w(p):
        w = state('42', 'S2'); w['data_block.0.ssa.q_linear.weight'].zero_(); torch.save(w, p); write_weights(W)
    with mutate(SCK, zero_w):
        judge(W, expect_stop='q_linear squared sum', name='an all-zero q_linear in checkpoint.pth (Codex BX-15)')
dgs, dgq = os.path.join(SD, 'log', 'diag.csv'), os.path.join(SQD, 'log', 'diag.csv')
QLC = 'fr:' + QL
with mutate(dgs, lambda p: open(p, 'w').write(open(p + '.keep').read().replace('fr:data_block.0.ssa.v_lif.neuron,', 'fr:data_block.0.ssa.v_lif.neuron,'
                                                                                + QLC + ',', 1))):
    judge(W, expect_stop='diag.csv columns differ', name='S2 diag with a query-LIF column')
with mutate(dgq, lambda p: open(p, 'w').write(open(p + '.keep').read().replace(',' + QLC, ',fr:other'))):
    judge(W, expect_stop='diag.csv columns differ', name='S2q diag without the query-LIF column')
with mutate(dgq, lambda p: open(p, 'w').write(open(p + '.keep').read().replace(',frk3:time_block.Mem.1.lif', ',frk3:time_block.Mem.0.lif'))):
    judge(W, expect_stop='repeats a column', name='S2q diag with a branch column twice')
with mutate(dgs, lambda p: open(p, 'w').write(open(p + '.keep').read().replace('frk0:encoding_neo.emb_lif,frk1:encoding_neo.emb_lif',
                                                                                'frk1:encoding_neo.emb_lif,frk0:encoding_neo.emb_lif'))):
    judge(W, expect_stop='diag.csv columns differ', name='S2 diag branch columns in another order')


def colset(col, val):
    def f(p):
        L_ = open(p + '.keep').read().split('\n'); h = L_[0].split(','); i = h.index(col)
        for j in range(1, len(L_)):
            if L_[j]:
                r = L_[j].split(','); r[i] = val; L_[j] = ','.join(r)
        open(p, 'w').write('\n'.join(L_))
    return f


with mutate(dgs, colset('frk2:time_block.Mem.0.lif', '1.2')):
    judge(W, expect_stop='outside [0, 1]', name='S2 branch firing 1.2')
with mutate(dgq, colset(QLC, '-0.1')):
    judge(W, expect_stop='outside [0, 1]', name='S2q query firing -0.1')


def val_off(p):
    L_ = open(p + '.keep').read().split('\n'); r = L_[11].split(','); r[-1] = '0.999'; L_[11] = ','.join(r)
    open(p, 'w').write('\n'.join(L_))


with mutate(dgs, val_off):
    judge(W, expect_stop='differs from best_log_0.csv', name='diag validation accuracy != the epoch log')
nes, neq = os.path.join(SD, 'log', 'neuron_energy.csv'), os.path.join(SQD, 'log', 'neuron_energy.csv')
with mutate(nes, lambda p: open(p, 'a').write(f'{QL},lif,hippo,4,12800.0,0.1,0.1,1.0,6e-07,6e-07,6e-07\n')):
    judge(W, expect_stop='neuron_energy.csv modules', name='S2 neuron energy with a query-LIF row')
with mutate(neq, lambda p: open(p, 'w').write(''.join(x for x in open(p + '.keep') if not x.startswith(QL + ',')))):
    judge(W, expect_stop='neuron_energy.csv modules', name='S2q neuron energy without the query-LIF row')
with mutate(nes, edit_text('encoding_neo.emb_lif,', 'encoding_neo.emb_lif.neuron,')):
    judge(W, expect_stop='neuron_energy.csv modules', name='S2 neuron energy with a soma-site name (F)')
with mutate(nes, edit_text('time_block.Mem.1.lif,lif,neo,100,512.0,0.012,0.012', 'time_block.Mem.1.lif,lif,neo,100,512.0,1.5,0.012')):
    judge(W, expect_stop='outside [0, 1]', name='S2 site test firing 1.5')
# Codex BX-05: the file is bound to its RESULT row (kind / path / T / neurons per path; neo / hippo means = rho_neo / rho_hippo)
with mutate(nes, edit_text('time_block.Mem.1.lif,lif,neo,100,512.0', 'time_block.Mem.1.lif,lif,hippo,100,512.0')):
    judge(W, expect_stop='path hippo', name='S2 neuron energy: a site with path hippo')
with mutate(nes, edit_text('encoding_neo.emb_lif,lif,neo,100,', 'encoding_neo.emb_lif,lif,neo,4,')):
    judge(W, expect_stop='T 4', name='S2 neuron energy: a site with T 4')
with mutate(neq, edit_text(QL + ',lif,hippo,4,12800.0', QL + ',lif,hippo,4,512.0')):
    judge(W, expect_stop='neurons 512.0', name='S2q neuron energy: the query LIF with 512 neurons')
with mutate(nes, edit_text('time_block.Mem.0.lif,lif,', 'time_block.Mem.0.lif,fft,')):
    judge(W, expect_stop='kind fft', name='S2 neuron energy: kind fft')
with mutate(nes, edit_text('time_block.Mem.0.lif,lif,neo,100,512.0,0.012,', 'time_block.Mem.0.lif,lif,neo,100,512.0,0.0125,')):
    judge(W, expect_stop='is not the RESULT rho_neo', name='S2 neuron energy: a site rho changed (the row rho_neo kept)')
with mutate(neq, edit_text(QL + ',lif,hippo,4,12800.0,0.07,', QL + ',lif,hippo,4,12800.0,0.071,')):
    judge(W, expect_stop='is not the RESULT rho_hippo', name='S2q neuron energy: the query LIF rho changed (the row rho_hippo kept)')
aos = os.path.join(SD, 'log', 'attn_ops.csv')
with mutate(aos, edit_text('0.630000', '0.700000')):
    judge(W, expect_stop='S2 values', name='S2 attn_uJ != 0.9 pJ x adds')
with mutate(aos, edit_text('500000.000000,200000.000000,0.630000', '0.000000,200000.000000,0.180000')):
    judge(W, expect_stop='S2 values', name='S2 q k^T 0 with A v > 0 (impossible without the bias)')
FC1 = 'data_block.0.mlp.fc1.lif.neuron'                              # +0.07 there keeps the hippo mean = the row rho_hippo (BX-05 check)
with mutate(nes, lambda p: (edit_text(f'{KL},lif,hippo,4,12800.0,0.12,0.12', f'{KL},lif,hippo,4,12800.0,0.05,0.05')(p),
                            edit_text(f'{FC1},lif,hippo,4,12800.0,0.12,0.12', f'{FC1},lif,hippo,4,12800.0,0.19,0.19')(p))):
    judge(W, expect_stop='S2 values', name='S2 q k^T adds above N x the non-zero keys (key firing 0.05)')
with mutate(aos, edit_text('n,qk_adds_per_sample,av_adds_per_sample,attn_uJ',
                           'n,qk_mac_per_sample,qk_mac_once_per_sample,av_adds_per_sample,attn_uJ,attn_uJ_once')):
    judge(W, expect_stop='attn_ops.csv columns differ', name='S2 attention header of the graded-key counter')
tp = os.path.join(SD, 'log', 'test_probs.npz')


def flip_one(p):
    q = dict(np.load(p)); P = q['P'].copy(); i = int(np.where(P.argmax(1) == YTE)[0][0]); P[i] = 0.01; P[i, (YTE[i] + 1) % 20] = 0.81
    q['P'] = P; np.savez(p, **q)


with mutate(tp, flip_one):
    judge(W, expect_stop='counts', name='probabilities give another count')
bl = os.path.join(SD, 'log', 'best_log_0.csv')
with mutate(bl, lambda p: open(p, 'w').writelines(open(p + '.keep').readlines()[:-1])):
    judge(W, expect_stop='best_log_0.csv has 49 rows', name='49 epochs')
fr = os.path.join(SD, 'log', 'final+result.csv')
with mutate(fr, edit_text(',10,5.1', ',11,5.1')):
    judge(W, expect_stop='final+result.csv differs', name='final+result spiking layers mismatch')
with mutate(fr, edit_text(',kappa', ',n')):
    judge(W, expect_stop='final+result.csv repeats a column', name='final+result repeated column')
with mutate(fr, edit_text(',10,5.1', ',10,nan')):
    judge(W, expect_stop='not finite', name='final+result kappa NaN')
with mutate(WL, lambda p: open(p, 'w').writelines(open(p + '.keep').readlines()[1:])):
    judge(W, expect_stop='weight list: 43 files', name='weight list with a file missing')
with mutate(WL, lambda p: open(p, 'w').writelines(open(p + '.keep').readlines() + [open(p + '.keep').readlines()[0]])):
    judge(W, expect_stop='listed twice', name='weight list with a line twice')
with mutate(WL, lambda p: open(p, 'w').write(open(p + '.keep').read().replace('  ', ' ', 1))):
    judge(W, expect_stop='not "<sha256>  <path>"', name='weight list line format')
ckq = os.path.join(SQD, 'model_state', 'checkpoint.pth')
RHQ = os.path.join(SQD, 'log', 'run_hashes.sha256')
with mutate(ckq, lambda p: torch.save(state('7', 'S2q'), p)):                 # same signature, other values
    judge(W, expect_stop='files changed since the run recorded them', name='a checkpoint changed after the run recorded it')
    with mutate(RHQ, lambda p: write_hashes(SQD)):                      # the run record re-written too: the weight list still catches it
        judge(W, expect_stop='weight files changed', name='a checkpoint and its run record changed after the weight list')
with mutate(RHQ, lambda p: os.remove(p)):
    judge(W, expect_stop='run_hashes.sha256 missing', name='no run hash record')
with mutate(RHQ, lambda p: open(p, 'w').writelines(open(p + '.keep').readlines()[::-1])):
    judge(W, expect_stop='want the registered 12 files in order', name='run hash record in another order')
with mutate(os.path.join(SQD, 'logargs.txt'), lambda p: open(p, 'a').write('x\n')):
    judge(W, expect_stop='files changed since the run recorded them', name='logargs.txt changed after the run')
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
eq('rows-only is not a registered reading, no label, activity not checked', (o['registered_reading'], o['registration']['gate_passed'],
   o['labels']['soma_label'], o['activity']), (False, False, NOLAB, 'not checked (rows only)'))

# --------------------------------------------------------------- 3. readings, labels, activity (full path: the activity needs the files)
o = judge(build({'S2': ks(Q1K, [-12] * 5), 'S2q': ks(Q1K, [0] * 5)}, os.path.join(TMP, 'g1worse')), name='G1 worse')
eq('G1 S2 - Q1 -12 counts: worse / reversed; label names Q1 clearly better', (o['readings']['G1'], 'the soma-kept branch-state readout (Q1) '
   'is clearly better than the soma-free Neocortex (S2)' in o['labels']['soma_label']), ('reversed', True))
eq('G3 S2 - S2q -12 counts: reversed; spike query clearly better', (o['readings']['G3'], 'the spike query (S2q) is clearly better than the '
   'graded query (S2)' in o['labels']['spike_label']), ('reversed', True))
o = judge(build({'S2': ks(Q1K, [12] * 5), 'S2q': ks(Q1K, [12] * 5)}, os.path.join(TMP, 'g1better')), name='G1 better')
eq('G1 +12: better / shown; G3 0 counts: not shown', (o['readings']['G1'], o['readings']['G3'], 'the soma-free Neocortex with self-firing '
   'branches (S2) is clearly better than the soma-kept branch-state readout (Q1)' in o['labels']['soma_label']), ('shown', 'not shown', True))
o = judge(build({'S2': ks(Q1K, [12, 12, 12, -1, -1]), 'S2q': ks(Q1K, [0] * 5)}, os.path.join(TMP, 'g1three')), name='G1 3 / 5')
eq('G1 +12 / +12 / +12 / -1 / -1 counts (mean +0.30 %p, 3 / 5): no clear difference, bar A -> bar only',
   (o['verdicts']['G1'], o['readings']['G1']), ('no clear difference', 'bar only'))
o = judge(build({'S2': ks(Q1K, [14, 14, 14, 14, -1]), 'S2q': ks(Q1K, [0] * 5)}, os.path.join(TMP, 'g1four')), name='G1 4 / 5')
eq('G1 +14 x 4 / -1 counts (mean 0.486 %p < 0.5): no clear difference (mean rule)', (o['verdicts']['G1'], o['readings']['G1']),
   ('no clear difference', 'bar only'))
o = judge(build({'S2': ks(Q1K, [15, 15, 15, 15, -3]), 'S2q': ks(Q1K, [0] * 5)}, os.path.join(TMP, 'g1four5')), name='G1 4 / 5 at 0.5')
eq('G1 +15 x 4 / -3 counts (mean 57 / 5 = 0.5035 %p, 4 / 5): better', o['verdicts']['G1'], 'better')
o = judge(build({'S2': ks(Q1K, [2, 2, 2, -1, -1]), 'S2q': ks(Q1K, [0] * 5)}, os.path.join(TMP, 'g1small')), name='G1 small')
eq('G1 mean +0.035 %p: below both bars -> not shown', o['readings']['G1'], 'not shown')
o = judge(build({'S2': ks(Q1K, [-3] * 5), 'S2q': ks(Q1K, [0] * 5)}, os.path.join(TMP, 'g1revbar')), name='G1 reverse bar')
eq('G1 -3 counts: no clear difference, reverse bar B (Q1 / S2 0.998 <= 1.5) -> reverse bar only, label names it',
   (o['readings']['G1'], 'reverse adoption bar B passed only' in o['labels']['soma_label']), ('reverse bar only', True))
B15, TOT = {}, sum(Fraction(x) for x in Q1E.values()) * Fraction(3, 2)   # S2 energy sum = 1.5 x the stored Q1 sum (exact)
for i, s in enumerate(SEEDS):
    e = Fraction(round(Fraction(Q1E[s]) * Fraction(3, 2) * 10 ** 6), 10 ** 6) if i < 4 else TOT - sum(Fraction(B15[x][2]) for x in SEEDS[:4])
    ac = (e - Fraction('4.6') * Fraction(MACR)) / Fraction('0.9')
    B15[s] = (f'{float(ac):.4f}', MACR, f'{float(e):.6f}')
    assert Fraction(B15[s][2]) == e
assert sum(Fraction(v[2]) for v in B15.values()) == TOT
o = judge(build({'S2': ks(Q1K, [3] * 5), 'S2q': ks(Q1K, [0] * 5)}, os.path.join(TMP, 'bar15'), over={'S2': {'syn': B15}}), name='bar A at 1.5x')
eq('G1 +3 counts at S2 / Q1 energy exactly 1.5: bar A withheld -> bar withheld, verdict kept, flagged',
   (o['comparisons']['G1']['energy_x_exact'], o['comparisons']['G1']['bar'], o['readings']['G1'], o['verdicts']['G1'],
    any('G1' not in f and 'S2 - Q1' in f for f in o['flags'])), ('3/2', 'withheld', 'bar withheld', 'no clear difference', True))
eq('bar-withheld label keeps the verdict', 'bar reading withheld; the accuracy verdict stands' in o['labels']['soma_label'], True)
o = judge(build(SPEC, os.path.join(TMP, 'lo'), over={'S2': {'site': {'7': {'encoding_neo.emb_lif': 0.0005}}}}), name='S2 site 0.05 % in one seed')
eq('S2 activity fail (embedding site 0.0005 < 0.001 in seed 7): G1 / G2 / G3 labels withheld, readings stand; S2q pass',
   (o['activity']['S2']['result'], o['activity']['S2']['outside'], o['activity']['S2q']['result'], o['labels']['soma_label'][:17],
    o['labels']['reference_label'][:17], o['labels']['spike_label'][:17], o['readings']),
   ('fail', [('7', 'encoding_neo.emb_lif', 0.0005)], 'pass', 'G1 label withheld', 'G2 label withheld', 'G3 label withheld',
    {'G1': 'bar only', 'G2': 'bar only', 'G3': 'shown'}))
o = judge(build(SPEC, os.path.join(TMP, 'hi'), over={'S2': {'site': {'1024': {'time_block.Mem.1.lif': 0.6}}}}), name='S2 site 60 %')
eq('S2 activity fail (last site 0.6 > 0.5): too high is a failure too', (o['activity']['S2']['result'], o['labels']['soma_label'][:17]),
   ('fail', 'G1 label withheld'))
o = judge(build(SPEC, os.path.join(TMP, 'qhi'), over={'S2q': {'qrho': {'2026': 0.6}}}), name='S2q query LIF 60 %')
eq('S2q activity fail (query LIF 0.6): only G3 withheld; G1 / G2 labels kept', (o['activity']['S2q']['result'], o['labels']['spike_label'][:17],
   o['labels']['soma_label'][:17], o['labels']['reference_label'][:9]), ('fail', 'G3 label withheld', 'SHD, 100 tokens, ', 'SHD, 100 '))
eq('S2q fail: G1 label is the registered no-clear-difference text', o['labels']['soma_label'].startswith('SHD, 100 tokens, relative position '
   'bias off: no clear difference between the soma-free Neocortex (S2)'), True)
o = judge(build(SPEC, os.path.join(TMP, 'edge'), over={'S2': {'site': {'7': {'encoding_neo.emb_lif': 0.001, 'time_block.Mem.1.lif': 0.5}}},
                                                     'S2q': {'qrho': {'42': 0.5}}}), name='activity at the bounds')
eq('activity at exactly 0.001 / 0.5: pass', (o['activity']['S2']['result'], o['activity']['S2q']['result']), ('pass', 'pass'))
o = judge(build(SPEC, os.path.join(TMP, 'qlo'), over={'S2q': {'qrho': {'42': 0.0}, 'site': {'42': 0.0}}}), name='S2q silent')
eq('S2q fully silent sites and query in seed 42: S2q fail, 4 values outside', (o['activity']['S2q']['result'], len(o['activity']['S2q']['outside'])),
   ('fail', 4))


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
eq('consistent fixture passes; same readings as the full path', o and o['readings'], {'G1': 'bar only', 'G2': 'bar only', 'G3': 'shown'})
last = row_vals('S2q', '1024', SPEC['S2q'][-1])[0]


def withL(**kw):
    return good[:-1] + [line(dict(last, **kw))]


run_rows(good[:-1], '(S2q, seed 1024) missing', expect_stop='(S2q, seed 1024) missing')
run_rows(good + [good[0]], 'duplicate', expect_stop='duplicate')
run_rows(good + ['SKIP(rc=1, no result) cond=S2 pe=0 seed=42'], 'skip line', expect_stop='not a RESULT line')
run_rows(good + [''], 'empty line', expect_stop='empty line')
run_rows(good, 'other sha', expect_stop='sha', sha='def5678')
run_rows(withL(sha='def5678'), 'two shas', expect_stop='sha')
run_rows(withL(epochs_run='49'), 'early stop', expect_stop='epochs_run=49')
run_rows(withL(acc='0.883400'), 'not a count ratio', expect_stop='count ratio')
run_rows(withL(params='455681'), 'params', expect_stop='params')
run_rows(withL(n_spiking_layers='10'), 'S2q layers 10 (want 11)', expect_stop='n_spiking_layers=10')
s2r = row_vals('S2', '42', SPEC['S2'][0])[0]
run_rows([line(dict(s2r, n_spiking_layers='11'))] + good[1:], 'S2 layers 11 (want 10)', expect_stop='n_spiking_layers=11')
run_rows(withL(syn_energy_uJ='246.700000'), 'syn energy != AC / MAC', expect_stop='syn_energy_uJ')
run_rows(good + [line(dict(s2r, cond='F', params='390144', params_used='300544', params_M='0.390144'))], 'a stored condition (F) in the new file',
         expect_stop='not registered in this file')
run_rows(good + [line(dict(s2r, cond='Q1'))], 'a qa31 condition (Q1) in the new file', expect_stop='not registered in this file')
run_rows(good[:-1] + [line(last).replace('cond=S2q', 'cond=S3')], 'cond S3', expect_stop='unexpected condition')
run_rows(good[:-1] + [line(last).replace(' pe=0 ', ' pe=1 ')], 'pe 1', expect_stop='pe=1')
run_rows(rows(SPEC, over={'S2q': {'mac': 52.2343}}), 'S2q MAC 52.2343 (not the registered structure)', expect_stop='MAC counts differ')
run_rows(rows(SPEC, over={'S2': {'mac': 52.0806}}), 'S2 MAC = Q1 (no per-branch BN)', expect_stop='MAC counts differ')


# --------------------------------------------------------------------------------------------------------- 5. gate and precheck
def gate(lines, name, expect_stop=None, sha='6dd0070fc', ref_path=REF, glr=None, nonpz=False):
    w = tempfile.mkdtemp(dir=TMP)
    open(os.path.join(w, 'g.txt'), 'w').write(''.join(lines))
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            out = J.main(['--gate', '--raw', os.path.join(w, 'g.txt'), '--ref', ref_path, '--sha', sha]
                         + (['--gate_log_root', glr] + ([] if nonpz else ['--npz', MINI]) if glr else []))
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
gate([gl('F', pe='pe=1')], 'F pe1', expect_stop='pe=1')
gate([gl('F'), gl('F')], 'duplicate F', expect_stop='duplicate')
gate([gl('F'), 'SKIP(rc=1)\n'], 'skip line', expect_stop='not a RESULT line')
gate([gl('F')], 'other registered sha', sha='1234567', expect_stop='want the registered 1234567')
gate([gl('F').replace(' macro_f1=0.286096 ', ' macro_f1=0.286097 ')], 'macro-F1 one digit off', expect_stop='gate mismatch')
gate([gl('F').replace(' epochs=1 epochs_run=1 ', ' epochs=50 epochs_run=50 ')], '50 epochs', expect_stop='epochs=50')
bad_ref = os.path.join(TMP, 'ref_bad.txt'); open(bad_ref, 'w').write(open(REF).read().replace('acc=0.339664', 'acc=0.340106'))
gate([gl('F')], 'changed reference', ref_path=bad_ref, expect_stop='gate reference')
GLR = os.path.join(W, 'log', 'flif-v1-shd-qa35-gate')
GROW = open(os.path.join(W, 'gate_raw.txt')).read()
GDIR = os.path.join(GLR, 'SHD', '261224', GPAR, GBASE)
o = gate([GROW], 'gate with its run folder', sha=SHA, glr=GLR)
eq('gate run folder checked: 12 recorded files', o and o['artifacts']['files'], 12)
gate([GROW], 'gate log root not the gate suite', sha=SHA, glr=os.path.join(W, 'log', 'flif-v1-shd-qa35'), expect_stop='is not the gate suite')
for kw, nm in ((dict(neo_dend='graded'), 'gate folder holding an S2 config'), (dict(neo_linrec=0), 'gate F without the linear recurrence'),
               (dict(epoch=50), 'gate config with 50 epochs'), (dict(neo_key_mem='graded'), 'gate config with membrane keys')):
    with mutate(os.path.join(GDIR, 'model_state', 'config.pt'), lambda p: torch.save(gate_cfg(GDIR, **kw), p)):
        gate([GROW], nm, sha=SHA, glr=GLR, expect_stop='config.pt differs from the registered gate run')
with mutate(os.path.join(GDIR, 'model_state', 'checkpoint.pth'), lambda p: torch.save(state('42', 'S2'), p)):
    gate([GROW], 'gate checkpoint of the S2 model', sha=SHA, glr=GLR, expect_stop='not the registered F model')
# Codex BX-13: the gate run's config date / best_val_acc, best_epoch.txt, test probabilities and speaker file against its row
GV = GROW.split(' val_acc_best=')[1].split()[0]
for kw, nm in ((dict(best_val_acc=0.1), 'gate config best_val_acc 0.1'), (dict(date='261223'), 'gate config date 261223 (folder 261224)'),
               (dict(best_val_acc=float(GV) + 1e-6), 'gate config best_val_acc one digit off')):
    with mutate(os.path.join(GDIR, 'model_state', 'config.pt'), lambda p: torch.save(gate_cfg(GDIR, **dict(dict(best_val_acc=float(GV)), **kw)), p)):
        gate([GROW], nm, sha=SHA, glr=GLR, expect_stop='config.pt differs from the registered gate run')
with mutate(os.path.join(GDIR, 'log', 'best_epoch.txt'), lambda p: open(p, 'w').write('0 0.100000\n')):
    gate([GROW], 'gate best_epoch.txt with another accuracy', sha=SHA, glr=GLR, expect_stop='best_epoch.txt differs')
GTP = os.path.join(GDIR, 'log', 'test_probs.npz')


def tp_mut(fn):
    def f(p):
        z = dict(np.load(p + '.keep')); fn(z); np.savez(p, **z)
    return f


def one_more_right(z):
    pr = z['P'].argmax(1); i = int(np.where(pr != YTE)[0][0]); z['P'][i] = 0.01; z['P'][i, YTE[i]] = 0.81


with mutate(GTP, tp_mut(one_more_right)):
    gate([GROW], 'gate test_probs.npz with one more correct prediction', sha=SHA, glr=GLR, expect_stop='test_probs.npz counts')
with mutate(GTP, tp_mut(lambda z: z.update(Y=(z['Y'] + 1) % 20))):
    gate([GROW], 'gate test_probs.npz with other labels', sha=SHA, glr=GLR, expect_stop='test_probs.npz shape / finiteness / row sums / units / labels')
with mutate(GTP, tp_mut(lambda z: z.update(P=z['P'] * 2))):
    gate([GROW], 'gate test_probs.npz rows not summing to 1', sha=SHA, glr=GLR, expect_stop='test_probs.npz shape / finiteness / row sums')
GSP = os.path.join(GDIR, 'log', 'speaker_result.csv')
with mutate(GSP, lambda p: open(p, 'w').write(open(p + '.keep').read().replace('acc_all\n', 'acc_all\n', 1).rsplit(',', 1)[0] + ',0.999999\n')):
    gate([GROW], 'gate speaker_result.csv with another speaker-11 accuracy (not compared with the row; the run hash record catches it)',
         sha=SHA, glr=GLR, expect_stop='files changed since the run recorded them')
with mutate(GSP, lambda p: open(p, 'w').write('acc_all\n0.3\n')):
    gate([GROW], 'gate speaker_result.csv incomplete (the earlier fixture)', sha=SHA, glr=GLR, expect_stop='speaker_result.csv')
gate([GROW], 'gate run folder without --npz', sha=SHA, glr=GLR, nonpz=True, expect_stop='needs the SHD npz')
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
   type(dec(MAN['base'][k])) is type(v) and dec(MAN['base'][k]) == v for k, v in config_hand('S2', '42', 0).items()
   if k not in ('seed', 'cond', 'neo_dend', 'model_params', 'model_params_used', 'best_epoch', 'best_val_acc')), True)
eq('manifest: 157 base keys, epoch 50, root_path dataset, neo_qform / neo_key_mem none, neo_linrec 0, attn_causal 0 (qa33, the base), '
   'neo_dend not in the base',
   (len(MAN['base']), MAN['base']['epoch'], MAN['base']['root_path'], MAN['base']['neo_qform'], MAN['base']['neo_key_mem'],
    MAN['base']['neo_linrec'], MAN['base']['attn_causal'], 'neo_dend' in MAN['base'], sorted(MAN['delta'])),
   (157, 50, 'dataset', 'none', 'none', 0, 0, False, ['cond', 'neo_dend', 'seed']))
q31 = json.load(open(os.path.join(HERE, 'qa31_shd_config_manifest.json')))['base']
eq('manifest base = the qa31 SHD manifest base + neo_qform / neo_key_mem none + attn_causal 0, apart from neo_linrec 1 -> 0 (every other key, '
   'value, type)',
   (set(MAN['base']) == set(q31) | {'neo_qform', 'neo_key_mem', 'attn_causal'}, q31['neo_linrec'],
    all(type(MAN['base'][k]) is type(v) and MAN['base'][k] == v for k, v in q31.items() if k != 'neo_linrec')), (True, 1, True))
try:
    with contextlib.redirect_stdout(io.StringIO()):
        J.main(['--precheck', '--sha', SHA, '--no-code-check', '--stored', STO])
    FAIL.append('precheck with a changed stored file: no stop')
except J.Stop as e:
    (PASS if 'stored rows' in str(e) else FAIL).append(f'precheck with a changed stored file: stop "{e}"')
eq('registered parameter counts = the smoke rows = Q1 (independent copy)', all(J.PARAMS[c] == PAR[c] == J.PARAMS['Q1'] for c in PAR), True)
eq('registered folder names = the smoke folders (independent copy)', all(J.BASE[c] == BASE_DIR[c] for c in PAR), True)
eq('spiking-layer counts = the smoke rows', all(str(J.NLAYERS[c]) == NL[c] for c in NL), True)
eq('registered MAC counts (S2 / S2q = Q1 + 0.1536; F; Q1)', J.MAC_REG, {'S2': MACR, 'S2q': MACR, 'F': '45.5270', 'Q1': '52.0806'})
eq('state-dict signatures = the qa30 F and the smoke S2 / S2q checkpoints (written out)', __import__('importlib').reload(J).KEYSIG, SMOKE_SIG)
eq('attention headers = the smoke files (F header for S2 / S2q)', (J.AO_HEAD['S2'], J.AO_HEAD['S2q'], J.AO_HEAD['F']), (AOH, AOH, AOH))
eq('neuron-energy modules = the smoke files', (J.ne_mods('S2q'), J.ne_mods('S2'), J.ne_mods('F')), (NEMQ, nem('S2'), NEMF))
eq('diag headers = the smoke files', (J.diag_head('S2q'), J.diag_head('S2')), (DIAGQ, diagh('S2')))
eq('activity bounds 0.001 / 0.5 (registered)', (J.ACT_LO, J.ACT_HI), (0.001, 0.5))
R_ = 'NSMT/nsmt_flif_v1/classification/'
eq('outside_change: registered training / non-training files and text results pass', J.outside_change(
   [R_ + 'neurons.py', R_ + 'layers.py', R_ + 'scripts/run_mitbih4.sh', R_ + 'summarize_qa35_shd.py', R_ + 'results/flif-v1-shd-qa35/raw.txt',
    R_ + 'scripts/qa35_driver.sh', R_ + 'qa35_efficiency.py']), [])
eq('outside_change: train.py, energy.py, an executable under results, an older judge are outside',
   J.outside_change([R_ + 'train.py', R_ + 'energy.py', R_ + 'results/x/run.py', R_ + 'summarize_qa32_shd.py']),
   [R_ + 'train.py', R_ + 'energy.py', R_ + 'results/x/run.py', R_ + 'summarize_qa32_shd.py'])
real_blobs = dict(J.TRAIN_BLOBS)                             # planted 40-hex values (independent of the registration fill)
J.TRAIN_BLOBS = {f: f'{i + 1:040x}' for i, f in enumerate(sorted(J.TRAIN_CHANGED))}
eq('blob_problems: every file at its reviewed blob -> none', J.blob_problems(lambda f: J.TRAIN_BLOBS[f]), [])
eq('blob_problems: one file at another blob -> named', J.blob_problems(lambda f: 'f' * 40 if f.endswith('neurons.py') else J.TRAIN_BLOBS[f]),
   [R_ + 'neurons.py'])
eq('blob_problems: a failed lookup (None) -> a problem (Codex BX-09)', len(J.blob_problems(lambda f: None if f.endswith('/model.py') else J.TRAIN_BLOBS[f])), 1)
J.TRAIN_BLOBS[R_ + 'layers.py'] = None
eq('blob_problems: a None registered value with a None lookup -> problems, never a match (Codex BX-09)',
   len(J.blob_problems(lambda f: None if f.endswith('layers.py') else J.TRAIN_BLOBS[f])), 2)
J.TRAIN_BLOBS = real_blobs
eq('TRAIN_BLOBS filled (40-hex git blob ids)', all(isinstance(v, str) and len(v) == 40 and all(ch in '0123456789abcdef' for ch in v)
                                                    for v in J.TRAIN_BLOBS.values()), True)

shutil.rmtree(TMP)
print('\n'.join(('FAIL ' + x) for x in FAIL))
if os.environ.get('QA35_VERBOSE'):
    print('\n'.join('PASS ' + x for x in PASS))
print(f'{len(PASS)} PASS, {len(FAIL)} FAIL')
sys.exit(1 if FAIL else 0)
