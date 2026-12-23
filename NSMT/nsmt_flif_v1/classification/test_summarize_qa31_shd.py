"""MODI 2026-12-23 (qa31 / E33): tests of summarize_qa31_shd.py (adapted from test_summarize_qa30_shd.py) on synthetic Q0 / Q1 / Q2
rows and run folders (nothing trained) against the real committed qa30 rows (F / L / D; read through --stored, the file hash checked). The fixture is self-consistent (BD P1-3): syn energy = 0.9 AC + 4.6 MAC of the printed
op counts, totals = syn + neuron energy, D has 8 spiking layers, every accuracy / macro-F1 comes from the predictions written to
test_probs.npz, the folders, config.pt values and types are an independent hand copy of the runner's options. Expected verdicts are
written by hand from the rule (not computed with the judge's functions). The SHD test labels / speakers are read from the local npz
(read only) into a small npz whose hash replaces the registered one for these tests.
usage (classification folder): python test_summarize_qa31_shd.py    (TMPDIR decides where the temporary fixture goes)
"""
import contextlib
import csv
import hashlib
import io
import os
import shutil
import sys
import tempfile

import json

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa31_shd as J  # noqa: E402

SEEDS = ('42', '7', '2026', '123', '1024')
PAR = {'Q0': (406528, 316928), 'Q1': (455680, 366080), 'Q2': (455680, 366080)}       # the smoke rows (written out here)
NL = {'Q0': '10', 'Q1': '10', 'Q2': '11'}
QF = {'Q0': 'soma_proj', 'Q1': 'branch_proj', 'Q2': 'branch_proj_lif'}
FK = dict(zip(SEEDS, (1894, 1893, 1915, 1744, 1696)))           # stored qa30 F correct counts (written out here)
N, NU, NS, NV = 2264, 1840, 381, 43
SHA = 'abc1234'
PASS, FAIL = [], []
TMP = tempfile.mkdtemp(prefix='qa31judge_')
z = np.load(os.path.join(HERE, 'dataset', 'shd', 'shd_bin10ms_1s.npz'))
YTE, KTE = np.asarray(z['y_test']), np.asarray(z['spk_test'])
MINI = os.path.join(TMP, 'mini.npz')
np.savez(MINI, y_test=YTE, spk_test=KTE)
J.NPZ_SHA = hashlib.sha256(open(MINI, 'rb').read()).hexdigest()
SUB = dict(unseen45=np.isin(KTE, (4, 5)), seen_train=~np.isin(KTE, (4, 5, 9)), val_spk=KTE == 9)
assert {k: int(v.sum()) for k, v in SUB.items()} == dict(unseen45=NU, seen_train=NS, val_spk=NV)


def f1m(y, p, k=20):
    c = np.zeros((k, k), int)
    np.add.at(c, (y, p), 1)
    tp = np.diag(c).astype(float)
    den = 2 * tp + (c.sum(0) - tp) + (c.sum(1) - tp)
    return float(np.where(tp > 0, 2 * tp / np.maximum(den, 1), 0.).mean())


def preds(k):
    """k correct; the unseen / seen / speaker-9 shares fixed as before; the first k_sub samples of each subset are right"""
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


BASE_PARENT = ('261223+{c}_pe0+seed{s}+model+myModel+keep_ratio+0.0+patch_size+1+time_num_layers+2+embed_dim+128+num_heads+8+alpha+0.0'
               '+mlp_ratios+1.0+epoch+50+lr+0.001+gating+attn')
BASE_DIR = {c: 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_' + t + '_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx'
            for c, t in (('Q0', 'nqf0'), ('Q1', 'nqf1'), ('Q2', 'nqf2'))}   # the smoke folders (written out here)


MAN = json.load(open(os.path.join(HERE, 'qa31_shd_config_manifest.json')))


def dec(v):
    return torch.device(v['__device__']) if isinstance(v, dict) and set(v) == {'__device__'} else v


def config(c, s, best, vbest=700, d=None):
    """a full config.pt (Codex BN P2-2): the manifest base + delta + run-specific keys of the run folder d; the hand-written subset
    (config_hand) must agree with it"""
    cfg = {k: dec(v) for k, v in MAN['base'].items()}
    cfg.update(seed=int(s), cond=c, neo_qform=QF[c], model_params=PAR[c][0], model_params_used=PAR[c][1], best_epoch=best,
               best_val_acc=vbest / 827, date='261223')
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
                neo_mtq='none', neo_key_neo=0, neo_mcal=0, neo_qform=QF[c], neo_neuron='pop_lif', neo_where='both', pop_soma_init=0.5,
                hippo_xattn=True, hippo_xattn_mode='query', neo_grad=1.0, neo_res='ms', neo_readout='memd', neo_linrec=1, hippo_ssa=False)


def row_vals(c, s, k, ac=120., mac=20., rho=0.18, best=40, vbest=700, root=None):
    """values of one run; the default energy: 0.9 x 120 + 4.6 x 20 = 200 uJ"""
    p, ku, ks, kv = preds(k)
    syn = 0.9 * float(f'{ac:.4f}') + 4.6 * float(f'{mac:.4f}')
    nm = 7.1
    u = SUB['unseen45']
    d = dict(exp='nsmt_flif_v1_shd_qa30', dataset='SHD', cond=c, pe='0', seed=s, epochs='50', epochs_run='50', acc=f'{k / N:.6f}',
             macro_f1=f'{f1m(YTE, p):.6f}', n=str(N), total_op_M=f'{ac + mac + 30:.4f}', AC_op_M=f'{ac:.4f}', MAC_op_M=f'{mac:.4f}',
             params_M=f'{PAR[c][0] / 1e6:.6f}', syops_firing_rate='0.500000', syn_energy_uJ=f'{syn:.6f}', neuron_lif_uJ='4.700000',
             neuron_model_fft_uJ=f'{nm:.6f}', neuron_model_direct_uJ=f'{nm:.6f}', total_fft_uJ=f'{float(f"{syn:.6f}") + nm:.6f}',
             total_direct_uJ=f'{float(f"{syn:.6f}") + nm:.6f}', rho_neo=f'{rho:.6f}', rho_hippo='0.090000',
             n_spiking_layers=NL[c], acc_unseen45=f'{ku / NU:.6f}', macro_f1_unseen45=f'{f1m(YTE[u], p[u]):.6f}',
             n_unseen45=str(NU), acc_seen_train=f'{ks / NS:.6f}', n_seen_train=str(NS), acc_val_spk=f'{kv / NV:.6f}', n_val_spk=str(NV),
             best_epoch=str(best), val_acc_best=f'{vbest / 827:.6f}', params=str(PAR[c][0]), params_used=str(PAR[c][1]), time_s='2700',
             sha=SHA, dir='/x')
    if root:
        d['dir'] = os.path.join(root, 'SHD', '261223', BASE_PARENT.format(c=c, s=s), BASE_DIR[c].format(s=s))
    return d, p


def line(d):
    return 'RESULT ' + ' '.join(f'{a}={b}' for a, b in d.items())


def state(c, s, share=(0.4, 0.3, 0.2, 0.1)):
    """a small state dict of condition c (Q2 alone carries the query-LIF buffers)"""
    w = {'head.weight': torch.ones(20, 128) * int(s), 'encoding.emb_bn.weight': torch.ones(128)}
    if c == 'Q0':
        w['data_block.0.ssa.q_linear.weight'] = torch.ones(128, 128)
    else:
        W = torch.ones(128, 512, dtype=torch.float64)
        for j, v in enumerate(share):
            W[:, j * 128:(j + 1) * 128] = v ** 0.5
        w['data_block.0.ssa.q_linear.weight'] = W.float()
    if c == 'Q2':
        w['data_block.0.ssa.q_lif.neuron.tau'] = torch.tensor(2.0); w['data_block.0.ssa.q_lif.neuron.b'] = torch.tensor(1.0)
    return w


def sig(sd):                                                         # hand copy of the signature formula
    return hashlib.sha256('\n'.join(k + ':' + str(tuple(v.shape)) + ':' + str(v.dtype) for k, v in sorted(sd.items())).encode()).hexdigest()


J.KEYSIG = {c: sig(state(c, '42')) for c in QF}


def write_run(d, p, best=40, vbest=700, qfire=0.08, share=(0.4, 0.3, 0.2, 0.1), attn=('100000.0', '80000.0', '0.162000')):
    rd = d['dir']; ms = os.path.join(rd, 'model_state'); lg = os.path.join(rd, 'log')
    os.makedirs(ms); os.makedirs(lg)
    c, s = d['cond'], d['seed']
    torch.save(config(c, s, best, vbest, rd), os.path.join(ms, 'config.pt'))
    torch.save(state(c, s, share), os.path.join(ms, 'checkpoint.pth')); torch.save(state(c, s), os.path.join(ms, 'best+model.pt'))
    fk = ['acc', 'macro_f1', 'n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ', 'neuron_lif_uJ',
          'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers']
    with open(os.path.join(lg, 'final+result.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['weights', 'score', 'acc', 'macro_f1'] + [f'f1_{i}' for i in range(20)] + fk[2:] + ['kappa'])
        wr.writerow(['best', d['acc'], d['acc'], d['macro_f1']] + ['0.500000'] * 20 + [d[k] for k in fk[2:]] + ['5.1'])
    va = [400 + 7 * e if e < best else vbest - 5 for e in range(50)]      # 400 + 7 x 39 = 673 < 700: one maximum
    va[best] = vbest
    with open(os.path.join(lg, 'best_log_0.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['epoch', 'train_loss', 'train_ce', 'val_acc', 'val_macro_f1'])
        for e in range(50):
            wr.writerow([e, '1.000000', '1.000000', f'{va[e] / 827:.6f}', '0.500000'])
    open(os.path.join(lg, 'best_epoch.txt'), 'w').write(f'{best} {vbest / 827:.6f}\n')
    np.savez(os.path.join(lg, 'test_probs.npz'), P=probs(p), Y=YTE, units=np.arange(N))
    u = SUB['unseen45']
    sp = dict(acc_all=d['acc'], macro_f1_all=d['macro_f1'], n_all=str(N), acc_unseen45=d['acc_unseen45'],
              macro_f1_unseen45=d['macro_f1_unseen45'], n_unseen45=str(NU), acc_seen_train=d['acc_seen_train'], macro_f1_seen_train='0.5',
              n_seen_train=str(NS), acc_val_spk=d['acc_val_spk'], macro_f1_val_spk='0.5', n_val_spk=str(NV))
    for k in range(12):
        m = KTE == k
        sp[f'acc_spk{k}'] = f'{(p[m] == YTE[m]).mean():.6f}'
    with open(os.path.join(lg, 'speaker_result.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(list(sp)); wr.writerow(list(sp.values()))
    with open(os.path.join(lg, 'attn_ops.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['n', 'qk_adds_per_sample', 'av_adds_per_sample', 'attn_uJ'])
        wr.writerow([N] + list(attn))
    QL = 'fr:data_block.0.ssa.q_lif.neuron'
    FRS = ['fr:encoding.emb_lif.neuron', 'fr:encoding_neo.emb_lif.neuron', 'fr:time_block.Mem.0.lif.neuron', 'fr:time_block.Mem.1.lif.neuron',
           'fr:data_block.0.ssa.k_lif.neuron', 'fr:data_block.0.ssa.v_lif.neuron'] + ([QL] if c == 'Q2' else []) + [
           'fr:data_block.0.ssa.attn_lif.neuron', 'fr:data_block.0.ssa.proj_linear.lif.neuron', 'fr:data_block.0.mlp.fc1.lif.neuron',
           'fr:data_block.0.mlp.fc2.lif.neuron']                    # the smoke header (written out here)
    SIL = ['silent:encoding_neo.emb_lif.neuron', 'silent:time_block.Mem.0.lif.neuron', 'silent:time_block.Mem.1.lif.neuron']
    cols = FRS + SIL + ['q_norm', 'gnorm_neo', 'gnorm_hippo', 'gnorm_head', 'epoch_s', 'val_acc']
    with open(os.path.join(lg, 'diag.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['epoch'] + cols)
        for e in range(-1, 50):
            r = {k: '0.1' for k in FRS}
            r.update({k: '0.2' for k in SIL}, **{QL: f'{qfire:.6f}'}, q_norm='3.0',
                     gnorm_neo='nan' if e < 0 else '0.5', gnorm_hippo='nan' if e < 0 else '0.5', gnorm_head='nan' if e < 0 else '0.5',
                     epoch_s='' if e < 0 else '50.0', val_acc='' if e < 0 else f'{va[e] / 827:.6g}')
            wr.writerow([e] + [r[k] for k in cols])


def build(spec, where, over=None):
    """spec: cond -> 5 correct counts (Q0 / Q1 / Q2); over: cond -> dict of row_vals / write_run options. Writes raw.txt and the runs."""
    root = os.path.join(where, 'log'); os.makedirs(root)
    lines = []
    for c, ks in spec.items():
        for s, k in zip(SEEDS, ks):
            o = dict((over or {}).get(c, {}))
            wr = {x: o.pop(x) for x in ('qfire', 'share', 'attn') if x in o}
            if isinstance(wr.get('qfire'), dict):
                wr['qfire'] = wr['qfire'].get(s, 0.08)
            d, p = row_vals(c, s, k, root=root, **o)
            write_run(d, p, best=o.get('best', 40), vbest=o.get('vbest', 700), **wr)
            lines.append(line(d))
    open(os.path.join(where, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    return where


REF = os.path.join(HERE, 'results', 'flif-v1-shd-qa30-smoke', 'raw.txt')
ref = {(x.split()[3], x.split()[4]): x for x in open(REF)}


def gl(cond, pe='pe=0', sha='6dd0070fc'):
    t = ref[(f'cond={cond}', pe)].replace(' sha=6dd0070fc ', f' sha={sha} ')
    return t.replace(' time_s=', ' time_s=1').rsplit(' dir=', 1)[0] + ' dir=/new/run\n'


GATE_RAW = os.path.join(TMP, 'gate_raw.txt')
open(GATE_RAW, 'w').write(gl('F', sha=SHA))


def judge(where, sha=SHA, rows_only=False, extra=(), expect_stop=None, name='', gate_raw=GATE_RAW):
    argv = ['--raw', os.path.join(where, 'raw.txt'), '--sha', sha, '--out', os.path.join(where, 'o')]
    argv += ['--rows-only'] if rows_only else ['--npz', MINI, '--log_root', os.path.join(where, 'log'), '--gate_raw', gate_raw]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            out = J.main(argv + list(extra))
    except J.Stop as e:
        ok = expect_stop is not None and expect_stop in str(e)
        (PASS if ok else FAIL).append(f'{name}: stop "{e}"' + ('' if ok else f' (want {expect_stop!r})'))
        return None
    if expect_stop is not None:
        FAIL.append(f'{name}: no stop (want {expect_stop!r})')
        return None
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


# hand-made gaps (1 count = 100 / 2264 = 0.0442 %p; 12 counts = 0.530 %p, 11 = 0.486 %p); default energy 200 uJ for every new run
Q0 = ks([3] * 5)                                   # G4 Q0 - F: 3 counts = 0.133 %p every seed; energy 200 / ~216 -> bar A pass
Q1 = [k + 12 for k in Q0]                          # G1 Q1 - Q0: 12 counts every seed -> better
Q2 = [k - 1 for k in Q1]                           # G2 Q1 - Q2: 1 count -> no clear difference, bar A not reached (0.044 %p)
SPEC = {'Q0': Q0, 'Q1': Q1, 'Q2': Q2}

# ------------------------------------------------------------------------------------------------- 1. full path with artifacts
W = build(SPEC, os.path.join(TMP, 'base'))
o = judge(W, name='base full')
C, R = o['comparisons'], o['readings']
eq('registered reading', o['registered_reading'], True)
eq('registration record: gate re-checked, 15 rows, 15 run folders', (o['registration']['gate_passed'], o['registration']['rows'],
   o['registration']['artifacts'], o['registration']['gate']['fields']), (True, 15, 15, 35))
eq('decision.json has no NaN (allow_nan=False)', 'NaN' not in open(os.path.join(W, 'o', 'decision.json')).read(), True)
eq('manifest records diag.csv and best+model.pt hashes', all(set(v) >= {'diag_sha256', 'best_model_sha256', 'checkpoint_sha256'}
   for v in json.load(open(os.path.join(W, 'o', 'manifest.json')))['runs'].values()), True)
eq('manifest written', os.path.isfile(os.path.join(W, 'o', 'manifest.json')), True)
eq('G1 better / shown', (C['G1']['accuracy_verdict'], R['G1']), ('better', 'shown'))
eq('G1 mean exact 12 counts', C['G1']['mean_exact'], str(__import__('fractions').Fraction(1200, 2264)))
eq('G2 1 count: no clear difference, not shown (0.044 %p < 0.1)', (C['G2']['accuracy_verdict'], R['G2']), ('no clear difference', 'not shown'))
eq('G3 Q1 - F 15 counts: better', (C['G3']['accuracy_verdict'], R['G3']), ('better', 'shown'))
eq('G4 Q0 - F 3 counts: bar only (energy 200 / ~216 <= 1.5)', R['G4'], 'bar only')
eq('G3 = G1 + G4 (exact)', o['g3_is_g1_plus_g4'], True)
eq('branch label shown', o['labels']['branch_label'].startswith('SHD, 100 tokens, relative position bias off: in this retrained comparison '
                                                                 'of two readout configurations, the query read from the 4 branch states (Q1) '
                                                                 'is clearly better'), True)
eq('branch label names the changed parts and is not a stage-2 test', 'input information, projection capacity' in o['labels']['branch_label']
   and 'not a test of stage 2' in o['labels']['branch_label'], True)
eq('branch label: +49,152 parameters, last soma note', '+49,152 parameters vs W0' in o['labels']['branch_label']
   and "the last soma is not on Q1's task-loss path" in o['labels']['branch_label'], True)
eq('Q2 activity pass (0.08)', o['q2_activity']['result'], 'pass')
eq('spike label: no clear difference', 'no clear difference between the graded (Q1) and the spike (Q2)' in o['labels']['spike_label'], True)
eq('reference label: shown, G4 bar only beside it, +65,536', 'clearly better than the reference F' in o['labels']['reference_label']
   and 'Q0 - F (a learned projection on the soma membrane): bar only' in o['labels']['reference_label']
   and '+65,536' in o['labels']['reference_label'], True)
eq('report only Q1 - L / Q1 - D / Q2 - F present', sorted(o['report_only']), ['Q1 - D', 'Q1 - L', 'Q2 - F'])
eq('report only: no verdict / bar / reading (Codex BN P2-5)', all(not ({'accuracy_verdict', 'bar', 'bar_rev', 'reading'} & set(v))
   for v in list(o['report_only'].values()) + o['report_only_subsets']), True)
eq('report-only rows in the summary have no verdict column', '| Q1 - L | ' in open(os.path.join(W, 'o', 'summary.md')).read()
   and 'better | ' not in [x for x in open(os.path.join(W, 'o', 'summary.md')) if x.startswith('| Q1 - L |')][0], True)
eq('Q1 - D mean (stored D counts)', round(o['report_only']['Q1 - D']['mean_d'], 6),
   round(100 * (sum(Q1) - (1558 + 1659 + 1753 + 1723 + 1610)) / 5 / 2264, 6))
eq('branch shares 0.4 / 0.3 / 0.2 / 0.1', [round(x, 6) for x in o['cells']['Q1']['branch_share']['42']], [0.4, 0.3, 0.2, 0.1])
eq('cells have stored F / L / D and new Q0 / Q1 / Q2', sorted(o['cells']), ['D', 'F', 'L', 'Q0', 'Q1', 'Q2'])
eq('F cell = stored qa30 F accuracy', round(o['cells']['F']['acc'], 4), round(100 * sum(FK.values()) / 5 / 2264, 4))

# ---------------------------------------------------------------------------------------- 2. artifact fail-closed
RAW = os.path.join(W, 'raw.txt')
rd = lambda c, s: os.path.join(W, 'log', 'SHD', '261223', BASE_PARENT.format(c=c, s=s), BASE_DIR[c].format(s=s))
Q1D, Q2D, Q0D = rd('Q1', '42'), rd('Q2', '42'), rd('Q0', '42')
l1 = [x for x in open(RAW) if ' cond=Q1 pe=0 seed=42 ' in x][0]
l2 = [x for x in open(RAW) if ' cond=Q2 pe=0 seed=42 ' in x][0]
with mutate(RAW, edit_text(l1, l1.replace(Q1D, Q2D))):
    judge(W, expect_stop='differ from the registered ones', name='Q1 row pointing at the Q2 folder')
C1 = lambda **kw: (lambda p: torch.save(dict(config('Q1', '42', 40, 700, Q1D), **kw), p))
with mutate(os.path.join(Q1D, 'model_state', 'config.pt'), C1(neo_qform='branch_proj_lif')):
    judge(W, expect_stop='neo_qform', name='Q1 config with the Q2 readout')
with mutate(os.path.join(Q0D, 'model_state', 'config.pt'),
            lambda p: torch.save({k: v for k, v in config('Q0', '42', 40, 700, Q0D).items() if k != 'neo_qform'}, p)):
    judge(W, expect_stop='neo_qform', name='config without neo_qform')
with mutate(os.path.join(Q1D, 'model_state', 'config.pt'), C1(neo_linrec=0)):
    judge(W, expect_stop='neo_linrec', name='config linrec off')
with mutate(os.path.join(Q1D, 'model_state', 'config.pt'), C1(neo_mcal=1)):
    judge(W, expect_stop='neo_mcal', name='config M_cal on')
for k_, v_ in (('pop_taus', '2,8,16,32'), ('neo_reset', 'zero'), ('num_layers', 2), ('head_pool', 'max'), ('time_steps', 8)):
    with mutate(os.path.join(Q1D, 'model_state', 'config.pt'), C1(**{k_: v_})):
        judge(W, expect_stop=k_, name=f'config {k_} changed (a manifest-only key, Codex BN P2-2)')
with mutate(os.path.join(Q1D, 'model_state', 'config.pt'), C1(best_val_acc=0.5)):
    judge(W, expect_stop='best_val_acc', name='config best_val_acc != the row')
with mutate(os.path.join(Q1D, 'model_state', 'config.pt'), C1(extra_key=1)):
    judge(W, expect_stop='<keys>', name='config with an extra key')
with mutate(os.path.join(Q1D, 'model_state', 'config.pt'), C1(num_heads=8.0)):
    judge(W, expect_stop='num_heads', name='config num_heads 8.0 (type)')
with mutate(os.path.join(Q1D, 'model_state', 'config.pt'), C1(save_log_path='/elsewhere/log')):
    judge(W, expect_stop='save_log_path', name='config save path elsewhere')
with mutate(os.path.join(Q1D, 'model_state', 'checkpoint.pth'), lambda p: torch.save({'x': torch.zeros(1)}, p)):
    judge(W, expect_stop='not the registered Q1 model', name='checkpoint without q_linear')
with mutate(os.path.join(Q1D, 'model_state', 'checkpoint.pth'), lambda p: torch.save(state('Q0', '42'), p)):
    judge(W, expect_stop='not the registered Q1 model', name='Q1 checkpoint with a D x D projection (a Q0 state dict)')
with mutate(os.path.join(Q1D, 'model_state', 'checkpoint.pth'), lambda p: torch.save(state('Q2', '42'), p)):
    judge(W, expect_stop='not the registered Q1 model', name='Q1 folder holding a Q2 checkpoint (Codex BN P2-1)')
with mutate(os.path.join(Q2D, 'model_state', 'checkpoint.pth'), lambda p: torch.save(state('Q1', '42'), p)):
    judge(W, expect_stop='not the registered Q2 model', name='Q2 folder holding a Q1 checkpoint (no query-LIF buffers)')
with mutate(os.path.join(Q2D, 'model_state', 'best+model.pt'), lambda p: torch.save({}, p)):
    judge(W, expect_stop='best+model.pt is not a state dict', name='empty best+model.pt')
def nan_w(p):
    w = state('Q1', '42'); w['data_block.0.ssa.q_linear.weight'][0, 0] = float('nan'); torch.save(w, p)
with mutate(os.path.join(Q1D, 'model_state', 'checkpoint.pth'), nan_w):
    judge(W, expect_stop='non-finite', name='NaN in W1')
def zero_w(p):
    w = state('Q1', '42'); w['data_block.0.ssa.q_linear.weight'].zero_(); torch.save(w, p)
with mutate(os.path.join(Q1D, 'model_state', 'checkpoint.pth'), zero_w):
    judge(W, expect_stop='squared sum', name='W1 all zero')
dg2 = os.path.join(Q2D, 'log', 'diag.csv')
QLC = 'fr:data_block.0.ssa.q_lif.neuron'
with mutate(dg2, lambda p: open(p, 'w').write(open(p + '.keep').read().replace(',' + QLC, ',fr:other'))):
    judge(W, expect_stop='diag.csv columns differ', name='Q2 diag without the query-LIF column')
with mutate(dg2, lambda p: open(p, 'w').write(open(p + '.keep').read().replace(',' + QLC, ',fr:other.ssa.q_lif.neuron'))):
    judge(W, expect_stop='diag.csv columns differ', name='Q2 diag with another module ending in ssa.q_lif.neuron (Codex BN P1-4)')
with mutate(dg2, lambda p: open(p, 'w').write(open(p + '.keep').read().replace(',fr:data_block.0.ssa.k_lif.neuron', ',' + QLC))):
    judge(W, expect_stop='repeats a column', name='Q2 diag with the query-LIF column twice')
def fire12(p):
    L_ = open(p + '.keep').read().split('\n'); h = L_[0].split(','); i = h.index(QLC)
    for j in range(1, len(L_)):
        if L_[j]:
            r = L_[j].split(','); r[i] = '1.2'; L_[j] = ','.join(r)
    open(p, 'w').write('\n'.join(L_))
with mutate(dg2, fire12):
    judge(W, expect_stop='outside [0, 1]', name='Q2 query firing 1.2')
dg1 = os.path.join(Q1D, 'log', 'diag.csv')
with mutate(dg1, lambda p: open(p, 'w').write(open(p + '.keep').read().replace('fr:encoding.emb_lif.neuron', QLC))):
    judge(W, expect_stop='diag.csv columns differ', name='Q1 diag with a query-LIF column')
def val_off(p):
    L_ = open(p + '.keep').read().split('\n'); r = L_[11].split(','); r[-1] = '0.999'; L_[11] = ','.join(r)
    open(p, 'w').write('\n'.join(L_))
with mutate(dg1, val_off):
    judge(W, expect_stop='differs from best_log_0.csv', name='diag validation accuracy != the epoch log (Codex BN P2-2)')
tp = os.path.join(Q1D, 'log', 'test_probs.npz')
def flip_one(p):
    q = dict(np.load(p)); P = q['P'].copy(); i = int(np.where(P.argmax(1) == YTE)[0][0]); P[i] = 0.01; P[i, (YTE[i] + 1) % 20] = 0.81
    q['P'] = P; np.savez(p, **q)
with mutate(tp, flip_one):
    judge(W, expect_stop='counts', name='probabilities give another count')
bl = os.path.join(Q1D, 'log', 'best_log_0.csv')
with mutate(bl, lambda p: open(p, 'w').writelines(open(p + '.keep').readlines()[:-1])):
    judge(W, expect_stop='best_log_0.csv has 49 rows', name='49 epochs')
fr = os.path.join(Q1D, 'log', 'final+result.csv')
with mutate(fr, edit_text(',10,5.1', ',8,5.1')):
    judge(W, expect_stop='final+result.csv differs', name='final+result mismatch')
with mutate(fr, edit_text('weights,score,acc,macro_f1,f1_0', 'weights,score,acc,macro_f1,f1_00')):
    judge(W, expect_stop='final+result.csv columns differ', name='final+result header changed (exact column set)')
with mutate(fr, edit_text(',kappa', ',n')):
    judge(W, expect_stop='final+result.csv repeats a column', name='final+result repeated column')
with mutate(os.path.join(Q1D, 'log', 'attn_ops.csv'), lambda p: os.remove(p)):
    judge(W, expect_stop='attn_ops.csv missing', name='attn_ops missing')
with mutate(os.path.join(Q1D, 'log', 'attn_ops.csv'), edit_text('0.162000', '0.200000')):
    judge(W, expect_stop='attn_ops.csv n / values', name='attn_uJ != 0.9 pJ x adds (Codex BN P1-3)')
with mutate(os.path.join(Q1D, 'log', 'attn_ops.csv'), edit_text('100000.0,80000.0,0.162000', '-1.0,80000.0,0.072000')):
    judge(W, expect_stop='attn_ops.csv n / values', name='negative attention adds')
with mutate(MINI, lambda p: np.savez(p, y_test=YTE, spk_test=KTE, extra=np.zeros(1))):
    judge(W, expect_stop='sha256 differs', name='npz hash')
judge(W, extra=['--npz', ''], expect_stop='needs --npz', name='registered reading without npz')
STO = os.path.join(TMP, 'stored_raw.txt')
open(STO, 'w').write(open(J.STORED_RAW).read().replace(' time_s=', ' time_s=1', 1))
judge(W, extra=['--stored', STO], expect_stop='stored rows', name='stored qa30 rows changed (file hash)')
judge(W, gate_raw='', expect_stop='--gate_raw', name='registered reading without the gate (Codex BN P1-1)')
GBAD = os.path.join(TMP, 'gate_bad.txt'); open(GBAD, 'w').write(gl('F', sha=SHA).replace(' macro_f1=0.286096 ', ' macro_f1=0.286097 '))
judge(W, gate_raw=GBAD, expect_stop='gate mismatch', name='registered reading with a failed gate')
GSHA = os.path.join(TMP, 'gate_sha.txt'); open(GSHA, 'w').write(gl('F', sha='fed4321'))
judge(W, gate_raw=GSHA, expect_stop='want the registered', name='registered reading with a gate of another commit')
o = judge(W, rows_only=True, name='rows only')
eq('rows-only is not a registered reading', (o['registered_reading'], o['registration']['registered'], o['registration']['gate_passed']),
   (False, False, False))

# --------------------------------------------------------------- 3. Q2 activity, labels, bars (full path: the activity needs diag.csv)
o = judge(build(SPEC, os.path.join(TMP, 'silent'), over={'Q2': {'qfire': {'7': 0.0005}}}), name='Q2 low activity in one seed')
eq('Q2 activity: low activity (0.0005 < 0.001 in seed 7)', o['q2_activity']['result'], 'low activity')
eq('spike label withheld: low activity, numbers stand', o['labels']['spike_label'].startswith('G2 label withheld: low Q2 query activity')
   and 'not a proof of silence' in o['labels']['spike_label'], True)
eq('G2 verdict / reading kept under low activity', (o['comparisons']['G2']['accuracy_verdict'], o['readings']['G2']),
   ('no clear difference', 'not shown'))
o = judge(build(SPEC, os.path.join(TMP, 'allsilent'), over={'Q2': {'qfire': 0.0, 'attn': ('0.000000', '0.000000', '0.000000')}}),
          name='Q2 completely silent (zero attention adds, Codex BN P1-3)')
eq('full silence: the judge reads G1 / G3 / G4 and withholds only the G2 label',
   (o is not None and o['readings']['G1'], o and o['q2_activity']['result'], o and o['labels']['spike_label'][:17]),
   ('shown', 'low activity', 'G2 label withheld'))
eq('zero attention adds recorded in the flags', o is not None and sum('attention adds' in f for f in o['flags']), 5)
o = judge(build(SPEC, os.path.join(TMP, 'edge'), over={'Q2': {'qfire': {'7': 0.001}}}), name='Q2 firing exactly at the threshold')
eq('Q2 activity pass at 0.001', o['q2_activity']['result'], 'pass')
SP2 = {'Q0': ks([0] * 5), 'Q1': ks([-12] * 5), 'Q2': ks([0] * 5)}
o = judge(build(SP2, os.path.join(TMP, 'rev')), name='reversed')
eq('G1 -12 counts: worse / reversed', o['readings']['G1'], 'reversed')
eq('branch label reversed', 'the soma-membrane query (Q0) is clearly better' in o['labels']['branch_label'], True)
eq('G2 Q1 - Q2 -12: reversed, spike label limited to stage 1 (Codex BN P2-7)', (o['readings']['G2'],
   'in stage 1 (soma kept), adding the query LIF (Q2) gave a clearly higher accuracy' in o['labels']['spike_label'],
   'stage 2' in o['labels']['spike_label'].replace('stage 1', '')), ('reversed', True, False))
eq('G3 reversed: F clearly better', 'the reference F is clearly better' in o['labels']['reference_label'], True)
SP3 = {'Q0': ks([0] * 5), 'Q1': ks([12] * 3 + [-2] * 2), 'Q2': ks([0] * 5)}
o = judge(build(SP3, os.path.join(TMP, 'three')), name='3 / 5 seeds')
eq('G1 mean (36 - 4) / 5 = 6.4 counts, 3 / 5: no clear difference, bar A pass (0.283 %p, energy 1.0)', (o['readings']['G1'],
   o['comparisons']['G1']['pos']), ('bar only', 3))
SP4 = {'Q0': ks([0] * 5), 'Q1': ks([-3] * 5), 'Q2': ks([0] * 5)}
o = judge(build(SP4, os.path.join(TMP, 'revbar')), name='reverse bar')
eq('G1 -3 counts with equal energy: reverse bar only', o['readings']['G1'], 'reverse bar only')
eq('branch label + bar B note', '(reverse adoption bar B passed only; no accuracy claim)' in o['labels']['branch_label'], True)
o = judge(build(SP4, os.path.join(TMP, 'bar15'), over={'Q0': {'ac': 120., 'mac': 20.}, 'Q1': {'ac': 180., 'mac': 30.}}), name='bar B 1.5')
eq('G1 energy Q1 / Q0 = 300 / 200 = 1.5; bar B ratio Q0 / Q1 = 0.667 -> pass (not on the boundary)', o['comparisons']['G1']['bar_rev'], 'pass')
SP5 = {'Q0': ks([0] * 5), 'Q1': ks([3] * 5), 'Q2': ks([0] * 5)}
o = judge(build(SP5, os.path.join(TMP, 'bar15a'), over={'Q0': {'ac': 120., 'mac': 20.}, 'Q1': {'ac': 180., 'mac': 30.}}), name='bar A 1.5')
eq('G1 +3 counts at energy exactly 1.5x: bar A withheld -> reading bar withheld, verdict kept (Codex BN P1-2)',
   (o['comparisons']['G1']['bar'], o['readings']['G1'], o['verdicts']['G1']), ('withheld', 'bar withheld', 'no clear difference'))
eq('bar-withheld branch label keeps the verdict', 'no clear difference between the branch-state query' in o['labels']['branch_label']
   and 'bar reading withheld; the accuracy verdict stands' in o['labels']['branch_label'], True)
o = judge(build({'Q0': ks([0] * 5), 'Q1': ks([12] * 5), 'Q2': ks([0] * 5)}, os.path.join(TMP, 'shownbar'),
                over={'Q0': {'ac': 120., 'mac': 20.}, 'Q1': {'ac': 180., 'mac': 30.}}), name='shown with the bar withheld')
eq('settled verdict kept when the bar is withheld (qa30 BD P2-6)', (o['comparisons']['G1']['bar'], o['readings']['G1']), ('withheld', 'shown'))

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
last = row_vals('Q2', '1024', SPEC['Q2'][-1])[0]
def withL(**kw):
    return good[:-1] + [line(dict(last, **kw))]
run_rows(good[:-1], '(Q2, seed 1024) missing', expect_stop='(Q2, seed 1024) missing')
run_rows(good + [good[0]], 'duplicate', expect_stop='duplicate')
run_rows(good + ['SKIP(rc=1, no result) cond=Q1 pe=0 seed=42'], 'skip line', expect_stop='not a RESULT line')
run_rows(good + [''], 'empty line', expect_stop='empty line')
run_rows(good, 'other sha', expect_stop='sha', sha='def5678')
run_rows(withL(sha='def5678'), 'two shas', expect_stop='sha')
run_rows(withL(epochs_run='49'), 'early stop', expect_stop='epochs_run=49')
run_rows(withL(acc='0.883400'), 'not a count ratio', expect_stop='count ratio')
run_rows(withL(params='455681'), 'params', expect_stop='params')
run_rows(withL(n_spiking_layers='10'), 'Q2 layers 10 (want 11)', expect_stop='n_spiking_layers=10')
run_rows(withL(syn_energy_uJ='200.100000'), 'syn energy != AC / MAC', expect_stop='syn_energy_uJ')
q0r = row_vals('Q0', '1024', SPEC['Q0'][-1])[0]
run_rows(good + [line(dict(q0r, cond='F', params='390144', params_used='300544', params_M='0.390144'))], 'a stored condition (F) in the new file',
         expect_stop='not registered in this file')
run_rows(good[:-1] + [line(last).replace('cond=Q2', 'cond=Q3')], 'cond Q3', expect_stop='unexpected condition')
run_rows(good[:-1] + [line(last).replace(' pe=0 ', ' pe=1 ')], 'pe 1', expect_stop='pe=1')
q0row = row_vals('Q0', '42', SPEC['Q0'][0])[0]
run_rows([line(dict(q0row, params='455680', params_used='366080'))] + good[1:], 'Q0 with the Q1 parameter count', expect_stop='params')

# --------------------------------------------------------------------------------------------------------- 5. gate and precheck
def gate(lines, name, expect_stop=None, sha='6dd0070fc', ref_path=REF):
    w = tempfile.mkdtemp(dir=TMP)
    open(os.path.join(w, 'g.txt'), 'w').write(''.join(lines))
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            out = J.main(['--gate', '--raw', os.path.join(w, 'g.txt'), '--ref', ref_path, '--sha', sha])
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
bad_ref = os.path.join(TMP, 'ref_bad.txt'); open(bad_ref, 'w').write(open(REF).read().replace('acc=0.339664', 'acc=0.340106'))
gate([gl('F')], 'changed reference', ref_path=bad_ref, expect_stop='gate reference')
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    o = J.main(['--precheck', '--sha', SHA])
eq('precheck: the 30 stored qa30 rows', o, dict(stored=30))
eq('the manifest base = the hand-written registered subset (independent copy)', all(
   type(dec(MAN['base'][k])) is type(v) and dec(MAN['base'][k]) == v for k, v in config_hand('Q1', '42', 0).items()
   if k not in ('seed', 'cond', 'neo_qform', 'model_params', 'model_params_used', 'best_epoch', 'best_val_acc')), True)
eq('manifest: 154 base keys, epoch 50, root_path dataset', (len(MAN['base']), MAN['base']['epoch'], MAN['base']['root_path']),
   (154, 50, 'dataset'))
try:
    with contextlib.redirect_stdout(io.StringIO()):
        J.main(['--precheck', '--sha', SHA, '--stored', STO])
    FAIL.append('precheck with a changed stored file: no stop')
except J.Stop as e:
    (PASS if 'stored rows' in str(e) else FAIL).append(f'precheck with a changed stored file: stop "{e}"')
eq('registered parameter counts = the smoke rows (independent copy)', all(J.PARAMS[c] == PAR[c] for c in PAR), True)
eq('registered folder names = the smoke folders (independent copy)', all(J.BASE[c] == BASE_DIR[c] for c in PAR), True)
eq('spiking-layer counts = the smoke rows', all(str(J.NLAYERS[c]) == NL[c] for c in NL), True)

shutil.rmtree(TMP)
print('\n'.join(('FAIL ' + x) for x in FAIL))
if os.environ.get("QA31_VERBOSE"): print("\n".join("PASS " + x for x in PASS))
print(f'{len(PASS)} PASS, {len(FAIL)} FAIL')
sys.exit(1 if FAIL else 0)
