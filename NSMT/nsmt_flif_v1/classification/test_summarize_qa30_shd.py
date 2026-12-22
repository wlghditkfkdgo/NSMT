"""MODI 2026-12-23 (qa30; rewritten after Codex plan audit BD P1-1 / P1-3 / P1-5 / P2-6): tests of summarize_qa30_shd.py on synthetic
rows and synthetic run folders (nothing trained). The fixture is self-consistent (BD P1-3): syn energy = 0.9 AC + 4.6 MAC of the printed
op counts, totals = syn + neuron energy, D has 8 spiking layers, every accuracy / macro-F1 comes from the predictions written to
test_probs.npz, the folders, config.pt values and types are an independent hand copy of the runner's options. Expected verdicts are
written by hand from the rule (not computed with the judge's functions). The SHD test labels / speakers are read from the local npz
(read only) into a small npz whose hash replaces the registered one for these tests.
usage (classification folder): python test_summarize_qa30_shd.py    (TMPDIR decides where the temporary fixture goes)
"""
import contextlib
import csv
import hashlib
import io
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa30_shd as J  # noqa: E402

SEEDS = ('42', '7', '2026', '123', '1024')
PAR = {'F': (390144, 300544), 'M': (390144, 300544), 'S': (390144, 300544), 'P': (402944, 313344), 'L': (390400, 300800),
       'D': (192256, 192256)}
N, NU, NS, NV = 2264, 1840, 381, 43
SHA = 'abc1234'
PASS, FAIL = [], []
TMP = tempfile.mkdtemp(prefix='qa30judge_')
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
BASE_DIR = dict(F='seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx',
                M='seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nomem_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx',
                S='seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nshuf_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx',
                P='seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nomem_nqpos_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx',
                L='seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nlf_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx',
                D='seed{s}_rec0_tau2.0_wmfull_ssaT4_nope_nalif_ts1_f0_wdx')


def config(c, s, best):
    d = dict(data='SHD', patch_size=1, token_step=1, token_pad=0, embed_dim=128, num_heads=8, mlp_ratios=1.0, keep_ratio=0.0, alpha=0.0,
             tau=2.0, bias=False, scheduler='cosine', batch_size=32, eval_bs=32, lr=0.001, weight_decay=0.0001, wd_exclude_1d=1, epoch=50,
             hippo_T=4, neuron_all='lif', gating='attn', warm_up_epoch=0, pos_emb=False, model='myModel', ssa_pe=0, num_classes=20,
             num_channels=700, seq_len=100, time_num_layers=2, neo_memoryless=c in 'MP', neo_shuffle=c == 'S', neo_qpos=int(c == 'P'),
             neo_late_fuse=int(c == 'L'), seed=int(s), cond=c, model_params=PAR[c][0], model_params_used=PAR[c][1], best_epoch=best,
             max_lr=0.005, best_val_acc=0.85, neo_mtq='none')
    if c == 'D':
        d.update(hippo_ssa=True, hippo_xattn=False, neo_linrec=0, neo_neuron='sj_lif', neo_grad=0.5)
    else:
        d.update(neo_neuron='pop_lif', neo_where='both', pop_soma_init=0.5, hippo_xattn=True, hippo_xattn_mode='query', neo_grad=1.0,
                 neo_res='ms', neo_readout='memd', neo_linrec=1, hippo_ssa=False)
    return d


def row_vals(c, s, k, ac=120., mac=20., rho=0.18, best=40, vbest=700, root=None):
    """values of one run; the default energy: 0.9 x 120 + 4.6 x 20 = 200 uJ"""
    p, ku, ks, kv = preds(k)
    syn = 0.9 * float(f'{ac:.4f}') + 4.6 * float(f'{mac:.4f}')
    nm = 7.1 if c != 'D' else 4.8
    u = SUB['unseen45']
    d = dict(exp='nsmt_flif_v1_shd_qa30', dataset='SHD', cond=c, pe='0', seed=s, epochs='50', epochs_run='50', acc=f'{k / N:.6f}',
             macro_f1=f'{f1m(YTE, p):.6f}', n=str(N), total_op_M=f'{ac + mac + 30:.4f}', AC_op_M=f'{ac:.4f}', MAC_op_M=f'{mac:.4f}',
             params_M=f'{PAR[c][0] / 1e6:.6f}', syops_firing_rate='0.500000', syn_energy_uJ=f'{syn:.6f}', neuron_lif_uJ='4.700000',
             neuron_model_fft_uJ=f'{nm:.6f}', neuron_model_direct_uJ=f'{nm:.6f}', total_fft_uJ=f'{float(f"{syn:.6f}") + nm:.6f}',
             total_direct_uJ=f'{float(f"{syn:.6f}") + nm:.6f}', rho_neo='None' if c == 'D' else f'{rho:.6f}', rho_hippo='0.090000',
             n_spiking_layers='8' if c == 'D' else '10', acc_unseen45=f'{ku / NU:.6f}', macro_f1_unseen45=f'{f1m(YTE[u], p[u]):.6f}',
             n_unseen45=str(NU), acc_seen_train=f'{ks / NS:.6f}', n_seen_train=str(NS), acc_val_spk=f'{kv / NV:.6f}', n_val_spk=str(NV),
             best_epoch=str(best), val_acc_best=f'{vbest / 827:.6f}', params=str(PAR[c][0]), params_used=str(PAR[c][1]), time_s='2700',
             sha=SHA, dir='/x')
    if root:
        d['dir'] = os.path.join(root, 'SHD', '261223', BASE_PARENT.format(c=c, s=s), BASE_DIR[c].format(s=s))
    return d, p


def line(d):
    return 'RESULT ' + ' '.join(f'{a}={b}' for a, b in d.items())


def write_run(d, p, best=40, vbest=700):
    rd = d['dir']; ms = os.path.join(rd, 'model_state'); lg = os.path.join(rd, 'log')
    os.makedirs(ms); os.makedirs(lg)
    c, s = d['cond'], d['seed']
    torch.save(config(c, s, best), os.path.join(ms, 'config.pt'))
    w = {'head.weight': torch.ones(20, 128) * int(s)}
    if c == 'P':
        w['neo_qpos_table'] = torch.full((100, 1, 1, 128), 0.01)
    torch.save(w, os.path.join(ms, 'checkpoint.pth')); torch.save({}, os.path.join(ms, 'best+model.pt'))
    fk = ['acc', 'macro_f1', 'n', 'total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ', 'neuron_lif_uJ',
          'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_spiking_layers']
    with open(os.path.join(lg, 'final+result.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['weights', 'score'] + fk + ['kappa']); wr.writerow(['best', d['acc']] + [d[k] for k in fk] + ['5.1'])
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
        wr.writerow([N, '100000.0', '80000.0', '0.162000'])
    cols = ['fr:a', 'fr:b'] + ([] if c == 'D' else ['silent:x']) + ['q_norm', 'gnorm_neo', 'gnorm_hippo', 'gnorm_head', 'epoch_s', 'val_acc']
    with open(os.path.join(lg, 'diag.csv'), 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['epoch'] + cols)
        for e in range(-1, 50):
            r = dict(**{'fr:a': '0.1', 'fr:b': '0.05', 'silent:x': '0.2'}, q_norm='nan' if c == 'D' else '3.0',
                     gnorm_neo='nan' if e < 0 else '0.5', gnorm_hippo='nan' if e < 0 else '0.5', gnorm_head='nan' if e < 0 else '0.5',
                     epoch_s='' if e < 0 else '50.0', val_acc='' if e < 0 else f'{va[e] / 827:.6f}')
            wr.writerow([e] + [r[k] for k in cols])


def build(spec, where, over=None, feat_k=1500):
    """spec: cond -> 5 correct counts; over: cond -> dict of row_vals options. Writes raw.txt, runs, the feature baseline."""
    root = os.path.join(where, 'log'); os.makedirs(root)
    lines = []
    for c, ks in spec.items():
        for s, k in zip(SEEDS, ks):
            o = dict((over or {}).get(c, {}))
            d, p = row_vals(c, s, k, root=root, **o)
            write_run(d, p, best=o.get('best', 40), vbest=o.get('vbest', 700))
            lines.append(line(d))
    open(os.path.join(where, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    fd = os.path.join(where, 'feat'); os.makedirs(fd)
    p, ku, ks, kv = preds(feat_k)
    np.savez(os.path.join(fd, 'feature_test_probs.npz'), P=probs(p), Y=YTE, units=np.arange(N))
    sub = dict(SUB, spk4=KTE == 4, spk5=KTE == 5)
    v = ' '.join(f'acc_{n}={(p[m] == YTE[m]).mean():.6f} n_{n}={int(m.sum())}' for n, m in sub.items())
    open(os.path.join(fd, 'raw.txt'), 'w').write(
        f'RESULT exp=nsmt_flif_v1_shd_qa30_feat dataset=SHD model=logreg C=1.0 features=704 acc={feat_k / N:.6f} '
        f'macro_f1={f1m(YTE, p):.6f} n={N} {v} val_acc=0.300000 n_iter=200 converged=1 time_s=30 sha={SHA}\n')
    return where


def judge(where, sha=SHA, rows_only=False, extra=(), expect_stop=None, name=''):
    argv = ['--raw', os.path.join(where, 'raw.txt'), '--sha', sha, '--out', os.path.join(where, 'o')]
    if not rows_only:
        argv += ['--npz', MINI, '--log_root', os.path.join(where, 'log'), '--feat', os.path.join(where, 'feat', 'raw.txt')]
    else:
        argv += ['--rows-only']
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
    """change one file, restore it afterwards"""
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


BASE = 2000
# hand-made gaps (counts; 1 count = 100 / 2264 = 0.0442 %p): 12 counts = 0.530 %p, 11 = 0.486 %p
SPEC = {'F': [BASE] * 5,
        'S': [BASE - 12] * 4 + [BASE + 1],            # F - S: (48 - 1) / 5 = 9.4 counts = 0.415 %p -> no clear difference
        'P': [BASE - 14] * 4 + [BASE + 1],            # F - P: (56 - 1) / 5 = 11 counts = 0.486 %p -> no clear difference (just below)
        'L': [BASE - 20] * 3 + [BASE + 2] * 2,        # F - L: 3 / 5 positive -> no clear difference despite mean 11.2 counts
        'M': [BASE - 15] * 5,                         # F - M: 15 counts = 0.663 %p, 5 / 5 -> better
        'D': [BASE + 15] * 4 + [BASE - 2]}            # F - D: -(60 - 2) / 5 = -11.6 counts = -0.512 %p, 4 / 5 negative -> worse

# ------------------------------------------------------------------------------------------------- 1. full path with artifacts
W = build(SPEC, os.path.join(TMP, 'base'), over={'M': {'rho': 0.0002}})
o = judge(W, name='base full')
C = o['comparisons']
eq('registered reading', o['registered_reading'], True)
eq('manifest written', os.path.isfile(os.path.join(W, 'o', 'manifest.json')), True)
eq('F-S verdict', C['F - S']['accuracy_verdict'], 'no clear difference')
eq('F-P verdict', C['F - P']['accuracy_verdict'], 'no clear difference')
eq('F-L verdict', C['F - L']['accuracy_verdict'], 'no clear difference')
eq('F-M verdict', C['F - M']['accuracy_verdict'], 'better')
eq('F-D verdict', C['F - D']['accuracy_verdict'], 'worse')
eq('F-P mean (exact 11 counts)', C['F - P']['mean_exact'], str(__import__('fractions').Fraction(1100, 2264)))
eq('F-L sign count', (C['F - L']['pos'], C['F - L']['neg']), (3, 2))
eq('M activity (0.0002 vs 0.18)', o['activity']['M']['result'], 'fail')
eq('P activity (0.18 vs 0.18)', o['activity']['P']['result'], 'pass')
eq('memory note', o['labels']['memory_note'].startswith('F - M shown: reported, not interpreted alone (M activity fail)'), True)
eq('order/position label', o['labels']['order_position'], 'not shown')
eq('coupling label', o['labels']['coupling'].startswith('not shown'), True)
eq('allowed: the F-M sentence carries the failed M activity', o['allowed_sentences'],
   [J.SENTENCES['F - M'] + ' (M 활성 검사 fail: 기억 기여로 해석하지 않는 수치 비교)'])
eq('feature baseline label (2000 vs 1500 counts)', o['feature_baseline']['label'], 'higher')
eq('cells spk4 present', 'acc_spk4' in o['cells']['F'], True)
eq('P qpos norm (0.01 x sqrt(12800))', round(o['cells']['P']['qpos_table_norm'][0], 6), round(0.01 * 12800 ** 0.5, 6))
eq('speaker 9 classes (16 absent)', 16 in o['speaker9_test']['classes_present'], False)

# ---------------------------------------------------------------------------------------- 2. artifact fail-closed (BD P1-3)
RAW = os.path.join(W, 'raw.txt')
rd = lambda c, s: os.path.join(W, 'log', 'SHD', '261223', BASE_PARENT.format(c=c, s=s), BASE_DIR[c].format(s=s))
FD, MD = rd('F', '42'), rd('M', '42')
# an F row copied as M: the M line replaced by the F line with cond=M (same dir = the F folder)
fline = [x for x in open(RAW) if ' cond=F pe=0 seed=42 ' in x][0]
mline = [x for x in open(RAW) if ' cond=M pe=0 seed=42 ' in x][0]
with mutate(RAW, edit_text(mline, fline.replace(' cond=F ', ' cond=M '))):
    judge(W, expect_stop='differ from the registered ones', name='F row copied as M (F folder)')
# the M folder holding an F run (config cond F)
with mutate(os.path.join(MD, 'model_state', 'config.pt'), lambda p: torch.save(config('F', '42', 40), p)):
    judge(W, expect_stop='config.pt differs', name='M folder with the F config')
with mutate(os.path.join(MD, 'model_state', 'config.pt'), lambda p: torch.save(dict(config('M', '42', 40), neo_memoryless=1), p)):
    judge(W, expect_stop='config.pt differs', name='config type int for bool')
with mutate(os.path.join(FD, 'model_state', 'config.pt'), lambda p: torch.save(dict(config('F', '42', 40), neo_linrec=0), p)):
    judge(W, expect_stop='neo_linrec', name='config linrec off')
with mutate(os.path.join(FD, 'model_state', 'config.pt'), lambda p: torch.save(dict(config('F', '42', 40), neo_mtq='member'), p)):
    judge(W, expect_stop='neo_mtq', name='config multi-timescale query on')
with mutate(os.path.join(FD, 'model_state', 'config.pt'), lambda p: torch.save(dict(config('F', '42', 40), neo_key_neo=1), p)):
    judge(W, expect_stop='neo_key_neo', name='config Neocortex keys on (qa29 option, when present)')
with mutate(os.path.join(FD, 'model_state', 'config.pt'), lambda p: torch.save(dict(config('F', '42', 40), neo_key_neo=0), p)):
    o = judge(W, name='config qa29 option present at its default')
eq('config qa29 option present at its default (0): accepted', o is not None, True)
# two rows pointing at one folder (F seed 7 -> F seed 42 folder)
f7 = [x for x in open(RAW) if ' cond=F pe=0 seed=7 ' in x][0]
with mutate(RAW, edit_text(f7, f7.replace(rd('F', '7'), FD))):
    judge(W, expect_stop='differ from the registered ones', name='shared folder')
# folder outside the log root
with mutate(RAW, edit_text(f7, f7.replace(os.path.join(W, 'log'), os.path.join(TMP, 'elsewhere')))):
    judge(W, expect_stop='is not log_root/SHD', name='outside log root')
tp = os.path.join(FD, 'log', 'test_probs.npz')
def nanprobs(p):
    q = dict(np.load(p)); q['P'] = q['P'].copy(); q['P'][5, 3] = np.nan; np.savez(p, **q)
with mutate(tp, nanprobs):
    judge(W, expect_stop='test_probs.npz shape / finiteness', name='NaN probabilities')
def flip_one(p):
    q = dict(np.load(p)); P = q['P'].copy(); i = int(np.where(P.argmax(1) == YTE)[0][0]); P[i] = 0.01; P[i, (YTE[i] + 1) % 20] = 0.81
    q['P'] = P; np.savez(p, **q)
with mutate(tp, flip_one):
    judge(W, expect_stop='counts', name='probabilities give another count')
with mutate(tp, lambda p: np.savez(p, **dict(dict(np.load(p)), units=np.arange(N)[::-1].copy()))):
    judge(W, expect_stop='units', name='units reversed')
bl = os.path.join(FD, 'log', 'best_log_0.csv')
with mutate(bl, lambda p: open(p, 'w').writelines(open(p + '.keep').readlines()[:-1])):
    judge(W, expect_stop='best_log_0.csv has 49 rows', name='49 epochs')
with mutate(bl, edit_text(f'\n10,1.000000,1.000000,{470 / 827:.6f}', f'\n10,1.000000,1.000000,{700 / 827:.6f}')):
    judge(W, expect_stop='not the first validation maximum', name='earlier tie in the validation log')
with mutate(os.path.join(FD, 'log', 'best_epoch.txt'), lambda p: open(p, 'w').write('39 0.846433\n')):
    judge(W, expect_stop='best_epoch.txt', name='best_epoch.txt')
fr = os.path.join(FD, 'log', 'final+result.csv')
with mutate(fr, edit_text(',10,5.1', ',8,5.1')):
    judge(W, expect_stop='final+result.csv differs', name='final+result mismatch')
with mutate(fr, lambda p: open(p, 'a').write(open(p + '.keep').readlines()[1])):
    judge(W, expect_stop='2 data rows', name='final+result two rows')
dg = os.path.join(FD, 'log', 'diag.csv')
with mutate(dg, edit_text('\n3,0.1,0.05,0.2,3.0,0.5', '\n3,0.1,0.05,0.2,nan,0.5')):
    judge(W, expect_stop='diag.csv epoch 3 q_norm missing', name='diag NaN query norm (F)')
with mutate(dg, edit_text('\n3,0.1,0.05,0.2,3.0,0.5', '\n3,0.1,0.05,0.2,inf,0.5')):
    judge(W, expect_stop='q_norm=inf', name='diag inf')
with mutate(os.path.join(FD, 'log', 'attn_ops.csv'), lambda p: os.remove(p)):
    judge(W, expect_stop='attn_ops.csv: missing', name='attn_ops missing')
with mutate(os.path.join(FD, 'log', 'speaker_result.csv'), edit_text(',2264,', ',2263,')):
    judge(W, expect_stop='speaker_result.csv n_all', name='speaker csv')
with mutate(os.path.join(rd('P', '42'), 'model_state', 'checkpoint.pth'), lambda p: torch.save({'x': torch.zeros(1)}, p)):
    judge(W, expect_stop='position table', name='P checkpoint without table')
mf = row_vals('F', '42', BASE)[0]['macro_f1']
with mutate(RAW, edit_text(f'macro_f1={mf} ', 'macro_f1=0.111111 ')):
    with mutate(fr, edit_text(f',{mf},', ',0.111111,')):
        judge(W, expect_stop='macro_f1 0.111111 not reproduced', name='macro-F1 not from the predictions')
with mutate(MINI, lambda p: np.savez(p, y_test=YTE, spk_test=KTE, extra=np.zeros(1))):
    judge(W, expect_stop='sha256 differs', name='npz hash')
judge(W, extra=['--npz', ''], expect_stop='needs --npz', name='registered reading without npz')
FR = os.path.join(W, 'feat', 'raw.txt')
with mutate(FR, edit_text('converged=1', 'converged=0')):
    judge(W, expect_stop='fixed fields', name='feature not converged')
with mutate(FR, edit_text(f'sha={SHA}', 'sha=def5678')):
    judge(W, expect_stop='fixed fields', name='feature other sha')
with mutate(os.path.join(W, 'feat', 'feature_test_probs.npz'), lambda p: np.savez(p, **dict(dict(np.load(p)), P=probs(preds(1400)[0])))):
    judge(W, expect_stop='not reproduced', name='feature probs')
o = judge(W, rows_only=True, name='rows only')
eq('rows-only is not a registered reading', o['registered_reading'], False)
eq('rows-only has no feature baseline', 'feature_baseline' in o, False)

# -------------------------------------------------------------------------- 3. row fail-closed (rows only; consistent fixture)
def rows(spec, over=None):
    out = []
    for c, ks in spec.items():
        for s, k in zip(SEEDS, ks):
            out.append(line(row_vals(c, s, k, **dict((over or {}).get(c, {})))[0]))
    return out


def run_rows(lines, name, expect_stop=None, sha=SHA):
    w = tempfile.mkdtemp(dir=TMP)
    open(os.path.join(w, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    return judge(w, sha=sha, rows_only=True, expect_stop=expect_stop, name=name)


good = rows(SPEC)
o = run_rows(good, 'consistent fixture')
eq('consistent fixture passes', o is not None, True)
lastD = row_vals('D', '1024', BASE - 2)[0]                          # the D seed-1024 row of SPEC
def withD(**kw):
    return good[:-1] + [line(dict(lastD, **kw))]
run_rows(good[:-1], '(D, seed 1024) missing', expect_stop='(D, seed 1024) missing')
run_rows(good + [good[0]], 'duplicate', expect_stop='duplicate')
run_rows(good + ['SKIP(rc=1, no result) cond=F pe=0 seed=42'], 'skip line', expect_stop='not a RESULT line')
run_rows(good + [''], 'empty line', expect_stop='empty line')
run_rows(good, 'other sha', expect_stop='sha', sha='def5678')
run_rows(withD(sha='def5678'), 'two shas', expect_stop='sha')
run_rows(withD(n='2263'), 'wrong n', expect_stop='n=2263')
run_rows(withD(epochs_run='49'), 'early stop', expect_stop='epochs_run=49')
run_rows(withD(acc='nan'), 'nan', expect_stop='not finite')
run_rows(withD(acc='0.883400'), 'not a count ratio', expect_stop='count ratio')
run_rows(withD(acc_val_spk=f'{1 / 43:.6f}'), 'subsets', expect_stop='speaker subsets')
run_rows(withD(params='192257'), 'params', expect_stop='params')
run_rows(withD(params_M='0.192257'), 'params_M', expect_stop='params_M')
run_rows(withD(rho_neo='0.1'), 'D rho_neo', expect_stop='rho_neo=0.1')
run_rows(withD(n_spiking_layers='10'), 'D layers 10', expect_stop='n_spiking_layers=10')
run_rows(withD(syn_energy_uJ='200.100000'), 'syn energy != AC / MAC', expect_stop='syn_energy_uJ')
run_rows(withD(total_fft_uJ='300.000000'), 'total != syn + neuron', expect_stop='total_fft_uJ')
run_rows(withD(AC_op_M='-4.0000'), 'negative ops', expect_stop='AC_op_M=-4.0000 <= 0')
run_rows(withD(total_op_M='100.0000'), 'AC + MAC > total', expect_stop='AC_op_M + MAC_op_M > total_op_M')
run_rows(good[:-1] + [line(lastD).replace(' sha=', ' extra=1 sha=')], 'extra field', expect_stop='fields differ')
run_rows(good[:-1] + [line(lastD).replace(' time_s=2700 ', ' time_s=2700 time_s=2701 ')], 'repeated key', expect_stop='a key given twice')
run_rows(good[:-1] + [line(lastD).replace('cond=D', 'cond=U')], 'cond U', expect_stop='unexpected condition')
run_rows(good[:-1] + [line(lastD).replace('seed=1024', 'seed=1')], 'seed 1', expect_stop='unexpected seed')
run_rows(good[:-1] + [line(lastD).replace(' pe=0 ', ' pe=1 ')], 'pe 1 (no bias arm)', expect_stop='pe=1')
run_rows(withD(best_epoch='50'), 'best epoch', expect_stop='best_epoch')

# -------------------------------------------------------------------------------- 4. labels, activity, bar (rows only)
o = run_rows(rows(dict(SPEC, S=[BASE - 12] * 5, P=[BASE - 12] * 4 + [BASE])), 'partial')
eq('F-S 5 x 12 counts better', o['comparisons']['F - S']['accuracy_verdict'], 'better')
eq('F-P 4 x 12 + 0 (0.424 %p) no clear', o['comparisons']['F - P']['accuracy_verdict'], 'no clear difference')
eq('partial label', o['labels']['order_position'], 'partial: only F - S (order shuffle) better')
eq('M activity default rho (pass)', o['activity']['M']['result'], 'pass')
STRONG = dict(SPEC, S=[BASE - 12] * 5, P=[BASE - 15] * 4 + [BASE + 1], L=[BASE - 12] * 5)
o = run_rows(rows(STRONG), 'consistent')
eq('F-P (60 - 1) / 5 = 11.8 counts = 0.521 %p, 4 / 5: better', o['comparisons']['F - P']['accuracy_verdict'], 'better')
eq('consistent label', o['labels']['order_position'].startswith('consistent'), True)
eq('coupling shown', o['labels']['coupling'].startswith('shown'), True)
eq('allowed sentences (S, P, both, L, M)', o['allowed_sentences'],
   [J.SENTENCES[k] for k in ('F - S', 'F - P', 'both', 'F - L', 'F - M')])
o = run_rows(rows(STRONG, over={'P': {'rho': 0.0002}}), 'P silent')
eq('P activity fail', o['activity']['P']['result'], 'fail')
eq('P failing blocks the consistent label', o['labels']['order_position'].startswith('F - S better; F - P better as a number only (P activity fail)'), True)
eq('P failing: no F-P / both sentences', [x for x in o['allowed_sentences'] if x in (J.SENTENCES['F - P'], J.SENTENCES['both'])], [])
eq('F-P accuracy verdict unchanged', o['comparisons']['F - P']['accuracy_verdict'], 'better')
o = run_rows(rows(STRONG, over={'P': {'rho': 0.018}}), 'P on the 10 % boundary')
eq('P exactly 0.1 x F: rounding corner -> withheld', o['activity']['P']['result'], 'withheld')
eq('withheld P also blocks', 'blocked' in o['labels']['order_position'], True)
o = run_rows(rows(STRONG, over={'F': {'rho': 0.0}, 'M': {'rho': 0.0}, 'P': {'rho': 0.0}}), 'F silent')
eq('F silent: M activity withheld (not pass)', o['activity']['M']['result'], 'withheld')
o = run_rows(rows(dict(SPEC, S=[BASE - 12] * 5, P=[BASE + 12] * 5)), 'mixed')
eq('mixed label', o['labels']['order_position'].startswith('mixed'), True)
o = run_rows(rows(dict(SPEC, L=[BASE - 12] * 5), over={'F': {'ac': 180., 'mac': 30.}, 'L': {'ac': 120., 'mac': 20.}}), 'bar 1.5x exactly')
eq('energy ratio 300 / 200 = 1.5', o['comparisons']['F - L']['energy_x'], 1.5)
eq('bar at 1.5x exactly: withheld', o['comparisons']['F - L']['adoption_bar'], 'withheld')
eq('settled accuracy verdict kept when the bar is withheld', o['comparisons']['F - L']['accuracy_verdict'], 'better')
eq('reading stays shown', o['comparisons']['F - L']['reading'], 'shown')
o = run_rows(rows(dict(SPEC, L=[BASE - 12] * 5), over={'F': {'ac': 220., 'mac': 30.}}), 'bar 1.68x')
eq('bar below at 1.68x', o['comparisons']['F - L']['adoption_bar'], 'below')
o = run_rows(rows(dict(SPEC, L=[BASE - 3] * 5)), 'bar only')
eq('F-L +3 counts (0.13 %p): bar pass, accuracy no clear', (o['comparisons']['F - L']['adoption_bar'], o['comparisons']['F - L']['accuracy_verdict']),
   ('pass', 'no clear difference'))
eq('reading', o['comparisons']['F - L']['reading'], 'not shown (adoption bar passed)')
o = run_rows(rows(dict(SPEC, L=[BASE - 2] * 5)), 'below bar')
eq('F-L +2 counts (0.088 %p) bar below', o['comparisons']['F - L']['adoption_bar'], 'below')

# --------------------------------------------------------------------------------------------------------- 5. gate (BD P1-1)
REF = os.path.join(HERE, 'results', 'flif-v1-shd-qa30-smoke', 'raw.txt')
ref = {(x.split()[3], x.split()[4]): x for x in open(REF)}
def gl(cond, pe='pe=0', sha='6dd0070fc'):
    """a new gate row = the committed smoke row with another time, folder and (optionally) sha"""
    t = ref[(f'cond={cond}', pe)].replace(' sha=6dd0070fc ', f' sha={sha} ')
    return t.replace(' time_s=', ' time_s=1').rsplit(' dir=', 1)[0] + ' dir=/new/run\n'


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


o = gate([gl('F'), gl('D')], 'F and D')
eq('gate fields compared', o and o['fields'], 35)
gate([gl('M'), gl('P')], 'M and P rows', expect_stop='gate rows')
gate([gl('F'), gl('F', pe='pe=1')], 'F pe1', expect_stop='pe=1')
gate([gl('F')], 'F only', expect_stop='gate rows')
gate([gl('F'), gl('D'), gl('D')], 'duplicate D', expect_stop='duplicate')
gate([gl('F'), gl('D'), 'SKIP(rc=1)\n'], 'skip line', expect_stop='not a RESULT line')
gate([gl('F'), gl('D')], 'other registered sha', sha='1234567', expect_stop='want the registered 1234567')
gate([gl('F').replace(' macro_f1=0.286096 ', ' macro_f1=0.286097 '), gl('D')], 'macro-F1 one digit off', expect_stop='gate mismatch')
gate([gl('F').replace(' epochs=1 epochs_run=1 ', ' epochs=50 epochs_run=50 '), gl('D')], '50 epochs', expect_stop='epochs=50')
gate([gl('F').replace(' time_s=', ' time_s=1 time_s='), gl('D')], 'repeated key', expect_stop='a key given twice')
bad_ref = os.path.join(TMP, 'ref_bad.txt'); open(bad_ref, 'w').write(open(REF).read().replace('acc=0.339664', 'acc=0.340106'))
gate([gl('F'), gl('D')], 'changed reference', ref_path=bad_ref, expect_stop='gate reference')

shutil.rmtree(TMP)
print('\n'.join(('FAIL ' + x) for x in FAIL))
if os.environ.get("QA30_VERBOSE"): print("\n".join("PASS " + x for x in PASS))
print(f'{len(PASS)} PASS, {len(FAIL)} FAIL')
sys.exit(1 if FAIL else 0)
