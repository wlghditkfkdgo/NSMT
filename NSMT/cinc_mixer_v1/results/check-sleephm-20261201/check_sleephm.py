"""Checks before training (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG pre-registration "Sleep-EDF SpkMixer order test (가) + ETT
token-mean head (나)"). CPU only; every check fails closed (exit 2 on the first FAIL).
  k0  default paths unchanged: k0_run.py output of the code before the change (HEAD copy, --old) and of the changed code (--new),
      bit for bit (outputs in training / evaluation mode and every parameter) for 5 default configurations; outputs non-trivial.
  k1  Sleep-EDF data: fold 0 split sizes / subjects as the other session's (14 / 2 / 4 subjects), x [60, 16], the last token is
      the target epoch, context = the 15 epochs before it; ctx_shuffle keeps the target last and the context as a set, draws a new
      order every training epoch and a fixed one in evaluation; perm_seed gives the same context set in a fixed order.
  k2  token step 1 on [B, 60, 16]: SpkMixer and SF-de tokens = the 16 epoch spectra in order (no padding).
  k3  last-token readout: SpkMixer logits = head(h[:, :, -1]) averaged over T_h (h = block output); SF-de logits = head of the last
      token of the last block.
  k4  context sensitivity at the token-mixer level (dense random spike input, BN warmed on the same distribution, evaluation mode,
      the module must fire): memoryless SpkMixer mixer = last-token output unchanged when the context tokens are replaced; SF-de SSA
      without position bias = unchanged when the context order is permuted (max |d| <= 1e-5); base SpkMixer mixer and SF-de SSA with
      the bias = the last-token output changes when the context order is permuted. (v1 of this check ran the full models at random
      init; their mixers did not fire, so it was vacuous: check_sleephm_v1_vacuous.txt.)
  k5  token-mean forecast head: head Linear(D -> H) (parameters D*H), output = head(token mean) (manual recomputation); with the
      memoryless SpkMixer and SF-de without bias the forecast is unchanged when the patch tokens are permuted (order-blind model),
      with the base SpkMixer it changes; the token mixer must fire in all three (rate > 0.01; the fourth run passed at rate 4e-5,
      i.e. vacuously, and was redone with the first block's Linear x 4 and the SSA scale x 30).
usage (from cinc_mixer_v1/): python -B results/check-sleephm-20261201/check_sleephm.py --old <k0_old.pt> --new <k0_new.pt>
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, C)
os.chdir(C)
import numpy as np                                               # noqa: E402
import torch                                                     # noqa: E402
from spikingjelly.clock_driven import functional                 # noqa: E402
from load_model import LOAD_MODEL                               # noqa: E402
from forecast_wrap import Forecaster                            # noqa: E402
import rhythm_data as rd                                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--old', required=True)
ap.add_argument('--new', required=True)
a = ap.parse_args()
torch.set_num_threads(8)
n_pass = 0


def ok(cond, msg):
    global n_pass
    if not cond:
        print('FAIL ' + msg)
        sys.exit(2)
    n_pass += 1
    print('PASS ' + msg, flush=True)


# ---------------------------------------------------------------- k0
O, N = torch.load(a.old), torch.load(a.new)
ok(sorted(O) == sorted(N) and len(O) == 5, f'k0 same 5 configurations {sorted(O)}')
for k in sorted(O):
    same = all(torch.equal(O[k][s], N[k][s]) for s in ('train', 'eval'))
    po, pn = O[k]['params'], N[k]['params']
    same_p = sorted(po) == sorted(pn) and all(torch.equal(po[q], pn[q]) for q in po)
    nontriv = float(N[k]['eval'].std()) > 1e-6 and float(N[k]['train'].std()) > 1e-6
    ok(same and same_p and nontriv, f'k0 {k}: outputs (train / eval) and {len(po)} parameters bit-identical, outputs non-trivial')

# ---------------------------------------------------------------- k1
ns = argparse.Namespace(data='SLEEPEDF', fold=0, ctx_epochs=16, ctx_shuffle=False, patch_size=1, crop_tokens=0)
D = rd.build(ns, 42)
info = D['info']
ok(info['test_subjects'] == [0, 1, 2, 3] and info['val_subjects'] == [4, 5], f'k1 fold 0 test subjects {info["test_subjects"]}, validation {info["val_subjects"]}')
ok(D['num_channels'] == 60 and D['seq_len'] == 16 and D['num_classes'] == 5, 'k1 60 bins x 16 epochs, 5 classes')
x0, y0 = D['train'][0]
ok(tuple(x0.shape) == (60, 16), f'k1 sample shape {tuple(x0.shape)}')
tr = D['train']
j = tr.idx[100]
ok(np.array_equal(tr.ctx[j], tr.ctx[j][-1] - np.arange(15, -1, -1)) and int(tr.y[j]) == int(tr.y[j]),
   'k1 context = the target epoch and the 15 epochs before it, target last')
ok(torch.equal(tr[100][0][:, -1], torch.from_numpy(tr.z[tr.ctx[j][-1]])), 'k1 last token = the target epoch spectrum')
ns2 = argparse.Namespace(**{**vars(ns), 'ctx_shuffle': True})
Dz = rd.build(ns2, 42)
xs, ys = Dz['train'][100]
ok(int(ys) == int(y0 if False else Dz['train'].y[j]) and torch.equal(xs[:, -1], tr[100][0][:, -1]), 'k1 ctx_shuffle keeps the target last (and the label)')
cols = lambda x: sorted(tuple(np.round(c.numpy(), 6)) for c in x.T[:-1])
ok(cols(xs) == cols(tr[100][0]) and not torch.equal(xs, tr[100][0]), 'k1 ctx_shuffle: same context set, different order')
Dz['train'].set_epoch(0); e0 = Dz['train'][100][0]; Dz['train'].set_epoch(1); e1 = Dz['train'][100][0]
ok(not torch.equal(e0, e1), 'k1 ctx_shuffle: a new order every training epoch')
v0 = Dz['test'][7][0]; v1 = Dz['test'][7][0]
ok(torch.equal(v0, v1) and not torch.equal(v0, D['test'][7][0]), 'k1 ctx_shuffle: a fixed (shuffled) order in evaluation')
te = D['test']
P = rd.SleepPsdSet(te.z, te.ctx, te.y, te.idx, True, False, 42, perm_seed=1)
p1 = P[7][0]; p1b = P[7][0]
ok(torch.equal(p1, p1b) and cols(p1) == cols(te[7][0]) and torch.equal(p1[:, -1], te[7][0][:, -1]) and not torch.equal(p1, te[7][0]),
   'k1 perm_seed: fixed shuffled context, target last')

# ---------------------------------------------------------------- k2 / k3 / k4 (Sleep models)
def sargs(**kw):
    d = dict(seed=0, keep_ratio=0.15, gating='attn', patch_size=1, embed_dim=48, num_heads=4, num_classes=5, num_channels=60,
             seq_len=16, mlp_ratios=1, num_layers=1, time_num_layers=2, bias=False, tau=2.0, spk_encoding=False, hippo_T=4,
             mixer='lif', mixer_comb='muxlin', connect_f='IAND', device='cpu', token_step=1, cls_read='last')
    d.update(kw)
    return argparse.Namespace(**d)


xb = torch.stack([D['train'][i][0] for i in range(0, 4000, 25)])          # [160, 60, 16] real training samples


def make(kind, **kw):
    torch.manual_seed(3)
    if kind.startswith('spk'):
        m = LOAD_MODEL['spkMixer'](sargs(model='spkMixer', **kw), True)
    else:
        m = LOAD_MODEL['myModel'](sargs(model='myModel', hippo_ssa=True, neuron_all='lif', **kw), True)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.weight.mul_(10.0)
    m.train(); m.train_mode = 'training'
    for _ in range(3):                                                    # BN running statistics on real data
        m(xb); functional.reset_net(m)
    m.eval(); m.train_mode = 'testing'
    return m


def logits(m, x):
    with torch.no_grad():
        z = m(x)
    functional.reset_net(m)
    return z[0] if isinstance(z, tuple) else z


spk = make('spk')
tok = spk.tokens(xb)
ok(tuple(tok.shape) == (4, 160, 16, 60) and torch.equal(tok[0], xb.permute(0, 2, 1)) and torch.equal(tok[3], tok[0]),
   'k2 SpkMixer tokens [T_h 4, B, 16, 60] = the epoch spectra in order (no padding)')
ssa = make('ssa')
pt, _ = ssa._tokens_mc(xb)
ok(tuple(pt.shape) == (4, 160, 16, 60) and torch.equal(pt[0], xb.permute(0, 2, 1)), 'k2 SF-de tokens = the epoch spectra in order')
with torch.no_grad():
    z, e, m0, feat, h = spk.forward_parts(xb)
functional.reset_net(spk)
man = spk.head(h[:, :, -1]).mean(0)
ok(torch.allclose(z, man, atol=0, rtol=0) and float(h.mean()) > 0, f'k3 SpkMixer logits = head(last token) (block output rate {float(h.mean()):.3f})')
with torch.no_grad():
    pt, _ = ssa._tokens_mc(xb)
    xh = ssa.encoding(pt)
    for blk in ssa.data_block:
        xh = blk(xh, None, self_kv=False)
    man2 = ssa.head(xh[:, :, -1]).mean(0)
functional.reset_net(ssa)
z2 = logits(ssa, xb)
ok(torch.equal(z2, man2) and float(xh.mean()) > 0, f'k3 SF-de logits = head(last token) (block output rate {float(xh.mean()):.3f})')

# k4 at the token-mixer level (the full model at random init does not fire its mixer: block output rate = embedding rate above, so
# a full-model check would pass vacuously -- seen in the first run of this script, kept in check_sleephm_v1_vacuous.txt). As the
# 11-27 memoryless check: the mixer / SSA input = dense random spikes x [T_h 4, B 32, N 16, D 48] (rate 0.3), BN warmed on the same
# distribution (150 passes, training mode), evaluation mode; the module output must fire (rate > 0).
def mixer_of(kind, **kw):
    m = make(kind, **kw)
    blk = m.blocks[0] if kind.startswith('spk') else m.data_block[0]
    if not kind.startswith('spk'):                    # the SSA does not fire at random init even on dense spikes (rate 0.000 in the
        blk.ssa.scale = blk.ssa.scale * 30.0          # second run): attention scale x 30 for this check only (a constant factor on the
                                                      # scores; the order (in)variance under test does not depend on it)
        if getattr(blk.ssa, 'pe', False):             # the relative bias table starts at 0 (learned), so at init SF-de is order-blind
            with torch.no_grad():                     # too (third run of this script); the check fills it with N(0, 3) values
                blk.ssa.relative_bias_table.normal_(0., 3., generator=torch.Generator().manual_seed(17))
    return blk.mix if kind.startswith('spk') else blk.ssa, m


def warm_eval(fn, m):
    g = torch.Generator().manual_seed(21)
    m.train()
    with torch.no_grad():
        for _ in range(150):
            fn((torch.rand(4, 32, 16, 48, generator=g) < 0.3).float())
            functional.reset_net(m)
    m.eval()


def run_mix(fn, m, x):
    with torch.no_grad():
        o = fn(x)
    functional.reset_net(m)
    return o


g = torch.Generator().manual_seed(11)
xm = (torch.rand(4, 32, 16, 48, generator=g) < 0.3).float()
perm = torch.cat([torch.randperm(15, generator=g), torch.tensor([15])])
xmp = xm[:, :, perm]
xmr = xm.clone(); xmr[:, :, :15] = (torch.rand(4, 32, 15, 48, generator=g) < 0.3).float()   # other context, same target token
for kind, kw, name, x2, want_change in (('spk', dict(token_memory='off'), 'memoryless SpkMixer mixer, context replaced', xmr, False),
                                        ('ssa', dict(ssa_pe=0), 'SF-de SSA without position bias, context order permuted', xmp, False),
                                        ('spk', dict(), 'base SpkMixer mixer, context order permuted', xmp, True),
                                        ('ssa', dict(), 'SF-de SSA with position bias, context order permuted', xmp, True)):
    fn, m = mixer_of(kind, **kw)
    warm_eval(fn, m)
    o1, o2 = run_mix(fn, m, xm), run_mix(fn, m, x2)
    rate = float(o1.mean())
    d = float((o2[:, :, -1] - o1[:, :, -1]).abs().max())
    if want_change:
        ok(rate > 0 and d > 0, f'k4 {name}: last-token output changes (max |d| {d:.3f}), module fires (rate {rate:.3f})')
    else:
        ok(rate > 0 and d <= 1e-5, f'k4 {name}: last-token output unchanged (max |d| {d:.2e}), module fires (rate {rate:.3f})')


# ---------------------------------------------------------------- k5 (forecast head)
def fargs(**kw):
    d = dict(seed=0, keep_ratio=0.25, gating='attn', patch_size=8, embed_dim=32, num_heads=2, num_classes=1, num_channels=1,
             seq_len=96, mlp_ratios=1, num_layers=1, time_num_layers=2, bias=False, tau=2.0, spk_encoding=False, hippo_T=4,
             mixer='lif', mixer_comb='muxlin', connect_f='IAND', device='cpu')
    d.update(kw)
    return argparse.Namespace(**d)


def fmake(model, head_kind, **kw):
    torch.manual_seed(5)
    ar = fargs(model=model, **kw)
    m = Forecaster(LOAD_MODEL[model](ar, True), ar.embed_dim, 96, bias=False, head_kind=head_kind)
    with torch.no_grad():
        for mod in m.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.weight.mul_(25.0)
        blk = m.inner.blocks[0] if model == 'spkMixer' else m.inner.data_block[0]
        for mod in blk.modules():                     # the token mixer barely fires otherwise (rate 4e-5 in the fourth run: about 1-2
            if isinstance(mod, torch.nn.Linear):      # spikes, a vacuous pass); block Linear x 4 more, SSA scale x 30 -> rate 0.18-0.32
                mod.weight.mul_(4.0)
        if model != 'spkMixer':
            blk.ssa.scale = blk.ssa.scale * 30.0
    xf = torch.randn(8, 96, 3, generator=torch.Generator().manual_seed(9))
    m.train(); m.train_mode = 'training'
    for _ in range(3):
        m(xf); functional.reset_net(m)
    m.eval(); m.train_mode = 'testing'
    return m, xf


fm, xf = fmake('spkMixer', 'mean')
ok(tuple(fm.head.weight.shape) == (96, 32), f'k5 mean head Linear(D 32 -> H 96), weight {tuple(fm.head.weight.shape)}')
with torch.no_grad():
    y = fm(xf); functional.reset_net(fm)
    B, L, Cc = xf.shape
    mu = xf.mean(1, keepdim=True); xc = xf - mu; sd = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5); xc = xc / sd
    f = fm.features(xc.permute(0, 2, 1).reshape(B * Cc, 1, L)); functional.reset_net(fm)
    man = fm.head(f.mean(1)).reshape(B, Cc, 96).permute(0, 2, 1) * sd + mu
ok(torch.allclose(y, man, rtol=1e-6, atol=1e-6) and float(f.mean()) > 0, f'k5 mean-head output = head(token mean) (token rate {float(f.mean()):.3f})')


def tok_perm_out(m, xf, spk_kind):
    inner = m.inner
    o = inner.tokens if spk_kind else inner._tokens_mc
    p = torch.randperm(inner.num_patches, generator=torch.Generator().manual_seed(2))

    def t(x):
        r = o(x)
        return r[:, :, p] if spk_kind else (r[0][:, :, p], r[1])
    if spk_kind:
        inner.tokens = t
    else:
        inner._tokens_mc = t
    try:
        with torch.no_grad():
            y = m(xf)
    finally:
        inner.__dict__.pop('tokens', None); inner.__dict__.pop('_tokens_mc', None)
    functional.reset_net(m)
    return y


def mix_rate(m, xf, spk_kind):
    """firing rate of the first block's token mixer (SpkMixer blk.mix / SF-de blk.ssa output) on xf (evaluation mode)."""
    blk = m.inner.blocks[0] if spk_kind else m.inner.data_block[0]
    name = 'mix' if spk_kind else 'forward'
    mod = blk if spk_kind else blk.ssa
    orig, seen = getattr(mod, name), []

    def rec(*args, **kw):
        o = orig(*args, **kw)
        seen.append(float((o[0] if isinstance(o, tuple) else o).float().mean()))
        return o
    setattr(mod, name, rec)
    try:
        with torch.no_grad():
            m(xf)
    finally:
        mod.__dict__.pop(name, None)
    functional.reset_net(m)
    return sum(seen) / max(1, len(seen))


for model, kw, name, spk_kind in (('spkMixer', dict(token_memory='off'), 'memoryless SpkMixer', True),
                                  ('myModel', dict(hippo_ssa=True, neuron_all='lif', ssa_pe=0), 'SF-de without bias', False)):
    m, xf = fmake(model, 'mean', **kw)
    with torch.no_grad():
        y0 = m(xf)
    functional.reset_net(m)
    d = float((tok_perm_out(m, xf, spk_kind) - y0).abs().max())
    r = mix_rate(m, xf, spk_kind)
    ok(d <= 1e-4 and r > 1e-2, f'k5 {name} + mean head: patch tokens permuted -> max |d forecast| {d:.2e} (order-blind), token mixer rate {r:.2e}')
m, xf = fmake('spkMixer', 'mean')
with torch.no_grad():
    y0 = m(xf)
functional.reset_net(m)
d = float((tok_perm_out(m, xf, True) - y0).abs().max())
r = mix_rate(m, xf, True)
ok(d > 1e-3 and r > 1e-2, f'k5 base SpkMixer + mean head: patch tokens permuted -> max |d forecast| {d:.4f} (> 1e-3, order reaches the forecast), mixer rate {r:.2e}')
print(f'ALL {n_pass} CHECKS PASSED')
