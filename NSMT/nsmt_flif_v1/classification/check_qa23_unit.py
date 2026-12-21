"""MODI 2026-12-22 (qa23 / E25): unit checks of swa_posthoc.py (no data). CPU checks decide the exit code; the u5 GPU case is
reported separately (GPU PASS / FAIL / NOT RUN) and is required on the registered GPU machine (Codex audit AQ P2-9).
  u1  Avg: K = 1 / 2 / 8 distinct captures = the offline float64 mean of (w_hat, w_1 .. w_K); a 'mean of the last two' accumulator
      fails the K = 2 case; the first capture is an independent copy of w_hat (later in-place changes do not reach it); write() keeps
      the parameter dtype; state_dict save -> reload equal
  u2  bn_recompute: reset + momentum None -> running mean / var = the per-batch-weighted means of the batch statistics; momenta and
      eval mode restored; num_batches_tracked = batches; a BatchNorm that sees no batch stops; a stateful spikingjelly LIF before the
      BatchNorm gives the same statistics as a fresh model per batch (reset_net around every batch)
  u3  same_buffers: a changed non-BatchNorm buffer stops; BatchNorm statistics may change
  u4  RESULT parsing and source selection: repeated key stops, SKIP / second RESULT / sha mismatch stop, MIT-BIH pe filter
  u5  rel_dist: the formula on CPU; a GPU mean against a CPU w_hat gives the same value (the 2026-12-22 smoke crash)
  u6  bn_recompute after Codex AQ P2-3: entry modes (module .training, train_mode) restored, also after an exception (momentum too);
      NaN input stops (non-finite statistics); a BatchNorm called twice per batch stops; a changed non-persistent buffer stops
  u7  recipe_check / same_val / cfg_core_sha (Codex AQ P1-1): the registered recipe passes; head_wd 10 -> 0, data_path of another
      dataset, a bool for an int, None for a value stop; the core ignores only the VARY keys
  u8  csv_one / csv_vs_row (Codex AQ P1-2): two headers, a missing column, a repeated column stop; a shared field that differs stops
      (names only); MIT-BIH firing_rate / energy compared without their units
  u9  find_src with the three real MIT-BIH SKIP forms (Codex AQ P2-1), loose_fields repeated cond, load_manifest schema
  u10 step_report: a parameter without a gradient keeps AdamW step 0 (torch 1.12) and is reported as never updated (Codex AQ P2-4)
usage (classification/): python check_qa23_unit.py
"""
import hashlib
import os
import sys
import tempfile

import torch
import torch.nn as nn
from spikingjelly.clock_driven import neuron, functional

import swa_posthoc as S

R = []


def ok(name, cond, note=''):
    R.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'} {name}{(' -- ' + note) if note else ''}")


def stops(fn):
    try:
        fn()
    except S.Fail:
        return True
    return False


class Toy(nn.Module):
    def __init__(self, lif=False):
        super().__init__()
        self.lin = nn.Linear(3, 4)
        self.lif = neuron.LIFNode() if lif else None
        self.bn = nn.BatchNorm1d(4)
        self.register_buffer('fixed', torch.arange(3.))
        self.train_mode = 'training'

    def forward(self, x):
        h = self.lin(x)
        if self.lif is not None:
            h = self.lif(h) + h                                        # the spike depends on the neuron state
        return self.bn(h)


def set_params(m, v):
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(v)


def seed_fn(s):
    torch.manual_seed(s)


# ---- u1 Avg -------------------------------------------------------------------------------------------------------------------
m = Toy()
for K, vals in ((1, [0., 4.]), (2, [0., 1., 5.]), (8, [0., 3., -1., 7., 2., 2.5, -4., 9., 1.25])):
    set_params(m, vals[0])
    a = S.Avg(m)
    first = {n: t.clone() for n, t in a.mean.items()}
    for v in vals[1:]:
        set_params(m, v)
        a.update(m)
    want = sum(vals) / len(vals)
    got = max(float((t - want).abs().max()) for t in a.mean.values())
    ok(f'u1 K={K} running mean = offline mean of {len(vals)} models', got < 1e-12 and a.n == K + 1, f'max |diff| {got:.2e}, n {a.n}')
# a wrong accumulator (mean of the last two) fails the K = 2 case
vals = [0., 1., 5.]
wrong = vals[0]
for v in vals[1:]:
    wrong = (wrong + v) / 2
ok('u1 the halving accumulator differs at K = 2 (the test can fail)', abs(wrong - sum(vals) / 3) > 0.5, f'{wrong} vs {sum(vals) / 3}')
# random distinct captures, K = 8
torch.manual_seed(0)
caps = [{n: torch.randn_like(p, dtype=torch.float64) for n, p in m.named_parameters()} for _ in range(9)]
with torch.no_grad():
    for n, p in m.named_parameters():
        p.copy_(caps[0][n].float())
a = S.Avg(m)
w_hat = {n: p.detach().clone() for n, p in m.named_parameters()}
for c in caps[1:]:
    with torch.no_grad():
        for n, p in m.named_parameters():
            p.copy_(c[n].float())
    a.update(m)
off = {n: sum(c[n].float().double() for c in caps) / len(caps) for n in a.names}
got = max(float((off[n] - a.mean[n]).abs().max()) for n in a.names)
ok('u1 K=8 random captures: running = offline (float64)', got < 1e-12, f'{got:.2e}')
# independence of the first capture
set_params(m, 0.)
a = S.Avg(m)
set_params(m, 100.)
ok('u1 the first capture is a copy (in-place change after Avg() does not reach it)', all(float(t.abs().max()) == 0. for t in a.mean.values()))
a.update(m)
a.write(m)
ok('u1 write() keeps float32 and gives the mean', all(p.dtype == torch.float32 and float((p - 50.).abs().max()) == 0. for p in m.parameters()))
with tempfile.TemporaryDirectory() as d:
    torch.save(m.state_dict(), os.path.join(d, 'x.pt'))
    m2 = Toy()
    m2.load_state_dict(torch.load(os.path.join(d, 'x.pt')), strict=True)
    ok('u1 save -> reload equal', all(torch.equal(x, y) for x, y in zip(m.state_dict().values(), m2.state_dict().values())))

# ---- u2 bn_recompute ------------------------------------------------------------------------------------------------------------
torch.manual_seed(1)
batches = [torch.randn(5, 3) * (i + 1) + i for i in range(4)] + [torch.randn(2, 3)]   # a short last batch
loader = [(b, None) for b in batches]
m = Toy()
m.bn.momentum = 0.3
with torch.no_grad():
    m.bn.running_mean.fill_(9.); m.bn.running_var.fill_(9.)
m.eval(); m.train_mode = 'testing'
nb, seen = S.bn_recompute(m, loader, 0, 'cpu', seed_fn)
with torch.no_grad():
    hs = [m.lin(b) for b in batches]
mu = sum(h.mean(0) for h in hs) / len(hs)
var = sum(h.var(0, unbiased=True) for h in hs) / len(hs)
ok('u2 running mean = mean of batch means (equal batch weights, momentum None)', float((m.bn.running_mean - mu).abs().max()) < 1e-6)
ok('u2 running var = mean of unbiased batch variances', float((m.bn.running_var - var).abs().max()) < 1e-5)
ok('u2 momentum restored, entry modes restored (eval, train_mode testing), batches counted', m.bn.momentum == 0.3 and not m.training
   and not m.bn.training and m.train_mode == 'testing' and nb == 5 and seen == {'bn': 5})


class Two(Toy):
    def __init__(self):
        super().__init__()
        self.bn2 = nn.BatchNorm1d(4)                                   # never called


ok('u2 a BatchNorm without a batch stops', stops(lambda: S.bn_recompute(Two(), loader, 0, 'cpu', seed_fn)))
# stateful neuron: reset_net around every batch = a fresh model per batch
ml = Toy(lif=True)
S.bn_recompute(ml, loader, 0, 'cpu', seed_fn)
ref_mu, ref_var = [], []
for b in batches:
    f = Toy(lif=True)
    f.load_state_dict({k: v for k, v in ml.state_dict().items()}, strict=True)
    functional.reset_net(f)
    with torch.no_grad():
        h = f.lin(b)
        h = f.lif(h) + h
    ref_mu.append(h.mean(0)); ref_var.append(h.var(0, unbiased=True))
ok('u2 stateful LIF + reset_net: statistics of fresh-state batches',
   float((ml.bn.running_mean - sum(ref_mu) / len(ref_mu)).abs().max()) < 1e-6 and
   float((ml.bn.running_var - sum(ref_var) / len(ref_var)).abs().max()) < 1e-5)
# the same pass WITHOUT reset gives different statistics (the check can fail)
eq = [(b, None) for b in batches[:4]]                                  # equal batch sizes (a kept state cannot take a short batch)
mr = Toy(lif=True); mr.load_state_dict(ml.state_dict())
S.bn_recompute(mr, eq, 0, 'cpu', seed_fn)
mn = Toy(lif=True); mn.load_state_dict(ml.state_dict())
mn.bn.reset_running_stats(); mn.bn.momentum = None; mn.train()
functional.reset_net(mn)
with torch.no_grad():
    for b, _ in eq:
        mn(b)
ok('u2 without reset_net the statistics differ (the neuron keeps state)', float((mn.bn.running_mean - mr.bn.running_mean).abs().max()) > 1e-4)

# ---- u3 same_buffers ------------------------------------------------------------------------------------------------------------
m = Toy()
sd_a = S.cpu_sd(m)
pn = {n for n, _ in m.named_parameters()}
bn = [n for n, _ in S.bn_modules(m)]
sd_b = {k: v.clone() for k, v in sd_a.items()}
sd_b['bn.running_mean'] += 1.
ok('u3 BatchNorm statistics may change', S.same_buffers(sd_a, sd_b, pn, bn) == 1)
sd_b['fixed'] += 1.
ok('u3 a changed non-BatchNorm buffer stops', stops(lambda: S.same_buffers(sd_a, sd_b, pn, bn)))

# ---- u4 parsing / source selection ----------------------------------------------------------------------------------------------
ok('u4 repeated key stops', stops(lambda: S.fields('RESULT a=1 b=2 a=3')))
with tempfile.TemporaryDirectory() as d:
    raw = os.path.join(d, 'raw.txt')
    l1 = 'RESULT exp=x cond=c seed=7 val=1 pe=0 dir=/a'
    l2 = 'RESULT exp=x cond=c seed=7 val=1 pe=1 dir=/b'
    with open(raw, 'w') as f:
        f.write(l1 + '\n' + l2 + '\n')
    sha = hashlib.sha256(l1.encode()).hexdigest()
    r, ln = S.find_src(raw, 'mit', 'c', 7, None, None, sha)
    ok('u4 MIT-BIH pe filter picks the pe0 row', ln == l1 and r['dir'] == '/a')
    ok('u4 sha mismatch stops', stops(lambda: S.find_src(raw, 'mit', 'c', 7, None, None, '0' * 64)))
    with open(raw, 'a') as f:
        f.write(l1.replace('/a', '/c') + '\n')
    ok('u4 a second RESULT stops', stops(lambda: S.find_src(raw, 'mit', 'c', 7, None, None, sha)))
    e1 = 'RESULT exp=y ds=ETTh1 pl=96 cond=c seed=42 dir=/e'
    with open(raw, 'w') as f:
        f.write(e1 + '\nSKIP(rc=1) cond=c seed=42 ds=ETTh1 pl=96\n')
    ok('u4 a SKIP of the same key stops', stops(lambda: S.find_src(raw, 'ett', 'c', 42, 'ETTh1', 96, hashlib.sha256(e1.encode()).hexdigest())))
    with open(raw, 'w') as f:
        f.write(e1 + '\n' + e1.replace('pl=96', 'pl=720') + '\n')
    r, _ = S.find_src(raw, 'ett', 'c', 42, 'ETTh1', 96, hashlib.sha256(e1.encode()).hexdigest())
    ok('u4 ETT selection by ds / pl', r['dir'] == '/e')

# ---- u5: weight distance with the mean on the GPU and w_hat on the CPU (the 2026-12-22 smoke crash) ------------------------------
g = torch.Generator().manual_seed(5)
xa = {'w': torch.randn(3, 4, generator=g, dtype=torch.float64), 'b': torch.randn(4, generator=g, dtype=torch.float64)}
xb = {'w': torch.randn(3, 4, generator=g), 'b': torch.randn(4, generator=g)}
want = (sum(float(((xa[n] - xb[n].double()) ** 2).sum()) for n in xa) / sum(float((xb[n].double() ** 2).sum()) for n in xa)) ** 0.5
ok('u5 rel_dist on CPU tensors = the formula', abs(S.rel_dist(xa, xb, list(xa)) - want) < 1e-12)
if torch.cuda.is_available():
    got = S.rel_dist({n: t.cuda() for n, t in xa.items()}, xb, list(xa))
    GPU = 'PASS' if abs(got - want) < 1e-12 else 'FAIL'
    print(f'GPU {GPU} u5 rel_dist with a GPU mean and a CPU w_hat (no device error, same value) -- {got} vs {want}')
else:
    GPU = 'NOT RUN'
    print('GPU NOT RUN u5 rel_dist GPU case (no CUDA device)')

# ---- u6 bn_recompute: modes, exceptions, finiteness, update counts, non-persistent buffers ---------------------------------------
class Boom(Toy):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        if self.calls == 3:
            raise RuntimeError('boom')
        return super().forward(x)


mb = Boom(); mb.eval(); mb.train_mode = 'testing'; mb.bn.momentum = 0.2
try:
    S.bn_recompute(mb, loader, 0, 'cpu', seed_fn)
    raised = False
except RuntimeError:
    raised = True
ok('u6 an exception in the pass: momentum and entry modes restored', raised and mb.bn.momentum == 0.2 and not mb.training
   and not mb.bn.training and mb.train_mode == 'testing')
mn_ = Toy()
nan_loader = [(torch.full((5, 3), float('nan')), None)]
ok('u6 NaN input -> non-finite statistics stop', stops(lambda: S.bn_recompute(mn_, nan_loader, 0, 'cpu', seed_fn)))


class Twice(Toy):
    def forward(self, x):
        return self.bn(self.bn(self.lin(x)))


ok('u6 a BatchNorm updated twice per batch stops (updates != batches)', stops(lambda: S.bn_recompute(Twice(), loader, 0, 'cpu', seed_fn)))


class NP(Toy):
    def __init__(self):
        super().__init__()
        self.register_buffer('sched', torch.zeros(2), persistent=False)

    def forward(self, x):
        self.sched += 1.                                               # changes a non-persistent buffer
        return super().forward(x)


ok('u6 a changed non-persistent buffer stops (bitwise check over named_buffers)', stops(lambda: S.bn_recompute(NP(), loader, 0, 'cpu', seed_fn)))
z = Toy()
s0 = S.buf_snap(z, ['bn'])
with torch.no_grad():
    z.fixed[0] = -0.0
ok('u6 the snapshot is bitwise (+0.0 -> -0.0 is a change)', stops(lambda: S.same_snap(s0, S.buf_snap(z, ['bn']), 'x')))

# ---- u7 recipe ------------------------------------------------------------------------------------------------------------------
cfg = dict(S.RECIPE['ett']); cfg.update(S.RECIPE_COND[S.F_COND]); cfg.update(S.RECIPE_DS['ETTh1'])
cfg.update(data='ETTh1', data_path='ETTh1.csv', pred_len=96, best_epoch=4, epochs_run=8, seed=42, save_result_path='/x',
           best_val_loss=0.5, model_params=10)
ok('u7 the registered ETT recipe passes', S.recipe_check(cfg, 'ett', S.F_COND, 42, 'ETTh1', 96, 4, 8) > 30)
for name, k, v in (('head_wd 10 -> 0', 'head_wd', 0.0), ('data_path of ETTm1', 'data_path', 'ETTm1.csv'), ('patience 2', 'patience', 2),
                   ('a bool for wd_exclude_1d', 'wd_exclude_1d', True), ('None for lr', 'lr', None), ('neo_neuron sj_lif for F', 'neo_neuron', 'sj_lif')):
    c2 = dict(cfg); c2[k] = v
    ok(f'u7 recipe: {name} stops', stops(lambda: S.recipe_check(c2, 'ett', S.F_COND, 42, 'ETTh1', 96, 4, 8)))
c2 = dict(cfg); del c2['val_per_epoch']
ok('u7 recipe: a missing key stops', stops(lambda: S.recipe_check(c2, 'ett', S.F_COND, 42, 'ETTh1', 96, 4, 8)))
ok('u7 recipe: best_epoch != b stops', stops(lambda: S.recipe_check(cfg, 'ett', S.F_COND, 42, 'ETTh1', 96, 5, 9)))
ok('u7 same_val: 1 == 1.0, True != 1, None only with None', S.same_val(1, 1.0) and not S.same_val(True, 1) and not S.same_val(None, 0)
   and S.same_val(None, None) and not S.same_val('1', 1))
c3 = dict(cfg); c3.update(seed=7, pred_len=720, best_epoch=1, epochs_run=5, best_val_loss=0.9, save_result_path='/y', model_params=11)
c4 = dict(cfg); c4['lr'] = 0.001
ok('u7 the config core ignores only the VARY keys', S.cfg_core_sha(cfg) == S.cfg_core_sha(c3) and S.cfg_core_sha(cfg) != S.cfg_core_sha(c4))

# ---- u8 final+result.csv --------------------------------------------------------------------------------------------------------
H = S.CSV_HEAD['ett']
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, 'f.csv')
    vals = [str(i) for i in range(len(H))]
    open(p, 'w').write(','.join(H) + '\n' + ','.join(vals) + '\n')
    h, v = S.csv_one(p, ',', 'ett')
    ok('u8 csv_one reads the registered 20 columns', h == H and len(v) == 20)
    open(p, 'w').write(','.join(H) + '\n' + ','.join(H) + '\n' + ','.join(vals) + '\n')
    ok('u8 a repeated header (3 lines) stops', stops(lambda: S.csv_one(p, ',', 'ett')))
    open(p, 'w').write(','.join(H[:-1]) + '\n' + ','.join(vals[:-1]) + '\n')
    ok('u8 a missing column stops', stops(lambda: S.csv_one(p, ',', 'ett')))
    open(p, 'w').write(','.join(H[:-1] + [H[0]]) + '\n' + ','.join(vals) + '\n')
    ok('u8 a repeated column stops', stops(lambda: S.csv_one(p, ',', 'ett')))
row = {k: x for k, x in zip(H, vals) if k != 'weights'}
ok('u8 csv_vs_row: equal shared fields pass', S.csv_vs_row(H, vals, row, 'ett') == 19)
row2 = dict(row); row2['total_fft_uJ'] = '999'
try:
    S.csv_vs_row(H, vals, row2, 'ett'); msg = 'no stop'
except S.Fail as e:
    msg = str(e)
ok('u8 csv_vs_row: a differing total_fft_uJ stops, names only', 'total_fft_uJ' in msg and '999' not in msg, msg)
HM = S.CSV_HEAD['mit']
vm = ['1'] * len(HM)
vm[HM.index('firing_rate')] = '49.90 %'; vm[HM.index('energy')] = '7.86 uJ'
rowm = {k: '1' for k in HM if k not in ('firing_rate', 'energy', 'shuffle_replay', 'loss', 'total_op', 'ACop', 'MACop', 'capacity')}
rowm.update(firing_rate='49.90', syn_energy_uJ='7.86')
ok('u8 MIT-BIH firing_rate / energy compared without their units', S.csv_vs_row(HM, vm, rowm, 'mit') > 20)
rowm['syn_energy_uJ'] = '7.87'
ok('u8 MIT-BIH energy that differs stops', stops(lambda: S.csv_vs_row(HM, vm, rowm, 'mit')))

# ---- u9 source selection with the real MIT-BIH SKIP forms, manifest schema ----------------------------------------------------------
with tempfile.TemporaryDirectory() as d:
    raw = os.path.join(d, 'raw.txt')
    l1 = 'RESULT exp=x cond=c seed=7 lr=0.01 val=1 val_f1=0.9 pe=0 dir=/a'
    sha = hashlib.sha256(l1.encode()).hexdigest()
    for f_ in ('SKIP(rc=1, no result) cond=c seed=7 lr=0.01 val=1 out=/x/o.stdout', 'SKIP(result parse failed) cond=c seed=7 out=/x/o.stdout',
               'SKIP(validation parse failed) cond=c seed=7 out=/x/o.stdout'):
        open(raw, 'w').write(l1 + '\n' + f_ + '\n')
        ok(f'u9 MIT-BIH {f_.split(")")[0]}) of the same cond / seed stops', stops(lambda: S.find_src(raw, 'mit', 'c', 7, None, None, sha)))
    open(raw, 'w').write(l1 + '\nSKIP(rc=1, no result) cond=c seed=7 lr=0.01 val=0 out=/x\n')
    r, _ = S.find_src(raw, 'mit', 'c', 7, None, None, sha)
    ok('u9 a SKIP that is explicitly another setting (val=0) does not stop', r['dir'] == '/a')
    open(raw, 'w').write(l1 + '\nSKIP(rc=1, no result) cond=c cond=d seed=7 out=/x\n')
    ok('u9 a line repeating cond stops', stops(lambda: S.find_src(raw, 'mit', 'c', 7, None, None, sha)))
    mp = os.path.join(d, 'm.json')
    open(mp, 'w').write('{"mit|c|7": {"raw": "/r", "line_sha": "x", "dir": "/d", "files": {}, "cfg_core": "y", "b": 29}}')
    ok('u9 a manifest entry without N stops', stops(lambda: S.load_manifest(mp, 'mit|c|7')))
    ok('u9 a key not in the manifest stops', stops(lambda: S.load_manifest(mp, 'mit|c|42')))

# ---- u10 AdamW update counts ------------------------------------------------------------------------------------------------------
lin, unused = nn.Linear(3, 2), nn.Linear(3, 2)
opt = torch.optim.AdamW([{'params': list(lin.parameters()) + list(unused.parameters()), 'lr': 0.01, 'weight_decay': 0.1}])
for _ in range(7):
    opt.zero_grad(); lin(torch.randn(4, 3)).sum().backward(); opt.step()
w_before = unused.weight.detach().clone()
groups = [{'steps': 7}]
names = {id(p): n for n, p in list(('lin.' + a, b) for a, b in lin.named_parameters()) + list(('unused.' + a, b) for a, b in unused.named_parameters())}
S.step_report(opt, groups, names)
g0 = groups[0]
ok('u10 a parameter without a gradient: AdamW step 0, weight unchanged, reported as never updated',
   g0['tensors'] == 4 and g0['tensors_never_updated'] == 2 and g0['step_min'] == 0 and g0['step_max'] == 7
   and torch.equal(unused.weight, w_before) and g0['decay_factor_real_max'] == 1. and set(g0['never_updated_names']) == {'unused.weight', 'unused.bias'},
   str({k: g0[k] for k in ('tensors', 'tensors_never_updated', 'step_min', 'step_max')}))
n_f = sum(1 for _, c in R if not c)
print(f'CPU {len(R) - n_f} PASS, {n_f} FAIL; GPU case {GPU}')
sys.exit(1 if n_f or GPU == 'FAIL' else 0)
