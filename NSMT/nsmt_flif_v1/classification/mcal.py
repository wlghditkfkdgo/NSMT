"""MODI 2026-12-23 (qa27 M_cal; pre-registration draft /home/yschoi/codex_audit_qa16_20261215/parallel_20261223/mcal/prereg_draft.md).

M_cal = the memoryless control M (--neo_memoryless: every token runs through the Neocortex alone, one step from a zero state) whose
Neocortex spiking sites get a fixed input gain each (model.myModel(neo_mcal=1) registers a 0-dim buffer `cal_gain` on every site;
layers.NeoNeuron multiplies its input current by it). Why: from a zero state one Euler step gives the soma the reset-before membrane
0.1171875 I (sum_k w_k / tau_k = 15/64 with w_k = 0.5, tau 4 / 8 / 16 / 32, then / tau_s = 2), so M's Neocortex hardly fires (stored
runs 0.21-0.34 %; at initialisation exactly 0 on the calibration batches) and its layer weights get no gradient at the start. F - M then
mixes "state carried across tokens" with "the Neocortex layers silenced".

calibrate(model, train_dataset, criterion, ratio, out_dir) -- called once by train.py after the model is built and before the
optimizer exists:
  data     the first CAL_BATCHES x CAL_BS indices of numpy default_rng(CAL_SEED).permutation(len(train_dataset)): training data only,
           the same indices for every run seed; batches of CAL_BS (the training batch size) in that order
  target   for every site, the number of spikes of the SAME model with the state carried across tokens (neo_memoryless off, gains 1)
           on those batches, BatchNorm in training mode (batch statistics, as in training), no gradient
  gains    site by site in input order (embedding neuron, time_block layer 0, layer 1, ...; upstream gains already fixed, downstream
           ones at 1), a bisection of log2 g in [LOG2_LO, LOG2_HI] (ITERS halvings) for the smallest float32 gain g whose memoryless
           spike count reaches the target (spike counts are integers; the element counts of the two modes are equal); then the float32
           just below g (numpy nextafter toward -inf) is evaluated directly and must give fewer spikes than the target. Monotonicity
           in g is not assumed beyond this bracket. Stop rules (the run fails, the runner writes a SKIP line): target 0 spikes; the
           target already reached at g = 1 (the gain would not be > 1); the target reached at the lower end of the range; not reached
           at its upper end; the bracket not confirmed. spikes - target (the excess) is recorded.
  report   per-site firing / dead-channel fraction, query statistics (block 0: membrane before q_bn, query after q_bn, score scale
           gamma q k^T over the T_h steps) for three configurations of the initial weights -- F (state carried, gains 1), M (memoryless,
           gains 1), M_cal (memoryless, calibrated gains) -- and one diagnostic gradient each (the training loss on calibration batch 0;
           no optimizer step; every .grad reset to None afterwards)
  restore  every state_dict entry (BatchNorm running statistics included) is put back, then the gains are set; the RNG states (torch
           CPU / CUDA, numpy, random), train / eval mode and train_mode are restored. The function checks both.
  output   out_dir/mcal_calib.json (gains as float and float.hex, targets, counts, statistics, data hash; run identity: training seed,
           run folder (tag and option folders), commit of the code, sha256 of the initial state before and after the gains; strict JSON, no NaN / Infinity) and one
           stdout line 'MCAL ...'.
  checks   check_setup(model, args) first: the registered MIT-BIH model (time_layers 2, branch tau 4 / 8 / 16 / 32, soma w 0.5 / tau_s 2 /
           threshold 1 at initialisation, neo_grad 1, no linear recurrence, no Neocortex keys); anything else stops the run.
The gains stay fixed for the whole run (no re-estimation); they are saved in the state_dict. A model with gains refuses a training-mode
forward before calibrate() has run on it (layers.NeoNeuron checks the `_mcal_ready` flag that calibrate sets), so another entry point
cannot train it silently with gains 1.

TrainProbe(model): forward hooks (training forwards only; no effect on any computed value) that log per epoch to out_dir/mcal_train.csv
the per-site firing and dead-channel fraction, the block-0 query / score statistics of that epoch's training batches, and the L2
distance of five Neocortex / query tensors from their values when training started (no gradient is read).
finish(model, out_dir, weights_path): after best+model.pt is written, out_dir/mcal_run.json with the sha256 of mcal_calib.json,
mcal_train.csv, the weight file and the final state (the same state hash as in calibrate).
"""
import csv
import hashlib
import json
import os
import random

import numpy as np
import torch
from spikingjelly.clock_driven import functional

CAL_SEED = 20261223          # index generator (numpy default_rng); independent of the run seed
CAL_BATCHES = 4
CAL_BS = 512
LOG2_LO, LOG2_HI, ITERS = -4.0, 12.0, 40
VERSION = 'qa27-mcal-2'
DW_TENSORS = {'L0_win_dw': 'time_block.Mem.0.w_in.weight', 'L1_win_dw': 'time_block.Mem.1.w_in.weight',
              'L1_soma_dw': 'time_block.Mem.1.lif.neuron.soma.weight', 'L1_bnb_dw': 'time_block.Mem.1.bn.bias',
              'qbn_b_dw': 'data_block.0.ssa.q_bn.bias'}


def state_sha256(sd):
    """sha256 over the state_dict in key order: key, dtype, shape and the CPU bytes of every tensor (judge: summarize_qa27.state_sha256)"""
    h = hashlib.sha256()
    for k in sd:
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode() + b'|' + str(t.dtype).encode() + b'|' + str(tuple(t.shape)).encode() + b'|')
        h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.view(torch.int16).numpy().tobytes())
    return h.hexdigest()


def file_sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def commit_of_code():
    """full commit hash of the checkout holding this file (the runner records the short one); a failing git stops the run"""
    import subprocess
    r = subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise RuntimeError(f'mcal: git rev-parse failed: {r.stderr.strip()[:200]}')
    return r.stdout.strip()


def check_setup(model, args):
    """the registered MIT-BIH M_cal model and settings (P2-7); stops the run otherwise"""
    bad = []
    if not (getattr(model, 'neo_mcal', False) and getattr(model, 'neo_memoryless', False)):
        bad.append('neo_mcal 1 with neo_memoryless')
    if float(getattr(args, 'neo_grad', 1.0)) != 1.0:
        bad.append(f'neo_grad {getattr(args, "neo_grad", None)}')
    for k in ('neo_key_neo', 'neo_linrec'):                            # qa29 / qa30 options (absent in older code = 0)
        if int(getattr(args, k, 0) or 0) or getattr(model, k, False):
            bad.append(f'{k} on')
    if len(model.time_block.Mem) != 2 or int(getattr(args, 'time_num_layers', 2)) != 2:
        bad.append(f'time layers {len(model.time_block.Mem)}')
    for n, site in model.mcal_sites():
        u = site.neuron
        if [float(t) for t in u.tau.detach().cpu().flatten()] != [4.0, 8.0, 16.0, 32.0]:
            bad.append(f'{n} tau {u.tau.detach().cpu().flatten().tolist()}')
        if getattr(u, 'linrec', False):
            bad.append(f'{n} linear recurrence')
        sm = u.soma
        if not (sm.tau_s == 2.0 and sm.threshold == 1.0 and bool((sm.weight.detach() == 0.5).all())):
            bad.append(f'{n} soma tau_s {sm.tau_s} threshold {sm.threshold} w init not all 0.5')
    if bad:
        raise RuntimeError('mcal: not the registered M_cal setup: ' + '; '.join(bad))


def cal_indices(n):
    if n < CAL_BATCHES * CAL_BS:
        raise ValueError(f'mcal: the training set has {n} samples (< {CAL_BATCHES * CAL_BS})')
    return np.random.default_rng(CAL_SEED).permutation(n)[:CAL_BATCHES * CAL_BS]


def cal_data(dataset):
    """(indices, X [n, 1, L] float32, y [n] long) of the calibration samples, read from the training dataset only"""
    idx = cal_indices(len(dataset))
    xs, ys = [], []
    for i in idx:
        x, y = dataset[int(i)]
        xs.append(torch.as_tensor(x).float())
        ys.append(torch.as_tensor(y).long().reshape(()))
    return idx, torch.stack(xs), torch.stack(ys)


def _hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


class SiteStats:
    """spike count, element count and per-channel spike count of every Neocortex site (forward hooks on the NeoNeuron modules)"""
    def __init__(self, model, train_only=False):
        self.sites = model.mcal_sites()
        self.train_only = train_only
        self.reset()
        self.handles = [m.register_forward_hook(self._hook(n)) for n, m in self.sites]

    def reset(self):
        self.s = {n: dict(sp=0, el=0, ch=None) for n, _ in self.sites}

    def _hook(self, name):
        def f(mod, inp, out):
            if self.train_only and not mod.training:
                return
            with torch.no_grad():
                o = out.detach()
                cd = 2 if mod.layout == 'DN' else o.ndim - 1                 # 'DN': [T, B, D, N'], 'ND': [T, B, N', D]
                st = self.s[name]
                st['sp'] += int(round(float(o.sum(dtype=torch.float64))))
                st['el'] += o.numel()
                c = o.transpose(cd, -1).reshape(-1, o.shape[cd]).sum(0, dtype=torch.float64)
                st['ch'] = c if st['ch'] is None else st['ch'] + c
        return f

    def summary(self):
        out = {}
        for n, st in self.s.items():
            if not st['el']:
                raise RuntimeError(f'mcal: site {n} saw no forward')
            out[n] = dict(spikes=st['sp'], elems=st['el'], rate=st['sp'] / st['el'], dead=float((st['ch'] == 0).double().mean()))
        return out

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


class QueryStats:
    """block 0 of the hippocampus attention: norm of the membrane entering q_bn and of the query after it (per token and sample), and
    the score S = gamma q k^T over the T_h steps (rms, mean |S|, mean over query rows of the standard deviation over keys)"""
    def __init__(self, model, train_only=False):
        ssa = model.data_block[0].ssa
        if not getattr(ssa, 'q_direct', False):
            raise NotImplementedError('mcal QueryStats: the q_direct (memd) query model')
        self.ssa, self.train_only = ssa, train_only
        self.reset()
        self.handles = [ssa.k_lif.register_forward_hook(self._k), ssa.q_bn.register_forward_hook(self._q)]

    def reset(self):
        self.k = None
        self.acc = dict(n=0, m_norm=0., q_norm=0., s_rms=0., s_abs=0., s_rowstd=0.)

    def _k(self, mod, inp, out):
        if self.train_only and not mod.training:
            return
        self.k = out.detach()

    def _q(self, mod, inp, out):
        if self.train_only and not mod.training:
            return
        with torch.no_grad():
            m = inp[0].detach().transpose(-1, -2)                             # [B, N, C] (q_bn reads [B, C, N])
            q = out.detach().transpose(-1, -2)
            k = self.k                                                        # [T, B, N, C] (spikes)
            if k is None or k.shape[1:] != q.shape:
                raise RuntimeError('mcal QueryStats: no key of this forward')
            T, B, N, C = k.shape
            H = self.ssa.num_heads
            qh = q.reshape(B, N, H, C // H).permute(0, 2, 1, 3)               # [B, H, N, dh]
            kh = k.reshape(T, B, N, H, C // H).permute(0, 1, 3, 2, 4)         # [T, B, H, N, dh]
            s = (qh.unsqueeze(0) @ kh.transpose(-2, -1)) * self.ssa.scale      # [T, B, H, N, N]
            a = self.acc
            a['n'] += 1
            a['m_norm'] += float(m.norm(dim=-1).mean())
            a['q_norm'] += float(q.norm(dim=-1).mean())
            a['s_rms'] += float(s.square().mean().sqrt())
            a['s_abs'] += float(s.abs().mean())
            a['s_rowstd'] += float(s.std(-1, unbiased=False).mean())
            self.k = None

    def summary(self):
        a = self.acc
        if not a['n']:
            raise RuntimeError('mcal QueryStats: no forward')
        return {k: a[k] / a['n'] for k in ('m_norm', 'q_norm', 's_rms', 's_abs', 's_rowstd')} | dict(batches=a['n'])

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def _set_gains(model, gains):
    for n, site in model.mcal_sites():
        site._buffers['cal_gain'].fill_(float(gains[n]))


def _batches(X, Y, dev, nb=CAL_BATCHES):
    for b in range(nb):
        yield X[b * CAL_BS:(b + 1) * CAL_BS].to(dev), Y[b * CAL_BS:(b + 1) * CAL_BS].to(dev)


def _neo_pass(model, X, Y, dev):
    """Neocortex path only, on every calibration batch, no gradient; returns SiteStats.summary()"""
    ss = SiteStats(model)
    try:
        with torch.no_grad():
            for x, _ in _batches(X, Y, dev):
                if x.dim() != 3:
                    x = x.unsqueeze(1)
                _, neo_in = model._tokens_mc(x)
                model.neo_forward(neo_in, x.clone().detach())
                functional.reset_net(model)
        return ss.summary()
    finally:
        ss.close()


def _full_pass(model, X, Y, dev):
    ss, qs = SiteStats(model), QueryStats(model)
    try:
        with torch.no_grad():
            for x, _ in _batches(X, Y, dev):
                model(x)
                functional.reset_net(model)
        return dict(sites=ss.summary(), query=qs.summary())
    finally:
        ss.close()
        qs.close()


def _grad_step(model, X, Y, dev, criterion, ratio):
    """the training loss of train.train_one_epoch on calibration batch 0, backward, per-tensor sum |grad| (None = no gradient)"""
    for p in model.parameters():
        p.grad = None
    x, y = next(_batches(X, Y, dev, 1))
    out = model(x)
    if isinstance(out, tuple):
        z, _, _, org_x, rec_x = out
        mse = ((org_x - rec_x) ** 2).mean()
    else:
        z, mse = out, torch.zeros(1, device=dev)
    ce = criterion(z, y)
    loss = ce * (1 - ratio) + mse * ratio
    loss.backward()
    g = {n: (None if p.grad is None else float(p.grad.abs().sum(dtype=torch.float64))) for n, p in model.named_parameters()}
    for p in model.parameters():
        p.grad = None
    functional.reset_net(model)
    neo = {n: v for n, v in g.items() if n.startswith(('encoding_neo.', 'time_block.')) or '.ssa.q_bn.' in n}
    return dict(loss=float(loss), ce=float(ce), neo=neo,
                zero_neo=sorted(n for n, v in neo.items() if not (v or 0) > 0),
                total_abs=sum(v for v in g.values() if v is not None))


def calibrate(model, dataset, criterion, ratio, out_dir, args=None, verbose=True):
    if not getattr(model, 'neo_mcal', False) or not getattr(model, 'neo_memoryless', False):
        raise RuntimeError('mcal.calibrate: a model built with neo_mcal 1 and neo_memoryless')
    if args is None:
        raise RuntimeError('mcal.calibrate: the run arguments are needed (setup check, run identity)')
    check_setup(model, args)
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('mcal.calibrate: called after a backward pass (gradients present)')
    dev = next(model.parameters()).device
    sites = [n for n, _ in model.mcal_sites()]
    gkeys = {k for k in model.state_dict() if k.endswith('.cal_gain')}
    if len(gkeys) != len(sites) or any(float(site._buffers['cal_gain']) != 1.0 for _, site in model.mcal_sites()):
        raise RuntimeError('mcal.calibrate: expected one cal_gain buffer per site, all at 1.0 (uncalibrated)')
    sd0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for _, site in model.mcal_sites():
        site._mcal_ready = True                                       # calibrate runs training-mode forwards (layers.NeoNeuron)
    rng0 = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None, np.random.get_state(),
            random.getstate())
    mode0 = (model.training, getattr(model, 'train_mode', None), model.neo_memoryless)
    idx, X, Y = cal_data(dataset)
    rec = dict(version=VERSION, cal_seed=CAL_SEED, cal_batches=CAL_BATCHES, cal_bs=CAL_BS, log2_range=[LOG2_LO, LOG2_HI],
               iters=ITERS, n_train=len(dataset), idx_sha256=_hash(idx.astype(np.int64)), x_sha256=_hash(X.numpy()),
               labels=np.bincount(Y.numpy(), minlength=5).tolist(), sites=sites,
               run=dict(seed=int(args.seed), folder='/'.join(os.path.normpath(args.save_result_path).split(os.sep)[-2:]),
                        commit=commit_of_code(), init_state_sha256=state_sha256(sd0)))
    try:
        model.train()
        model.train_mode = 'training'
        one = {n: 1.0 for n in sites}
        # target: the state-carrying model, same weights
        _set_gains(model, one)
        model.neo_memoryless = False
        tgt = _neo_pass(model, X, Y, dev)
        model.neo_memoryless = True
        base = _neo_pass(model, X, Y, dev)
        gains, trace = dict(one), {}
        for n in sites:
            want = tgt[n]['spikes']
            if tgt[n]['elems'] != base[n]['elems']:
                raise RuntimeError(f'mcal: site {n} element counts differ ({tgt[n]["elems"]} vs {base[n]["elems"]})')

            def count_g(g):
                g = float(np.float32(g))
                _set_gains(model, dict(gains, **{n: g}))
                return g, _neo_pass(model, X, Y, dev)[n]['spikes']

            def count(l2):
                return count_g(2.0 ** l2)
            lo, hi = LOG2_LO, LOG2_HI
            if want <= 0:
                raise RuntimeError(f'mcal: site {n}: the state-carrying target is 0 spikes')
            _, c_one = count_g(1.0)
            if c_one >= want:
                raise RuntimeError(f'mcal: site {n}: target {want} spikes already reached at gain 1 ({c_one}): the gain would not be > 1')
            g_lo, c_lo = count(lo)
            g_hi, c_hi = count(hi)
            if c_lo >= want or c_hi < want:
                raise RuntimeError(f'mcal: site {n}: target {want} spikes outside [{c_lo}, {c_hi}] of gains [{g_lo}, {g_hi}]')
            for _ in range(ITERS):
                mid = (lo + hi) / 2.
                g, c = count(mid)
                if c >= want:
                    hi = mid
                else:
                    lo = mid
            g_fin, c_fin = count(hi)
            g_prev = float(np.nextafter(np.float32(g_fin), np.float32(-np.inf)))
            g_below, c_below = count_g(g_prev)                             # the float32 just below, evaluated directly
            if not (c_fin >= want and c_below < want and g_fin > 1.0 and np.isfinite(g_fin) and g_below == g_prev):
                raise RuntimeError(f'mcal: site {n}: bisection did not bracket the target at adjacent float32 gains')
            gains[n] = g_fin
            trace[n] = dict(target_spikes=want, spikes=c_fin, excess=c_fin - want, gain_below=g_below, spikes_below=c_below,
                            spikes_at_gain_1=c_one)
            _set_gains(model, gains)
        ach = _neo_pass(model, X, Y, dev)
        for n in sites:
            if ach[n]['spikes'] != trace[n]['spikes']:
                raise RuntimeError(f'mcal: site {n}: the final pass gives {ach[n]["spikes"]} spikes, the search {trace[n]["spikes"]}')
        # report: three configurations of the initial weights
        diag, grad = {}, {}
        for name, nml, g in (('F', False, one), ('M', True, one), ('Mcal', True, gains)):
            model.load_state_dict(sd0)
            _set_gains(model, g)
            model.neo_memoryless = nml
            diag[name] = _full_pass(model, X, Y, dev)
            model.load_state_dict(sd0)
            _set_gains(model, g)
            grad[name] = _grad_step(model, X, Y, dev, criterion, ratio)
        rec.update(gains={n: gains[n] for n in sites}, gains_hex={n: float(gains[n]).hex() for n in sites},
                   target={n: tgt[n] for n in sites}, uncalibrated={n: base[n] for n in sites}, achieved={n: ach[n] for n in sites},
                   search=trace, init_diag=diag, init_grad=grad)
    finally:
        model.load_state_dict(sd0)
        model.train(mode0[0])
        if mode0[1] is not None:
            model.train_mode = mode0[1]
        model.neo_memoryless = mode0[2]
        torch.set_rng_state(rng0[0])
        if rng0[1] is not None:
            torch.cuda.set_rng_state_all(rng0[1])
        np.random.set_state(rng0[2])
        random.setstate(rng0[3])
        for p in model.parameters():
            p.grad = None
        functional.reset_net(model)
    _set_gains(model, rec['gains'])
    after = model.state_dict()
    if list(after) != list(sd0) or any(not torch.equal(after[k], sd0[k]) for k in sd0 if k not in gkeys):
        raise RuntimeError('mcal.calibrate: the model state changed outside the gains')
    if any(float(model.mcal_sites()[i][1]._buffers['cal_gain']) != rec['gains'][n] for i, n in enumerate(sites)):
        raise RuntimeError('mcal.calibrate: gains not set')
    if (model.training, getattr(model, 'train_mode', None), model.neo_memoryless) != mode0:
        raise RuntimeError('mcal.calibrate: modes not restored')
    rec['run']['cal_state_sha256'] = state_sha256(after)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'mcal_calib.json'), 'w') as f:
        json.dump(rec, f, indent=1, sort_keys=True, allow_nan=False)
    if verbose:
        print('MCAL ' + ' '.join(f"{n}: gain {rec['gains'][n]:.6g} target {rec['target'][n]['rate'] * 100:.4f} % "
                                 f"achieved {rec['achieved'][n]['rate'] * 100:.4f} % (uncal {rec['uncalibrated'][n]['rate'] * 100:.4f} %)"
                                 for n in sites), flush=True)
        print('MCAL init grad zero Neocortex tensors: ' + ' | '.join(f"{k} {len(v['zero_neo'])}" for k, v in rec['init_grad'].items()),
              flush=True)
    return rec


class TrainProbe:
    """per-epoch statistics of the training forwards (hooks; nothing they compute enters the model)"""
    FIELDS = ['epoch'] + [f'{s}_{k}' for s in ('emb', 'L0', 'L1') for k in ('rate', 'dead')] + [
        'm_norm', 'q_norm', 's_rms', 's_abs', 's_rowstd', 'batches'] + list(DW_TENSORS)

    def __init__(self, model):
        if [n for n, _ in model.mcal_sites()] != ['emb', 'L0', 'L1']:
            raise NotImplementedError('mcal TrainProbe: sites emb, L0, L1 (time_layers 2)')
        sd = dict(model.named_parameters())
        if any(v not in sd for v in DW_TENSORS.values()):
            raise NotImplementedError('mcal TrainProbe: tensors of DW_TENSORS missing')
        self.p = {k: sd[v] for k, v in DW_TENSORS.items()}
        self.p0 = {k: v.detach().clone() for k, v in self.p.items()}  # values when training starts (after the calibration)
        self.ss = SiteStats(model, train_only=True)
        self.qs = QueryStats(model, train_only=True)

    def end_epoch(self, epoch, out_dir):
        s, q = self.ss.summary(), self.qs.summary()
        with torch.no_grad():
            dw = {k: float((self.p[k].detach() - self.p0[k]).double().norm()) for k in self.p}
        row = dict(epoch=epoch, **{f'{n}_{k}': f"{s[n][k]:.8f}" for n in s for k in ('rate', 'dead')},
                   **{k: f'{q[k]:.6f}' for k in ('m_norm', 'q_norm', 's_rms', 's_abs', 's_rowstd')}, batches=q['batches'],
                   **{k: f'{v:.8e}' for k, v in dw.items()})
        p = os.path.join(out_dir, 'mcal_train.csv')
        new = not os.path.isfile(p)
        with open(p, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"MCAL epoch {epoch}: firing % " + ' '.join(f"{n} {s[n]['rate'] * 100:.4f}" for n in s)
              + ' dead ' + ' '.join(f"{n} {s[n]['dead']:.4f}" for n in s), flush=True)
        self.ss.reset()
        self.qs.reset()

    def close(self):
        self.ss.close()
        self.qs.close()


def finish(model, out_dir, weights_path):
    """after best+model.pt is written: out_dir/mcal_run.json (strict JSON) with the hashes the judge compares"""
    rec = dict(version=VERSION, calib_json_sha256=file_sha256(os.path.join(out_dir, 'mcal_calib.json')),
               train_csv_sha256=file_sha256(os.path.join(out_dir, 'mcal_train.csv')), weights_file_sha256=file_sha256(weights_path),
               final_state_sha256=state_sha256(model.state_dict()),
               gains={n: float(site._buffers['cal_gain']) for n, site in model.mcal_sites()})
    with open(os.path.join(out_dir, 'mcal_run.json'), 'w') as f:
        json.dump(rec, f, indent=1, sort_keys=True, allow_nan=False)
    return rec
