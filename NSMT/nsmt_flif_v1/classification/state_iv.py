"""MODI 2026-12-23 (qa26 / E26, stream e18br; user request 12-23 "[4. 통합 실험 우선순위]에 적힌 내용대로 진행"; design = Codex AX
sections 4.4 / 4.5 / 4.8, AW2 section 2 rows 4 and 9 and "A. 선형 recurrence의 순위"). No training, no change to neurons.py.

Fixed-weight state interventions on the Neocortex population neurons of pop LIF (나) (neurons.PopulationFLIF, alpha 1, method 'pred',
full history, soma 'lif', reset 'spikede'): each such neuron gets an instance-level forward (installed by StateIV, removed on exit) that
runs EXACTLY the calls of neurons.LIFNeuron.forward for the path these models use (x [T, B, D], analog False or 'pre', no aux, no
init_first) -- rhs, integrate, _apply_reset, emit -- and adds, when asked:

  reset at step b (before step b's update)
    'd'  branch reset: u_b = 0 AND the stored increment history is cut at b (window_start(t) = max(orig, b) for t >= b). The alpha 1
         predictor computes u_{t+1} = sum_{j in [start, t]} b_{t-j} F_j from history['F']; zeroing u alone would let F_0 .. F_{b-1}
         re-enter at every later step (the AW2 hazard; 'naive' keeps that wrong variant for the demonstration only). The kernel
         weights depend on t - j only, so the cut run equals a fresh run started at b (tested bitwise, check_state_iv).
    's'  soma reset: the soma membrane V_{b-1} = 0 (a separate state; the branches and their history are untouched).
    'ds' both = a fresh start at b of this neuron.
  soma_every   the soma membrane is set to 0 before every step (with carry 1 on all branches = the test-time memoryless path).
  branch readout suppression (the soma reads ro instead of the branch state u_{t+1}; the branch dynamics and history are untouched,
  so only the readout changes, as SpikeWeave's gamma = 0 suppression, SW App. C.2):
    full[k]  = c  remove the fraction c of branch k's readout: ro_k = (1 - c) u_{t+1,k}   (c = 1: branch k fully suppressed)
    carry[k] = c  remove the fraction c of branch k's carried part only: ro_k = u_{t+1,k} - c (u_{t+1,k} - I_t / tau_k), where
                  I_t / tau_k = the branch state a zero-state branch would have after this input (the direct term; c = 1 gives it
                  exactly). Branches do not interact, so carry 1 of branch k equals that branch being memoryless.
    c may be a [K] or [D, K] tensor (per unit: random masks); c == 0 entries keep u exactly (torch.where), c == 1 entries are exact.
  record       accumulate (float64) per branch the sums of squares of the soma-weighted readout w_dk u_{t+1,dk} and of the weighted
               carried part w_dk (u_{t+1,dk} - I_t / tau_k) (for the RMS-matched removal fractions), of the soma input without
               suppression and of the removed soma input sum_k w_dk (u_{t+1,dk} - ro_dk) (the actual removal under a condition), and
               the element count.
  capture      keep the branch states u_{t+1} and the soma membranes after reset (unit checks only).
Without any option the installed forward is bitwise the original forward (gate G1). That gate alone does not detect every future
change of neurons.py: check_supported() checks the values / white lists of the supported path and check_sources() pins the sources
of the replicated methods (Codex AZ P2-2). Scope of 'd' (Codex AZ P2-1): the cut run equals a fresh run for a neuron whose input
current after b is the same; in a stack, R_d of an earlier neuron keeps its soma, so a later neuron's input after b differs and its
branches are not those of a prefix-free model. Everything is evaluation only: no parameter or buffer is written (state hash gate).
usage: imported by e18br_eval.py / check_state_iv.py
"""
import contextlib
import hashlib
import inspect
import types

import torch

from neurons import PopulationFLIF

__all__ = ['StateIV', 'pop_neurons', 'check_supported', 'check_sources', 'check_args']


SRC_METHODS = ('forward', 'rhs', 'integrate', '_apply_reset', 'emit', 'initial_soma', 'new_history', '_check_length', 'current_tau',
               'window_start', 'history_coefficients', '_stats', 'num_members', 'has_soma')
# Codex AZ P2-2: sha256 of the source of every method this module replicates or calls, as resolved on PopulationFLIF / Soma at the base
# commit 6dd0070fc (neurons.py unchanged in this worktree). Any change (or a new override in a subclass) stops the evaluation.
PINNED_SRC = {
    'PopulationFLIF.forward': ('LIFNeuron', '45f9acadeffde281ffacf4093ec5d1ebb463537c7aaf865b1345e5750ad301e4'),
    'PopulationFLIF.rhs': ('LIFNeuron', '3f2a2b256246870eac459cf2c184330c99e64e2add39542448ad86866b2546ac'),
    'PopulationFLIF.integrate': ('FLIFNeuron', 'ac4656130f6d71d8ed3358663b83ea8efa444c695de8036b04ce59063d26ded8'),
    'PopulationFLIF._apply_reset': ('LIFNeuron', 'fd43767f1e29ad2523ae90ffa917fbf1d5a4e241b7149f491e7f1a3b0bfbbc98'),
    'PopulationFLIF.emit': ('PopulationFLIF', 'fd02841c130c5ff32719f56ded6ff1c53049bbb84b8ac98875546bf597b62ddd'),
    'PopulationFLIF.initial_soma': ('PopulationFLIF', 'a28107ce9035b9b1b197e11b4234f5258ebd5842252d05d396c79076e436772b'),
    'PopulationFLIF.new_history': ('LIFNeuron', '660056cbbcd620a2f4417be644a448b5bb4f959af05859a5bba749d58b72ee6a'),
    'PopulationFLIF._check_length': ('LIFNeuron', '3c215d5f542ce408906b95dc5efb196419328d7f83d9352740aa0f68c20be382'),
    'PopulationFLIF.current_tau': ('LIFNeuron', 'c7ff6b8032524561f07cdc8f574255795f94bc64b0683a5db10b61b285d638be'),
    'PopulationFLIF.window_start': ('FLIFNeuron', '2e695a5c6865c5cd809038eb80ba88fcca72b8dc802693b3420d3b909f92b3f3'),
    'PopulationFLIF.history_coefficients': ('FLIFNeuron', '431adef76486ce6bca174b9762604b8d84133d60d7afb2c02f76cac353623f05'),
    'PopulationFLIF._stats': ('LIFNeuron', '138c05e119e1040fd74062c95f239ff02dd00ebc7c73e7e09a4836458bb408b7'),
    'PopulationFLIF.num_members': ('LIFNeuron', '2a71f9322dc36efd31168218f5d49da12334b6e5c36c032c904f36189821cd65'),
    'PopulationFLIF.has_soma': ('PopulationFLIF', '5a75a3cff170dd37fb80f5955426e6c0d1cfe074c5176aeeedca46b00223b2d1'),
    'Soma.forward': ('Soma', '333f5d37dfc805388e72cb5f1165e7b9e717cc853f45fe8f17f1fb68173dac8c'),
    'Soma.current_tau_s': ('Soma', '1e504d5c7ec9c881bd1d7ed7c50f248056ff96288c99deb732203014a3a9b8c0'),
    'arctan_spike': ('arctan_spike', 'b57ef5a9b3a43ec59bd58f626583bd19f9b22340e49df019b2fcd664e5f3591b'),
    'ArcTanSpike': ('ArcTanSpike', '0899f3362c4430807cf94b7109f1ac13e58e96b074c6d1c78e7dd93dda4644e5'),
}
N_VARS = {'alpha': 1.0, 'members_fire': False, 'memory': None, 'method': 'pred', 'reset_mode': 'spikede', 'soma_mode': 'lif', 'step': 1.0,
          'surrogate_scale': 5.0, 'threshold': 1.0, 'max_length': int, 'size': int}             # int: any positive int
SOMA_VARS = {'reset_mode': 'subtract', 'surrogate_scale': 5.0, 'tau_s': 2.0, 'threshold': 1.0}
TAUS = (4., 8., 16., 32.)


def _module_internal():
    return set(vars(torch.nn.Module()))


def src_hashes():
    """{name: (owner class, sha256 of its source)} for the methods resolved on PopulationFLIF and Soma, plus the spike function."""
    import neurons as NN
    out = {}
    for cls, names in ((NN.PopulationFLIF, SRC_METHODS), (NN.Soma, ('forward', 'current_tau_s'))):
        for nm in names:
            owner = next(c for c in cls.__mro__ if nm in c.__dict__)
            obj = owner.__dict__[nm]
            obj = obj.fget if isinstance(obj, property) else obj
            out[f'{cls.__name__}.{nm}'] = (owner.__name__, hashlib.sha256(inspect.getsource(obj).encode()).hexdigest())
    for nm in ('arctan_spike', 'ArcTanSpike'):
        out[nm] = (nm, hashlib.sha256(inspect.getsource(getattr(NN, nm)).encode()).hexdigest())
    return out


def check_sources():
    got = src_hashes()
    bad = sorted(k for k in set(got) | set(PINNED_SRC) if got.get(k) != PINNED_SRC.get(k))
    if bad:
        raise RuntimeError(f'state_iv: neuron source differs from the pinned base 6dd0070fc: {bad}')


def check_supported(n, where=''):
    """the population neuron path this module reproduces (Codex AZ P2-2: explicit values and white lists); anything else stops.
    It does not detect every possible future change by itself: check_sources() pins the replicated sources as well."""
    bad = []
    if type(n) is not PopulationFLIF:
        raise RuntimeError(f'state_iv: unsupported neuron {where}: type {type(n).__name__}')
    internal = _module_internal()
    nv = {k: v for k, v in vars(n).items() if k not in internal}
    if set(nv) != set(N_VARS):
        bad.append(f'attributes {sorted(set(nv) ^ set(N_VARS))}')
    for k, v in N_VARS.items():
        if v is int:
            if type(nv.get(k)) is not int or nv.get(k) < 1:
                bad.append(f'{k} {nv.get(k)!r}')
        elif type(nv.get(k)) is not type(v) or nv.get(k) != v:
            bad.append(f'{k} {nv.get(k)!r} (want {v!r})')
    if set(n._parameters) or set(n._buffers) != {'tau', 'b'} or set(n._modules) != {'soma'}:
        bad.append(f'parameters {list(n._parameters)} buffers {list(n._buffers)} modules {list(n._modules)} (learnable tau / tau_eps?)')
    soma = n._modules.get('soma')
    if type(soma).__name__ != 'Soma':
        bad.append(f'soma {type(soma).__name__}')
    else:
        sv = {k: v for k, v in vars(soma).items() if k not in internal}
        if sv != SOMA_VARS or any(type(sv[k]) is not type(v) for k, v in SOMA_VARS.items()):
            bad.append(f'soma attributes {sv}')
        if set(soma._parameters) != {'weight'} or set(soma._buffers) or set(soma._modules):
            bad.append(f'soma parameters {list(soma._parameters)} buffers {list(soma._buffers)} (tau_s_rho / blk_mask?)')
        elif tuple(soma.weight.shape) != (nv.get('size'), len(TAUS)):
            bad.append(f'soma weight {tuple(soma.weight.shape)}')
    if not bad:
        if n.tau.tolist() != list(TAUS):
            bad.append(f'tau {n.tau.tolist()}')
        if n.b.numel() != n.max_length or not bool((n.b == 1).all()):
            bad.append('predictor coefficients are not all 1 (alpha 1)')
        if n.has_soma is not True or n.members_fire or n.num_members != len(TAUS):
            bad.append('no soma / members fire / member count')
    inst = [k for k in ('forward', 'window_start', '_iv', 'integrate', 'rhs', 'emit', 'history_coefficients', '_apply_reset', 'new_history')
            if k in n.__dict__]
    if inst:                                                          # Codex BD P2-4: e.g. qa30's --neo_linrec installs an instance
        bad.append(f'instance methods already installed: {inst}')    # integrate (no history['F']: the window_start cut would be void)
    if n._forward_hooks or n._forward_pre_hooks or soma is not None and (soma._forward_hooks or soma._forward_pre_hooks):
        bad.append('hooks already registered')
    if bad:
        raise RuntimeError(f'state_iv: unsupported neuron {where}: {bad}')


def check_args(a, body=None):
    """Codex BD P2-4 (from the qa30 audit): the run configuration must not switch the population neurons to another integrator;
    --neo_linrec (qa30, a linear-recurrence instance integrate) must be absent or 0 in the model args and on the model body."""
    for where, obj in (('args', a), ('body', body)):
        v = getattr(obj, 'neo_linrec', 0) if obj is not None else 0
        if v not in (0, None, False):
            raise RuntimeError(f'state_iv: neo_linrec = {v!r} in the {where} (the history cut needs the stored increments)')


def pop_neurons(body):
    """[(name, PopulationFLIF)] of the Neocortex (encoding_neo, then time_block, module order); the model must hold no other one."""
    out = []
    for pre in ('encoding_neo', 'time_block'):
        for name, sub in getattr(body, pre).named_modules():
            if isinstance(sub, PopulationFLIF):
                out.append((f'{pre}.{name}', sub))
    total = [name for name, sub in body.named_modules() if isinstance(sub, PopulationFLIF)]
    if len(total) != len(out) or not out:
        raise RuntimeError(f'state_iv: {len(out)} Neocortex population neurons, {len(total)} in the model ({total})')
    for name, n in out:
        check_supported(n, name)
    return out


def _cut(c, ref):
    """removal fraction c ([K] or [D, K]) as a tensor broadcastable to ref [B, D, K] (same dtype / device)"""
    c = torch.as_tensor(c, dtype=ref.dtype, device=ref.device)
    if c.shape not in ((ref.shape[-1],), tuple(ref.shape[1:])):
        raise RuntimeError(f'state_iv: removal fraction of shape {tuple(c.shape)} for a state {tuple(ref.shape)}')
    if bool(((c < 0) | (c > 1)).any()):
        raise RuntimeError('state_iv: removal fractions must lie in [0, 1]')
    return c


def _readout(self, nxt, x_t, spec):
    full, carry, rec = spec.get('full'), spec.get('carry'), spec.get('record')
    if full is None and carry is None and rec is None:
        return nxt
    direct = (x_t if x_t.ndim == nxt.ndim else x_t.unsqueeze(-1)) / self.current_tau()   # I_t / tau_k (zero-state branch after I_t)
    ro = nxt
    if carry is not None:
        c = _cut(carry, nxt)
        ro = torch.where(c == 0, nxt, torch.where(c == 1, direct, nxt - c * (nxt - direct)))
    if full is not None:
        c = _cut(full, nxt)
        ro = torch.where(c == 0, ro, torch.where(c == 1, torch.zeros_like(ro), ro * (1 - c)))
    if rec is not None:                                                  # float64 sums (no effect on the forward)
        w = self.soma.weight.detach().double()                           # [D, K]
        u, r = nxt.detach().double(), ro.detach().double()
        rec['full_ss'] += ((w * u) ** 2).sum((0, 1))                     # per branch: the soma-weighted readout w_dk u_{t+1,dk}
        rec['carry_ss'] += ((w * (u - direct.detach().double())) ** 2).sum((0, 1))   # its carried part
        rec['a_ss'] += float(((w * u).sum(-1) ** 2).sum())               # the soma input a_t = sum_k w_k u_{t+1,k} without suppression
        rec['rem_ss'] += float(((w * (u - r)).sum(-1) ** 2).sum())       # the removed soma input (0 without suppression)
        rec['n'] += nxt.shape[0] * nxt.shape[1]
    return ro


def _iv_forward(self, x, mode=None, oracle_p=None, return_aux=False, analog=False):
    """neurons.LIFNeuron.forward for x [T, B, D], analog False / 'pre', no aux (the same calls in the same order) + self._iv."""
    spec = self._iv
    if return_aux or oracle_p is not None or x.ndim != 3 or analog not in (False, 'pre') or getattr(self, 'init_first', False):
        raise NotImplementedError('state_iv forward: [T, B, D] current, analog False / pre, no aux, no init_first')
    if x.shape[0] < 1:
        raise ValueError('Expected nonempty [T, B, D] current')
    T, B, D = x.shape
    if D != self.size:
        raise ValueError(f'Expected D={self.size}, got {D}')
    self._check_length(T)
    b, what = spec.get('reset_at'), spec.get('reset', '')
    if (b is None) != (not what) or (b is not None and not (0 < int(b) < T)) or set(what) - {'d', 's'}:
        raise RuntimeError(f'state_iv: reset_at {b} / reset {what!r} for T = {T}')
    naive = bool(spec.get('naive', False))
    if naive and what != 'd':
        raise RuntimeError("state_iv: 'naive' is the branch-only reset without the history cut")
    cap = spec.get('capture')
    u = x.new_zeros(B, D, self.num_members)                          # v_0 = 0
    soma = self.initial_soma(x)
    history = self.new_history()
    spikes, live = [], []
    for t in range(T):
        if b is not None and t == b:
            if 'd' in what:
                u = torch.zeros_like(u)
            if 's' in what:
                soma = torch.zeros_like(soma)
        if spec.get('soma_every') and t > 0:
            soma = torch.zeros_like(soma)
        F, s = self.rhs(u, x[t])
        nxt, coeff, stats = self.integrate(t, u, F, x[t], history, oracle_p)
        nxt = self._apply_reset(nxt, s, history)                     # no-op for 'spikede'
        out, soma, drive = self.emit(_readout(self, nxt, x[t], spec), s, soma)
        spikes.append(out)
        if analog == 'pre':
            if self.soma.reset_mode != 'subtract':
                raise ValueError("analog 'pre' needs the subtractive soma reset")
            live.append(soma + self.soma.threshold * out.detach())
        if cap is not None:
            cap['u'].append(nxt.detach().clone())
            cap['soma'].append(soma.detach().clone())
        u = nxt
    out = torch.stack(spikes)
    return (out, {'analog': torch.stack(live)}) if analog else out


def _window_start_cut(self, t):
    s = type(self).window_start(self, t)
    b = self._iv.get('reset_at')
    if b is not None and 'd' in self._iv.get('reset', '') and not self._iv.get('naive', False) and t >= b:
        return max(s, int(b))
    return s


class StateIV:
    """with StateIV(body) as iv: iv.set(i, **spec) / iv.set_all(**spec) / iv.clear(); installs the forward on every Neocortex
    population neuron (pop_neurons order) and removes it on exit."""
    def __init__(self, body=None, neurons=None):
        if (body is None) == (neurons is None):
            raise RuntimeError('state_iv: give a model body or a list of neurons')
        check_sources()
        if body is not None:
            self.names, self.neurons = zip(*pop_neurons(body))
        else:
            for i, n in enumerate(neurons):
                check_supported(n, f'neuron {i}')
            self.names, self.neurons = tuple(f'neuron{i}' for i in range(len(neurons))), tuple(neurons)

    def __enter__(self):
        for n in self.neurons:
            n._iv = {}
            n.forward = types.MethodType(_iv_forward, n)
            n.window_start = types.MethodType(_window_start_cut, n)
        return self

    def clear(self):
        for n in self.neurons:
            n._iv = {}

    @contextlib.contextmanager
    def original(self):
        """the ORIGINAL forward inside the block (instance forward / window_start removed, the specs kept and restored after)"""
        saved = [tuple(n.__dict__.pop(k) for k in ('forward', 'window_start', '_iv')) for n in self.neurons]
        try:
            yield self
        finally:
            for n, (f_, w_, i_) in zip(self.neurons, saved):
                n.forward, n.window_start, n._iv = f_, w_, i_

    def set(self, i, **spec):
        allowed = {'reset_at', 'reset', 'naive', 'soma_every', 'full', 'carry', 'record', 'capture'}
        if set(spec) - allowed:
            raise RuntimeError(f'state_iv: unknown options {sorted(set(spec) - allowed)}')
        self.neurons[i]._iv = dict(spec)

    def set_all(self, **spec):
        for i in range(len(self.neurons)):
            self.set(i, **spec)

    def new_record(self, i):
        dev = self.neurons[i].soma.weight.device
        K = self.neurons[i].num_members
        return {'full_ss': torch.zeros(K, dtype=torch.float64, device=dev), 'carry_ss': torch.zeros(K, dtype=torch.float64, device=dev),
                'a_ss': 0., 'rem_ss': 0., 'n': 0}

    def __exit__(self, *exc):
        for n in self.neurons:
            for k in ('forward', 'window_start', '_iv'):
                n.__dict__.pop(k, None)
        return False
