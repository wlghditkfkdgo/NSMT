# nsmt_flif_v1 copy of NSMT/f_lif_pop_v3/forecasting/neurons.py (repo commit cd9b4cfec, 2026-10-14).
# The ONLY change: the line `from layers import arctan_spike, Soma` is replaced by inline copies of
# ArcTanSpike/arctan_spike (v3 layers.py:51-76) and Soma (v3 layers.py:347-376), because this folder
# has its own layers.py (the NSMT one). Everything else is byte-identical to the v3 file, except (MODI 2026-10-31) the `reset`
# option of LIFNeuron / FLIFNeuron / PopulationFLIF / Soma (default 'spikede' = unchanged; see LIFNeuron._apply_reset).
"""Neuron family: LIF -> f-LIF -> population / selective / selective population f-LIF.

Reference implementation: PhysAGI/spikeDE, commit fcd743befe504b1a471fa81887e6af7d6789da2e
(upstream HEAD on 2026-10-14, MIT licence), the code of "Fractional-order Spiking Neural
Network" (Ge et al., ICLR 2026, arXiv:2507.16937). analysis/spikede_parity.py runs the
original spikeDE classes against the ones here.

spikeDE splits a neuron into a right-hand side and a solver (spikeDE/neuron.py, solver.py):

    drift_k = (I_k - v_k) / tau
    s_k     = H(v_k + 1.0 * drift_k - theta)       spike on a one-step Euler look-ahead, dt = 1
    F_k     = drift_k - theta * s_k.detach() / tau  the reset lives inside the dynamics

    LIF   (odeint + euler) : v_{k+1} = v_k + h F_k
    f-LIF (fdeint + pred)  : v_{k+1} = sum_{j<=k} b_{k-j} F_j,
                             b_d = h^a / Gamma(a+1) * [(d+1)^a - d^a]     Caputo, Adams-Bashforth
    f-LIF (fdeint + gl)    : v_{k+1} = h^a F_k - sum_{m=1..k} c_{k+1-m} v_m,
                             c_0 = 1, c_j = (1 - (1+a)/j) c_{j-1}         Grunwald-Letnikov

with v_0 = 0, and the spike reported for step k is the one decided from v_k, before the
update. `pred` is the default of the paper's own training script and the scheme v3 has used
since v3-A. The surrogate gradient is spikeDE's arctan, (kappa/2) / (1 + (pi/2 kappa x)^2).

Each class adds one thing:

    LIFNeuron                     the spikeDE LIF, Euler-integrated
    FLIFNeuron(LIFNeuron)         the same right-hand side, fractional solver (pred | gl)
    PopulationFLIF(FLIFNeuron)    K members with their own tau on the same input current.
                                  soma='lif': the members do not fire, one LIF soma integrates
                                  them (the v3 arrangement, layers.Soma); soma='none': the members
                                  are K independent f-LIF neurons, K spike trains out
    SelectiveFLIF(FLIFNeuron)     past increments enter with c = m * b, m a 0/1 top-q mask by the
                                  similarity of xi = [v, I] (pred only)
    SelectivePopulationFLIF(SelectiveFLIF, PopulationFLIF)    both

Neutral limits hold exactly (check_neurons.py): FLIFNeuron(alpha=1) == LIFNeuron, under conditions that depend
on the solver (audits 78 and 81, A35): method='pred' only with the full history (memory=None; any truncation
drops old increments, since every b_d = h at alpha=1); method='gl' with memory=None or memory >= 2 (at alpha=1
c_1 = -1 and c_j = 0 for j >= 2, so only the previous state enters), but not with memory=1,
SelectiveFLIF(q=1) == FLIFNeuron, PopulationFLIF(K=1, soma='none') == FLIFNeuron,
SelectivePopulationFLIF(q=1) == PopulationFLIF, and with soma='lif' the two population classes
reproduce layers.PopulationNeuron in mode 'full' and mode 'hard'.

All classes take a [T, B, D] input current and return [T, B, out_features] spikes, with the
same aux dictionary as layers.PopulationNeuron so the rest of the pipeline is unchanged.
"""
import math

import torch
import torch.nn as nn

# ---- inlined from f_lif_pop_v3/forecasting/layers.py (unchanged) ------------------------------
class ArcTanSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        """
        x: (...) membrane minus threshold
        return: (...) Heaviside spike in {0., 1.}
        """
        ctx.save_for_backward(x)
        ctx.scale = scale

        return (x >= 0.).to(x.dtype)

    @staticmethod
    def backward(ctx, gradient):
        """
        gradient: (...)
        return: (...) arctan surrogate (s/2) / (1 + (pi/2 * s * x)^2)
        """
        x, = ctx.saved_tensors
        s = ctx.scale

        return gradient * (s / 2.) / (1. + (math.pi / 2. * s * x).square()), None


def arctan_spike(x, scale=5.):
    return ArcTanSpike.apply(x, scale)


class Soma(nn.Module):
    """Single spiking site of the population (prereg D1, D-D).

    The K branches never reset; they only hold memory and the retrieval key. Firing and
    subtractive reset happen here once per patch, which is the DH-SNN arrangement
    (Zheng et al., Nat. Commun. 2024):

        a_n = sum_k w_k u(n+1,k),   v_n = v_{n-1} + (a_n - v_{n-1}) / tau_s
        s_n = H(v_n - theta),       v_n <- v_n - theta * s_n

    D-D is the u(n+1) in that first line: the soma reads the state that ALREADY contains
    I_n. Reading u(n) instead would leave the last patch unable to reach the last spike
    (gate G15) and delay every selection by one step.
    """
    def __init__(self, embed_dim, num_population=4, tau_s=2., threshold=1., surrogate_scale=5., reset='subtract'):
        super().__init__()

        if tau_s <= 1. or threshold <= 0.:
            raise ValueError('Require tau_s > 1 and threshold > 0')
        if reset not in ('subtract', 'zero'):                         # MODI 2026-10-31: 'zero' = hard reset of the soma
            raise ValueError("Soma reset must be 'subtract' or 'zero'")
        self.reset_mode = reset   # not 'reset': spikingjelly reset_net calls m.reset()
        self.weight = nn.Parameter(torch.full((embed_dim, num_population), 1. / num_population))
        self.tau_s = float(tau_s)
        self.threshold = float(threshold)
        self.surrogate_scale = float(surrogate_scale)                # O2: pinned 코드가 넘기는 5.0

    def enable_learnable_tau(self):
        """MODI 2026-11-30 (learnable tau, user decision 11-30 "둘 다"): tau_s becomes one learnable value per unit,
        tau_s = 1 + exp(rho_s) (always > 1), rho_s initialised to log(tau_s - 1) (per-step decay factor d = 1 - 1/tau_s =
        sigmoid(rho_s)). Without this call the soma reads the float tau_s exactly as before."""
        self.tau_s_rho = nn.Parameter(torch.full((self.weight.shape[0],), math.log(self.tau_s - 1.), dtype=self.weight.dtype))

    def current_tau_s(self):
        rho = self._parameters.get('tau_s_rho')                     # MODI 2026-11-30: None unless enable_learnable_tau()
        return self.tau_s if rho is None else 1. + torch.exp(rho)

    def enable_block_mask(self):
        """MODI 2026-12-21 (multi-timescale query MQ-s, user request 12-21 "multi-timescale query를 시도해보자"): unit d reads one
        branch only, k(d) = d // (D / K) (K contiguous blocks of units; with H heads and H a multiple of K, every head has one branch).
        A fixed 0 / 1 buffer `blk_mask` [D, K] multiplies the mixing weights; the kept weight starts at the unit's weight sum (K x the
        initial 1/K or pop_soma_init value), the others at 0 (masked: no gradient). No RNG. Without this call nothing changes."""
        D, K = self.weight.shape
        if D % K:
            raise ValueError(f'block mask: D = {D} must be a multiple of K = {K}')
        if 'blk_mask' in self._buffers:
            raise RuntimeError('block mask already enabled')
        mask = torch.zeros(D, K, dtype=self.weight.dtype, device=self.weight.device)
        mask[torch.arange(D), torch.div(torch.arange(D), D // K, rounding_mode='floor')] = 1.
        self.register_buffer('blk_mask', mask)
        with torch.no_grad():
            self.weight.copy_(mask * self.weight.sum(-1, keepdim=True))

    def forward(self, u, v):                                         # u: [B, D, K]   v: [B, D]
        m = self._buffers.get('blk_mask')                            # MODI 2026-12-21 (MQ-s): None unless enable_block_mask()
        a = ((self.weight if m is None else self.weight * m) * u).sum(-1)   # 구성원 혼합 -> 소마 입력 전류
        charge = v + (a - v) / self.current_tau_s()
        s = arctan_spike(charge - self.threshold, self.surrogate_scale)

        if self.reset_mode == 'zero':                                     # MODI 2026-10-31
            return charge * (1. - s.detach()), s, a
        return charge - self.threshold * s.detach(), s, a            # detach_reset

# ---- end of inlined helpers ---------------------------------------------------------------

__all__ = ['LIFNeuron', 'FLIFNeuron', 'PopulationFLIF', 'SelectiveFLIF', 'SelectivePopulationFLIF', 'DendriteLIF',   # qa35: + DendriteLIF
           'NEURONS', 'NEUTRAL', 'build_neuron', 'pred_coefficients', 'gl_coefficients', 'select_mask']

STATS = ('pearson', 'cosine', 'recent', 'random')
AXES = ('unit', 'shared', 'input')
PARTS = ('all', 'input')
KEEP = ('kappa', 'cap_rate', 'would_cap_rate', 'eta', 'support_p', 'support_rho', 'support_braw',
        'support_c', 'support_size', 'score_std')                   # layers.PopulationNeuron의 aux 키


def pred_coefficients(alpha, length, step=1., dtype=torch.float32):
    """b_d = h^a / Gamma(a+1) [(d+1)^a - d^a], d = 0..length-1 (spikeDE AdamsBashforthSNN).
    Built in float64 and cast; with step = 1 this is bitwise layers.fractional_coefficients."""
    if not 0. < alpha <= 1.:
        raise ValueError('Require 0 < alpha <= 1')
    d = torch.arange(length, dtype=torch.float64)
    b = ((d + 1.).pow(alpha) - d.pow(alpha)) / math.exp(math.lgamma(alpha + 1.))
    if step != 1.:
        b = b * step ** alpha

    return b.to(dtype)


def gl_coefficients(alpha, length, dtype=torch.float32):
    """c_0 = 1, c_j = (1 - (1+a)/j) c_{j-1}, j = 1..length (spikeDE GrunwaldLetnikovSNN)."""
    c = [1.]
    for j in range(1, length + 1):
        c.append((1. - (1. + alpha) / j) * c[-1])

    return torch.tensor(c, dtype=torch.float64).to(dtype)


@torch.no_grad()
def select_mask(xi, xi_hist, q, stat='pearson', axis='shared', generator=None):
    #  xi: [B, D, F]   xi_hist: [B, D, J, F]   ->   m: [B, D, J] in {0, 1},  sim: [B, D, J]
    """Keep the round(q J) past slots most similar to the present; layers.Selector.hard_mask.

    axis 'shared' flattens every unit's descriptor into one vector (one decision for the whole
    population of units), 'unit' decides per unit, 'input' looks at the input current only.
    'recent' and 'random' keep the same number of slots without looking at the content. The
    random mask comes from a CPU generator and is moved to the data's device (the legacy code
    left it on the CPU). No gradient: m is a hard 0/1.
    """
    B, D, J, F = xi_hist.shape
    if q >= 1.:                                                      # 중립 극한: 통계를 계산하지 않는다
        ones = xi_hist.new_ones(B, D, J)
        return ones, ones
    keep = max(1, int(round(q * J)))                                 # 파이썬 round: 짝수 쪽으로
    if stat in ('recent', 'random'):
        if stat == 'recent':
            sim = torch.arange(J, dtype=xi_hist.dtype).expand(B, 1, J)
        else:
            sim = torch.rand(B, 1, J, generator=generator).to(xi_hist.dtype)
        sim = sim.to(xi_hist.device)
        idx = sim.topk(keep, dim=-1).indices
        m = torch.zeros_like(sim).scatter_(-1, idx, 1.)
        return m.expand(B, D, J), sim.expand(B, D, J)
    if axis == 'unit':
        q_, k_ = xi.unsqueeze(-2), xi_hist
    elif axis == 'shared':
        q_ = xi.reshape(B, 1, 1, D * F)
        k_ = xi_hist.permute(0, 2, 1, 3).reshape(B, 1, J, D * F)
    else:
        q_ = xi[..., -1].reshape(B, 1, 1, D)
        k_ = xi_hist[..., -1].permute(0, 2, 1).reshape(B, 1, J, D)
    if stat == 'pearson':
        q_, k_ = q_ - q_.mean(-1, keepdim=True), k_ - k_.mean(-1, keepdim=True)
    num = (q_ * k_).sum(-1)
    den = (q_.square().sum(-1).sqrt() * k_.square().sum(-1).sqrt()).clamp_min(1e-12)
    sim = num / den                                                  # [B, D or 1, J]
    idx = sim.topk(keep, dim=-1).indices
    m = torch.zeros_like(sim).scatter_(-1, idx, 1.)

    return m.expand(B, D, J), sim.expand(B, D, J)


class LIFNeuron(nn.Module):
    """spikeDE LIFNeuron, Euler-integrated: tau dv/dt = -v + I, reset -theta*s/tau inside F.

    Args
    ----
    size : int
        D, the number of neurons (units).
    tau : float
        Membrane time constant (spikeDE default 0.5; the paper's vision models use 2.0).
    threshold : float
        theta.
    surrogate_scale : float
        kappa of the arctan surrogate (spikeDE passes 5.0).
    step : float
        h, the integration step. The spike look-ahead keeps dt = 1 as in spikeDE.
    max_length : int
        Longest sequence; sizes the coefficient table b (all h for LIF, kept for the
        diagnostics that read neuron.b).
    """
    def __init__(self, size, tau=2., threshold=1., surrogate_scale=5., step=1., max_length=64,
                 dtype=torch.float32, reset='spikede'):
        super().__init__()

        # MODI 2026-10-31: reset = how far a spike lowers the membrane at its step: 'spikede' (default, spikeDE: -theta*s/tau
        # inside F), 'subtract' (exactly theta), 'zero' (to exactly 0, the spikingjelly hard reset); see _apply_reset
        if reset not in ('spikede', 'subtract', 'zero'):
            raise ValueError("reset must be 'spikede', 'subtract' or 'zero'")
        if reset != 'spikede' and type(self).__name__.startswith('Selective'):
            raise NotImplementedError('reset options are defined for the LIF / f-LIF / population classes')
        self.reset_mode = reset   # not 'reset': spikingjelly reset_net calls m.reset()

        tau = torch.as_tensor(tau, dtype=torch.float64).reshape(-1)
        if tau.numel() < 1 or not bool((tau > 0.).all()):
            raise ValueError('Require tau > 0')
        if threshold <= 0. or step <= 0. or max_length < 1:
            raise ValueError('Require threshold > 0, step > 0, max_length >= 1')
        self.register_buffer('tau', tau.to(dtype))
        self._check_members()
        self.size = int(size)
        self.threshold = float(threshold)
        self.surrogate_scale = float(surrogate_scale)
        self.step = float(step)
        self.max_length = int(max_length)
        self.members_fire = True                                     # spikeDE: 각 뉴런이 스스로 발화·리셋
        self.register_buffer('b', pred_coefficients(1., max_length, step, dtype))   # alpha=1: 모두 h

    # ---- structure -------------------------------------------------------------------------
    def _check_members(self):
        if self.tau.numel() != 1:
            raise ValueError(f'{type(self).__name__} is a single neuron: give one tau '
                             f'(a population is PopulationFLIF)')

    def enable_learnable_tau(self):
        """MODI 2026-11-30 (learnable tau, user decision 11-30 "둘 다"; DH-SNN-style per-unit time constants): every unit and
        member gets its own learnable time constant tau[d, k] = 1 + exp(rho[d, k]) (always > 1; per-step decay factor
        d = 1 - 1/tau = sigmoid(rho)), rho initialised to log(tau_k - 1) of the fixed values; a soma (PopulationFLIF soma='lif')
        learns its tau_s per unit the same way. The fixed buffer `tau` stays (member count, initial values). Without this call
        rhs reads the buffer exactly as before."""
        if not bool((self.tau > 1.).all()):
            raise ValueError('learnable tau needs every initial tau > 1')
        rho = torch.log(self.tau.double() - 1.).to(self.tau.dtype)
        self.tau_rho = nn.Parameter(rho.reshape(1, -1).expand(self.size, -1).clone())   # [D, K]
        if self.has_soma:
            self.soma.enable_learnable_tau()

    def enable_tau_eps(self, per_unit=True):
        """MODI 2026-12-13 (user request 12-12 item 1, "{2+a, 4+b, 8+c, 16+d}, -1 < a, b, c, d < 1의 학습가능한 epsilon"): every member
        time constant becomes tau_k + tanh(eps), eps a learnable offset initialised to 0 (so the model starts exactly as the fixed
        buffer), one per unit and member ([D, K], per_unit) or one per member for the whole neuron ([K]). The soma keeps its fixed
        tau_s. Needs every fixed tau >= 2 (so every tau stays > 1). Without this call rhs reads the buffer exactly as before."""
        if self._parameters.get('tau_rho') is not None:
            raise ValueError('tau_eps: not with the learnable tau (tau_rho)')
        if not bool((self.tau >= 2.).all()):
            raise ValueError('tau_eps needs every fixed tau >= 2')
        shape = (self.size, self.num_members) if per_unit else (self.num_members,)
        self.tau_eps = nn.Parameter(torch.zeros(shape, dtype=self.tau.dtype))

    def current_tau(self):
        rho = self._parameters.get('tau_rho')                       # MODI 2026-11-30: None unless enable_learnable_tau()
        if rho is not None:
            return 1. + torch.exp(rho)
        eps = self._parameters.get('tau_eps')                       # MODI 2026-12-13: None unless enable_tau_eps()
        return self.tau if eps is None else self.tau + torch.tanh(eps)

    @property
    def num_members(self):
        return self.tau.numel()

    @property
    def has_soma(self):
        return False

    @property
    def out_features(self):
        return self.size * (self.num_members if self.members_fire else 1)

    # ---- right-hand side (spikeDE LIFNeuron.forward) ---------------------------------------
    def rhs(self, u, x):
        #  u: [B, D, K] v_k   x: [B, D] I_k   ->   F_k: [B, D, K],  s_k: [B, D, K] or None
        """F_k and the member spikes; members that do not fire (soma='lif') have no reset term."""
        # MODI 2026-11-13 (frequency bands): x [B, D, K] = one current per member (branch); [B, D] = the same current for all
        tau = self.current_tau()                                      # MODI 2026-11-30: the buffer unless learnable tau
        drift = ((x if x.ndim == u.ndim else x.unsqueeze(-1)) - u) / tau   # (-v + I) / tau
        if not self.members_fire:
            return drift, None
        look = u + 1. * drift                                        # v + dt * drift, dt = 1 (spikeDE)
        s = arctan_spike(look - self.threshold, self.surrogate_scale)
        if self.reset_mode != 'spikede':                                  # MODI 2026-10-31: reset applied after the update
            return drift, s

        return drift - (s.detach() * self.threshold) / tau, s

    def reset_gain(self):
        """Coefficient of F_t in v_{t+1} (Euler: h)."""
        return self.step

    def _apply_reset(self, nxt, s, history):
        """MODI 2026-10-31: 'subtract' / 'zero' lower the updated membrane of the spiking members by theta / by all of it
        (spike detached, as detach_reset). The stored increment F_t (f-LIF pred history) is corrected by the same amount over
        its coefficient, so v_{t+1} = sum_j b_{t-j} F_j still holds for every later step."""
        if self.reset_mode == 'spikede' or s is None:
            return nxt
        sd = s.detach()
        delta = sd * (self.threshold if self.reset_mode == 'subtract' else nxt)
        if history['F']:
            history['F'][-1] = history['F'][-1] - delta / self.reset_gain()
        return nxt - delta

    # ---- integrator --------------------------------------------------------------------------
    @staticmethod
    def new_history():
        return {'F': [], 'v': [], 'keys': [], 'input': []}

    def _check_length(self, T):
        if T > self.max_length:
            raise ValueError(f'T={T} exceeds the coefficient table ({self.max_length})')

    @staticmethod
    def _stats(c=None, b_hist=None, m=None, sim=None, like=None):
        """aux statistics in layers.Selector's format: zeros at t=0, neutral without selection."""
        if c is None:                                                # 이력 없음 (t=0)
            zeros = like.new_zeros(like.shape[:2])
            return {k: zeros for k in KEEP}
        J = c.shape[-1]
        zeros = torch.zeros_like(c[..., 0])
        if m is None:                                                # 선택 없음: layers의 mode='full'
            ones = torch.ones_like(zeros)
            return {'eta': zeros, 'kappa': ones, 'cap_rate': zeros, 'would_cap_rate': zeros,
                    'support_size': ones * J, 'score_std': zeros, 'support_p': ones,
                    'support_rho': ones, 'support_braw': ones, 'support_c': ones}
        frac = m.mean(-1)                                            # layers의 mode='hard'
        return {'eta': zeros, 'kappa': c.sum(-1) / b_hist.sum(), 'cap_rate': zeros,
                'would_cap_rate': zeros, 'support_size': m.sum(-1),
                'score_std': sim.std(-1, unbiased=False), 'support_p': frac, 'support_rho': frac,
                'support_braw': frac, 'support_c': frac}

    def window_start(self, t):
        """First history index that still enters at step t (spikeDE get_memory_bounds)."""
        return 0

    def has_history(self, t):
        return t > self.window_start(t)

    def _neutral_stats(self, u, t):
        """Statistics of a step whose past enters unselected (no coefficient tensor exists)."""
        J = t - self.window_start(t)
        if J < 1:
            return self._stats(like=u)
        c = u.new_ones(*u.shape[:2], J)
        return self._stats(c=c, b_hist=c[0, 0])

    def integrate(self, t, u, F, x, history, oracle_p=None):
        """Euler (spikeDE euler_integrate_tuple): v_{t+1} = v_t + h F_t."""
        return u + self.step * F, None, self._neutral_stats(u, t)

    def _check_init_first(self):
        """MODI 2026-12-11 (first-token fill): only the population neuron of the pop LIF model (PopulationFLIF, alpha 1, method
        'pred', full history, soma 'lif') is supported; its predictor then adds v_0 (FLIFNeuron.integrate), which equals the Euler
        recursion started at v_0 (check_fill.py)."""
        if not (type(self).__name__ == 'PopulationFLIF' and getattr(self, 'method', None) == 'pred' and getattr(self, 'memory', 0) is None
                and float(getattr(self, 'alpha', 0.)) == 1.0 and getattr(self, 'soma_mode', None) == 'lif'
                and float(getattr(self, 'step', 0.)) == 1.0 and self.has_soma):
            raise NotImplementedError('init_first: PopulationFLIF (alpha 1, method pred, full history, step 1, soma lif) only')

    # ---- output ------------------------------------------------------------------------------
    def initial_soma(self, x):
        return None

    def emit(self, nxt, s, soma):
        #  -> spikes [B, out_features], new soma state, soma drive (or None)
        """Members fire themselves: the output is their spikes, K trains side by side."""
        return s.reshape(s.shape[0], -1), soma, None

    # ---- the sequence --------------------------------------------------------------------------
    def forward(self, x, mode=None, oracle_p=None, return_aux=False, analog=False):
        #  x: [T, B, D] input current   ->   spikes: [T, B, out_features]
        """`mode` is accepted for layers.Embedding's call signature and ignored: the selection
        of these classes is fixed at construction. `analog` ('analog' | 'drive') reads the soma
        membrane after reset or the soma input, with the graph attached (soma='lif' only)."""
        if x.ndim == 4:                                              # MODI 2026-11-13: [T, B, D, K] per-member currents
            # MODI 2026-11-13 (STFT test): also without a soma (members fire themselves; output [T, B, D * K], unit-major)
            if x.shape[-1] != self.num_members or type(self).__name__ != 'PopulationFLIF' or return_aux:
                raise ValueError('per-member currents [T, B, D, K] need a PopulationFLIF with K members (no aux)')
        elif x.ndim != 3:
            raise ValueError('Expected nonempty [T, B, D] current')
        if x.shape[0] < 1:
            raise ValueError('Expected nonempty [T, B, D] current')
        T, B, D = x.shape[:3]
        if D != self.size:
            raise ValueError(f'Expected D={self.size}, got {D}')
        self._check_length(T)
        # MODI 2026-11-27 (user decision 11-27, plain LIF / f-LIF batch): analog 'pre' also for a single self-firing LIF / f-LIF neuron
        # (exact classes, one member, [T, B, D] current): the membrane its spike is decided on, look = v_t + (I_t - v_t) / tau (rhs)
        # MODI 2026-12-02 (neuron swap, memory+f-LIF): also SelectiveFLIF (same rhs, so the same look; selection acts in integrate)
        pre_single = (analog == 'pre' and not self.has_soma and type(self) in (LIFNeuron, FLIFNeuron, SelectiveFLIF) and self.members_fire
                      and self.num_members == 1 and x.ndim == 3)
        if analog and not self.has_soma and not pre_single:
            raise ValueError("analog/drive readouts read the soma; this neuron has none (soma='lif' does)")

        if getattr(self, 'init_first', False):                       # MODI 2026-12-11 (first-token fill, user request 12-11 item 3):
            self._check_init_first()                                 # every member starts at this neuron's own token-0 input current,
            u = (x[0] if x.ndim == 4 else x[0].unsqueeze(-1).expand(B, D, self.num_members)).clone()   # v_0 = I_0 (soma stays 0);
            self._v0 = u                                             # F_0 = 0, so v_1 = I_0. Off (default): unchanged.
        else:
            u = x.new_zeros(B, D, self.num_members)                  # v_0 = 0
        soma = self.initial_soma(x)
        history = self.new_history()
        spikes, live = [], []
        logs = {k: [] for k in ('state', 'voltage', 'coeff') + KEEP}
        has_history = torch.zeros(T, dtype=torch.bool, device=x.device)
        for t in range(T):
            F, s = self.rhs(u, x[t])
            nxt, coeff, stats = self.integrate(t, u, F, x[t], history, oracle_p)
            nxt = self._apply_reset(nxt, s, history)                 # MODI 2026-10-31 (no-op for 'spikede')
            out, soma, drive = self.emit(nxt, s, soma)
            spikes.append(out)
            if pre_single:                                            # MODI 2026-11-27: same arithmetic as rhs (look = u + 1. * drift)
                live.append((u + 1. * ((x[t].unsqueeze(-1) - u) / self.current_tau())).reshape(B, D))
            elif analog == 'pre':                                     # MODI 2026-11-27: the soma membrane before its reset
                if self.soma.reset_mode != 'subtract':                   # (v_after = charge - theta s.detach() -> charge = v_after + theta s)
                    raise ValueError("analog 'pre' needs the subtractive soma reset")
                live.append(soma + self.soma.threshold * out.detach())
            elif analog == 'members':                                 # MODI 2026-12-21 (MQ-m): the K branch states u(t+1, k) [B, D, K]
                if self.members_fire:                                    # (non-resetting branches that already hold I_t; graph attached)
                    raise ValueError("analog 'members': the branches of a soma neuron (members_fire False)")
                live.append(nxt)
            elif analog == 'pre_members':                             # MODI 2026-12-23 (qa31, --neo_qform branch_*): [soma membrane
                if self.members_fire or self.soma.reset_mode != 'subtract':   # before its reset (D) ; the K branch states u(t+1, k)
                    raise ValueError("analog 'pre_members': the branches of a soma neuron with the subtractive soma reset")
                live.append(torch.cat([soma + self.soma.threshold * out.detach(),   # flattened branch-major: index k D + d (K D)]
                                       nxt.permute(0, 2, 1).reshape(nxt.shape[0], -1)], dim=-1))   # = [B, (1 + K) D], graph attached
            elif analog:
                live.append(drive if analog == 'drive' else soma)
            if return_aux:
                logs['state'].append(nxt.detach())
                logs['voltage'].append((soma if soma is not None else nxt).detach())
                logs['coeff'].append(None if coeff is None else coeff.detach())
                for key in KEEP:
                    logs[key].append(stats[key])
            has_history[t] = self.has_history(t)
            u = nxt
        if getattr(self, 'init_first', False):                       # MODI 2026-12-11: v_0 is per-forward state, not kept on the module
            self._v0 = None

        out = torch.stack(spikes)                                    # [T, B, out_features]
        if not return_aux:
            return (out, {'analog': torch.stack(live)}) if analog else out
        aux = {'spikes': out.detach(), 'coeff': logs['coeff'], 'has_history': has_history}
        if analog:
            aux['analog'] = torch.stack(live)
        aux.update({k: torch.stack(logs[k]) for k in ('state', 'voltage') + KEEP})

        return out, aux


class FLIFNeuron(LIFNeuron):
    """spikeDE f-LIF: the LIFNeuron right-hand side under a fractional (Caputo) solver.

    Args (in addition to LIFNeuron)
    ----
    alpha : float
        Fractional order in (0, 1]. alpha = 1 is the Euler LIF for 'pred' with the full history and for 'gl'
        with memory=None or memory >= 2 (see the module docstring).
    method : str
        'pred' (Adams-Bashforth predictor on the increments F, the paper scripts' default and
        v3's scheme) or 'gl' (Grunwald-Letnikov on the states, the README example).
    memory : int or None
        spikeDE's short-memory option: only the last `memory` steps enter. None = full history.
    """
    def __init__(self, size, alpha=.7, method='pred', memory=None, **kwargs):
        super().__init__(size, **kwargs)

        if not 0. < alpha <= 1.:
            raise ValueError('Require 0 < alpha <= 1')
        if method not in ('pred', 'gl'):
            raise ValueError("method must be 'pred' or 'gl'")
        if memory is not None and memory < 1:
            raise ValueError('memory must be None (full history) or >= 1')
        self.alpha = float(alpha)
        self.method = method
        self.memory = None if memory is None else int(memory)
        dtype = self.tau.dtype
        self.register_buffer('b', pred_coefficients(alpha, self.max_length, self.step, dtype))
        if method == 'gl' and self.reset_mode != 'spikede':
            raise NotImplementedError("reset options are defined for method 'pred'")
        if method == 'gl':
            self.register_buffer('c', gl_coefficients(alpha, self.max_length, dtype))
            self.h_alpha = self.step ** self.alpha

    def reset_gain(self):
        """Coefficient of F_t in v_{t+1} (pred: b_0)."""
        return self.b[0].item()

    def window_start(self, t):
        """spikeDE get_memory_bounds: the first history index that still enters at step t."""
        return 0 if self.memory is None else max(0, t + 1 - self.memory)

    def history_coefficients(self, t, start, u, x, history, b_hist, past, oracle_p=None):
        #  -> c: [B, D, J] weights of the stored increments, extra term or None, aux statistics
        """Without selection every stored increment keeps its kernel weight b(t - j)."""
        c = b_hist.expand(*u.shape[:2], b_hist.numel()).clone()      # layers의 mode='full'과 같은 경로

        return c, None, self._stats(c=c, b_hist=b_hist)

    def integrate(self, t, u, F, x, history, oracle_p=None):
        if self.method == 'gl':
            return self._integrate_gl(t, u, F, history)
        history['F'].append(F)
        b0 = self.b[0].item()
        nxt = b0 * F                                                 # 현재 스텝 항 b_0 F_t
        start = self.window_start(t)
        coeff, stats = None, self._stats(like=u)
        if t > start:
            past = torch.stack(history['F'][start:t], dim=-2)        # [B, D, J, K]
            b_hist = self.b[1:t - start + 1].flip(0)                 # b(t-j), 오래된 slot이 앞
            coeff, extra, stats = self.history_coefficients(t, start, u, x, history, b_hist, past, oracle_p)
            nxt = nxt + torch.einsum('bdj,bdjk->bdk', coeff, past)   # 과거 증분 재합산
            if extra is not None:
                nxt = nxt + extra
        if getattr(self, 'init_first', False):                       # MODI 2026-12-11 (first-token fill): the predictor above assumes
            nxt = nxt + self._v0                                     # v_0 = 0; with v_0 = I_0 it is v_{t+1} = v_0 + sum_j b F_j

        return nxt, coeff, stats

    def _integrate_gl(self, t, u, F, history):
        """spikeDE GrunwaldLetnikovSNN: v_{t+1} = h^a F_t - sum_{j=start}^{t-1} c_{t-j} v_{j+1}."""
        if getattr(self, 'init_first', False):                       # MODI 2026-12-11: not defined for 'gl'
            raise NotImplementedError('init_first: method pred only')
        nxt = self.h_alpha * F
        if t > 0:
            conv = 0
            for j in range(self.window_start(t), t):
                conv = conv + self.c[t - j] * history['v'][j]        # history['v'][j] = v_{j+1}
            nxt = nxt - conv
        history['v'].append(nxt)

        return nxt, None, self._neutral_stats(u, t)


class PopulationFLIF(FLIFNeuron):
    """K f-LIF members with their own time constants on the same input current.

    soma='lif' (default, the v3 arrangement, DH-SNN style): the members are non-resetting
    fractional branches and do not fire. One LIF soma per unit mixes them,
        a_t = sum_k w_k v_{t+1,k},  V_t = V_{t-1} + (a_t - V_{t-1}) / tau_s,
        s_t = H(V_t - theta),       V_t <- V_t - theta s_t      (layers.Soma, w learnable, 1/K)
    soma='none': the members are K independent spikeDE f-LIF neurons with their own reset;
    the output is K spike trains per unit, out_features = D * K.

    heterogeneous=False replaces the K time constants by their harmonic mean (the same total
    leak), as layers.PopulationNeuron does.
    """
    def __init__(self, size, tau=(4., 8., 16., 32.), soma='lif', tau_s=2., heterogeneous=True, **kwargs):
        super().__init__(size, tau=tau, **kwargs)

        if soma not in ('lif', 'none'):
            raise ValueError("soma must be 'lif' or 'none'")
        if not heterogeneous:
            K = self.num_members
            self.tau = torch.full_like(self.tau, float(K / (1. / self.tau).sum()))
        self.soma_mode = soma
        self.members_fire = soma == 'none'
        if soma == 'lif':
            self.soma = Soma(size, self.num_members, tau_s, self.threshold, self.surrogate_scale,
                             reset='zero' if self.reset_mode == 'zero' else 'subtract')   # MODI 2026-10-31: the soma keeps subtract unless 'zero'

    def _check_members(self):
        pass                                                         # K >= 1

    @property
    def has_soma(self):
        return self.soma_mode == 'lif'

    def initial_soma(self, x):
        return x.new_zeros(x.shape[1], x.shape[2]) if self.has_soma else None

    def emit(self, nxt, s, soma):
        if not self.has_soma:
            return super().emit(nxt, s, soma)
        v, spikes, drive = self.soma(nxt, soma)                      # 갱신된 가지 상태 u(t+1)을 읽는다 (D-D)

        return spikes, v, drive

    # MODI 2026-12-23 (qa30) -- exact linear recurrence of the alpha = 1 branch path (--neo_linrec 1; default off) ------------------
    def linrec_problem(self):
        """None if this neuron is the exact case of enable_linrec, else the reason (nothing is changed)."""
        if type(self) is not PopulationFLIF:                          # SelectivePopulationFLIF / layers.RecurrentPopulationFLIF: no
            return f'PopulationFLIF only, not {type(self).__name__}'
        if 'integrate' in self.__dict__ or getattr(self, 'linrec', False):
            return 'an instance integrator is already installed'
        if not (self.method == 'pred' and self.memory is None and self.alpha == 1.0 and self.soma_mode == 'lif'
                and not self.members_fire and self.has_soma):
            return 'alpha 1, method pred, full history, soma lif (non-resetting branches) only'
        return self._linrec_coeff_problem()

    def _linrec_coeff_problem(self):
        b = self.b
        if b.ndim != 1 or b.numel() != self.max_length or not bool(torch.isfinite(b).all()) or not bool((b > 0).all()):
            return 'coefficient table b: 1-D, max_length entries, finite and positive'
        if not bool((b == b[0]).all()):
            return 'needs b_d = b_0 for every lag'
        if b[0].item() != torch.tensor(float(self.step), dtype=torch.float64).to(b.dtype).item():
            return f'b_0 = {b[0].item()} differs from the step h = {self.step} (alpha 1: b_d = h)'
        return None

    def enable_linrec(self):
        """MODI 2026-12-23 (qa30; Codex AX 2.3 A, AW2 'A. 선형 recurrence'; BD P2-1 / P2-2): with alpha = 1, method 'pred', the full
        history (memory None) and non-resetting branches (soma 'lif': the members do not fire, so rhs adds no reset term and
        _apply_reset is a no-op), every predictor coefficient is b_d = h, so FLIFNeuron.integrate's
            v_{t+1} = b_0 F_t + sum_{j<t} b_{t-j} F_j  (+ v_0 with neo_init first)   equals   v_{t+1} = v_t + b_0 F_t.
        This call makes integrate() that per-branch state update (O(T) work and saved tensors instead of re-stacking and re-summing
        the t stored increments at every step, O(T^2)). Exact in real arithmetic; floating-point sums are taken in another order, so
        results agree to rounding (t = 0 bitwise; check_qa30_linrec.py). The increments are NOT stored: history['F'] stays empty, and
        the per-step coefficient tensor of the aux output is None (the aux statistics keep their values). A branch reset at a
        boundary b in this form is u_b <- 0 (the state alone; nothing else carries the past); the predictor form needs u_b <- 0 AND
        every stored increment F_j, j < b, zeroed (docs: qa30 check record). Instance-level switch: the class method (the default
        path) is not touched; without this call nothing changes. Refused (NotImplementedError) for any other neuron (selection,
        recurrence, finite memory, fractional order, firing members, a coefficient table that is not h at every lag) and for a neuron
        that already has an instance integrator. b_0 is read from the buffer at every step (as FLIFNeuron.integrate does), so a later
        load_state_dict cannot leave a stale value; the table is re-checked at t = 0 of every sequence."""
        why = self.linrec_problem()
        if why is not None:
            raise NotImplementedError(f'linrec: {why}')
        self.linrec = True
        self.integrate = self._integrate_linrec                       # instance attribute: shadows the class method for this neuron
        return self

    def _integrate_linrec(self, t, u, F, x, history, oracle_p=None):
        """v_{t+1} = v_t + b_0 F_t (enable_linrec). u = v_t already holds v_0 (neo_init first: forward starts u at v_0), so nothing
        is added again. Returns (nxt, None, the aux statistics of FLIFNeuron.integrate without selection: the same values, shape
        [B, D], built without the length-t coefficient tensor)."""
        if t < 1:
            why = self._linrec_coeff_problem()                        # the buffer may have been replaced (load_state_dict)
            if why is not None:
                raise RuntimeError(f'linrec: {why}')
        nxt = u + self.b[0].item() * F                                # the same Python float FLIFNeuron.integrate multiplies F_t by
        if t < 1:
            return nxt, None, self._stats(like=u)
        zeros = u.new_zeros(u.shape[:2])
        ones = torch.ones_like(zeros)
        return nxt, None, {'eta': zeros, 'kappa': ones, 'cap_rate': zeros, 'would_cap_rate': zeros, 'support_size': ones * t,
                           'score_std': zeros, 'support_p': ones, 'support_rho': ones, 'support_braw': ones, 'support_c': ones}
    # MODI 2026-12-23 (qa30) -- end ---------------------------------------------------------------------------------------------


# MODI 2026-12-23 (qa30) -- model-level switch for the linear recurrence ---------------------------------------------------------
def enable_linrec(model):
    """MODI 2026-12-23 (qa30, --neo_linrec 1; BD P2-1): PopulationFLIF.enable_linrec on every population neuron of `model`, all or
    none: every PopulationFLIF-family neuron is checked first (a subclass, alpha < 1, finite memory, firing members, an installed
    integrator, ... -> NotImplementedError naming it, and nothing is switched), and a model without any population neuron raises
    (the flag would do nothing). Returns the module names switched, in model order."""
    found = [(name, m) for name, m in model.named_modules() if isinstance(m, PopulationFLIF)]
    if not found:
        raise NotImplementedError('linrec: the model has no population neuron (PopulationFLIF)')
    bad = [(name, m.linrec_problem()) for name, m in found if m.linrec_problem() is not None]
    if bad:
        raise NotImplementedError('linrec: ' + '; '.join(f'{n}: {w}' for n, w in bad))
    for name, m in found:
        m.enable_linrec()
    return [name for name, _ in found]


def linrec_names(model):
    """names of the population neurons running the linear recurrence (for checks)."""
    return [name for name, m in model.named_modules() if isinstance(m, PopulationFLIF) and getattr(m, 'linrec', False)]
# MODI 2026-12-23 (qa30) -- end ---------------------------------------------------------------------------------------------


# MODI 2026-12-24 (qa35, dendrite proposal stage 2; user request 12-23 "(가) + query에 spike 넣지 않음 마지막 LIF layer의 4개의 dendrite
# membrane potential을 Linear+BN 통과시킨 것으로 함. (왜? : 시간 + 메모리 측면에서)") -- soma-free self-firing branches ------------------
class DendriteLIF(nn.Module):
    """K self-firing LIF branches per unit, no soma (model.myModel --neo_dend): branch k of unit d is one spikeDE LIF neuron with its
    own time constant tau_k (default 4 / 8 / 16 / 32), threshold theta, arctan surrogate kappa and subtractive reset, Euler step 1,
    v_0 = 0, driven by its own input current:
        drift = (I_t - v_t) / tau_k,   look_t = v_t + 1. * drift   (LIFNeuron.rhs: the value the threshold is compared with)
        s_t = H(look_t - theta),       v_{t+1} = look_t - theta * s_t.detach()          (reset 'subtract', as LIFNeuron._apply_reset)
    reset 'spikede' (check only): v_{t+1} = v_t + (drift - theta s_t.detach() / tau_k) (the spikeDE reset inside F).
    Per branch this is exactly LIFNeuron(D, tau=tau_k, reset=...) (Euler; check_qa35_build.py u1: spikes and pre-reset membranes
    bitwise, input gradients within 1e-6 x max(1, max|g|) in float32 and 1e-12 x max(1, max|g|) in float64: LIFNeuron recomputes the
    pre-reset membrane, so its backward sums the same terms in another order); here the K branches run side by side on [T, M, K, D]
    currents. forward(x [T, M, K, D]) -> (spikes [T, M, K, D], pre-reset membranes look [T, M, K, D]); graph attached to both.
    energy.FiringRateRecorder records it (_fr_record; output[0] = the spikes, kind 'lif': every branch is one LIF neuron with its own
    reset). syops has no hook for it (as for PopulationFLIF: syops matches exact types; the neuron updates are in the recorder's
    neuron energy). No parameter."""
    _fr_record = True
    _fr_kind = 'lif'

    def __init__(self, size, tau=(4., 8., 16., 32.), threshold=1., surrogate_scale=5., reset='subtract', dtype=torch.float32):
        super().__init__()
        if reset not in ('subtract', 'spikede'):
            raise ValueError("DendriteLIF reset must be 'subtract' or 'spikede'")
        tau = torch.as_tensor(tau, dtype=torch.float64).reshape(-1)
        if tau.numel() < 1 or not bool((tau > 0.).all()) or threshold <= 0.:
            raise ValueError('DendriteLIF: tau > 0 (at least one branch) and threshold > 0')
        self.register_buffer('tau', tau.to(dtype))
        self.size = int(size)
        self.threshold = float(threshold)
        self.surrogate_scale = float(surrogate_scale)
        self.reset_mode = reset   # not 'reset': spikingjelly reset_net calls m.reset()
        self.members_fire = True

    @property
    def num_members(self):
        return self.tau.numel()

    def forward(self, x):
        if x.ndim != 4 or x.shape[0] < 1 or x.shape[2] != self.num_members or x.shape[3] != self.size:
            raise ValueError(f'DendriteLIF expects [T, M, {self.num_members}, {self.size}] currents, got {tuple(x.shape)}')
        T, M, K, D = x.shape
        tau = self.tau.reshape(1, K, 1)
        v = x.new_zeros(M, K, D)
        spikes, pre = [], []
        for t in range(T):
            drift = (x[t] - v) / tau
            look = v + 1. * drift
            s = arctan_spike(look - self.threshold, self.surrogate_scale)
            if self.reset_mode == 'subtract':
                v = look - s.detach() * self.threshold
            else:
                v = v + (drift - (s.detach() * self.threshold) / tau)
            spikes.append(s)
            pre.append(look)
        return torch.stack(spikes), torch.stack(pre)
# MODI 2026-12-24 (qa35) -- end ---------------------------------------------------------------------------------------------


class SelectiveFLIF(FLIFNeuron):
    """f-LIF whose past increments enter with c(t, j) = m(t, j) b(t - j), m in {0, 1}.

    m keeps the round(q J) past slots whose descriptor xi_j = [v_j, I_j] is most similar to the
    present xi_t (stat 'pearson' | 'cosine'), or the same number of slots without looking at
    the content ('recent' | 'random', controls). The present increment always enters with b_0.

    part='all' (default, the v3 design) drops whole increments. part='input' drops only their
    input part I_j/tau and keeps the leak and reset parts of every past slot (the stabilised
    candidate of the 2Q (A) diagnostic, not yet trained). q = 1 is exactly FLIFNeuron.
    """
    def __init__(self, size, q=.5, stat='pearson', axis='shared', part='all', seed=0, **kwargs):
        super().__init__(size, **kwargs)

        if self.method != 'pred':
            raise ValueError("selection acts on the stored increments F_j: method must be 'pred'")
        if not 0. < q or stat not in STATS or axis not in AXES or part not in PARTS:
            raise ValueError(f'q > 0, stat in {STATS}, axis in {AXES}, part in {PARTS}')
        self.q, self.stat, self.axis, self.part = float(q), stat, axis, part
        self.seed = int(seed)
        self.generator = torch.Generator().manual_seed(self.seed)

    def reseed(self, seed=None):
        """Reset the 'random' control's generator so an evaluation is reproducible."""
        self.generator.manual_seed(self.seed if seed is None else int(seed))

    def integrate(self, t, u, F, x, history, oracle_p=None):
        self._xi = torch.cat([u, x.unsqueeze(-1)], dim=-1)          # 질의는 갱신 전 상태로 (G6)
        if self.part == 'input':
            history['input'].append((x.unsqueeze(-1) / self.tau).expand_as(F))
        out = super().integrate(t, u, F, x, history, oracle_p)
        history['keys'].append(self._xi)

        return out

    def history_coefficients(self, t, start, u, x, history, b_hist, past, oracle_p=None):
        keys = torch.stack(history['keys'][start:t], dim=-2)         # [B, D, J, K+1]
        m, sim = select_mask(self._xi, keys, self.q, self.stat, self.axis, self.generator)
        c = b_hist * m                                               # 사전등록 2J: c = m * b
        extra = None
        if self.part == 'input' and self.q < 1.:
            # 버린 칸의 누설·리셋 부분은 원래 무게 b로 남긴다: sum (b - c)(F_j - I_j/tau)
            past_in = torch.stack(history['input'][start:t], dim=-2)
            extra = torch.einsum('bdj,bdjk->bdk', b_hist - c, past - past_in)
        stats = self._stats(c=c, b_hist=b_hist, m=m, sim=sim) if self.q < 1. else self._stats(c=c, b_hist=b_hist)

        return c, extra, stats


class SelectivePopulationFLIF(SelectiveFLIF, PopulationFLIF):
    """Population f-LIF with the shared selection: xi_j = [v_{j,1..K}, I_j] for every unit.
    With soma='lif', axis='shared', stat='pearson', part='all' this is layers.PopulationNeuron
    in mode 'hard'."""


NEURONS = {'lif': LIFNeuron, 'flif': FLIFNeuron, 'pop_flif': PopulationFLIF,
           'sel_flif': SelectiveFLIF, 'sel_pop_flif': SelectivePopulationFLIF}
NEUTRAL = {'sel_flif': 'flif', 'sel_pop_flif': 'pop_flif'}          # q = 1: 보정은 중립 극한과 공유
_BASE_ARGS = ('tau', 'threshold', 'surrogate_scale', 'step', 'max_length', 'dtype')
_ARGS = {LIFNeuron: _BASE_ARGS,
         FLIFNeuron: _BASE_ARGS + ('alpha', 'method', 'memory'),
         PopulationFLIF: _BASE_ARGS + ('alpha', 'method', 'memory', 'soma', 'tau_s', 'heterogeneous'),
         SelectiveFLIF: _BASE_ARGS + ('alpha', 'method', 'memory', 'q', 'stat', 'axis', 'part', 'seed')}
_ARGS[SelectivePopulationFLIF] = tuple(dict.fromkeys(_ARGS[PopulationFLIF] + _ARGS[SelectiveFLIF]))


def build_neuron(name, size, **kwargs):
    """The class `name` with only the keyword arguments it accepts."""
    if name not in NEURONS:
        raise ValueError(f'neuron must be one of {tuple(NEURONS)}')
    cls = NEURONS[name]

    return cls(size, **{k: v for k, v in kwargs.items() if k in _ARGS[cls]})


# ======================================================================================================================
# BEGIN DH-SNN OFFICIAL CODE (MODI 2026-12-02, neuron swap; user request 12-01: "공식 github 코드를 찾아서 그대로 복사 붙여넣기 하여
# 사용할 것. neuron.py에 class를 append"). Copied verbatim, NOT edited, from https://github.com/eva1801/DH-SNN
# commit 79ab1fb7a5944535f4395ffdc2c5487d343f365c (Zheng et al., "Temporal dendritic heterogeneity incorporated with spiking
# neural networks for learning multi-timescale dynamics", Nature Communications 15, 277, 2024). Blocks (1-based, inclusive):
#   SHD/SNN_layers/spike_neuron.py lines 1-117  (file sha256 1be2d27f5a67776ed56c813c23058bac05c903c245eed053206574e8738ba1a6)
#   SHD/SNN_layers/spike_dense.py lines 5-5  (file sha256 4d1c72e046fa03d6ba83f9f0a6b326344963cd5779296c8c9663f999db99cb20)
#   SHD/SNN_layers/spike_dense.py lines 47-158  (file sha256 4d1c72e046fa03d6ba83f9f0a6b326344963cd5779296c8c9663f999db99cb20)
# Each block is followed by one added newline (spike_neuron.py has none at its end). check_dh_verbatim.py compares every
# block with the official files byte for byte. The adapter that feeds our tokens (zero initial state, tokens in order, mask
# kept as a buffer, syops counting of the unmasked synapses) is layers.DHNeoLayer; nothing below is changed for it.
# License of the copied code (LICENSE of the repository, sha256 8125dee452c97468527fb92749731cd7f30b7f1de4be67f07b210783d8efbe4a):
#   MIT License
#
#   Copyright (c) 2023 eva1801
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
# ======================================================================================================================
# ---- DH-SNN block: SHD/SNN_layers/spike_neuron.py lines 1-117 ----
import numpy as np
import torch
import torch.nn as nn
import math
import torch.nn.functional as F

surrograte_type = 'MG'
print('gradient type: ', surrograte_type)


gamma = 0.5
lens = 0.5
R_m = 1


beta_value = 1.8
b_j0_value = 0.01



def gaussian(x, mu=0., sigma=.5):
    return torch.exp(-((x - mu) ** 2) / (2 * sigma ** 2)) / torch.sqrt(2 * torch.tensor(math.pi)) / sigma

# define approximate firing function

class ActFun_adp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):  # input = membrane potential- threshold
        ctx.save_for_backward(input)
        return input.gt(0).float()  # is firing ???

    @staticmethod
    def backward(ctx, grad_output):  # approximate the gradients
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        # temp = abs(input) < lens
        scale = 6.0
        hight = .15
        if surrograte_type == 'G':
            temp = torch.exp(-(input**2)/(2*lens**2))/torch.sqrt(2*torch.tensor(math.pi))/lens
        #multi gaussian
        elif surrograte_type == 'MG':
            temp = gaussian(input, mu=0., sigma=lens) * (1. + hight) \
                - gaussian(input, mu=lens, sigma=scale * lens) * hight \
                - gaussian(input, mu=-lens, sigma=scale * lens) * hight
        elif surrograte_type =='linear':
            temp = F.relu(1-input.abs())
        elif surrograte_type == 'slayer':
            temp = torch.exp(-5*input.abs())
        elif surrograte_type == 'rect':
            temp = input.abs() < 0.5
        return grad_input * temp.float()*gamma
    

    
act_fun_adp = ActFun_adp.apply    



def mem_update_pra(inputs, mem, spike, v_th, tau_m, dt=1,device=None):
    """
    neural model with soft reset
    """   
    alpha = torch.sigmoid(tau_m)
    mem = mem * alpha  + (1 - alpha) * R_m * inputs-v_th*spike
    inputs_ = mem - v_th

    spike = act_fun_adp(inputs_)  
    return mem, spike


def mem_update_pra_noreset(inputs, mem, spike, v_th, tau_m, dt=1,device=None):
    """
    neural model without reset
    Args:
        input(float): soma input.
        mem(float): soma membrane potential
        spike(int): spike or not spike
        vth(float): threshold
        tau_m(float): time factors of soma
    """   
    alpha = torch.sigmoid(tau_m)
    #without reset
    mem = mem * alpha  + (1 - alpha) * R_m * inputs#-v_th*spike
    inputs_ = mem - v_th

    spike = act_fun_adp(inputs_)  
    return mem, spike
def mem_update_pra_hardreset(inputs, mem, spike, v_th, tau_m, dt=1,device=None):
    """
    neural model with hard reset
    Args:
        input(float): soma input.
        mem(float): soma membrane potential
        spike(int): spike or not spike
        vth(float): threshold
        tau_m(float): time factors of soma
    """   
    alpha = torch.sigmoid(tau_m)
    #hard reset
    mem = mem * alpha*(1-spike)  + (1 - alpha) * R_m * inputs#-v_th*spike
    inputs_ = mem - v_th

    spike = act_fun_adp(inputs_)  
    return mem, spike


def output_Neuron_pra(inputs, mem, tau_m, dt=1,device=None):
    """
    The read out neuron is leaky integrator without spike
    Args:
        input(float): soma input.
        mem(float): soma membrane potential
        tau_m(float): time factors of soma
    """
    alpha = torch.sigmoid(tau_m).to(device)
    mem = mem *alpha +  (1-alpha)*inputs
# ---- DH-SNN block: SHD/SNN_layers/spike_dense.py lines 5-5 ----
from torch.autograd import Variable
# ---- DH-SNN block: SHD/SNN_layers/spike_dense.py lines 47-158 ----
#DH-SFNN layer
class spike_dense_test_denri_wotanh_R(nn.Module):
    def __init__(self,input_dim,output_dim,tau_minitializer = 'uniform',low_m = 0,high_m = 4,
                 tau_ninitializer = 'uniform',low_n = 0,high_n = 4,vth = 0.5,dt = 1,branch = 4,device='cpu',bias=True,test_sparsity = False,sparsity=0.5,mask_share=1):
        """
        Args:
            input_dim(int): input dimension.
            output_dim(int): the number of readout neurons
            tau_minitializer(str): the method of initialization of tau_m
            low_m(float): the low limit of the init values of tau_m
            high_m(float): the upper limit of the init values of tau_m
            tau_ninitializer(str): the method of initialization of tau_n
            low_n(float): the low limit of the init values of tau_n
            high_n(float): the upper limit of the init values of tau_n
            vth(float): threshold
            branch(int): the number of dendritic branches
            test_sparsity(bool): if testing the sparsity of connection pattern 
            sparsity(float): the sparsity ratio
            mask_share(int): the number of neuron share the same connection pattern 
        """
        super(spike_dense_test_denri_wotanh_R, self).__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.device = device
        self.vth = vth
        self.dt = dt
        if test_sparsity:
            self.sparsity = sparsity 
        else:
            self.sparsity = 1/branch
        
        #group size for hardware implementation
        self.mask_share = mask_share
        self.pad = ((input_dim)//branch*branch+branch-(input_dim)) % branch
        self.dense = nn.Linear(input_dim+self.pad,output_dim*branch)
        #sparsity
        self.overlap = 1/branch
        self.tau_m = nn.Parameter(torch.Tensor(self.output_dim))
        self.tau_n = nn.Parameter(torch.Tensor(self.output_dim,branch))
        self.test_sparsity = test_sparsity
        
        #the number of dendritic branch
        self.branch = branch

        self.create_mask()
        
        # timing factor of membrane potential
        if tau_minitializer == 'uniform':
            nn.init.uniform_(self.tau_m,low_m,high_m)
        elif tau_minitializer == 'constant':
            nn.init.constant_(self.tau_m,low_m)
            
            
        # timing factor of dendritic branches
        if tau_ninitializer == 'uniform':
            nn.init.uniform_(self.tau_n,low_n,high_n)
        elif tau_ninitializer == 'constant':
            nn.init.constant_(self.tau_n,low_n)

    

    #init
    def set_neuron_state(self,batch_size):
        #mambrane potential
        self.mem = Variable(torch.rand(batch_size,self.output_dim)).to(self.device)
        self.spike = Variable(torch.rand(batch_size,self.output_dim)).to(self.device)
        # dendritic currents
        if self.branch == 1:
            self.d_input = Variable(torch.rand(batch_size,self.output_dim,self.branch)).to(self.device)
        else:
            self.d_input = Variable(torch.zeros(batch_size,self.output_dim,self.branch)).to(self.device)
        #threshold
        self.v_th = Variable(torch.ones(batch_size,self.output_dim)*self.vth).to(self.device)

    #create connection pattern
    def create_mask(self):
        
        input_size = self.input_dim+self.pad
        self.mask = torch.zeros(self.output_dim*self.branch,input_size).to(self.device)
        for i in range(self.output_dim//self.mask_share):
            seq = torch.randperm(input_size)
            # j as the branch index
            for j in range(self.branch):
                if self.test_sparsity:
                    if j*input_size // self.branch+int(input_size * self.sparsity)>input_size:
                        for k in range(self.mask_share):
                            self.mask[(i*self.mask_share+k)*self.branch+j,seq[j*input_size // self.branch:-1]] = 1
                            self.mask[(i*self.mask_share+k)*self.branch+j,seq[:j*input_size // self.branch+int(input_size * self.sparsity)-input_size]] = 1
                    else: 
                        for k in range(self.mask_share):
                            self.mask[(i*self.mask_share+k)*self.branch+j,seq[j*input_size // self.branch:j*input_size // self.branch+int(input_size * self.sparsity)]] = 1
                else:
                    for k in range(self.mask_share):
                        self.mask[(i*self.mask_share+k)*self.branch+j,seq[j*input_size // self.branch:(j+1)*input_size // self.branch]] = 1
    def apply_mask(self):
        self.dense.weight.data = self.dense.weight.data*self.mask
    def forward(self,input_spike):
        # timing factor of dendritic branches
        beta = torch.sigmoid(self.tau_n)
        padding = torch.zeros(input_spike.size(0),self.pad).to(self.device)
        k_input = torch.cat((input_spike.float(),padding),1)
        #update dendritic currents 
        self.d_input = beta*self.d_input+(1-beta)*self.dense(k_input).reshape(-1,self.output_dim,self.branch)
        #summation of dendritic currents
        l_input = (self.d_input).sum(dim=2,keepdim=False)
        
        #update membrane potential and generate spikes
        self.mem,self.spike = mem_update_pra(l_input,self.mem,self.spike,self.v_th,self.tau_m,self.dt,device=self.device)
        
        return self.mem,self.spike
    
    
# END DH-SNN OFFICIAL CODE
