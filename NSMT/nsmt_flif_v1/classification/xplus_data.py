"""MODI 2026-12-23 (qa28 X+; Codex AW2 section 3.2, AW1 E-6, PW2 3.2 (3) / 6.7): a synthetic known-address positive control for the
query-intervention protocol of qa19 / N64. Task = delayed associative retrieval with paired histories. Nothing here trains; the
training entry is train_xplus.py, the protocol / analytic controls / judge are xplus_eval.py.

Sequence (N = 8 tokens of P = 32 samples, one channel, flattened to 256 samples; the model reads it with patch = token step = 32 and
no padding, so model token j = generator token j exactly):
  token 0          cue        role 'cue',   key part = key pattern of the cued symbol (+ noise), value part 0 (+ noise)
  tokens 1..6      6 slots    two candidates at two distinct random slots: role 'cand', key part = key pattern of symbol s_a / s_b,
                              value part = value pattern of class v_a / v_b; the other 4 slots are fillers: role 'fill', key and
                              value parts = fresh Gaussian noise
  token 7          query      role 'query', key / value parts 0 (+ noise); the readout reads this position only (--head_pool last)
Token layout (32 dims): [0:4] role one-hot (cue, cand, fill, query) x ROLE_AMP, [4:18] key part (14), [18:32] value part (14).
Vocabulary (fixed by TASK_SEED, the same for every split, run and seed): 8 key patterns and 4 value patterns, Gaussian, each scaled to
norm sqrt(14). Per example: s_a != s_b uniform over the 8 symbols, (slot_a, slot_b) distinct uniform over the 6 slots, v_a and v_b
independent uniform over the 4 classes (equal values allowed), cue choice c uniform over {a, b}, per-dim noise N(0, NOISE^2) on every
token. Label = v_c. So neither the cue (the binding of symbol to value changes every example) nor the position (slots random) alone
gives the answer; a cue-blind model can at best output one of the two candidate values (accuracy (1 + 1/4) / 2 = 0.625; pair accuracy
on pairs with v_a != v_b exactly 0, because its two outputs are identical).
Counterfactual pair (test): the same example twice, cue = s_a in member 0 and cue = s_b in member 1; everything else (candidate bank,
fillers, query, every noise draw, including the cue token's noise) is bit-identical. Correct key of member 0 = slot_a, of member 1 =
slot_b.
Cue paths (install_masks, the model is unchanged; the masks are instance-level wrappers / hooks set by train_xplus.py and
xplus_eval.py):
  (1) hippocampus input: token 0 is set to 0 (the hippocampus never sees the cue, not even in its BatchNorm batch statistics);
  (2) hippocampus keys / values: column 0 of k_lif / v_lif outputs is set to 0 (the cue position is excluded from K / V: its score is
      gamma q . 0 = 0 without the relative bias and its value is 0);
  (3) Neocortex input: the value part [18:32] of every token is set to 0 (the Neocortex sees roles, keys and the cue, never the
      values; a candidate's value reaches the readout only through the hippocampus K / V path -- the hippocampus embeds the whole
      32-dim token and both K and V are made from that embedding, so the value can also shape K (Codex AY P1-1));
  (4) readout: --head_pool last (position 7 only); one attention block, so position 7's output depends on the other positions only
      through K / V.
Hence, in eval() with the fixed BatchNorm statistics, for a fixed query at position 7 the logits cannot depend on the cue (checked
bitwise in test_xplus.py / xplus_eval.py gates). In training the BatchNorm batch statistics (Neocortex, q_bn, projection, MLP) couple
examples and the positions of one example, so the uniqueness of the cue path is a fact of the evaluation mode only (AY P2-1).
The correct address is the candidate slot the generator designates; nothing assumes that a trained K is a pure symbol code.
Mask record (AY P2-2): train_xplus.py stores MASK_VERSION and the three flags in config.pt; restore() is the single X+ loader and
refuses a config without them (legacy_ok=True only for the pre-AY pilot checkpoints, which were trained with all three masks on).
"""
import numpy as np
import torch

TASK_SEED = 20261223           # vocabulary seed (task definition)
N_TOK, P = 8, 32
SLOTS = (1, 2, 3, 4, 5, 6)
CUE_POS, QUERY_POS = 0, 7
ROLE, KEY, VAL = slice(0, 4), slice(4, 18), slice(18, 32)
DK = DV = 14
N_KEYS, N_VALS = 8, 4
ROLE_AMP = 1.0
NOISE = 0.1
FILL_SCALE = 1.0
SPLIT_SEEDS = {'train': 1, 'val': 2, 'test': 3}    # combined with the data seed: seed = data_seed * 10 + split code
CUE_BLIND_ACC = (1 + 1 / N_VALS) / 2   # population expectation; the sample ceiling is 1 - n_pairs_diff / (2 n_pairs) (AY P2-3)
MASK_VERSION = 'qa28-masks-v1'


def vocab():
    """(keys [8, 14], values [4, 14]) float64, fixed by TASK_SEED; every pattern has norm sqrt(14)."""
    g = np.random.default_rng(TASK_SEED)
    k = g.standard_normal((N_KEYS, DK))
    v = g.standard_normal((N_VALS, DV))
    k *= np.sqrt(DK) / np.linalg.norm(k, axis=1, keepdims=True)
    v *= np.sqrt(DV) / np.linalg.norm(v, axis=1, keepdims=True)
    return k, v


def _rng(data_seed, split):
    if split not in SPLIT_SEEDS:
        raise ValueError(split)
    return np.random.default_rng(int(data_seed) * 10 + SPLIT_SEEDS[split])


def make(n, data_seed, split, pairs=False):
    """n examples (pairs=False: one cue each, c uniform) or n pairs (pairs=True: 2n sequences, member 0 cue = s_a, member 1 cue = s_b,
    interleaved as [p0m0, p0m1, p1m0, ...]). Returns dict of numpy arrays:
      tok [M, 8, 32] float32 tokens, x [M, 1, 256] float32 model input, y [M] int64 label,
      s_a, s_b, slot_a, slot_b, v_a, v_b [M] int64, cue [M] int64 (0 = a cued, 1 = b cued), pos_ok / pos_bad [M] int64 (slot of the
      correct / distractor candidate), pair [M] int64 (pair index; -1 when pairs=False)."""
    K, V = vocab()
    g = _rng(data_seed, split)
    s = np.stack([g.choice(N_KEYS, 2, replace=False) for _ in range(n)])          # [n, 2]
    sl = np.stack([g.choice(SLOTS, 2, replace=False) for _ in range(n)])          # [n, 2]
    vv = g.integers(0, N_VALS, (n, 2))
    c = g.integers(0, 2, n)
    fill = g.standard_normal((n, N_TOK, DK + DV)) * FILL_SCALE
    noise = g.standard_normal((n, N_TOK, P)) * NOISE
    tok = np.zeros((n, N_TOK, P))
    tok[:, CUE_POS, 0] = ROLE_AMP
    tok[:, QUERY_POS, 3] = ROLE_AMP
    for j in SLOTS:
        tok[:, j, 2] = ROLE_AMP
        tok[:, j, 4:] = fill[:, j]
    ar = np.arange(n)
    for m in (0, 1):
        tok[ar, sl[:, m], :] = 0.
        tok[ar, sl[:, m], 1] = ROLE_AMP
        tok[ar, sl[:, m], KEY] = K[s[:, m]]
        tok[ar, sl[:, m], VAL] = V[vv[:, m]]
    tok = tok + noise
    if pairs:
        M = 2 * n
        T = np.repeat(tok, 2, axis=0)
        cue = np.tile([0, 1], n)
        idx = np.repeat(ar, 2)
        pair = idx.copy()
    else:
        T, cue, idx, pair = tok, c, ar, np.full(n, -1)
    T = T.copy()
    T[np.arange(len(T)), CUE_POS, KEY] = K[s[idx, cue]] + noise[idx, CUE_POS, KEY]
    T = T.astype(np.float32)
    out = dict(tok=T, x=T.reshape(len(T), 1, N_TOK * P).copy(), y=vv[idx, cue].astype(np.int64),
               s_a=s[idx, 0].astype(np.int64), s_b=s[idx, 1].astype(np.int64),
               slot_a=sl[idx, 0].astype(np.int64), slot_b=sl[idx, 1].astype(np.int64),
               v_a=vv[idx, 0].astype(np.int64), v_b=vv[idx, 1].astype(np.int64), cue=cue.astype(np.int64),
               pos_ok=np.where(cue == 0, sl[idx, 0], sl[idx, 1]).astype(np.int64),
               pos_bad=np.where(cue == 0, sl[idx, 1], sl[idx, 0]).astype(np.int64), pair=pair.astype(np.int64))
    return out


def tokens_of_x(x):
    """model input [M, 1, 256] -> tokens [M, 8, 32] (the model's patch = token step = 32 cut, no padding)"""
    return x.reshape(x.shape[0], N_TOK, P)


# ---------------------------------------------------------------------------------------------------------- model masks
class Masks:
    """instance-level cue-path masks on a built myModel body (the class code is not changed). install() wraps body._tokens_mc
    (hippocampus token 0 -> 0, Neocortex value dims -> 0) and hooks k_lif / v_lif of the single attention block (column 0 -> 0).
    remove() restores the instance exactly. kv / hip / neo flags exist for the leak-ablation tests only (all True in training)."""
    def __init__(self, body, kv=True, hip=True, neo=True):
        self.body, self.kv, self.hip, self.neo, self.h = body, kv, hip, neo, []

    def install(self):
        b = self.body
        if getattr(b, '_xp_masks', None) is not None:
            raise RuntimeError('X+ masks already installed')
        if len(b.data_block) != 1 or not getattr(b.data_block[0], 'use_xattn', False) or b.num_patches != N_TOK:
            raise RuntimeError('X+ masks: one hippocampus cross-attention block over 8 tokens')
        orig = type(b)._tokens_mc.__get__(b)
        hk = torch.ones(1, 1, N_TOK, 1)
        hk[:, :, CUE_POS] = 0.
        nk = torch.ones(1, 1, 1, P)
        nk[..., VAL] = 0.
        me = self

        def tm(x):
            hippo, neo = orig(x)
            if me.hip:
                hippo = hippo * hk.to(hippo.device, hippo.dtype)
            if me.neo:
                neo = neo * nk.to(neo.device, neo.dtype)
            return hippo, neo
        b._tokens_mc = tm
        s = b.data_block[0].ssa

        def colzero(mod, inp, out):
            if out.dim() != 4 or out.shape[2] != N_TOK:
                raise RuntimeError(f'X+ kv mask: k / v LIF output {tuple(out.shape)}')
            m = torch.ones(1, 1, N_TOK, 1, device=out.device, dtype=out.dtype)
            m[:, :, CUE_POS] = 0.
            return out * m
        if self.kv:
            self.h = [s.k_lif.register_forward_hook(colzero), s.v_lif.register_forward_hook(colzero)]
        b._xp_masks = self
        return self

    def remove(self):
        for h in self.h:
            h.remove()
        self.h = []
        self.body.__dict__.pop('_tokens_mc', None)
        self.body._xp_masks = None


def sample_ceiling(d):
    """the cue-blind accuracy ceiling of a pair test set: 1 - n_pairs_diff / (2 n_pairs) (AY P2-3)"""
    diff = d['v_a'][0::2] != d['v_b'][0::2]
    return 1. - float(diff.sum()) / len(d['y'])


def mask_config(args):
    """the mask record written into config.pt by train_xplus.py"""
    args.xp_mask_version, args.xp_mask_kv, args.xp_mask_hip, args.xp_mask_neo = MASK_VERSION, 1, 1, 1
    return args


def restore(run_dir, dev='cuda', legacy_ok=False):
    """the single X+ checkpoint loader: config.pt -> LOAD_MODEL -> best+model.pt -> the masks of the record -> eval / testing.
    Returns (model, namespace)."""
    import argparse
    import os
    from load_model import LOAD_MODEL
    a = torch.load(os.path.join(run_dir, 'model_state', 'config.pt'), map_location='cpu')
    ns = argparse.Namespace(**a)
    rec = (getattr(ns, 'xp_mask_version', None), getattr(ns, 'xp_mask_kv', None), getattr(ns, 'xp_mask_hip', None),
           getattr(ns, 'xp_mask_neo', None))
    if rec != (MASK_VERSION, 1, 1, 1):
        if not (legacy_ok and rec == (None, None, None, None)):
            raise RuntimeError(f'X+ restore: mask record {rec} (want {(MASK_VERSION, 1, 1, 1)})')
    ns.device = dev
    m = LOAD_MODEL[ns.model](ns, True).to(dev)
    m.load_state_dict(torch.load(os.path.join(run_dir, 'model_state', 'best+model.pt'), map_location=dev))
    Masks(m).install()
    m.eval()
    m.train_mode = 'testing'
    return m, ns
