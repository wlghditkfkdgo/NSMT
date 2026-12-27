"""MODI 2026-12-27 (qa36 / E38; research question 1 of the user request relayed 12-27, pre-registered in docs/MODI_PROJECT_LOG.md):
repeated retrieval with the weights of F (rd_pop_lif_memd: pop LIF (나) Neocortex, membrane shortcut, the last layer's pre-reset soma
membrane as the direct query through q_bn, one IAND attention block, no relative position bias) shared by every search.

Terms. T_h = the hippocampus spiking steps (every token repeated T_h = 4 times; the internal spike steps of one search). r = the number
of EXTRA searches (r = 0: one search = the original F). The Neocortex time axis is the token axis (N tokens in true time order).

    E    = hippocampus embedding spikes of the raw tokens [T_h, B, N, D] (before any attention), computed once per input and the
           candidate source of every search (each search restarts from E: E is the block input, K and V come from E).
    K, V = k / v (Linear + BN + LIF over the T_h steps) of E [T_h, B, heads, N, D / heads], computed once and reused by every search.
    U    = the Neocortex input current of the raw tokens = encoding_neo emb_linear + emb_bn [N, B, 1, D] (F's u0), computed once.
    search 0:       I_0 = U                                   (fb / nou; = F exactly)
                    I_0 = U + alpha * mean_T(E)               (inj: the direct-injection control, one search only)
    search k >= 1:  I_k = U + alpha * mean_T(H_{k-1})         (fb: input-anchored feedback)
                    I_k = alpha * mean_T(H_{k-1})             (nou: the same feedback without U; E is still the candidate source)
    each search:    e_k = emb_lif(I_k) over the tokens (neuron state starts at 0 in every call), m_k = time_block(e_k, u0 = I_k,
                    readout memd) = the last Neocortex layer's pre-reset soma membrane [N, B, 1, D] (F's query source)
                    q_k = q_bn(m_k) once per token, copied to the T_h steps; S_k = q_k K^T * dim^-0.5 [T_h, B, heads, N, N]
                    H_k = E * (1 - proj(attn_lif(S_k V))); H_k = H_k * (1 - mlp(H_k))   (F's block: IAND)
    mean_T(X) = the mean over the T_h steps of X [T_h, B, N, D], put on the token axis [N, B, 1, D] (patch axis kept: token n feeds
    token n). alpha is a fixed float (not a parameter; default 0.25); no linear layer is added; U is a BN output, mean_T(H) a spike
    rate in [0, 1]. Output: H_r -> the unchanged head / pooling (MIT-BIH: myModel._training / _testing; ETT: Forecaster head).

The score / value product of the attention block is re-implemented here (to reuse K / V and to read or edit the scores); every module
(BN, LIF, Linear, MLP) is the model's own, called with the same tensors and operations as SSA_rel_scl.forward / Block.forward, so a
search with I = U is bit-identical to F's forward (check_qa36_build.py). BatchNorm is shared by the searches: in training every search
updates the running statistics of the BNs downstream of the Neocortex input (Neocortex layer BNs, q_bn, proj / MLP BNs); U, E, K, V
are computed once, so emb_bn / k_bn / v_bn are updated once per step as in F.
check_model() refuses every configuration the re-implementation does not cover.
"""
import torch

RR_MODES = ('none', 'fb', 'nou', 'inj')


def mean_T(X):
    """[T_h, B, N, D] -> [N, B, 1, D]: the mean over the T_h steps, on the token axis (token n -> token n)."""
    return X.mean(0).transpose(0, 1).unsqueeze(2)


def check_model(m):
    """Raise unless m is a myModel of F's form (the repeated-retrieval code assumes exactly these settings)."""
    bad = []
    if not (getattr(m, 'hippo_xattn', False) and getattr(m, 'hippo_xattn_mode', '') == 'query' and not getattr(m, 'hippo_ssa', False)
            and not getattr(m, 'no_neo', False) and not getattr(m, 'hippo_only', False)):
        bad.append('query-form dual path (hippo_xattn query, no hippo_ssa / no_neo / hippo_only)')
    if bad or not hasattr(m, 'encoding_neo') or not hasattr(m, 'time_block'):
        raise NotImplementedError('repeated retrieval: needs F (rd_pop_lif_memd) -- ' + '; '.join(bad or ['a Neocortex path']))
    if len(m.data_block) != 1:
        bad.append('one hippocampus block')
    if getattr(m, 'res_mode', 'iand') != 'iand':
        bad.append('res_mode iand')
    if getattr(m, 'neo_res', 'none') != 'ms' or getattr(m, 'neo_readout', 'spike') != 'memd':
        bad.append('neo_res ms with the memd readout')
    for k in ('neo_memoryless', 'neo_bidir', 'neo_current', 'neo_from_hippo', 'neo_query_u0', 'neo_late_fuse', 'neo_streams',
              'neo_trep', 'prefix_tokens', 'prefix_attn'):
        if getattr(m, k, False):
            bad.append(f'no {k}')
    for k, want in (('neo_shuffle', None), ('token_shuffle', None), ('neo_bidir_merge', 'none'), ('neo_qform', 'none'),
                    ('neo_dend', 'none'), ('neo_band', 'none'), ('aux_past', 'none'), ('roll_mode', 'none')):
        if (getattr(m, k, want) or want) != want:
            bad.append(f'{k} {want}')
    if float(getattr(m, 'neo_kd_w', 0.) or 0.) != 0.:
        bad.append('neo_kd_w 0')
    # MODI 2026-12-27 (Codex audit CC-13): the reads start from the zero neuron state only with these neurons
    if getattr(m, 'neo_init', 'zero') != 'zero':
        bad.append('neo_init zero')
    if getattr(m, 'neuron_all', 'sj_lif') != 'lif':
        bad.append('neuron_all lif (spikeDE hippocampus neurons: no state kept between calls)')
    if getattr(m, 'neo_neuron', '') != 'pop_lif' or getattr(m, 'neo_where', '') != 'both':
        bad.append('pop LIF Neocortex (neo_neuron pop_lif, neo_where both)')
    if getattr(m, 'neo_learn_tau', False) or (getattr(m, 'neo_tau_eps', 'none') or 'none') != 'none':
        bad.append('fixed Neocortex time constants (no neo_learn_tau / neo_tau_eps)')
    # MODI 2026-12-27 (Codex audit CD-12): no DH-SNN Neocortex; the Neocortex layers are the pop LIF NeoLayer modules
    if getattr(m, 'neo_dh', False) or any(type(x).__name__ == 'DHNeoLayer' for x in m.modules()):
        bad.append('no DH-SNN Neocortex (neo_dh 0)')
    if not hasattr(m.time_block, 'Mem') or not all(type(x).__name__ == 'NeoLayer' and x.spikede and not x.recurrent
                                                   and any(type(y).__name__ == 'PopulationFLIF' for y in x.lif.modules())
                                                   for x in m.time_block.Mem):
        bad.append('pop LIF Neocortex layers (time_block.Mem: passive NeoLayer with a PopulationFLIF neuron)')
    if getattr(m.encoding_neo, 'pos', None) is not None or getattr(m.encoding, 'pos', None) is not None:
        bad.append('no position embedding')
    if m.encoding_neo.embed_dim != m.encoding.embed_dim:
        bad.append('equal Neocortex / hippocampus width')
    if getattr(m.time_block, '_keep_spk', False) or getattr(m.time_block, '_mtq', 'none') != 'none' \
            or getattr(m.time_block, '_qform_branch', False):
        bad.append('plain memd time_block')
    blk = m.data_block[0]
    if not getattr(blk, 'use_xattn', False) or getattr(blk, 'use_ssa', False) or getattr(blk, 'no_attn', False) \
            or getattr(blk, 'stream_rev', False):
        bad.append('xattn block')
    s = getattr(blk, 'ssa', None)
    if s is None or not (s.q_from_kv and getattr(s, 'q_direct', False) and s.score == 'dot' and not s.pe and not s.kv_cat
                         and s.attn_bn is None and s.q_linear is None):
        bad.append('direct-query dot-score attention without bias / kv_cat / attention BN')
    elif (getattr(s, 'q_once', False) or getattr(s, 'q_per_step', False) or getattr(s, 'late_fuse', False)
          or getattr(s, 'q_form', 'none') != 'none' or getattr(s, 'k_mem', 'none') != 'none' or getattr(s, 'k_from_kv', False)
          or getattr(s, 'attn_window', 0) or getattr(s, '_op_counter', None) is not None):
        bad.append('plain q_direct attention (no q_once / q_per_step / late_fuse / q_form / k_mem / k_from_kv / window / counter)')
    if bad:
        raise NotImplementedError('repeated retrieval: needs F (rd_pop_lif_memd) -- ' + '; '.join(bad))


def kv_of(m, E):
    """K, V of the block input E [T_h, B, N, D] (SSA_rel_scl.forward, q_from_kv: the keys / values come from the own tokens)."""
    s = m.data_block[0].ssa
    T, B, N, C = E.shape
    xf = E.flatten(0, 1)
    k = s.k_linear(xf)
    k = s.k_lif(s.k_bn(k.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous())
    k = k.reshape(T, B, N, s.num_heads, C // s.num_heads).permute(0, 1, 3, 2, 4).contiguous()
    v = s.v_linear(xf)
    v = s.v_lif(s.v_bn(v.transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous().reshape(T, B, N, C).contiguous())
    v = v.reshape(T, B, N, s.num_heads, C // s.num_heads).permute(0, 1, 3, 2, 4).contiguous()
    return k, v


def query_of(m, x_neo, T):
    """q_bn of the Neocortex output x_neo [N, B, 1, D], copied to the T_h steps -> [T_h, B, heads, N, D / heads] (Block.forward's
    gradient share neo_grad and kv layout, then SSA_rel_scl.forward's q_direct branch)."""
    blk = m.data_block[0]
    s = blk.ssa
    g = getattr(blk, 'neo_grad', 0.5)
    mx = (g * x_neo + (1 - g) * x_neo.detach())
    if mx.shape[2] != 1:
        raise ValueError(f'repeated retrieval: one Neocortex stream, got {tuple(mx.shape)}')
    kv = mx.transpose(0, 2).expand(T, -1, -1, -1).contiguous()              # [T_h, B, N, D]
    _, B, N, C = kv.shape
    q = s.q_bn(kv[0].transpose(-1, -2)).transpose(-1, -2)
    q = q.unsqueeze(0).expand(T, -1, -1, -1).reshape(T, B, N, C)
    return q.reshape(T, B, N, s.num_heads, C // s.num_heads).permute(0, 1, 3, 2, 4).contiguous()


def scores_of(m, q, k):
    """S = q k^T * scale [T_h, B, heads, N (query), N (key)] (no mask, no bias: check_model)."""
    return (q @ k.transpose(-2, -1)) * m.data_block[0].ssa.scale


def attn_current(S, v):
    """A = S V, back to [T_h, B, N, D]: the input current of the attention neuron."""
    T, B, Hh, N, d = v.shape
    return (S @ v).transpose(2, 3).reshape(T, B, N, Hh * d).contiguous()


def block_out(m, E, A):
    """The rest of F's block from the attention current A: a = proj(attn_lif(A)); H = E (1 - a); H = H (1 - mlp(H))."""
    blk = m.data_block[0]
    s = blk.ssa
    a = s.proj_linear(s.attn_lif(A))
    x = E * (1. - a)
    return x * (1. - blk.mlp(x))


def neo_read(m, I, org_seq=None):
    """One Neocortex read of the input current I [N, B, 1, D] in token order (the spikeDE neurons start at 0 in every call):
    e = emb_lif(I) [N, B, 1, D], m = time_block(e, u0 = I, readout memd) [N, B, 1, D] (myModel.neo_forward, neo_res ms)."""
    enc = m.encoding_neo
    N, B = I.shape[0], I.shape[1]
    x = I.transpose(-1, -2).contiguous()                                    # [N, B, D, 1]: Embedding.forward's neuron layout
    e = enc.emb_lif(x.reshape(N, B, enc.embed_dim, -1).contiguous()).transpose(-1, -2).contiguous()
    return e, m.time_block(e, org_seq, u0=I, readout='memd')


def neo_current(m, neo_in):
    """U = emb_bn(emb_linear(token)) [N, B, 1, D] (Embedding.current; the BN output that F's neo_forward returns as u0)."""
    return m.encoding_neo.current(neo_in).transpose(-1, -2).contiguous()


def depth(m, r=None):
    """The number of extra searches of this call: r if given, else m.rr_eval_r if set (evaluation), else the trained m.rr_r."""
    if r is None:
        r = m.rr_r if getattr(m, 'rr_eval_r', None) is None else m.rr_eval_r
    r = int(r)
    if r < 0 or (m.rr_mode == 'inj' and r != 0):
        raise ValueError(f'repeated retrieval: r = {r} with mode {m.rr_mode} (inj: r = 0, the one injected search)')
    return r


def rr_hippo(m, patched_x, neo_in, org_seq=None, r=None, trace=None, edit=None):
    """The repeated-retrieval hippocampus output H_r [T_h, B, N, D] and the last Neocortex output m_r [N, B, 1, D] (see the module
    docstring). patched_x [T_h, B, N, P] and neo_in [N, B, 1, P] from myModel._tokens_mc. trace: a list that receives one dict per
    search (I, mem, S, A, H) plus a first dict (E, K, V, U) -- evaluation only. edit(k, S) -> S': replaces the scores of search k
    before the value product -- evaluation only (the restore / perturbation interventions)."""
    mode = m.rr_mode
    if mode not in RR_MODES[1:]:
        raise ValueError(f'rr_hippo: rr_mode {mode}')
    R = depth(m, r)
    alpha = float(m.rr_alpha)
    E = m.encoding(patched_x)                                               # [T_h, B, N, D] (res_mode iand: spikes only)
    U = neo_current(m, neo_in)                                              # [N, B, 1, D]
    T = E.shape[0]
    K = V = None
    fb = None
    if trace is not None:
        trace.append(dict(E=E, U=U))
    for k in range(R + 1):
        if k == 0:
            I = U + alpha * mean_T(E) if mode == 'inj' else U
        elif mode == 'fb':
            I = U + alpha * fb
        else:                                                               # nou
            I = alpha * fb
        _, mem = neo_read(m, I, org_seq)
        if K is None:                                                       # after the first Neocortex read, as in F's forward
            K, V = kv_of(m, E)
            if trace is not None:
                trace[0].update(K=K, V=V)
        S = scores_of(m, query_of(m, mem, T), K)
        if edit is not None:
            S = edit(k, S)
        A = attn_current(S, V)
        H = block_out(m, E, A)
        if trace is not None:
            trace.append(dict(I=I, mem=mem, S=S, A=A, H=H))
        fb = mean_T(H)
    return H, mem
