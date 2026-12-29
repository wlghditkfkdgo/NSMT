import torch
import torch.nn as nn
import math   # MODI 2026-12-02 (dhtau: DH_TAU_INITS)

# snn
from spikingjelly.clock_driven.neuron import MultiStepLIFNode, surrogate
# from spikingjelly.clock_driven import functional

from einops import rearrange
from spikingjelly.activation_based.encoding import PoissonEncoder
from utils import create_temporal_proximity_mask

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from utils import RelBias1DDeterministicFn
from neurons import LIFNeuron, FLIFNeuron, PopulationFLIF   # nsmt_flif_v1: spikeDE LIF / f-LIF / population f-LIF for the neocortex path
from neurons import SelectiveFLIF, spike_dense_test_denri_wotanh_R   # MODI 2026-12-02 (neuron swap): memory+f-LIF, official DH-SNN layer


__all__ = ['spikformer']

def make_look_ahead_mask(x):
    T, B, N, D = x.shape
    device = x.device
    mask = torch.triu(torch.ones((N, N))).reshape(1, 1, 1, N, N).to(device)
    
    return mask

class SpikLinearLayer(nn.Module):
    def __init__(self, in_dim, out_dim=None, tau=2.0, lif_bias=False, neuron=None):
        super().__init__()
        
        self.in_dim = in_dim
        self.out_dim = out_dim if out_dim is not None else in_dim
        
        self.linear = nn.Linear(in_dim, self.out_dim, bias=lif_bias)
        self.bn = nn.BatchNorm1d(self.out_dim)
        # nsmt_flif_v1: `neuron` = a ready-made neocortex neuron (NeoNeuron); None keeps the paper's spikingjelly LIF
        self.lif = neuron if neuron is not None else MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy')
        
    def forward(self, x):
        
        x_shape = x.shape
        
        x = self.linear(x.flatten(0, 1))
        x = self.bn(x.transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous()
        x = self.lif(x.reshape(x_shape[0], x_shape[1], x_shape[2], -1).contiguous())

        return x

    def forward_ms(self, x, u):
        """MODI 2026-11-08 (membrane shortcut): the neuron reads the real-valued stream u + BN(W x) instead of BN(W x) alone.
        x: input spikes [T, B, N, C_in]; u: stream [T, B, N, C_out]. Returns (new stream, spikes of this layer's neuron)."""
        x = self.linear(x.flatten(0, 1))
        x = self.bn(x.transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous()
        u = u + x.reshape(u.shape)
        return u, self.lif(u.contiguous())

class SpikLinearMaxLayer(nn.Module):
    def __init__(self, in_dim, out_dim=None, kernel_size=2, spk='lif', tau=2.0, lif_bias=False):
        super().__init__()
        
        self.in_dim = in_dim
        self.out_dim = out_dim if out_dim is not None else in_dim
        self.kernel_size = kernel_size
        
        self.linear = nn.Linear(in_dim, self.out_dim, bias=lif_bias)
        self.bn = nn.BatchNorm1d(self.out_dim)
        self.max_pool = nn.MaxPool1d(kernel_size)
        self.spk_neuron = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())
      
    def forward(self, x):
        
        x_shape = x.shape
        
        x = x.view(-1, x_shape[-1]) if x.is_contiguous() else x.reshape(-1, x_shape[-1])
        x = self.linear(x)
        x = self.bn(x)
        x = self.max_pool(x)
        x = self.spk_neuron(x.reshape(x_shape[0], x_shape[1], x_shape[2], -1).contiguous())
        
        return x
    
    
class SpkEncoder(nn.Module):
    def __init__(self, time_steps) -> None:
        super().__init__()
        
        self.T = time_steps
        # self.batch_size = batch_size
        # self.seq_len = seq_len
        # self.device = device
        
        self.encoder = PoissonEncoder()
    
    def forward(self, x):
        
        device = x.device
        
        spk_encoding = torch.zeros((self.T, x.shape[0], x.shape[1]), device=device)
        
        for t in range(self.T):
            spk_encoding[t] = self.encoder(x)
            
        return spk_encoding
    
    

class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.1, lif_bias=False, tau=2.0):
        super().__init__()
        
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        
        
        self.fc1 = SpikLinearLayer(in_features, hidden_features)
        self.fc2 = SpikLinearLayer(hidden_features, out_features)

        self.c_hidden = hidden_features
        self.c_output = out_features
        
        self.dropout = nn.Dropout(drop)
        
        

    def forward(self, x, ms_u=None):
        T, B, N, C = x.shape
        x = self.fc1(x)
        if ms_u is not None:                            # MODI 2026-11-08 (membrane shortcut): (new stream, fc2 spikes on the stream)
            return self.fc2.forward_ms(x, ms_u)
        x = self.fc2(x)

        return x
    
class SSA_rel_scl(nn.Module):
    def __init__(self, dim, seq_len, num_heads=8, pe=True, lif_bias=False, tau=2.0, topk_ratio=None, drop=0.1, attn_bn=False, kv_cat=False,
                 q_from_kv=False, score='dot') -> None:
        super().__init__()

        self.seq_len = seq_len
        # MODI 2026-11-18 (coupling attention test): score 'xnor_log' = XNOR similarity + Log-PE of Lv et al. (NeurIPS 2025,
        # "Toward Relative Positional Encoding in Spiking Transformers"; official code microsoft/SeqSNN spikformer_xnor_log.py):
        # per head  score_ij = (d - |q_i| - |k_j| + 2 q_i.k_j + R_ij) * sigmoid(s)   (d - |q| - |k| + 2 q.k = channels where q = k),
        # R_ij = ceil(log2((N - 1) / (|i - j| + 1))) clipped at 0 (the paper's formula; a fixed integer buffer, no learned bias
        # table), s = one learned scalar per module, init -4 (the official code), attention neuron threshold 0.5 (official
        # common_thr / 2). 'dot' = the unchanged default (q.k * dim^-0.5 + learned relative bias, threshold 1).
        self.score = str(score)
        if self.score not in ('dot', 'xnor_log'):
            raise ValueError(f'score {score}: dot | xnor_log')
        if self.score == 'xnor_log' and kv_cat:
            raise ValueError('score xnor_log: not with kv_cat')
        # MODI 2026-10-21 (BN audit): optional BN in front of the attention neuron (the only neuron without Linear+BN in front)
        self.attn_bn = nn.BatchNorm1d(dim) if attn_bn else None
        self.num_heads = num_heads
        self.scale = dim ** -0.5
        self.pe = pe
        self.topk = int(topk_ratio * seq_len) if topk_ratio is not None else None
        
        self.q_linear = nn.Linear(dim, dim, bias=lif_bias)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())

        self.k_linear = nn.Linear(dim, dim, bias=lif_bias)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())
        
        self.v_linear = nn.Linear(dim, dim, bias=lif_bias)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())
        
        if self.score == 'xnor_log':                    # MODI 2026-11-18: official threshold common_thr / 2 = 0.5
            self.attn_lif = MultiStepLIFNode(tau=tau, v_threshold=0.5, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())
        else:
            self.attn_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())

        self.proj_linear = SpikLinearLayer(in_dim=dim, out_dim=dim, tau=tau, lif_bias=lif_bias)

        if self.score == 'xnor_log':                    # MODI 2026-11-18: learned scale, fixed integer Log-PE (exact integer arithmetic)
            self.xl_scale = nn.Parameter(torch.tensor(-4.0))
            if self.seq_len < 2:
                raise ValueError('xnor_log needs at least 2 tokens')
            L1 = self.seq_len - 1
            R = torch.zeros(self.seq_len, self.seq_len)
            for i in range(self.seq_len):
                for j in range(self.seq_len):
                    r = 0
                    while (2 ** r) * (abs(i - j) + 1) < L1:   # smallest r >= 0 with 2^r >= (N-1)/(|i-j|+1)
                        r += 1
                    R[i, j] = r
            self.register_buffer('log_pe', R if pe else torch.zeros_like(R))
        elif pe:
            self.relative_bias_table = nn.Parameter(torch.zeros((2 * self.seq_len -1), num_heads))
            
            # coords = torch.meshgrid((torch.arange(1), torch.arange(self.seq_len)), indexing='ij')
            # coords = torch.flatten(torch.stack(coords), 1)
            
            # relative_coords = coords[:, :, None] - coords[:, None, :]
            # relative_coords[1] += self.seq_len - 1
            # relative_coords = rearrange(relative_coords, 'c h w -> h w c')
            # relative_coords = relative_coords.contiguous()
            
            # relative_idx = relative_coords.sum(-1).flatten().unsqueeze(1)
            # self.register_buffer("relative_idx", relative_idx)

            pos = torch.arange(self.seq_len)
            rel_pos_idx = pos[None, :] - pos[:, None]           # (N, N), offset = j - i
            rel_pos_idx = rel_pos_idx + (self.seq_len - 1)              # shift to [0, 2N-2]
            self.register_buffer("rel_pos_idx", rel_pos_idx.long())

        # MODI 2026-10-26 (B): kv_cat = the own tokens keep their key / value (Spikformer-style self-attention) and the kv tokens
        # (neocortex) add a second key / value pair with their own Linear + BN + LIF. Without softmax, attention over the
        # concatenated keys [own; kv] is the sum of the two attention terms; both use the same relative bias (kv token j = position j).
        self.kv_cat = bool(kv_cat)
        # MODI 2026-10-30: q_from_kv = the queries come from kv (the neocortex) and the keys / values from the own tokens
        # (hippocampus); no new parameters, so the default path keeps its init.
        self.q_from_kv = bool(q_from_kv)
        if self.q_from_kv and self.kv_cat:
            raise ValueError('q_from_kv and kv_cat are exclusive')
        if self.kv_cat:
            self.k2_linear = nn.Linear(dim, dim, bias=lif_bias)
            self.k2_bn = nn.BatchNorm1d(dim)
            self.k2_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())
            self.v2_linear = nn.Linear(dim, dim, bias=lif_bias)
            self.v2_bn = nn.BatchNorm1d(dim)
            self.v2_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())

        # self.dropout = nn.Dropout(drop)
    def _band(self, N, ref):
        """MODI 2026-10-28 (PPG): 0/1 mask [N, N]; query token i keeps key tokens j with 0 <= i - j < W (attn_window W > 0) or
        0 <= i - j (W = -1, all past). Set by the owner (ppg_model.TokenRegressor); absent = no mask (the default path)."""
        W = int(self.attn_window)
        d = torch.arange(N, device=ref.device)
        d = d[:, None] - d[None, :]
        return ((d >= 0) & (d < (N if W < 0 else W))).to(ref.dtype)

    def forward(self, x, mask=None, kv=None, ms_u=None):
        T,B,N,C = x.shape
        
        # T, batch_size, seq_len, _ = x.shape 
        x_for_qkv = x.flatten(0, 1)  # TB, N, D
        # MODI 2026-10-21 (1-C): with kv [T, B, N, C] the keys / values come from kv and only the queries from x
        x_for_kv = x_for_qkv if (kv is None or self.kv_cat or self.q_from_kv) else kv.flatten(0, 1)   # MODI 2026-10-26: kv_cat keeps the own k / v
        if self.q_from_kv and kv is None:
            raise ValueError('q_from_kv needs kv')
        x_for_q = kv.flatten(0, 1) if self.q_from_kv else x_for_qkv                # MODI 2026-10-30: queries from the neocortex
        q_once = self.q_from_kv and getattr(self, 'q_once', False)                # MODI 2026-11-27: kv is the same at every T_h step
        
        # MODI 2026-12-23 (qa29 X1, model.neo_key_neo; QKs): the keys from kv (the Neocortex soma spikes, the same tensor the queries
        #   read, already copied to every T_h step [T, B, N, C]) instead of the own tokens; same k_linear / k_bn / k_lif and T_h schedule,
        #   the values stay on the own tokens. Absent / False (default): unchanged.
        # MODI 2026-12-24 (qa32 / E34, model.neo_key_mem; K_m / K_ms): the keys from the same tensor the direct query reads (kv[0] =
        #   the last Neocortex layer's reset-before soma membrane [B, N, C], the same at every T_h step): k_linear and k_bn once per
        #   token on one copy; 'graded' (K_m) copies the graded key to the T_h steps (k_lif not run), 'lif' (K_ms) runs the existing
        #   k_lif over the T_h copies (spikes). The values stay on the own tokens. Absent / 'none' (default): unchanged.
        km = getattr(self, 'k_mem', 'none')
        if km != 'none':
            if (km not in ('graded', 'lif') or kv is None or not self.q_from_kv or not getattr(self, 'q_direct', False)
                    or getattr(self, 'q_per_step', False) or getattr(self, 'late_fuse', False) or getattr(self, 'q_form', 'none') != 'none'
                    or getattr(self, 'k_from_kv', False) or self.kv_cat or ms_u is not None or self.score != 'dot' or kv.shape != x.shape):
                raise NotImplementedError(f'k_mem {km}: direct-query (memd) dot-score attention, kv = the membrane of shape [T, B, N, C]')
            z = self.k_bn(self.k_linear(kv[0]).transpose(-1, -2)).transpose(-1, -2)   # [B, N, C]: Linear and BN once per token
            z = z.unsqueeze(0).expand(T, -1, -1, -1)
            k = self.k_lif(z.contiguous()) if km == 'lif' else z.reshape(T, B, N, C)
        else:
            if getattr(self, 'k_from_kv', False):
                if kv is None or not self.q_from_kv or self.kv_cat or kv.shape != x.shape or ms_u is not None:
                    raise NotImplementedError('k_from_kv: q_from_kv attention with kv of the own shape [T, B, N, C], no kv_cat / shortcut')
                k = self.k_linear(kv.flatten(0, 1))
            else:
                k = self.k_linear(x_for_kv)
            k = self.k_lif(self.k_bn(k.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous())
        k = k.reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        v = self.v_linear(x_for_kv)
        v = self.v_lif(self.v_bn(v.transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous().reshape(T, B, N, C).contiguous())
        v = v.reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()
        
        lf = getattr(self, 'late_fuse', False)          # MODI 2026-12-15 (late additive fusion, model.neo_late_fuse): kv = [u0; state]
        if lf and (kv is None or kv.shape[-1] != 2 * C or not getattr(self, 'q_direct', False) or getattr(self, 'q_per_step', False)
                   or ms_u is not None or self.kv_cat or self.score != 'dot'):
            raise NotImplementedError('late_fuse: q_direct queries (one stream), kv = [u0; state] of width 2C, no membrane shortcut / kv_cat')
        qf = getattr(self, 'q_form', 'none')            # MODI 2026-12-23 (qa31 / E33, model.neo_qform): Q0 / Q1 / Q2 query readout
        if qf != 'none':
            # MODI 2026-12-24 (qa35, model.neo_dend): 'dend_proj' / 'dend_proj_lif' = kv is the last soma-free layer's K branch
            #   pre-reset membranes alone [K C] (no soma slot); the same Linear + BN (+ query LIF) as branch_proj / branch_proj_lif
            dend = qf in ('dend_proj', 'dend_proj_lif')
            w = C if qf == 'soma_proj' else (self.q_linear.in_features if dend else self.q_linear.in_features + C)   # kv = soma membrane [C]
            if (kv is None or kv.shape[-1] != w or not getattr(self, 'q_direct', False) or lf or ms_u is not None or self.kv_cat   # (Q0) or
                    or self.score != 'dot' or getattr(self, 'q_per_step', False) or getattr(self, 'k_from_kv', False)     # [soma pre ; K
                    or self.q_linear.in_features != (C if qf == 'soma_proj' else (w if dend else w - C))):              # branches]
                raise NotImplementedError(f'q_form {qf}: direct-query dot-score attention, kv of width {w}')
            src = kv[0] if (qf == 'soma_proj' or dend) else kv[0][..., C:]   # [B, N, C] / [B, N, K C] (the same at every T_h step)
            z = self.q_bn(self.q_linear(src).transpose(-1, -2)).transpose(-1, -2)   # Linear and BN once per token, one copy
            z = z.unsqueeze(0).expand(T, -1, -1, -1)
            q = self.q_lif(z.contiguous()) if qf in ('branch_proj_lif', 'dend_proj_lif') else z.reshape(T, B, N, C)   # Q2 / S2q: LIF over T_h
        elif getattr(self, 'q_direct', False) and getattr(self, 'q_per_step', False):   # MODI 2026-12-11 (idea A, neo_from_hippo): one
            q = self.q_bn(kv.flatten(0, 1).transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C)   # membrane per hippocampus step
        elif lf:                                                                   # MODI 2026-12-15: the query = q_bn(u0) (the current
            q = self.q_bn(kv[0][..., :C].contiguous().transpose(-1, -2)).transpose(-1, -2)   # token's input current, as the control U)
            q = q.unsqueeze(0).expand(T, -1, -1, -1).reshape(T, B, N, C)
        elif getattr(self, 'q_direct', False):                                     # MODI 2026-11-27 (--neo_readout memd): the membrane
            q = self.q_bn(kv[0].transpose(-1, -2)).transpose(-1, -2)               # itself, BN only, is the query (real-valued; no
            q = q.unsqueeze(0).expand(T, -1, -1, -1).reshape(T, B, N, C)           # q_linear, no query LIF); once, then the T_h copies
        else:
            if q_once:                                                             # (one Neocortex stream expanded over T_h): q_linear
                q = self.q_linear(kv[0]).unsqueeze(0).expand(T, -1, -1, -1).reshape(T * B, N, C)   # once, then the same copies
            else:
                q = self.q_linear(x_for_q)
            q = self.q_lif(self.q_bn(q.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous())
        q = q.reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()

        if self.score == 'xnor_log':                    # MODI 2026-11-18: matching channels + Log-PE, times the learned scale
            d_h = q.shape[-1]
            attn_scores = d_h - q.sum(-1).unsqueeze(-1) - k.sum(-1).unsqueeze(-2) + 2 * (q @ k.transpose(-2, -1))
            attn_scores = (attn_scores + self.log_pe) * torch.sigmoid(self.xl_scale)
        else:
            attn_scores = (q @ k.transpose(-2, -1)) * self.scale  # attn shape = [T B head N N]

        if mask is not None:
            attn_scores = attn_scores + mask * float('-inf')

        if self.pe and self.score == 'dot':
            # relative_bias = self.relative_bias_table.gather(0, self.relative_idx.repeat(1, self.num_heads))
            # relative_bias = rearrange(relative_bias, '(h w) c -> 1 c h w', h=1*self.seq_len, w=1*self.seq_len)
            relative_bias = RelBias1DDeterministicFn.apply(self.relative_bias_table, self.rel_pos_idx)
            # -> (1, 1, H, N, N)로 브로드캐스트되게
            relative_bias = relative_bias.permute(2, 0, 1).unsqueeze(0).unsqueeze(0)
            
            attn_scores = attn_scores + relative_bias
        band = self._band(N, attn_scores) if getattr(self, 'attn_window', 0) else None
        if band is not None:                            # MODI 2026-10-28 (PPG): causal band (no softmax -> multiply, not -inf)
            attn_scores = attn_scores * band
        
        # if self.topk is not None and self.topk > 0:
        #     T_, B_, H_, Nq, Nk = attn_scores.shape
        #     k_keep = min(self.topk, Nk)

        #     # [T*B*H*N_q, N_k]
        #     attn_flat = attn_scores.reshape(-1, Nk)

        #     # 각 row마다 top-k index
        #     _, topk_idx = torch.topk(attn_flat, k=k_keep, dim=-1)

        #     # 같은 shape의 boolean mask 생성
        #     topk_mask = torch.zeros_like(attn_flat, dtype=torch.bool)
        #     topk_mask.scatter_(1, topk_idx, True)

        #     # 원래 shape로 복원
        #     topk_mask = topk_mask.view(T_, B_, H_, Nq, Nk)

        #     # top-k가 아닌 위치는 0으로 날려버림
        #     attn_scores = attn_scores.masked_fill(~topk_mask, 0.0)
        
        x = attn_scores @ v
        oc = getattr(self, '_op_counter', None)
        if oc is not None:                              # MODI 2026-11-27 (report only, attn_ops.py; None = default = nothing): additions in
            with torch.no_grad():                       # q k^T (q != 0 and k = 1) and A v (a != 0 and v = 1); k and v are 0 / 1 here
                oc['qk'] = oc.get('qk', 0.) + float(((q != 0).to(q.dtype) @ (k != 0).to(q.dtype).transpose(-2, -1)).sum())
                oc['av'] = oc.get('av', 0.) + float(((attn_scores != 0).to(v.dtype) @ (v != 0).to(v.dtype)).sum())
                oc['kv_binary'] = oc.get('kv_binary', True) and bool(((k == 0) | (k == 1)).all()) and bool(((v == 0) | (v == 1)).all())
                oc['calls'] = oc.get('calls', 0) + 1
                if self.kv_cat:
                    oc['kv_cat_uncounted'] = True
                if km != 'none':                        # MODI 2026-12-24 (qa32): products of the first T_h step (K_m: q and k are the
                    oc['qk_step0'] = oc.get('qk_step0', 0.) + float(((q[0] != 0).to(q.dtype) @ (k[0] != 0).to(q.dtype).transpose(-2, -1)).sum())
                    oc['k_binary'] = oc.get('k_binary', True) and bool(((k == 0) | (k == 1)).all())   # same at every step), k / v kind
                    oc['v_binary'] = oc.get('v_binary', True) and bool(((v == 0) | (v == 1)).all())
                    oc['k_mem'] = km
        if self.kv_cat:                                 # MODI 2026-10-26 (B): + the neocortex key / value term
            if kv is None:
                raise ValueError('kv_cat needs kv')
            kv2 = kv.flatten(0, 1)
            k2 = self.k2_linear(kv2)
            k2 = self.k2_lif(self.k2_bn(k2.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, N, C).contiguous())
            k2 = k2.reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()
            v2 = self.v2_linear(kv2)
            v2 = self.v2_lif(self.v2_bn(v2.transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous().reshape(T, B, N, C).contiguous())
            v2 = v2.reshape(T, B, N, self.num_heads, C//self.num_heads).permute(0, 1, 3, 2, 4).contiguous()
            s2 = (q @ k2.transpose(-2, -1)) * self.scale
            if mask is not None:
                s2 = s2 + mask * float('-inf')
            if self.pe:
                s2 = s2 + relative_bias
            if band is not None:
                s2 = s2 * band
            x = x + s2 @ v2

        x = x.transpose(2, 3).reshape(T, B, N, C).contiguous()
        if self.attn_bn is not None:
            x = self.attn_bn(x.flatten(0, 1).transpose(-1, -2).contiguous()).transpose(-1, -2).reshape(T, B, N, C).contiguous()
        x = self.attn_lif(x)
        if ms_u is not None:                            # MODI 2026-11-08 (membrane shortcut): (new stream, proj spikes on the stream)
            return self.proj_linear.forward_ms(x, ms_u)
        if lf:                                          # MODI 2026-12-15 (late additive fusion): the output projection neuron reads
            p = self.proj_linear                        # BN(W_proj a) + lf_bn(state) (both BatchNorm only, default affine 1 / 0); the
            z = p.linear(x.flatten(0, 1))               # state [B, N, C] is the same at every T_h step (as the direct query's copies)
            z = p.bn(z.transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous().reshape(T, B, N, C)
            s = self.lf_bn(kv[0][..., C:].contiguous().transpose(-1, -2)).transpose(-1, -2)
            return p.lif((z + s.unsqueeze(0)).contiguous())
        x = self.proj_linear(x)
        return x
    
    
    
    
class LowRankLinear(nn.Module):
    """MODI 2026-12-29 (qa40 / E42, low-rank membrane query): x -> up(down(x)), two Linear layers dim -> rank -> dim without bias and with
    nothing between them (no BatchNorm, activation or dropout). rank is used as given (rank >= dim: no rank limit on the product). It takes
    the place of SSA_rel_scl.q_linear on the once-per-token membrane query path (q_once); q_bn and q_lif after it are unchanged."""

    def __init__(self, dim, rank):
        super().__init__()
        if type(rank) is not int or rank < 1:
            raise ValueError(f'LowRankLinear: rank must be an int >= 1, got {rank!r}')
        self.dim, self.rank = int(dim), rank
        self.down = nn.Linear(self.dim, rank, bias=False)
        self.up = nn.Linear(rank, self.dim, bias=False)

    def forward(self, x):
        return self.up(self.down(x))


class MutualCrossAttention(nn.Module):
    def __init__(self, dim, out_seq=True, lif_bias=False, num_heads=8, tau=2.0, attn='MSSA', drop=0.1) -> None:
        super().__init__()
        
        self.scale = dim ** -0.5
        self.num_heads = num_heads
        self.out_seq = out_seq
        
        self.attn = attn
        # matrix decomposition

        # self.q_lif1 = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy')
        self.q_linear2 = nn.Linear(dim, dim, bias=lif_bias)
        self.q_bn2 = nn.BatchNorm1d(dim)
        self.q_lif2 = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())

        self.k_linear = nn.Linear(dim, dim, bias=lif_bias)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())

        self.v_linear = nn.Linear(dim, dim, bias=lif_bias)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())
        
        self.attn_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())
        
        self.proj_linear = nn.Linear(dim, dim, bias=lif_bias)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())
        
        self.dropout = nn.Dropout(drop)
        
    def visualize_attn_scores(self, attn_scores, title=None):
        # --- attn_scores 시각화 코드 (디버깅용) ---
        # 예시: 첫 번째 batch, head, query에 대한 attention map 시각화
        attn_slice = attn_scores[0, 0, 0].detach().cpu().numpy()  # shape: [N, T']
        plt.imshow(attn_slice, cmap='viridis', aspect='auto')
        plt.title('Attention Scores (first batch/head/query)')
        plt.xlabel('Key indices')
        plt.ylabel('Query indices')
        plt.colorbar()
        title = title if title is not None else "Attention Scores Visualization"    
        plt.savefig(title)
        plt.close()
        # ----------------------------
        
    def forward(self, q:torch.Tensor, kv:torch.Tensor):
        T, B, Nq, D = q.shape
        T, B, Nkv, D = kv.shape
        
        # mask = create_temporal_proximity_mask(T).to(q.device)
        # mask = mask.unsqueeze(0).unsqueeze(0).unsqueeze(0) # [1, 1, 1, T, T]
        
        q = self.q_linear2(q.flatten(0, 1))
        q = self.q_lif2(self.q_bn2(q.transpose(-1,-2)).transpose(-1, -2).reshape(T, B, Nq, self.num_heads, D//self.num_heads).contiguous())
        q = q.transpose(-2, -3).contiguous() #[T B h N D//h]
        
        k = self.k_linear(kv.flatten(0, 1))
        k = self.k_lif(self.k_bn(k.transpose(-1, -2)).transpose(-1, -2).reshape(T, B, Nkv, self.num_heads, D//self.num_heads).contiguous())

        k = k.transpose(-2, -3).contiguous()
        
        v = self.v_linear(kv.flatten(0, 1))
        v = self.v_lif(self.v_bn(v.transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous().reshape(T, B, Nkv, self.num_heads, D//self.num_heads).contiguous())
        v = v.transpose(-2, -3).contiguous()
        
        k = k.transpose(0, 3).contiguous() #[1 B h T' D//h]
        v = v.transpose(0, 3).contiguous()
        
        self.attn_scores = (q @ k.transpose(-1, -2)) # [T B h N T']
        
        # self.visualize_attn_scores(self.attn_scores.clone().detach())
        # self.visualize_attn_scores(mask.clone().detach(), title="Temporal_Proximity_Mask.png") 
        
        # self.attn_scores = self.attn_scores * mask
        z = (self.attn_scores @ v) * self.scale # [T B h N D//h]
        
        z = z.permute(0, 1, 3, 2, 4).contiguous()
        z = z.reshape(T, B, -1, D).contiguous()
        z = self.attn_lif(z.reshape(T, B, -1, D).contiguous())
        z = z.flatten(0, 1)
        z = self.proj_lif(self.proj_bn(self.proj_linear(z).transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous().reshape(T, B, -1, D).contiguous())
            
        return self.dropout(z)
    
    
class MemoryUpdate(nn.Module):
    def __init__(self, dim, out_seq=True, lif_bias=False, tau=2.0) -> None:
        super().__init__()
        
        self.scale = dim ** -0.5
        self.out_seq = out_seq
        self.count = 0
        # self.topk = dim // 2

        # self.gate = nn.Linear(dim, dim, bias=lif_bias)
        # self.gate = SpikLinearLayer(dim, dim, tau=tau, lif_bias=lif_bias)
        self.gate_linear = nn.Linear(dim, dim, bias=lif_bias)
        self.gate_bn = nn.BatchNorm1d(dim)
        self.gate_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy')
        
        self.proj = SpikLinearLayer(dim, dim, tau=tau, lif_bias=lif_bias)
        # self.proj_linear = nn.Linear(dim, dim, bias=lif_bias)
        # self.proj_bn = nn.BatchNorm1d(dim)
        # self.proj_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy')  
        # self.gate_lif = MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy')
        
    def forward(self, q:torch.Tensor, kv:torch.Tensor):
        T, B, Nq, D = q.shape
        T, B, Nkv, D = kv.shape
        
        topk = int(T * 0.5)
        g = self.gate_linear(kv.flatten(0, 1)) # [T B N D]
        g = g.reshape(T, B, Nkv, D).contiguous()
        # g = kv
        A = q.transpose(0, 2).contiguous() @ g.transpose(-1, -2).contiguous() # [T B T T']
        A = A * self.scale
        topk_val, topk_idx = A.topk(topk, dim=-1)
        
        mask = torch.full_like(A, 1e-8)
        mask.scatter_(-1, topk_idx, 1)
        A = mask * A

        # Call visualization function for debugging
        # self.visualize_mask(mask.clone().detach())

        update = A @ g #[T B T' D]
        update = update.transpose(0, 2).contiguous()
        # update = self.gate_bn(update.flatten(0, 1).transpose(-1, -2)).transpose(-1, -2).reshape(T, B, -1, D).contiguous()
        # update = self.gate_lif(update)
        update = self.proj(update).mean(2, keepdim=True) #[T B 1 D] 
        return update

    def visualize_mask(self, mask):
        # --- mask 시각화 코드 (디버깅용) ---
        mask_slice = mask[0, 0, 0].cpu().numpy()
        if mask_slice.ndim == 2:
            plt.imshow(mask_slice, cmap='gray')
            plt.title('Mask Visualization (first batch/head/query)')
            plt.xlabel('Top-k indices')
            plt.ylabel('Query indices')
            plt.colorbar()
            plt.savefig("mask_visualization.png")
            plt.close()
        elif mask_slice.ndim == 1:
            # Reshape 1D array to 2D for visualization
            plt.imshow(mask_slice.reshape(1, -1), cmap='gray', aspect='auto')
            plt.title('Mask Visualization (reshaped 1D array)')
            plt.xlabel('Top-k indices')
            plt.ylabel('Query indices')
            plt.colorbar()
            plt.savefig("mask_visualization.png")
            plt.close()
        else:
            print(f"Cannot plot mask: expected 1D or 2D array, got shape {mask_slice.shape}")
            plt.close()
        # ----------------------------
    
        # g = self.gate(kv)
        


# ---------------------------------------------------------------------------------------------------------------
# nsmt_flif_v1: neocortex-path neurons (same adapter as nsmt_flif_v1/forecasting/layers.py)
class NeoNeuron(nn.Module):
    """Adapter: NSMT's 4-D spiking tensors -> neurons.py [T, B, D] current -> same 4-D layout.

    layout 'DN': x is [T, B, D, N'] (model.Embedding feeds the neuron after BN in this order)
    layout 'ND': x is [T, B, N', D] (SpikLinearLayer feeds the neuron in this order)
    dim 0 is the spiking time axis. In the classification model it is the token axis (T = N) inside
    time_block, but the repetition axis (the same patch shown T times) inside encoding_neo.
    The neuron keeps its state inside forward(), so spikingjelly's reset_net is a no-op for it.
    """
    def __init__(self, neuron, layout):
        super().__init__()
        if layout not in ('DN', 'ND'):
            raise ValueError("layout must be 'DN' or 'ND'")
        self.neuron = neuron
        self.layout = layout

    def forward(self, x):
        # MODI 2026-12-23 (qa27 M_cal): a fixed input gain of this neuron (0-dim buffer `cal_gain`, registered only by
        # myModel(neo_mcal=1) on the Neocortex neurons and set once before training by mcal.calibrate; never trained). It scales the
        # input current of every path below (spikes and the reset-before membrane readout). A training-mode forward before
        # mcal.calibrate has run on this model stops (another entry point would train it with gains 1). No buffer (default): unchanged.
        _g = self._buffers.get('cal_gain')
        if _g is not None:
            if self.training and not getattr(self, '_mcal_ready', False):
                raise RuntimeError('neo_mcal: training-mode forward before mcal.calibrate (train.py) set the gains')
            x = x * _g
        # MODI 2026-12-23 (qa27 M_cal) end
        if getattr(self, '_capture', False):                          # MODI 2026-10-24: forward_charge through __call__ (hooks fire)
            s, self._charge = self._spikes_and_charge(x)
            return s
        if getattr(self, '_want_mem', False):                         # MODI 2026-11-27 (--neo_readout mem): spikes + the soma membrane
            self._want_mem = False                                    # before reset, layout 'ND' only, through __call__ (hooks fire)
            if self.layout != 'ND' or x.ndim != 4:
                raise ValueError("membrane readout: layout 'ND', [T, B, N, D] only")
            T, B, N1, D = x.shape
            mode = getattr(self, '_want_mem_mode', 'pre')                # MODI 2026-12-13 (--neo_readout memr): 'analog' = after reset
            self._want_mem_mode = 'pre'
            if mode == 'members_blk':                                    # MODI 2026-12-21 (MQ-m, --neo_mtq member): unit d reads its
                s, aux = self.neuron(x.reshape(T, B * N1, D), analog='members')   # branch k(d) = d // (D / K) (K contiguous blocks)
                m = aux['analog']                                        # [T, B * N1, D, K]
                K = m.shape[-1]
                if D % K:
                    raise ValueError(f'member query: D = {D} must be a multiple of K = {K}')
                W = D // K                                               # block k = units [k W, (k + 1) W) -> branch k; slices +
                self._mem_out = torch.cat([m[:, :, k * W:(k + 1) * W, k] for k in range(K)], dim=-1).reshape(T, B, N1, D)   # cat:
                # deterministic backward (gather's CUDA backward is scatter_add, refused under torch.use_deterministic_algorithms)
                return s.reshape(T, B, N1, D)
            if mode == 'pre_members':                                    # MODI 2026-12-23 (qa31, --neo_qform branch_*): [the soma
                s, aux = self.neuron(x.reshape(T, B * N1, D), analog='pre_members')   # membrane before reset ; the K branch states,
                self._mem_out = aux['analog'].reshape(T, B, N1, aux['analog'].shape[-1])   # branch-major] [T, B, N, (1 + K) D]
                return s.reshape(T, B, N1, D)
            s, aux = self.neuron(x.reshape(T, B * N1, D), analog=mode)
            self._mem_out = aux['analog'].reshape(T, B, N1, D)
            return s.reshape(T, B, N1, D)
        if x.ndim == 5:                                               # MODI 2026-11-13: per-member currents [T, B, N', D, K]
            return self.forward_branches(x)
        if x.ndim != 4:
            raise ValueError(f'NeoNeuron expects a 4-D tensor, got {tuple(x.shape)}')
        T, B = x.shape[0], x.shape[1]
        if self.layout == 'DN':
            D, N1 = x.shape[2], x.shape[3]
            cur = x.permute(0, 1, 3, 2).reshape(T, B * N1, D)
            s = self.neuron(cur)                                      # [T, B*N', D]
            return s.reshape(T, B, N1, D).permute(0, 1, 3, 2).contiguous()
        N1, D = x.shape[2], x.shape[3]
        s = self.neuron(x.reshape(T, B * N1, D))
        return s.reshape(T, B, N1, D)

    def forward_branches(self, x):
        """MODI 2026-11-13 (frequency bands): x [T, B, N', D, K] = one input current per member (branch) of a population
        neuron with a soma; returns the soma spikes [T, B, N', D] (this layout for both 'DN' and 'ND'). Same neuron call as
        forward(), only the current differs per member (neurons.LIFNeuron.rhs). Reached through forward() (hooks fire)."""
        if x.ndim != 5:
            raise ValueError(f'forward_branches expects [T, B, N, D, K], got {tuple(x.shape)}')
        T, B, N1, D, K = x.shape
        s = self.neuron(x.reshape(T, B * N1, D, K))
        if s.shape[-1] == D * K:                                      # MODI 2026-11-13 (STFT test): members fire themselves (no soma);
            return s.reshape(T, B, N1, D, K).amax(-1)                 # unit d spikes if any of its K members does (OR, stays 0/1)
        return s.reshape(T, B, N1, D)

    def forward_charge(self, x):
        """MODI 2026-10-23: (spikes, H - theta) in the layout of forward()'s output (layers.spikes_and_charge). Runs through
        the module call (MODI 2026-10-24) so that forward hooks on this module see it, as for forward()."""
        self._capture = True
        try:
            s = self(x)
        finally:
            self._capture = False
        h, self._charge = self._charge, None
        return s, h

    def _spikes_and_charge(self, x):
        if x.ndim != 4:
            raise ValueError(f'NeoNeuron expects a 4-D tensor, got {tuple(x.shape)}')
        T, B = x.shape[0], x.shape[1]
        if self.layout == 'DN':
            D, N1 = x.shape[2], x.shape[3]
            s, h = spikes_and_charge(self.neuron, x.permute(0, 1, 3, 2).reshape(T, B * N1, D))
            back = lambda z: z.reshape(T, B, N1, D).permute(0, 1, 3, 2).contiguous()
            return back(s), back(h)
        N1, D = x.shape[2], x.shape[3]
        s, h = spikes_and_charge(self.neuron, x.reshape(T, B * N1, D))
        return s.reshape(T, B, N1, D), h.reshape(T, B, N1, D)


NEO_NEURONS = ('sj_lif', 'lif', 'flif', 'pop_flif')


def spikes_and_charge(n, x):
    """MODI 2026-10-23 (membrane fusion): run a neurons.py neuron (LIFNeuron / FLIFNeuron / PopulationFLIF, members firing
    or one soma) on the current x [T, B, D] through the SAME rhs / integrate / emit calls as its forward(), and also return,
    with the graph attached, the value its threshold compares at every step minus the threshold:
        members fire: H_t = u_t + (I_t - u_t) / tau (rhs's look-ahead),   soma: H_t = V_{t-1} + (a_t - V_{t-1}) / tau_s,
    so spikes == (H - theta >= 0) exactly (arctan_spike's forward). -> (spikes [T, B, out_features], H - theta, same shape)"""
    if x.ndim != 3:
        raise ValueError('Expected [T, B, D] current')
    if 'tau_rho' in n._parameters:                                    # MODI 2026-11-30: this helper reads the fixed tau / tau_s
        raise NotImplementedError('spikes_and_charge: not with learnable tau')
    T, B, D = x.shape
    n._check_length(T)
    u = x.new_zeros(B, D, n.num_members)
    soma = n.initial_soma(x)
    history = n.new_history()
    out, charge = [], []
    for t in range(T):
        F, s = n.rhs(u, x[t])
        nxt, _, _ = n.integrate(t, u, F, x[t], history, None)
        if n.has_soma:
            prev = soma
            o, soma, drive = n.emit(nxt, s, soma)
            h = prev + (drive - prev) / n.soma.tau_s - n.soma.threshold
        else:
            o, soma, _ = n.emit(nxt, s, soma)
            h = (u + (x[t].unsqueeze(-1) - u) / n.tau - n.threshold).reshape(B, -1)
        out.append(o)
        charge.append(h)
        u = nxt
    out, charge = torch.stack(out), torch.stack(charge)
    if n._forward_pre_hooks:
        raise NotImplementedError('forward pre-hooks on a neuron run through spikes_and_charge')
    for hook in list(n._forward_hooks.values()):                      # the energy / syops recorders see the call as forward()
        hook(n, (x,), out)
    return out, charge


def build_neo_neuron(kind, size, T, layout, tau=2., alpha=.5, method='pred', step=1., memory=0, pop_taus=(4., 8., 16., 32.),
                     pop_soma_init=None, reset='spikede', pop_soma='lif', learn_tau=False, sel_q=.5, sel_stat='pearson', sel_axis='shared',
                     tau_eps='none'):
    """'lif' / 'flif': neurons.py classes wrapped in NeoNeuron; `T` = spiking steps (sizes the kernel table).
    'sj_lif' is handled by the callers (they keep their own spikingjelly LIF, constructed exactly as in nsmt_base)."""
    common = dict(tau=tau, threshold=1., surrogate_scale=5., step=step, max_length=int(T), reset=reset)   # reset: MODI 2026-10-31
    if kind == 'lif':
        n = LIFNeuron(size, **common)
    elif kind == 'flif':
        n = FLIFNeuron(size, alpha=alpha, method=method, memory=(int(memory) if memory else None), **common)
    elif kind in ('pop_flif', 'pop_lif', 'pop_rec'):
        # f_lif_pop_v3 population neuron: K non-resetting f-LIF branches (time constants pop_taus) mixed by learnable
        # weights into one LIF soma (time constant `tau`); same alpha / solver as 'flif'; output = soma spikes [T, B, D]
        # MODI 2026-10-21: 'pop_lif' = the same class with alpha 1 (pred + full history = exact Euler LIF branches);
        # 'pop_rec' = population f-LIF with a gated recurrent current tanh(g) W_rec s_{t-1} on the soma spikes (g init 0)
        common.pop('tau')
        cls = RecurrentPopulationFLIF if kind == 'pop_rec' else PopulationFLIF
        # MODI 2026-11-13 (STFT test): pop_soma 'none' = no soma, the K members are independent spiking neurons (their own
        # threshold and reset; pop_lif: spikeDE LIF, pop_flif: spikeDE f-LIF); only reached with per-member currents (NeoNeuron.forward_branches)
        if pop_soma not in ('lif', 'none') or (pop_soma == 'none' and kind == 'pop_rec'):
            raise ValueError("pop_soma must be 'lif' or 'none' (and 'none' is not defined for pop_rec)")
        n = cls(size, tau=tuple(float(t) for t in pop_taus), soma=pop_soma, tau_s=tau, heterogeneous=True,
                alpha=(1. if kind == 'pop_lif' else alpha), method=method, memory=(int(memory) if memory else None), **common)
        if pop_soma_init is not None and pop_soma == 'lif':            # stage 9 calibration: soma mix weights 1/K -> value
            with torch.no_grad():
                n.soma.weight.fill_(float(pop_soma_init))
    elif kind == 'sel_flif':
        # MODI 2026-12-02 (neuron swap, user decision 12-01 "(b) ... non-pop 즉, standard f-LIF으로"): memory+f-LIF = the 09-26 2N
        # neuron without the population: f-LIF whose past increments enter only for the round(q J) past steps whose [v, I] is most
        # similar to the present (stat over all units, 'shared'); q = 1 is exactly 'flif' (neurons.SelectiveFLIF)
        n = SelectiveFLIF(size, q=float(sel_q), stat=sel_stat, axis=sel_axis, part='all', alpha=alpha, method=method,
                          memory=(int(memory) if memory else None), **common)
    else:
        raise ValueError(f"build_neo_neuron needs 'lif', 'flif', 'sel_flif', 'pop_flif', 'pop_lif' or 'pop_rec', got {kind!r}")
    if learn_tau:                                                     # MODI 2026-11-30 (learnable tau): tau = 1 + exp(rho) per unit
        if kind not in ('lif', 'pop_lif') or pop_soma != 'lif':       # (and member), the soma's tau_s per unit (neurons.py)
            raise NotImplementedError("learnable tau: 'lif' / 'pop_lif' (with its soma) only")
        n.enable_learnable_tau()
    if tau_eps != 'none':                                             # MODI 2026-12-13 (learnable offset tau_k + tanh(eps), item 1)
        if kind != 'pop_lif' or pop_soma != 'lif' or learn_tau or tau_eps not in ('unit', 'layer'):
            raise NotImplementedError("tau_eps 'unit' / 'layer': 'pop_lif' with its soma, not with learn_tau")
        n.enable_tau_eps(per_unit=(tau_eps == 'unit'))
    return NeoNeuron(n, layout)


# ---- MODI 2026-12-02 (neuron swap, plan 1-snuggly-galaxy.md part 1): official DH-SNN layers in the Neocortex ------------------------
class MaskedDense(nn.Linear):
    """The class DHNeoLayer gives the official layer's nn.Linear (same forward and parameters, nothing else changes): syops matches
    exact module types, so this Linear is not counted as a dense one; dh_dense_syops_counter_hook counts only its unmasked synapses."""


def dh_dense_syops_counter_hook(module, input, output):
    """syops' linear_syops_counter_hook with the masked synapse count: rows x (unmasked weights) + the bias term exactly as syops
    counts it (once per call). AC if the input is 0/1 (scaled by its rate), else MAC."""
    from syops.ops import spike_rate
    inp = input[0]
    spike, rate = spike_rate(inp)
    n = int((inp.numel() // inp.shape[-1]) * int(module._dh_nnz) + (output.shape[-1] if module.bias is not None else 0))
    module.__syops__[0] += n
    if spike:
        module.__syops__[1] += n * rate
    else:
        module.__syops__[2] += n
    module.__syops__[3] += rate * 100


DH_SYOPS_HOOKS = {MaskedDense: dh_dense_syops_counter_hook}       # pass in custom_modules_hooks (energy of the DH runs)


def _taum(tau):
    """11-30 taum rule (flif-v1-ett-taum): tau' = 1 / (1 - (1 - 1/tau)^4) (the per-step decay of a 4x longer token step)."""
    return 1. / (1. - (1. - 1. / tau) ** 4)


# MODI 2026-12-02 (dhtau, user decision 12-02 "2. (나)": ETT DH with the time constants matched to the token count). The DH layer's
# initial time constants as ((low_n, high_n), (low_m, high_m)), parameter units, tau = 1 + exp(p) (sigmoid(p) = 1 - 1/tau), drawn by the
# official class with nn.init.uniform_ (the same random numbers for every entry: only the range changes, masks and weights do not).
#   official : tau_n ~ U(2, 6) (SHD script, tau 8.4-404), tau_m ~ U(0, 4) (class default, tau 2-55.6); used by every run before dhtau
#   br4-32   : branch tau 4-32 (the branch range of pop LIF (나)), soma tau 2 (pop LIF (나)'s soma; the official lower end)
#   taum     : branch tau 1.463-8.385 (the 11-30 taum rule applied to 4 and 32), soma tau 2
DH_TAU_INITS = {
    'official': ((2., 6.), (0., 4.)),
    'br4-32': ((math.log(3.), math.log(31.)), (0., 0.)),
    'taum': ((math.log(_taum(4.) - 1.), math.log(_taum(32.) - 1.)), (0., 0.)),
}


class DHNeoLayer(nn.Module):
    """Adapter around neurons.spike_dense_test_denri_wotanh_R (official DH-SFNN layer, copied verbatim, not changed). Official SHD
    settings (main_dense_denri.py, Dense_test_1layer): branch 4, vth 1, dt 1, tau_n ~ U(2, 6), tau_m ~ U(0, 4) (class default),
    test_sparsity False, mask_share 1; apply_mask once after construction and after every optimizer step (model.after_optimizer_step).
    Our choices (user decisions 12-01 / 12-02): the soma membrane and the previous spike start at 0 (the official set_neuron_state
    draws torch.rand; we call it, then overwrite mem / spike with zeros; d_input is already 0 with 4 branches, v_th = vth); the N
    tokens enter one per step in order 0 .. N-1; the random connection mask is the official one, drawn once at construction, kept as
    a persistent buffer (saved in checkpoints) and put back on the official object before every use.
    x [T, B, N', D_in] -> spikes [T, B, N', D_out]; self._mem_out = the official forward's mem (soma membrane before this step's
    reset, which the official update subtracts at the next step), same shape. No BatchNorm and no membrane shortcut (the official
    layer has neither)."""
    _fr_record, _fr_kind, num_members, alpha, memory = True, 'dh', 4, 1., None   # energy.FiringRateRecorder (report only)

    def __init__(self, in_dim, out_dim, tau_init='official'):
        super().__init__()
        (low_n, high_n), (low_m, high_m) = DH_TAU_INITS[tau_init]   # MODI 2026-12-02 (dhtau); 'official' = the values used before
        self.dh = spike_dense_test_denri_wotanh_R(in_dim, out_dim, tau_minitializer='uniform', low_m=low_m, high_m=high_m,
                                                  tau_ninitializer='uniform', low_n=low_n, high_n=high_n, vth=1, dt=1,
                                                  branch=4, device='cpu', test_sparsity=False)
        self.dh.dense.__class__ = MaskedDense
        self.register_buffer('mask', self.dh.mask.clone())
        self.dh.dense._dh_nnz = int(self.mask.sum().item())
        self.apply_mask()                                         # official: model.dense_1.apply_mask() before training
        self._mem_out = None

    def _sync(self):
        self.dh.mask = self.mask                                  # the buffer follows .to(device) / load_state_dict
        self.dh.device = self.mask.device

    def apply_mask(self):
        self._sync()
        self.dh.apply_mask()

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f'DHNeoLayer expects [T, B, N, D], got {tuple(x.shape)}')
        self._sync()
        T, B, N1, D = x.shape
        flat = x.reshape(T, B * N1, D)
        with torch.random.fork_rng(devices=[]):                   # set_neuron_state draws torch.rand on the CPU: global RNG untouched
            self.dh.set_neuron_state(B * N1)
        self.dh.mem = torch.zeros_like(self.dh.mem)               # user decision (a) 12-01: zero initial state
        self.dh.spike = torch.zeros_like(self.dh.spike)
        mems, spikes = [], []
        for t in range(T):                                        # tokens in order (user instruction 12-01 (c)(2))
            m, s = self.dh(flat[t])
            mems.append(m)
            spikes.append(s)
        self._mem_out = torch.stack(mems).reshape(T, B, N1, -1)
        return torch.stack(spikes).reshape(T, B, N1, -1)


def dh_layers(model):
    """The DHNeoLayer modules of a model (empty for every other model). The training loops re-apply their masks after every
    optimizer step, as the official script does."""
    return [m for m in model.modules() if isinstance(m, DHNeoLayer)]


class DHEmbedding(nn.Module):
    """encoding_neo with a DH layer (real-valued patches in, as the official first layer takes real inputs). forward keeps
    model.Embedding's call signature; return_pre gives (spikes, None) (no membrane shortcut stream)."""
    pos = None

    def __init__(self, tok_dim, embed_dim, tau_init='official'):
        super().__init__()
        self.embed_dim = embed_dim
        self.layer = DHNeoLayer(tok_dim, embed_dim, tau_init)

    def forward(self, x, pe=True, return_pre=False, extra=None):
        if extra is not None:
            raise NotImplementedError('DHEmbedding: no extra input current')
        s = self.layer(x)                                         # [T, B, 1, P] -> [T, B, 1, D]
        return (s, None) if return_pre else s


class DHTemporalBlock(nn.Module):
    """time_block with DH layers (D -> D, spikes between layers). readout 'memd': the last layer's soma membrane before reset."""
    def __init__(self, embed_dim, num_layers, tau_init='official'):
        super().__init__()
        self.num_layers = int(num_layers)
        self.Mem = nn.ModuleList([DHNeoLayer(embed_dim, embed_dim, tau_init) for _ in range(self.num_layers)])

    def forward(self, x, org_data=None, u0=None, readout='spike'):
        if u0 is not None or readout not in ('spike', 'memd'):
            raise NotImplementedError("DHTemporalBlock: no membrane shortcut stream; readout 'spike' or 'memd'")
        for layer in self.Mem:
            x = layer(x)
        return self.Mem[-1]._mem_out if readout == 'memd' else x


def swap_sj_neurons(root, kind, T, **neo_kw):
    """MODI 2026-10-29 (--neuron_all): every spikingjelly MultiStepLIFNode under `root` -> the spikeDE neuron `kind` (NeoNeuron,
    same options as build_neo_neuron; `T` = spiking steps of these layers). Size and layout from the owner: model.Embedding
    (emb_lif, embed_dim, 'DN'), SpikLinearLayer (lif, out_dim, 'ND'), SSA_rel_scl (q / k / v / attn / k2 / v2 _lif, dim, 'ND').
    Any other owner raises. Returns the number of replaced neurons."""
    n = 0
    for mod in list(root.modules()):
        for name, child in list(mod.named_children()):
            if not isinstance(child, MultiStepLIFNode):
                continue
            if name == 'emb_lif' and hasattr(mod, 'embed_dim'):
                size, layout = mod.embed_dim, 'DN'
            elif isinstance(mod, SpikLinearLayer) and name == 'lif':
                size, layout = mod.out_dim, 'ND'
            elif isinstance(mod, SSA_rel_scl):
                size, layout = mod.q_linear.out_features, 'ND'
            else:
                raise NotImplementedError(f'--neuron_all: no rule for {type(mod).__name__}.{name}')
            setattr(mod, name, build_neo_neuron(kind, size, T, layout, **neo_kw))
            n += 1
    return n


# ---- MODI 2026-10-21: soma-less population (tau groups / streams) and recurrent population ---------------------------------
# Rate-matched BN gamma init (MODI 2026-10-22): for each neuron family and tau, the gain whose initial firing on real CinC
# BN pre-activations (embedding input for spikingjelly LIF, first-mixer-layer input for spikeDE neurons; seed 0, 32 training
# windows) equals that of the tau = 2 neuron of the same family at gain 1 (0.0274 / 0.0369 / 0.0384), found by bisection.
# Replaces the 10-21 rule sqrt((2 tau - 1) / 3) x 2, which over-drove the spikeDE mixer neurons 3-9x (smoke, 10-22).
TAU_GAIN = {'sj': {4.: 1.901, 8.: 3.689, 16.: 7.652, 32.: 17.088},
            'lif': {4.: 1.632, 8.: 2.424, 16.: 3.432, 32.: 4.775},
            'flif': {4.: 1.758, 8.: 3.089, 16.: 5.547, 32.: 10.215}}


def tau_gain(tau, family='sj'):
    """BN gamma init for a neuron of `family` (sj = spikingjelly LIF, lif / flif = spikeDE) with time constant tau (table above;
    tau = 2 -> 1, so the default model is unchanged)."""
    t = float(tau)
    if t == 2.:
        return 1.
    if t not in TAU_GAIN[family]:
        raise ValueError(f'no calibrated gain for tau {t} ({family})')
    return TAU_GAIN[family][t]


def sj_lif(tau=2.):
    """the spikingjelly LIF used everywhere else in these models (embedding, MLP, attention)."""
    return MultiStepLIFNode(tau=float(tau), detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())


class GroupNeuron(nn.Module):
    """K groups of D/K units along one axis, group k with time constant taus[k]; every unit fires and resets itself
    (no soma). kind 'sj' = spikingjelly LIF (any input layout, `axis` = channel axis); 'lif' / 'flif' = spikeDE LIFNeuron /
    FLIFNeuron (alpha) on a 4-D [T, B, N', D] input (channel axis last), as NeoNeuron('ND')."""
    def __init__(self, size, taus, kind='sj', T=64, alpha=.5, axis=-1):
        super().__init__()
        self.taus, self.kind, self.axis = tuple(float(t) for t in taus), kind, axis
        K = len(self.taus)
        if size % K:
            raise ValueError(f'size {size} not divisible by {K} groups')
        self.G = size // K
        if kind == 'sj':
            self.parts = nn.ModuleList([sj_lif(t) for t in self.taus])
        elif kind in ('lif', 'flif'):
            mk = (lambda t: LIFNeuron(self.G, tau=t, threshold=1., surrogate_scale=5., max_length=int(T))) if kind == 'lif' else \
                 (lambda t: FLIFNeuron(self.G, alpha=alpha, method='pred', memory=None, tau=t, threshold=1., surrogate_scale=5., max_length=int(T)))
            self.parts = nn.ModuleList([NeoNeuron(mk(t), 'ND') for t in self.taus])
        else:
            raise ValueError(f'GroupNeuron kind {kind!r}')

    def forward(self, x):
        xs = torch.split(x, self.G, dim=self.axis)
        if getattr(self, '_capture', False):                          # MODI 2026-10-24: forward_charge through __call__
            parts = [p.forward_charge(c.contiguous()) for p, c in zip(self.parts, xs)]
            self._charge = torch.cat([b for _, b in parts], dim=self.axis)
            return torch.cat([a for a, _ in parts], dim=self.axis)
        return torch.cat([p(c.contiguous()) for p, c in zip(self.parts, xs)], dim=self.axis)

    def forward_charge(self, x):
        """MODI 2026-10-23: (spikes, H - theta) of the spikeDE groups (kind 'lif' / 'flif'), concatenated like forward(); through
        the module call (MODI 2026-10-24) so that hooks on this module and on every group see it."""
        if self.kind == 'sj':
            raise ValueError('charge capture is defined for the spikeDE groups')
        self._capture = True
        try:
            s = self(x)
        finally:
            self._capture = False
        h, self._charge = self._charge, None
        return s, h


def group_gamma(size, taus, family='sj'):
    """BN weight vector [size] for a GroupNeuron: group k gets tau_gain(taus[k], family)."""
    G = size // len(taus)
    return torch.cat([torch.full((G,), tau_gain(t, family)) for t in taus])


class RecurrentPopulationFLIF(PopulationFLIF):
    """Population f-LIF (soma='lif') whose input current at step t gets tanh(g) W_rec s_{t-1} from its own soma spikes;
    g = 0 at init gives exactly PopulationFLIF (the same rhs / integrate / emit calls). neurons.py is untouched."""
    def __init__(self, size, rec_scale=.1, **kwargs):
        super().__init__(size, **kwargs)
        self.w_rec = nn.Linear(size, size, bias=False)
        nn.init.uniform_(self.w_rec.weight, -rec_scale / size ** .5, rec_scale / size ** .5)
        self.w_rec._skip_global_init = True
        self.g = nn.Parameter(torch.zeros(1))

    def forward(self, x, mode=None, oracle_p=None, return_aux=False, analog=False):
        if return_aux or analog:
            raise ValueError('RecurrentPopulationFLIF: plain spike output only')
        T, B, D = x.shape
        self._check_length(T)
        u = x.new_zeros(B, D, self.num_members)
        soma = self.initial_soma(x)
        history = self.new_history()
        gamma = torch.tanh(self.g)
        s_prev = x.new_zeros(B, D)
        spikes = []
        for t in range(T):
            xt = x[t] + gamma * self.w_rec(s_prev)
            F, s = self.rhs(u, xt)
            nxt, _, _ = self.integrate(t, u, F, xt, history, oracle_p)
            out, soma, _ = self.emit(nxt, s, soma)
            spikes.append(out)
            s_prev, u = out, nxt
        return torch.stack(spikes)


CALIB_TAUS = (4., 8., 16., 32.)


def apply_tau_calibration(model, model_name, mixer, comb, taus):
    """Set the BN weights of a soma-less population model from calib/tau_gains_<model>_<mixer>_<comb>.json (calibrate_groups.py,
    MODI 2026-10-22). Only for the calibrated taus 4/8/16/32; a missing table or a grouped BN without an entry raises."""
    import json, os
    if tuple(float(t) for t in taus) != CALIB_TAUS:
        return False
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calib', f'tau_gains_{model_name}_{mixer}_{comb}.json')
    table = json.load(open(path))['gains']                              # FileNotFoundError = fail closed
    mods = dict(model.named_modules())
    for name, mod in mods.items():
        parts = getattr(mod, 'parts', None)
        if parts is not None and len(parts) > 1 and type(mod).__name__ in ('GroupNeuron', 'StreamNeurons'):
            parent, leaf = name.rsplit('.', 1)
            bn_name = parent + '.' + {'emb_lif': 'emb_bn', 'attn_neuron': 'attn_bn'}.get(leaf, 'bn')
            if bn_name not in table:
                raise KeyError(f'{path}: no calibrated gains for {bn_name}')
    with torch.no_grad():
        for bn_name, gains in table.items():
            bn = mods[bn_name]
            G = bn.weight.numel() // len(gains)
            for k, g in enumerate(gains):
                bn.weight[k * G:(k + 1) * G] = float(g)
    return True
