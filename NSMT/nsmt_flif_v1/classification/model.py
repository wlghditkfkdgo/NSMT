import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from spikingjelly.clock_driven.neuron import MultiStepLIFNode, surrogate
from spikingjelly.clock_driven import neuron as sj_neuron, functional as sj_functional

from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg 
from timm.models.layers import trunc_normal_
# from timm.optim.optim_factory import create_optimizer_v2

# from timm.models import create_model
from timm.utils import *

# from encoder import Embedding, Block, TemporalBlock
from layers import SpkEncoder, SpikLinearLayer, SpikLinearMaxLayer, MLP, SSA_rel_scl, MutualCrossAttention
from layers import build_neo_neuron, NeoNeuron, apply_tau_calibration, swap_sj_neurons   # nsmt_flif_v1; swap: MODI 2026-10-29
from layers import DHEmbedding, DHTemporalBlock   # MODI 2026-12-02 (neuron swap, DH-SNN)
from layers import DH_TAU_INITS                      # MODI 2026-12-02 (dhtau)
from positional import tAPE
from token_order import TokenShuffle, permute_tokens, permute_tokens_det   # MODI 2026-10-28 (shuffle-retrain); 2026-11-02 (neo_shuffle)
from utils import random_masking_3D, cyclic_shift_batch_dim1
from einops import rearrange

import math


__all__ = ['mymodel']

def dct_matrix(T: int, device=None, dtype=torch.float32):
    device = device or 'cpu'
    n = torch.arange(T, device=device, dtype=dtype).reshape(1, T)
    k = torch.arange(T, device=device, dtype=dtype).reshape(T, 1)
    C = torch.cos(math.pi * (n + 0.5) * k / T) * math.sqrt(2.0 / T)
    C[0, :] *= 1 / math.sqrt(2.0)
    return C  # (T,T)

def dct_time(x: torch.Tensor, C: torch.Tensor, time_dim: int = 1):
    # (B,T,D) 가정 버전
    if time_dim != 1:
        perm = list(range(x.dim()))
        perm[1], perm[time_dim] = perm[time_dim], perm[1]
        x = x.permute(*perm).contiguous()
        need_inv = (perm != list(range(len(perm))))
    else:
        need_inv = False

    Y = torch.matmul(x.transpose(1, 2).contiguous(), C.t()).transpose(1, 2)

    if need_inv:
        inv = list(range(len(perm)))
        inv[1], inv[time_dim] = inv[time_dim], inv[1]
        Y = Y.permute(*inv).contiguous()
    return Y

def idct_time(xc: torch.Tensor, C: torch.Tensor, time_dim: int = 1):
    if time_dim != 1:
        perm = list(range(xc.dim()))
        perm[1], perm[time_dim] = perm[time_dim], perm[1]
        xc = xc.permute(*perm).contiguous()
        need_inv = (perm != list(range(len(perm))))
    else:
        need_inv = False

    Y = torch.matmul(xc.transpose(1, 2).contiguous(), C).transpose(1, 2)

    if need_inv:
        inv = list(range(len(perm)))
        inv[1], inv[time_dim] = inv[time_dim], inv[1]
        Y = Y.permute(*inv).contiguous()
    return Y

def lowpass_memory(x_bin: torch.Tensor,
                         keep_ratio: float = 0.25,
                         time_dim: int = 1,
                         center: bool = True,
                         rebinarize: bool = False,
                         thresh: float = 0.5):
    """
    x_bin: (B,T,D) 바이너리 스파이크(0/1) 또는 {0,1}로 해석 가능한 텐서
    return: x_lp (연속 또는 재이산화), coeff_lp (저주파만 남긴 DCT 계수)
    """
    x = x_bin.to(dtype=torch.float32)
    T = x.shape[time_dim]
    C = dct_matrix(T, device=x.device, dtype=x.dtype)

    # (선택) 평균 제거: DC가 너무 크면 저역만 남길 때 정보가 평준화됨
    if center:
        mean = x.mean(dim=time_dim, keepdim=True)
        x = x - mean

    # DCT
    Xc = dct_time(x, C, time_dim=time_dim)

    # 저주파 유지
    k = max(1, int(math.ceil(T * keep_ratio)))
    mask = torch.zeros(T, device=x.device, dtype=x.dtype)
    mask[:k] = 1
    shp = [1] * x.dim()
    shp[time_dim] = T
    mask = mask.view(*shp)
    Xc_lp = Xc * mask

    # 역변환
    x_lp = idct_time(Xc_lp, C, time_dim=time_dim)

    # (선택) 평균 복원: 장기 추세를 살리고 싶다면
    if center:
        x_lp = x_lp + mean

    # (선택) 재이산화: 추론용/스파이크 유지가 필요할 때만
    if rebinarize:
        # 주의: 역전파 필요하면 STE 등으로 처리
        x_lp = (x_lp > thresh).to(x.dtype)

    return x_lp, Xc_lp, mask



class Decoder(nn.Module):
    def __init__(self, embed_dim, d_out=None, d_ff=2, tau=2.0, bias=False) -> None:
        super().__init__()
        
        # self.replay = Consolidation(dim=embed_dim, out_seq=True, lif_bias=bias, tau=tau)

        d_ff = embed_dim
        
        d_out = d_out or embed_dim
        
        # self.recon1 = nn.Linear(d_ff, 8, bias=bias)
        # self.recon2 = SpikLinearLayer(8, d_out, lif_bias=bias)
        # self.recon2 = nn.Linear(8, d_out, bias=bias)
        self.recon2 = nn.Linear(d_ff, d_out, bias=bias)
        
    def forward(self, x, tr_mx=None):
        """
        [original] x: N x L x C(embed_dim)
        [MyModel] x: T x B x D
        
        out: reconstructed output -> N x L x c_out
        if expand is True: out's shape becomes [B X L]
        """

        # tr_mx = self.replay(x, tr_mx)
        # x = x * (1. - tr_mx)
        # x = self.dropout(x)
        # x = self.recon2(self.recon1(x))
        T, B, N, D = x.shape
        x = self.recon2(x)
        # x = torch.where(x>0, torch.ones_like(x), torch.ones_like(x) * -1.)
        rec_x = x.reshape(T, B, N, -1)
        
        return rec_x
    
class Embedding(nn.Module):
    def __init__(self, num_patches, pe=False, patch_size=63, stride=2, embed_dim=128, dropout=0, bias=False, tau=2.0,\
                 rpe_kernel_size: int = 3,
                 rpe_depthwise: bool = True,
                 rpe_rebinarize: bool = True,
                 neuron=None, pos_emb=False) -> None:
        super().__init__()
        
        self.num_patches = num_patches
        # self.patch_size = patch_size
        # in_channel = patch_size
        self.rpe_rebinarize = rpe_rebinarize
        self.stride = stride
        self.embed_dim = embed_dim
        self.pe = pe
        
        self.emb_linear = nn.Linear(patch_size, embed_dim, bias=bias)
        # MODI 2026-10-21 (1-B): learned absolute position [1, N, D] added to the real-valued pre-activation (before BN and
        # the neuron); every repetition step receives the same value. pos_emb=False: no module, output unchanged.
        self.pos = None
        if pos_emb:
            self.pos = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.pos, std=.02)
        self.emb_bn = nn.BatchNorm1d(embed_dim)
        # nsmt_flif_v1: `neuron` (NeoNeuron, layout 'DN') replaces the LIF; None keeps the spikingjelly LIF.
        # For encoding_neo the input is [N, B, 1, P], so this neuron runs over the token axis (T = N).
        self.emb_lif = neuron if neuron is not None else MultiStepLIFNode(tau=tau, detach_reset=True, backend='cupy', surrogate_function=surrogate.Sigmoid())
        # positional encoding
        # Residual dropout
        # self.dropout = nn.Dropout(dropout)

    def current(self, x):
        """MODI 2026-11-30 (bidirectional Neocortex, half width): the neuron's input current of forward() -- emb_linear then BN --
        as [T, B, D, N'] (the 'DN' layout the neuron takes), without running the neuron. No position embedding."""
        if self.pos is not None:
            raise NotImplementedError('Embedding.current: no position embedding')
        T, B = x.shape[0], x.shape[1]
        x = self.emb_linear(x.flatten(0, 1))                      # [T*B, N', D]
        x = self.emb_bn(x.transpose(-1, -2).contiguous())         # [T*B, D, N']
        return x.reshape(T, B, self.embed_dim, -1).contiguous()

    def forward(self, x:torch.tensor, pe=True, return_pre=False, extra=None):
        T, B, _,_ = x.shape

        x = self.emb_linear(x.flatten(0, 1))                      # [T*B, N', D]
        if self.pos is not None:                                  # MODI 2026-10-21 (1-B): position of each token
            if x.shape[1] == self.num_patches:                    # hippocampus layout: tokens on dim 1 (T = repetitions)
                x = x + self.pos
            elif x.shape[1] == 1 and T == self.num_patches:       # token-axis layout (Neo-mixer / neocortex): tokens on dim 0
                x = (x.reshape(T, B, 1, -1) + self.pos.reshape(T, 1, 1, -1)).reshape(T * B, 1, -1)
            else:
                raise RuntimeError(f'pos_emb: cannot place {tuple(self.pos.shape)} on {tuple(x.shape)} (T={T})')
        x = self.emb_bn(x.transpose(-1, -2).contiguous())
        x = x.reshape(T, B, self.embed_dim, -1).contiguous() # [T B N D]
        x = x.flatten(3).contiguous() # [T B D N] 
        self.org_x = x.clone().detach().transpose(-1, -2).contiguous()
        # MODI 2026-11-08 (membrane shortcut): return_pre also returns the neuron's input current (the BN output, graph kept), [T B N D]
        pre = x.transpose(-1, -2).contiguous() if return_pre else None
        # MODI 2026-11-21 (4-2 coupling placement): extra = an input current [1 or T, B, D, N] added to the BN output in front of
        # the neuron (myModel.hippo_encoding, --neo_current); None = unchanged. Not with return_pre (membrane shortcut).
        if extra is not None:
            if return_pre:
                raise NotImplementedError('extra input current: not with return_pre')
            x = x.reshape(T, B, self.embed_dim, -1) + extra


        x = self.emb_lif(x.reshape(T, B, self.embed_dim, -1).contiguous())
        x = x.transpose(-1, -2).contiguous()  # [T B N D]

        return (x, pre) if return_pre else x


def band_split(x, n_bands=4, time_dim=-1):
    """MODI 2026-11-13 (frequency bands, user request 11-13): split x along time into n_bands signals by DCT coefficient
    range, halving the frequency range each time (n_bands = 4, n coefficients: [0, n/8), [n/8, n/4), [n/4, n/2), [n/2, n);
    ceil at the edges). Band 0 holds the lowest frequencies (and the mean). The bands add up to x (the DCT is orthonormal).
    Returns [n_bands, *x.shape]."""
    x = x.to(torch.float32)
    time_dim = time_dim % x.dim()
    n = x.shape[time_dim]
    if n < 2 ** (n_bands - 1):
        raise ValueError(f'band_split: {n} samples are too few for {n_bands} bands')
    C = dct_matrix(n, device=x.device, dtype=torch.float64).to(x.dtype)   # built in float64: the float32 table is only orthonormal to ~1e-5
    Xc = dct_time(x, C, time_dim=time_dim)
    edges = [0] + [int(math.ceil(n / 2 ** (n_bands - 1 - i))) for i in range(n_bands - 1)] + [n]
    out = []
    for i in range(n_bands):
        mask = torch.zeros(n, device=x.device, dtype=x.dtype)
        mask[edges[i]:edges[i + 1]] = 1
        shp = [1] * x.dim(); shp[time_dim] = n
        out.append(idct_time(Xc * mask.view(*shp), C, time_dim=time_dim))
    return torch.stack(out)


def band_edges(n, n_bands=4):
    """[0, ceil(n / 2^(n_bands-1)), ..., ceil(n / 2), n]: the edges band_split uses on n DCT coefficients, reused on n STFT bins."""
    return [0] + [int(math.ceil(n / 2 ** (n_bands - 1 - i))) for i in range(n_bands - 1)] + [n]


def stft_member_order(taus):
    """Member that reads STFT band i, for i = 0 (lowest) ... K - 1: members sorted by decreasing time constant; equal time
    constants keep the member order (Python's sort is stable), so with equal taus member i reads band i."""
    t = [float(v) for v in taus]
    return sorted(range(len(t)), key=lambda k: -t[k])


def stft_band_dims(patch_size, n_bands=4):
    """Number of real values per band of stft_bands for one channel (they add up to patch_size when it is even)."""
    nb = patch_size // 2 + 1
    e = band_edges(nb, n_bands)
    return [sum(1 if (k == 0 or (patch_size % 2 == 0 and k == patch_size // 2)) else 2 for k in range(e[i], e[i + 1])) for i in range(n_bands)]


def stft_bands(xp, patch_size, stride, n_bands=4):
    """MODI 2026-11-13 (STFT test, user request 11-13): short-time Fourier transform whose frames are the model's patches.
    xp [B, C, L'] (already padded) -> frames = xp.unfold(patch_size, stride) (frame n = the samples of token n), periodic Hann window,
    real FFT with orthonormal scaling -> patch_size // 2 + 1 bins per frame. The bins are grouped into n_bands frequency ranges
    (band_edges; band 0 = the lowest bins, including bin 0). A band's values are the real parts of its bins followed by their
    imaginary parts; the imaginary parts of bin 0 and of the Nyquist bin are always 0 and left out.
    Returns a list of n_bands tensors [N, B, 1, C * dim_i] (token axis first, channel-major)."""
    B, C, _ = xp.shape
    fr = xp.to(torch.float32).unfold(dimension=-1, size=patch_size, step=stride)        # [B, C, N, P]
    win = torch.hann_window(patch_size, periodic=True, device=fr.device, dtype=fr.dtype)
    X = torch.fft.rfft(fr * win, dim=-1, norm='ortho')                               # [B, C, N, P // 2 + 1]
    nb = X.shape[-1]
    e = band_edges(nb, n_bands)
    out = []
    for i in range(n_bands):
        ks = list(range(e[i], e[i + 1]))
        im = [k for k in ks if not (k == 0 or (patch_size % 2 == 0 and k == patch_size // 2))]
        v = torch.cat([X[..., ks].real, X[..., im].imag], dim=-1)                    # [B, C, N, dim_i]
        out.append(v.permute(2, 0, 1, 3).reshape(v.shape[2], B, 1, C * v.shape[-1]).contiguous())
    return out


class BandEmbedding(nn.Module):
    """MODI 2026-11-13 (frequency bands): Neocortex embedding whose population neuron receives one current per member.
    x [N, B, 1, P, K] (token axis first; slot k = the signal meant for member k) -> K Linear(P -> D) without sharing ->
    BatchNorm over the D * K (unit, member) channels -> the population neuron with currents [N, B, 1, D, K].
    Returns the soma spikes [N, B, 1, D] (and the member currents [N, B, 1, D, K] with return_pre, graph kept)."""
    def __init__(self, patch_size, embed_dim, n_members, neuron, bias=False, in_dims=None):
        super().__init__()
        self.embed_dim, self.n_members = embed_dim, n_members
        # MODI 2026-11-13 (STFT test): in_dims = input size of each member's Linear (the STFT bands have different sizes); the
        # input is then a list of n_members tensors [N, B, 1, in_dims[k]]. None = patch_size for every member (unchanged).
        self.in_dims = [patch_size] * n_members if in_dims is None else [int(d) for d in in_dims]
        if len(self.in_dims) != n_members:
            raise ValueError(f'BandEmbedding: {len(self.in_dims)} input sizes for {n_members} members')
        self.emb_linear = nn.ModuleList([nn.Linear(d, embed_dim, bias=bias) for d in self.in_dims])
        self.emb_bn = nn.BatchNorm1d(embed_dim * n_members)
        self.emb_lif = neuron                                         # NeoNeuron around a PopulationFLIF with a soma

    def forward(self, x, pe=True, return_pre=False):
        if isinstance(x, (list, tuple)):                              # MODI 2026-11-13: one tensor per member [T, B, N', in_dims[k]]
            xs = list(x)
        else:
            xs = [x[..., k] for k in range(x.shape[-1])]
        K = len(xs)
        if K != self.n_members or any(xs[k].shape[-1] != self.in_dims[k] for k in range(K)):
            raise ValueError(f'BandEmbedding built for {self.n_members} members of sizes {self.in_dims}, got {[tuple(z.shape) for z in xs]}')
        T, B, N1 = xs[0].shape[:3]
        cur = torch.stack([self.emb_linear[k](xs[k]) for k in range(K)], dim=-1)            # [T, B, N', D, K]
        cur = self.emb_bn(cur.reshape(T * B * N1, self.embed_dim * K)).reshape(T, B, N1, self.embed_dim, K)
        s = self.emb_lif(cur)                                         # [T, B, N', D] (NeoNeuron.forward_branches)
        return (s, cur) if return_pre else s


class HighFreqAmp(nn.Module):
    def __init__(self, dim, tau=2.0, bias=False):
        super().__init__()
        self.down1 = SpikLinearMaxLayer(dim, dim, kernel_size=2, tau=tau, lif_bias=bias) #[D//8]
        self.down2 = SpikLinearMaxLayer(dim // 2, dim // 2, kernel_size=2, tau=tau, lif_bias=bias) #[D//4]
        self.down3 = SpikLinearMaxLayer(dim // 4, dim // 4, kernel_size=2, tau=tau, lif_bias=bias) #[D//2]
        self.skip = SpikLinearLayer(dim, dim, tau=tau, lif_bias=bias)
       
        self.up1 = SpikLinearLayer(dim//8, dim, tau=tau, lif_bias=bias) #[D//1]self.max1 = SpikLinearLayer(dim, dim, tau=tau, lif_bias=bias) #[D//8]
        # self.up2 = SpikLinearLayer(dim//4, dim, tau=tau, lif_bias=bias) #[D//4]
        # self.up3 = SpikLinearLayer(dim//2, dim, tau=tau, lif_bias=bias) #[D//2]

        # self.agg = SpikLinearLayer(dim // 8 + dim // 4 + dim // 2 + dim, dim, tau=tau, lif_bias=bias)
        # self.agg = SpikLinearLayer(dim * 3, dim, tau=tau, lif_bias=bias)

        
    def forward(self, x):
        x_skip = self.skip(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)

        return x_skip * self.up1(x)

        # return self.agg(torch.cat([x1, x2, x3], dim=-1))
        # return x1 * x2 * x3
    

class Block(nn.Module):
    def __init__(self, T, dim, seq_len, num_heads, mlp_ratios=2., max_ratio=2, qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.1,
                drop_path=0.1, norm_layer=nn.LayerNorm, sr_ratio=1, lif_bias=False, tau=2.0, attn=False,
                time_num_layers=1, patch_size=16, ssa=False, xattn=False, ssa_pe=True, attn_bn=False, xattn_mode='replace',
                attn_score='dot'):
        super().__init__()
        
        topk_ratio = None
        self.use_ssa = bool(ssa)                         # stage 9 Hippo-only: Spikformer-style token self-attention (N x N)
        self.use_xattn = bool(xattn)                     # MODI 2026-10-21 (1-C): token cross-attention, q = hippocampus, k/v = neocortex
        
        # self.high_freq = HighFreqAmp(dim) if not attn else SSA_rel_scl(dim=dim, seq_len=seq_len, num_heads=num_heads, pe=True, lif_bias=lif_bias, tau=tau, drop=attn_drop)
        if self.use_ssa or self.use_xattn:
            self.ssa = SSA_rel_scl(dim=dim, seq_len=seq_len, num_heads=num_heads, pe=bool(ssa_pe), lif_bias=lif_bias, tau=tau, drop=attn_drop,
                                   attn_bn=bool(attn_bn),              # MODI 2026-10-21: BN before the attention neuron (spk_ssa_abn)
                                   kv_cat=(self.use_xattn and xattn_mode == 'cat'),   # MODI 2026-10-26 (B): own + neocortex keys / values
                                   q_from_kv=(self.use_xattn and xattn_mode == 'query'),   # MODI 2026-10-30: queries from the neocortex
                                   score=attn_score)                   # MODI 2026-11-18: dot | xnor_log (coupling attention test)
        else:
            self.mca = MutualCrossAttention(dim=dim, out_seq=False, lif_bias=lif_bias, num_heads=num_heads, tau=tau, drop=drop)
        mlp_hidden_dim = int(dim * mlp_ratios)
        mlp_input_dim = dim
        self.mlp = MLP(in_features=mlp_input_dim, hidden_features=mlp_hidden_dim, out_features=dim, drop=drop, lif_bias=lif_bias, tau=tau)
        self.dropout2 = nn.Dropout(0.1)
        self.dropout3 = nn.Dropout(0.1)
        self.shuffle_replay = False

    def forward(self, x: torch.Tensor, mx=None, self_kv=False, u=None):
        T, B, N, D = x.shape
        # MODI 2026-11-08 (membrane shortcut): with the stream u (real-valued, [T B N D]) the block returns (spikes, u) and replaces the
        # IAND x (1 - f(x)) by u <- u + BN(W_proj a); s = LIF_proj(u); u <- u + BN(W_fc2 h); s = LIF_fc2(u) (same modules, no new ones)
        if u is not None and not (self.use_ssa or self.use_xattn):
            raise NotImplementedError('membrane shortcut: hippo_ssa / hippo_xattn blocks only')

        if self.use_ssa:                                # stage 9: x = x (1 - SSA(x)); same IAND structure as the other blocks
            if u is not None:
                u, x = self.ssa(x, ms_u=u)
                u, x = self.mlp(x, ms_u=u)
                return x, u
            x = x * (1. - self.ssa(x))
            x = x * (1. - self.mlp(x))
            return x

        if self.use_xattn and getattr(self, 'no_attn', False):   # MODI 2026-11-21 (4-2 (나), --hippo_attn 0): no attention sub-block;
            if u is not None:                           # every token alone through the MLP (the Neocortex reaches the hippocampus
                raise NotImplementedError('hippo_attn 0: not with the membrane shortcut')   # through its embedding current)
            x = x * (1. - self.mlp(x))
            return x

        if self.use_xattn:                              # MODI 2026-10-21 (1-C): hippocampus T_h repeats attend over the N neocortex tokens
            g = getattr(self, 'neo_grad', 0.5)          # MODI 2026-10-26: task-gradient share to the neocortex (default 0.5)
            mx = (g * mx + (1 - g) * mx.detach())       # same gradient share as the memory-replay path
            if mx.shape[2] not in (1, x.shape[0]):      # MODI 2026-10-23: K neocortex streams must equal the T_h hippocampus steps
                raise ValueError(f'{mx.shape[2]} neocortex streams for {x.shape[0]} hippocampus steps')
            if getattr(self, 'stream_rev', False):      # MODI 2026-10-24: order control, stream K-1-t -> step t
                mx = mx.flip(2)
            kv = mx.transpose(0, 2).expand(x.shape[0], -1, -1, -1).contiguous()   # [N, B, 1, D] -> [T_h, B, N, D]; [N, B, K, D] -> [K, B, N, D]
            if u is not None:                           # MODI 2026-11-08 (membrane shortcut)
                u, x = self.ssa(x, kv=kv, ms_u=u)
                u, x = self.mlp(x, ms_u=u)
                return x, u
            x = x * (1. - self.ssa(x, kv=kv))
            x = x * (1. - self.mlp(x))
            return x

        if self_kv:                                     # nsmt_flif_v1 hippo_only (MODI decision 7): key/value = hippocampus
            x = x * (1. - self.mca(x, x))
            x = x * (1. - self.mlp(x))
            return x

        if mx is None:                                  # no_neo ablation: skip Memory-Replay fusion
            x = x * (1. - self.mlp(x))
            return x

        if (not self.training) and self.shuffle_replay and mx is not None and B > 1:
            mx = cyclic_shift_batch_dim1(mx)

        g = getattr(self, 'neo_grad', 0.5)              # MODI 2026-10-26 (default 0.5 = the ECG code)
        mx = (g * mx + (1 - g) * mx.detach()) # [1 B N D]
        mx = mx.transpose(0, 2).contiguous() * x

        x = x * (1. - self.mca(x, mx))
        x = x * (1. - self.mlp(x))
        
        return x
  
class RecurrentNeoLayer(nn.Module):
    """Zipser 1993 re-entrant recurrent spiking memory (ported from forecasting/ours.py).
    V(t+1)=decay*V(t)+W_in*in(t)+W_rec*s(t-1); W_rec feedback -> self-sustaining attractor (long-term hold)."""
    def __init__(self, dim, tau=2.0, bias=False, rec_scale=0.1, rec_gate=False):
        super().__init__()
        self.dim = dim
        self.w_in  = nn.Linear(dim, dim, bias=bias)
        self.w_rec = nn.Linear(dim, dim, bias=bias)
        nn.init.uniform_(self.w_rec.weight, -rec_scale / dim**0.5, rec_scale / dim**0.5)
        self.w_rec._skip_global_init = True   # review 6.3: preserve small W_rec init from model-wide re-init
        self.bn    = nn.BatchNorm1d(dim)
        self.lif   = sj_neuron.LIFNode(tau=tau, detach_reset=True, surrogate_function=surrogate.Sigmoid())
        # learnable recurrence gate g (init 0): pre = w_in + g*w_rec. g=0 => stable feedforward (=off baseline);
        # training grows g only if recurrence helps -> recurrent neo becomes a SAFE superset of feedforward.
        self.rec_gate = rec_gate
        if rec_gate:
            self.g = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        sj_functional.reset_net(self.lif)
        T, B, N, D = x.shape
        s = torch.zeros(B, N, D, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            rec = (self.g * self.w_rec(s)) if self.rec_gate else self.w_rec(s)
            pre = self.w_in(x[t]) + rec
            pre = self.bn(pre.reshape(-1, D)).reshape(B, N, D)
            s = self.lif(pre)
            outs.append(s)
        return torch.stack(outs, dim=0)


class NeoLayer(nn.Module):
    """Exact-passive superset Neocortex layer (review 8.1). Passive and active share the SAME
    preactivation (BN over the full T sequence) + single-step LIF loop. Active adds a ZERO-INIT
    gated recurrent residual pre_t = u_t + tanh(g)*W_rec s_{t-1}, g init 0 -> gamma 0 -> at init
    (and always for passive) active == passive EXACTLY. On MIT-BIH the gate can learn back to 0,
    recovering passive-level F1 (test of the 'self-gating fixes classification collapse' claim)."""
    def __init__(self, dim, tau=2.0, bias=False, recurrent=False, rec_scale=0.1, neuron=None):
        super().__init__()
        self.dim = dim
        self.recurrent = recurrent
        self.w_in = nn.Linear(dim, dim, bias=bias)
        self.bn   = nn.BatchNorm1d(dim)
        # nsmt_flif_v1: `neuron` (NeoNeuron, layout 'ND', spikeDE LIF / f-LIF) replaces the single-step LIF loop;
        # it integrates the same BN'd pre-activation u over the token axis T. Passive layers only.
        if neuron is not None and recurrent:
            raise ValueError('a spikeDE neocortex neuron is implemented for the passive NeoLayer only')
        self.spikede = neuron is not None
        self.lif  = neuron if neuron is not None else sj_neuron.LIFNode(tau=tau, detach_reset=True, surrogate_function=surrogate.Sigmoid())
        if recurrent:
            self.w_rec = nn.Linear(dim, dim, bias=bias)
            nn.init.uniform_(self.w_rec.weight, -rec_scale / dim**0.5, rec_scale / dim**0.5)
            self.w_rec._skip_global_init = True
            self.g = nn.Parameter(torch.zeros(1))            # zero-init gate -> exact passive at start
        self.store_v_seq = False
        self.v_seq = None

    def forward_charge(self, x):                             # MODI 2026-10-23: (spikes, H - theta), spikeDE neurons only
        if not self.spikede:
            raise ValueError('charge capture needs a spikeDE neocortex neuron')
        T, B, N, D = x.shape
        u = self.bn(self.w_in(x).reshape(-1, D)).reshape(T, B, N, D)
        return self.lif.forward_charge(u)

    def forward_ms(self, x, u, mem=False):                   # MODI 2026-11-08 (Neocortex membrane shortcut)
        """u <- u + BN(W x); this layer's neuron fires on the stream u instead of BN(W x) alone. Returns (u, spikes)."""
        if not self.spikede or self.recurrent:
            raise ValueError('the Neocortex membrane shortcut needs a spikeDE neuron in a passive NeoLayer')
        T, B, N, D = x.shape
        cur = self.bn(self.w_in(x).reshape(-1, D)).reshape(T, B, N, D)
        if u.ndim == 5:                                      # MODI 2026-11-13 (frequency bands): one stream per member [T, B, N, D, K];
            u = u + cur.unsqueeze(-1)                        # every member's stream receives this layer's current
            return u, self.lif(u)                            # NeoNeuron.forward_branches
        u = u + cur
        if mem:                                              # MODI 2026-11-27 (--neo_readout mem): also the soma membrane before reset
            self.lif._want_mem = True
            if mem == 'post':                                # MODI 2026-12-13 (--neo_readout memr): the soma membrane after its reset
                self.lif._want_mem_mode = 'analog'
            elif mem == 'members':                           # MODI 2026-12-21 (MQ-m, --neo_mtq member): unit d's branch k(d) state
                self.lif._want_mem_mode = 'members_blk'
            elif mem == 'pre_members':                       # MODI 2026-12-23 (qa31, --neo_qform branch_*): [soma membrane before
                self.lif._want_mem_mode = 'pre_members'      # reset ; the K branch states, branch-major] (1 + K) D wide
            s = self.lif(u)
            return u, s, self.lif._mem_out
        return u, self.lif(u)

    def forward(self, x):                                    # x: [T, B, N, D]
        T, B, N, D = x.shape
        u = self.bn(self.w_in(x).reshape(-1, D)).reshape(T, B, N, D)
        if self.spikede:                                 # nsmt_flif_v1: whole sequence at once (state kept inside)
            return self.lif(u)
        sj_functional.reset_net(self.lif)
        gamma = torch.tanh(self.g) if self.recurrent else None
        s = torch.zeros(B, N, D, device=x.device, dtype=x.dtype)
        outs, vs = [], []
        for t in range(T):
            pre = u[t]
            if self.recurrent:
                pre = pre + gamma * self.w_rec(s)
            s = self.lif(pre)
            outs.append(s)
            if self.store_v_seq:
                vs.append(self.lif.v)
        if self.store_v_seq:
            self.v_seq = torch.stack(vs, 0)
        return torch.stack(outs, dim=0)


class TailStatBN(nn.BatchNorm1d):
    """MODI 2026-12-15 (qa17 / E18, Neocortex prefix): BatchNorm1d whose training statistics come from the recent tokens only.
    tail = (T, t0) while a prefix sequence runs (set by myModel.neo_prefix_forward): the input's leading dimension is token-major
    (T tokens x M rows); in training the batch mean / biased variance of tokens t0 .. T-1 normalise every token (the running statistics
    are updated from those tokens only, as plain BatchNorm1d would on them alone), so the prefix never enters the statistics. In
    evaluation (running statistics, element-wise) and with tail None it is plain BatchNorm1d. Same parameters, buffers and state_dict
    keys as nn.BatchNorm1d; syops counts it with the BatchNorm hook (train_forecast.final_test)."""
    tail = None

    def forward(self, x):
        if self.tail is None or not self.training:
            return super().forward(x)
        T, t0 = self.tail
        if not (0 < t0 < T) or x.shape[0] % T:
            raise RuntimeError(f'TailStatBN: tail {self.tail} does not fit an input of {tuple(x.shape)}')
        rest = tuple(x.shape[1:])
        xs = x.reshape(T, x.shape[0] // T, *rest)
        rec = xs[t0:].reshape(-1, *rest)
        y_rec = super().forward(rec)                                   # batch statistics of the recent tokens; running stats updated
        dims = [0] + list(range(2, rec.dim()))
        mean = rec.mean(dims, keepdim=True)
        var = rec.var(dims, unbiased=False, keepdim=True)
        shp = [1, -1] + [1] * (rec.dim() - 2)
        pre = xs[:t0].reshape(-1, *rest)
        y_pre = (pre - mean) / torch.sqrt(var + self.eps)
        if self.affine:
            y_pre = y_pre * self.weight.view(shp) + self.bias.view(shp)
        return torch.cat([y_pre.reshape(t0, -1, *rest), y_rec.reshape(T - t0, -1, *rest)], 0).reshape(x.shape)


class TemporalBlock(nn.Module):
    def __init__(self, T, num_layers=2, patch_size=[16, 32], embed_dim=[64, 128, 256], ratio=2, lif_bias=False, tau=2.0, num_heads=8, mutual=False, topk:int | None=None, topk_temperature:float = 1.0, recurrent=False, rec_gate=False, exact=True,
                 neuron_fn=None):
        super().__init__()
        
        # self.T = T  # time step

        self.patch_size = patch_size
        self.T = T
        self.num_layers = int(num_layers)
        # hidden_dim = int(num_layers*embed_dim)

        # if (T < 11) and (embed_dim > 24):
        #     hidden_dim = 32
        # elif (11 < T < 40) or (embed_dim < 24):
        #     hidden_dim = 64
        # else:
        #     hidden_dim = 128
        # dpr = [x.item() for x in torch.linspace(0, 0.1, num_layers)]  # stochastic depth decay rule
        
        # self.in_layer = 
        self.exact = exact
        if neuron_fn is not None and (not exact or recurrent):          # nsmt_flif_v1
            raise ValueError('spikeDE neocortex neurons need the exact passive NeoLayer (no --neo_legacy / --neo_recurrent)')
        if exact:
            self.Mem = nn.ModuleList([NeoLayer(embed_dim, tau=tau, bias=lif_bias, recurrent=recurrent,
                                               neuron=(neuron_fn() if neuron_fn is not None else None))   # nsmt_flif_v1
                                      for l in range(int(num_layers))])
        elif recurrent:
            self.Mem = nn.ModuleList([RecurrentNeoLayer(embed_dim, tau=tau, bias=lif_bias, rec_gate=rec_gate) for l in range(int(num_layers))])
        else:
            self.Mem = nn.ModuleList(
                [SpikLinearLayer(embed_dim, embed_dim, lif_bias=lif_bias, tau=tau)
                for l in range(int(num_layers))])
        # self.Mem = SpikLinearLayer(hidden_dim, embed_dim, lif_bias=lif_bias, tau=tau, spk='lif')
        # self.mem = nn.parameter.Parameter(torch.randn((1, 1, hidden_dim, embed_dim)))
        # self.memory = MemoryBank(hidden_dim, embed_dim)
        # self.dropout = nn.ModuleList(
        #     [nn.Dropout(dpr[l])
        #      for l in range(num_layers)]
        # )
        # self.out_bn = nn.BatchNorm1d(embed_dim)
        # self.bias = nn.Linear(embed_dim, embed_dim, bias=lif_bias)
        # self.out = SpikLinearLayer(embed_dim, embed_dim, lif_bias=lif_bias, tau=tau, spk='lif')
        # self.out = MultiStepLIFNode(tau=2.0, backend='cupy', surrogate_function=surrogate.Sigmoid())


    def forward(self, x, org_data=None, u0=None, readout='spike'):
        T, B, N, D = x.shape
        if u0 is not None:                               # MODI 2026-11-08 (Neocortex membrane shortcut): the stream starts at the
            u = u0                                       # embedding neuron's input current; layer i: u <- u + BN_i(W_i s), s = n_i(u)
            for i in range(self.num_layers):
                if readout in ('mem', 'memd', 'memr') and i == self.num_layers - 1:   # MODI 2026-11-27: the last layer's soma membrane before reset
                    mq = 'members' if (readout == 'memd' and getattr(self, '_mtq', 'none') == 'member') else True   # MODI 2026-12-21 (MQ-m)
                    if readout == 'memd' and getattr(self, '_qform_branch', False):   # MODI 2026-12-23 (qa31): [soma pre ; K branches]
                        mq = 'pre_members'
                    u, x, m = self.Mem[i].forward_ms(x, u, mem=('post' if readout == 'memr' else mq))   # MODI 2026-12-13: memr = after reset
                    if getattr(self, '_keep_spk', False):        # MODI 2026-12-11 (idea B, neo_kd_w > 0): the last layer's spikes
                        self._last_spk = x                       # (unused by the memd query) feed myModel.neo_kd_dec
                    return m
                if readout == 'spkd' and i == self.num_layers - 1:   # MODI 2026-12-13 (--neo_readout spkd): the last layer's soma spikes
                    u, x = self.Mem[i].forward_ms(x, u)          # (0 / 1) are the query source, through q_bn only (as memd)
                    if getattr(self, '_keep_spk', False):
                        self._last_spk = x
                    return x
                u, x = self.Mem[i].forward_ms(x, u)
            return x
        if readout != 'spike':
            raise ValueError("neo_readout mem needs the Neocortex membrane shortcut (--neo_res ms)")
        # x_in = x
        # x = self.out_layer(x)
        # x = self.memory(x)
        # x = self.out_bn(x.flatten(0, 1).transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous()
        # x = x.view(T, B, -1, D).contiguous()
        # x = self.out(x)
        # x_in = x.transpose(0, 2).contiguous()
        for i in range(self.num_layers):
            x = self.Mem[i](x)
        # x = x + self.bias(x)
        # x = self.out(x)

        return x



class myModel(nn.Module):
    def __init__(self, gating=['original', 'ablation'], 
                 train_mode=['pretraining', 'training', 'testing', 'visual'], 
                 seq_len=187,
                data_patch_size=63, 
                num_classes=2, 
                time_num_layers=2,
                embed_dim=[64, 128, 256], 
                num_heads=[1, 2, 4], 
                mlp_ratios=1, 
                qkv_bias=False, 
                qk_scale=None,
                drop_rate=0.1, 
                attn_drop_rate=0., 
                drop_path_rate=0., 
                norm_layer=nn.LayerNorm,
                depths=[6, 8, 6], 
                sr_ratios=[8, 4, 2], 
                T = 4, 
                num_channels=3,
                data_patching_stride=2, 
                padding_patches=None, 
                lif_bias=False, 
                tau=2.0, 
                spk_encoding=False,
                attn=['SSA', 'MSSA'],
                keep_ratio=0.25,
                pretrained=False, pretrained_cfg=None, pretrained_cfg_overlay=None,
                **kwargs,
                ):
        super().__init__()
        
        self.train_mode = train_mode
        self.gating = gating
        self.keep_ratio = keep_ratio
        
        # self.T = T  # time step
        self.spk_encoding = spk_encoding
        self.patch_size = data_patch_size
        self.stride = data_patch_size // 2
        self.num_channels = num_channels
        
        _ps = int(kwargs.get('token_step', 0) or 0)
        _tp = int(kwargs.get('token_pad', 0) or 0)    # MODI 2026-11-29 (patch x stride grid): 1 = pad one token step at the end
        _lp = int(kwargs.get('token_lpad', 0) or 0)   # MODI 2026-12-13 (item 6): left replication pad (wider context, same token end points)
        if _tp and _ps <= 0:
            raise ValueError('token_pad needs token_step > 0 (the default path already pads one stride)')
        if _lp < 0 or (_lp and not (_ps > 0 and _tp and _lp < data_patch_size)):
            raise ValueError('token_lpad: 0 <= lpad < patch_size, with token_step > 0 and token_pad 1')
        if _ps > 0:                                   # MODI 2026-11-26 (Sleep-EDF, (나)): token step = token_step, no end padding
            self.stride = _ps                         # (patch 1 + stride 1 on [B, C, L] = one token per time step, here one per epoch)
            self.num_patches = int((seq_len - data_patch_size) / (self.stride) + 1)
            self.padding_patch_layer = nn.Identity()
            if _tp:                                   # MODI 2026-11-29: as the default path, with this step (PatchTST-style end padding)
                self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
                self.num_patches = self.num_patches + 1
            if _lp:                                   # MODI 2026-12-13: + lpad samples on the left (replication of the first sample)
                self.num_patches = int((seq_len + _lp - data_patch_size) / (self.stride) + 1) + 1
                self.padding_patch_layer = nn.ReplicationPad1d((_lp, self.stride))
        else:                                         # default (unchanged): stride = patch // 2, replication pad of one stride
            self.num_patches = int((seq_len - data_patch_size) / (self.stride) + 1)
            self.padding_patch_layer = nn.ReplicationPad1d((0, self.stride))
            self.num_patches = self.num_patches + 1
        self.token_lpad = _lp
        self.T = self.num_patches
        # stage 9: multichannel tokens (a token = P time steps x C channels, flattened) and a Spikformer-style Hippo-only
        # with its own number of repetitions T_h (SSA does not need T = N). Defaults keep the ECG model unchanged.
        self.in_channels = int(kwargs.get('in_channels', 1) or 1)
        self.tok_dim = self.patch_size * self.in_channels
        self.hippo_ssa = bool(kwargs.get('hippo_ssa', False))
        # MODI 2026-10-21: hippo_xattn (1-C) = hippocampus with its own T_h and token cross-attention over the neocortex tokens;
        # pos_emb (1-B) = learned absolute position in the hippocampus embedding; ssa_pe (1-B) = relative bias in SSA / xattn
        self.hippo_xattn = bool(kwargs.get('hippo_xattn', False))
        self.pos_emb = bool(kwargs.get('pos_emb', False))
        self.ssa_pe = bool(int(kwargs.get('ssa_pe', 1)))
        self.attn_bn = bool(kwargs.get('attn_bn', False))
        self.attn_score = str(kwargs.get('attn_score', 'dot'))           # MODI 2026-11-18 (coupling attention test): dot | xnor_log
        if self.hippo_xattn and self.hippo_ssa:
            raise ValueError('choose one of hippo_ssa and hippo_xattn')
        if self.attn_score != 'dot' and not (self.hippo_ssa or self.hippo_xattn):   # MODI 2026-11-18
            raise ValueError('attn_score xnor_log needs hippo_ssa or hippo_xattn')
        self.T_h = int(kwargs.get('hippo_T', 0) or 0) or self.T
        if self.T_h != self.T and not (self.hippo_ssa or self.hippo_xattn):
            raise ValueError('hippo_T != number of tokens is only allowed with hippo_ssa / hippo_xattn (the memory-replay cross-attention needs T = N)')
        # MODI 2026-10-26 (B): hippo_xattn_mode 'cat' = the hippocampus keeps its own keys / values (Spikformer-style self-attention)
        # and the neocortex tokens add a second key / value pair; neo_grad = task-gradient share to the neocortex through the
        # cross-attention / memory replay (0.5 = the ECG code); neo_memoryless = every token runs through the neocortex as its own
        # 1-step sequence (no state crosses tokens; the control for the T = N memory)
        self.hippo_xattn_mode = str(kwargs.get('hippo_xattn_mode', 'replace'))
        self.neo_grad = float(kwargs.get('neo_grad', 0.5))
        self.neo_memoryless = bool(kwargs.get('neo_memoryless', False))
        if self.hippo_xattn_mode not in ('replace', 'cat', 'query') or (self.hippo_xattn_mode in ('cat', 'query') and not self.hippo_xattn):
            raise ValueError("hippo_xattn_mode in {replace, cat, query}; cat / query need hippo_xattn")   # MODI 2026-10-30: + query
        if not 0. <= self.neo_grad <= 1.:
            raise ValueError('neo_grad must be in [0, 1]')

        # sine spike-encoding: roll the Hippocampus patch sequence per spiking step T with a
        # raised-cosine causal shift schedule (APE-like, ported from forecasting ours_roll).
        self.roll_mode = str(kwargs.get('roll_mode', 'none'))   # 'none'(repeat) | 'sine' | 'rand'
        self.neo_tau = float(kwargs.get('neo_tau', tau))            # P0/P1: Neo memory time-constant
        self.neo_recurrent = bool(kwargs.get('neo_recurrent', False))  # P1: re-entrant recurrent Neo (Zipser attractor)
        self.neo_rec_gate = bool(kwargs.get('neo_rec_gate', False))  # learnable recurrence gate (init 0): stable superset
        self.neo_exact = bool(kwargs.get('neo_exact', True))           # review 8.1: exact-passive superset NeoLayer
        self.no_neo = bool(kwargs.get('no_neo', False))             # ablation: Hippocampus only (no Neocortex / Memory Replay / low-pass aux)
        # nsmt_flif_v1: neocortex-path neuron replacement. 'both' = encoding_neo LIF + time_block LIFs, 'mlp' = time_block only;
        # both run over the token axis (T = N). The hippocampus path keeps the spikingjelly LIF in every condition.
        neo_neuron = str(kwargs.get('neo_neuron', 'sj_lif')); neo_where = str(kwargs.get('neo_where', 'both'))
        self.hippo_only = bool(kwargs.get('hippo_only', False))     # MODI decision 7: no neocortex, MCA key/value = hippocampus
        # stage 6: bidirectional neocortex -- a second embedding + time_block run over the REVERSED token axis; the two
        # spike outputs are fused by OR (max) after flipping the reverse one back, so the fused output stays 0/1
        self.neo_bidir = bool(kwargs.get('neo_bidir', False))
        # MODI 2026-11-30 (user decision 11-30, MUX-free bidirectional Neocortex with the membrane readout): neo_bidir_merge = how the
        # last-layer soma membranes of the forward (m_f) and reverse (m_b, flipped back) Neocortex are merged into the query input
        # (then q_bn as before): mean (m_f + m_b) / 2, sum m_f + m_b, bnsum BN_f(m_f) + BN_b(m_b), half = [m_f; m_b] with each
        # direction D/2 wide (no projection), gate g * m_f + (1 - g) * m_b, g = sigmoid(a * m_f + b * m_b + c) per channel (a = b =
        # c = 0 at init: the mean). The reverse direction shares encoding_neo's input projection (emb_linear + BN) and has its own
        # embedding neuron and Neocortex layers. 'none' (default) = unchanged. neo_learn_tau: every Neocortex neuron (embedding
        # neuron and layers, both directions) learns its time constants per unit (and member; the soma's tau_s per unit), tau = 1 +
        # exp(rho) (neurons.LIFNeuron.enable_learnable_tau); 0 (default) = the fixed values, unchanged.
        self.neo_bidir_merge = str(kwargs.get('neo_bidir_merge', 'none'))
        self.neo_learn_tau = bool(int(kwargs.get('neo_learn_tau', 0)))
        if self.neo_bidir_merge not in ('none', 'mean', 'sum', 'bnsum', 'half', 'gate'):
            raise ValueError("neo_bidir_merge in {none, mean, sum, bnsum, half, gate}")
        if self.neo_bidir_merge == 'half' and embed_dim % 2:
            raise ValueError('neo_bidir_merge half needs an even embed_dim')
        # MODI 2026-10-23: 'pop_lif' = population LIF with soma (alpha 1); 'popk_lif' / 'popk_flif' = soma-less population streams
        # (the K members fire themselves, as stream_mixer.StreamNeurons) whose K = len(pop_taus) streams become the K = T_h steps
        # of the hippocampus cross-attention (stream k is the key / value of hippocampus step k; requires hippo_xattn, T_h = K)
        if neo_neuron not in ('sj_lif', 'lif', 'flif', 'sel_flif', 'pop_flif', 'pop_lif', 'popk_lif', 'popk_flif') or neo_where not in ('both', 'mlp'):
            raise ValueError("neo_neuron in {sj_lif, lif, flif, sel_flif, pop_flif, pop_lif, popk_lif, popk_flif}, neo_where in {both, mlp}")
        self.neo_streams = neo_neuron.startswith('popk_')
        # MODI 2026-10-24: stream_rev = stream K-1-t feeds hippocampus step t (order control); neo_stream_fuse 'mx' = a second
        # (reverse-token) stream neocortex with its own parameters, fused per stream as neuron(BN(W [H_f; H_r; |H_f - H_r|]))
        self.stream_rev = bool(kwargs.get('stream_rev', False))
        self.neo_stream_fuse = str(kwargs.get('neo_stream_fuse', 'none'))
        if self.neo_stream_fuse not in ('none', 'mx') or (self.neo_stream_fuse == 'mx') != (self.neo_streams and self.neo_bidir):
            raise ValueError("neo_stream_fuse 'mx' goes with popk streams and neo_bidir (and only with them)")
        if (self.stream_rev or self.neo_stream_fuse != 'none') and not self.neo_streams:
            raise ValueError('stream_rev / neo_stream_fuse are for popk neocortex streams')
        if self.neo_streams and (not self.hippo_xattn or neo_where != 'both'
                                 or self.T_h != len(tuple(kwargs.get('pop_taus', (4., 8., 16., 32.))))):
            raise ValueError('popk neocortex streams need hippo_xattn, neo_where both and hippo_T = number of streams')
        if self.neo_bidir and (self.no_neo or self.hippo_only):
            raise ValueError('neo_bidir needs the neocortex path')
        if (self.hippo_xattn_mode in ('cat', 'query') and self.neo_streams) or (self.neo_memoryless and (self.neo_bidir or self.neo_streams or self.no_neo
                                                                                             or self.hippo_only or self.hippo_ssa)):
            raise ValueError('hippo_xattn_mode cat / query: not with popk streams; neo_memoryless: unidirectional single-stream neocortex only')
        if neo_neuron != 'sj_lif' and (self.no_neo or self.hippo_only):
            raise ValueError('no_neo / hippo_only have no neocortex path; do not combine them with --neo_neuron')
        if self.no_neo and self.hippo_only:
            raise ValueError('choose one of no_neo and hippo_only')
        if self.hippo_ssa and (self.no_neo or self.hippo_only or self.neo_bidir or neo_neuron != 'sj_lif'):
            raise ValueError('hippo_ssa has no neocortex path; do not combine it with no_neo / hippo_only / neo options')
        if self.hippo_xattn and (self.no_neo or self.hippo_only):
            raise ValueError('hippo_xattn needs the neocortex path')
        # MODI 2026-10-28: token_shuffle = shuffle-retrain diagnostic (token_order.TokenShuffle); Spikformer-style only (no aux target)
        self.token_shuffle = TokenShuffle(self.num_patches, kwargs.get('shuffle_seed', 0)) if kwargs.get('token_shuffle', False) else None
        if self.token_shuffle is not None and not self.hippo_ssa:
            raise ValueError('token_shuffle is implemented for hippo_ssa (Spikformer-style) only')
        # MODI 2026-11-02: neo_shuffle = Neocortex-only order control. The Neocortex runs the N tokens in a shuffled order (TokenShuffle:
        # per-sample random in training, the fixed default_rng(0) permutation in evaluation) and its outputs are put back at the
        # original token positions, so the Neocortex output of token i still meets hippocampus token i and the hippocampus (keys /
        # values, relative position bias) keeps the true order; state still crosses tokens, but the history it carries is not the past
        _nsfx = int(kwargs.get('neo_shuffle_fixed', -1))              # MODI 2026-12-28 (qa37): k >= 0 = one fixed order (TokenShuffle)
        if _nsfx >= 0 and not kwargs.get('neo_shuffle', False):
            raise ValueError('neo_shuffle_fixed needs neo_shuffle')
        self.neo_shuffle = TokenShuffle(self.num_patches, kwargs.get('shuffle_seed', 0), _nsfx) if kwargs.get('neo_shuffle', False) else None
        if self.neo_shuffle is not None and (not self.hippo_xattn or self.neo_memoryless or self.neo_bidir or self.neo_streams
                                             or self.token_shuffle is not None):
            raise ValueError('neo_shuffle: hippo_xattn with a unidirectional single-stream neocortex that keeps its memory '
                             '(not with neo_memoryless / neo_bidir / popk streams / token_shuffle)')
        # MODI 2026-11-20 (aux-target memory check, user decision 11-20): aux_shift s pairs the reconstruction of token i with the
        # target token i - s (aux_pair). 0 = unchanged; needs the single-stream Neocortex path (the weak_decoder input).
        self.aux_shift = int(kwargs.get('aux_shift', 0))
        if self.aux_shift != 0 and (self.no_neo or self.hippo_only or self.hippo_ssa or self.neo_streams
                                    or abs(self.aux_shift) >= self.num_patches):
            raise ValueError(f'aux_shift {self.aux_shift}: dual-path single-stream Neocortex only, |s| < {self.num_patches} tokens')
        self.neo_neuron, self.neo_where = neo_neuron, neo_where
        # MODI 2026-11-13 (frequency bands, user request 11-13): the Neocortex input is split into K = 4 signals and member k of
        # every population neuron of the Neocortex embedding receives its own signal through its own Linear(P -> D).
        #   'freq': the DCT bands, lowest band -> slowest member (largest tau)      'rev': lowest band -> fastest member (control)
        #   'same': the unsplit signal in all K slots (control: the K separate embeddings without the band split)
        # The member currents are the start of the membrane shortcut stream, one stream per member (needs --neo_res ms).
        # MODI 2026-11-13 (STFT test, user request 11-13): neo_band 'stft' = the bands are the bin groups of a short-time Fourier
        # transform whose frames are the tokens (model.stft_bands), lowest band -> the member with the largest tau (member order
        # when the taus are equal). neo_pop 'fire' = the population neurons of the Neocortex have no soma: the K members are
        # independent spiking neurons (time constants --pop_taus) and a unit spikes if any member does (OR).
        self.neo_band = str(kwargs.get('neo_band', 'none'))
        self.neo_pop = str(kwargs.get('neo_pop', 'soma'))
        if self.neo_band not in ('none', 'freq', 'same', 'rev', 'stft') or self.neo_pop not in ('soma', 'fire'):
            raise ValueError("neo_band in {none, freq, same, rev, stft}, neo_pop in {soma, fire}")
        if self.neo_pop == 'fire' and self.neo_band == 'none':
            raise NotImplementedError('neo_pop fire needs per-member inputs (--neo_band same / freq / rev / stft)')
        if self.neo_band != 'none' and (neo_neuron not in ('pop_lif', 'pop_flif') or neo_where != 'both' or not self.hippo_xattn
                                        or str(kwargs.get('neo_res', 'none')) != 'ms' or self.token_shuffle is not None
                                        or len(tuple(kwargs.get('pop_taus', (4., 8., 16., 32.)))) != 4):
            raise NotImplementedError('neo_band: query / cross-attention model with a 4-member population Neocortex (soma), '
                                      'neo_where both and --neo_res ms only')
        _neo = dict(tau=self.neo_tau, alpha=float(kwargs.get('neo_alpha', 0.5)), method=str(kwargs.get('fde_method', 'pred')),
                    step=float(kwargs.get('fde_step', 1.0)), memory=int(kwargs.get('fde_memory', 0)),
                    pop_taus=tuple(kwargs.get('pop_taus', (4., 8., 16., 32.))), pop_soma_init=kwargs.get('pop_soma_init', None),
                    reset=str(kwargs.get('neo_reset', 'spikede')),                       # MODI 2026-10-31
                    pop_soma=('none' if self.neo_pop == 'fire' else 'lif'))              # MODI 2026-11-13 (STFT test)
        if neo_neuron == 'sel_flif':                                   # MODI 2026-12-02 (neuron swap): memory+f-LIF options (2N values)
            _neo.update(sel_q=float(kwargs.get('neo_sel_q', 0.5)), sel_stat=str(kwargs.get('neo_sel_stat', 'pearson')),
                        sel_axis=str(kwargs.get('neo_sel_axis', 'shared')))
        _lt = {'learn_tau': True} if self.neo_learn_tau else {}        # MODI 2026-11-30: Neocortex neurons only (not swap_sj_neurons)
        self.neo_tau_eps = str(kwargs.get('neo_tau_eps', 'none') or 'none')   # MODI 2026-12-13 (item 1): learnable offset tau_k + tanh(eps)
        if self.neo_tau_eps != 'none':
            if self.neo_tau_eps not in ('unit', 'layer') or neo_neuron != 'pop_lif' or neo_where != 'both' or self.neo_learn_tau \
                    or self.neo_streams or self.neo_band != 'none' or self.neo_pop != 'soma':
                raise NotImplementedError("neo_tau_eps unit / layer: a 'pop_lif' Neocortex (neo_where both, soma), not with neo_learn_tau")
            _lt = {'tau_eps': self.neo_tau_eps}
        if self.neo_learn_tau and (neo_neuron not in ('lif', 'pop_lif') or neo_where != 'both' or self.neo_streams or self.neo_band != 'none'
                                   or self.neo_pop != 'soma'):
            raise NotImplementedError("neo_learn_tau: a 'lif' / 'pop_lif' Neocortex (neo_where both, soma, no streams / bands)")
        # MODI 2026-12-15 (qa17 / E18, bounded attention + prefix; user request 12-15 item 3): prefix_tokens = Np extra tokens that
        # precede the N recent tokens. prefix_attn 0: only the Neocortex reads them (its neurons are built for Np + N steps; the
        # hippocampus, the head and the query stay on the N recent tokens; forecast_wrap.Forecaster builds the tokens).
        # prefix_attn 1 (hippo_ssa only): the hippocampus attention reads all Np + N tokens (relative position table for Np + N).
        # 0 (default): _Tn = self.T, no change.
        self.prefix_tokens = int(kwargs.get('prefix_tokens', 0) or 0)
        self.prefix_attn = bool(int(kwargs.get('prefix_attn', 0) or 0))
        if self.prefix_tokens < 0 or (self.prefix_attn and not self.prefix_tokens):
            raise ValueError('prefix_tokens >= 0; prefix_attn needs prefix_tokens > 0')
        _Tn = self.T + (self.prefix_tokens if not self.prefix_attn else 0)
        emb_neuron = (build_neo_neuron(neo_neuron, embed_dim, _Tn, 'DN', **_neo, **_lt)
                      if (neo_neuron != 'sj_lif' and neo_where == 'both' and not self.neo_streams) else None)
        mlp_fn = ((lambda: build_neo_neuron(neo_neuron, embed_dim, _Tn, 'ND', **_neo, **_lt))
                  if (neo_neuron != 'sj_lif' and not self.neo_streams) else None)
        self._bd_dim = embed_dim // 2 if self.neo_bidir_merge == 'half' else embed_dim   # MODI 2026-11-30: width of each direction
        if self.neo_bidir_merge == 'half':                             # each direction's Neocortex layers are D/2 wide
            mlp_fn = lambda: build_neo_neuron(neo_neuron, embed_dim // 2, self.T, 'ND', **_neo, **_lt)
        _bd_neuron = lambda: build_neo_neuron(neo_neuron, embed_dim, self.T, 'DN', **_neo, **_lt)   # reverse embedding neuron (local: no lambda on the module)
        _T = self.T
        _t = torch.arange(_T, dtype=torch.float32)
        if self.roll_mode == 'rand':
            _sched = torch.randint(0, _T, (_T,)).sort(descending=True).values.long()  # random, time-ordered
            _sched[-1] = 0
        else:                                                    # sine (raised-cosine)
            _sched = torch.round((_T - 1) * 0.5 * (1.0 + torch.cos(math.pi * _t / max(_T - 1, 1)))).long()
        self.register_buffer('shift_sched', _sched.clamp_(0, _T - 1), persistent=False)

        print(f"len of tokens in sequence >> {self.num_patches}")


        self.spk_encoder = SpkEncoder(T) if spk_encoding else None
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depths)]  # stochastic depth decay rule

        self.encoding = Embedding(num_patches=self.num_patches,
                                    patch_size=self.tok_dim,             # stage 9: P x C (= P for the ECG model)
                                    embed_dim=embed_dim,
                                    stride=self.stride,
                                    pe=False,
                                    bias=lif_bias,
                                    tau=tau,
                                    pos_emb=self.pos_emb              # MODI 2026-10-21 (1-B)
                                    )
        if self.neo_streams:                                           # MODI 2026-10-23: K soma-less streams over the token axis
          from stream_mixer import StreamNeurons, _Embed, _Stack
          from layers import tau_gain
          kind, taus = neo_neuron.split('_', 1)[1], tuple(float(t) for t in _neo['pop_taus'])
          K = len(taus)
          g = torch.cat([torch.full((embed_dim,), tau_gain(t, kind)) for t in taus])   # per-family table, then the layer-wise table below
          self.encoding_neo = _Embed(self.tok_dim, embed_dim, K, StreamNeurons(kind, taus, embed_dim, self.T, _neo['alpha']),
                                     bias=lif_bias, bn_layout='ncl', gamma=g)
        elif self.neo_band != 'none':                                  # MODI 2026-11-13: one current per population member
          _dims = None
          if self.neo_band == 'stft':                                  # member order[i] reads band i (see _tokens_mc)
              _bd = stft_band_dims(self.patch_size)
              _ord = stft_member_order(_neo['pop_taus'])
              _dims = [0] * len(_bd)
              for _i, _m in enumerate(_ord):
                  _dims[_m] = _bd[_i] * self.in_channels
          self.encoding_neo = BandEmbedding(self.tok_dim, embed_dim, len(_neo['pop_taus']), emb_neuron, bias=lif_bias, in_dims=_dims)
        elif not self.hippo_ssa:                                       # stage 9: Hippo-only (SSA) builds no neocortex
          self.encoding_neo = Embedding(num_patches=self.num_patches,
                                    patch_size=self.tok_dim,
                                    embed_dim=embed_dim,
                                    stride=self.stride,
                                    pe=False,
                                    bias=lif_bias,
                                    tau=tau,
                                    neuron=emb_neuron                  # nsmt_flif_v1
                                    )
        if self.neo_bidir and self.neo_streams:                        # MODI 2026-10-24: reverse-token streams + per-stream fusion
            self.encoding_neo_rev = _Embed(self.tok_dim, embed_dim, K, StreamNeurons(kind, taus, embed_dim, self.T, _neo['alpha']),
                                           bias=lif_bias, bn_layout='ncl', gamma=g)
        elif self.neo_bidir:                                           # stage 6: its own parameters and neurons
            emb_neuron_rev = (build_neo_neuron(neo_neuron, embed_dim, self.T, 'DN', **_neo)
                              if (neo_neuron != 'sj_lif' and neo_where == 'both') else None)
            self.encoding_neo_rev = Embedding(num_patches=self.num_patches, patch_size=self.tok_dim, embed_dim=embed_dim,
                                              stride=self.stride, pe=False, bias=lif_bias, tau=tau, neuron=emb_neuron_rev)

        self.data_block = nn.ModuleList([Block(T=T,
                    dim=embed_dim, seq_len=self.num_patches + (self.prefix_tokens if self.prefix_attn else 0),   # MODI 2026-12-15 (E18)
                    num_heads=num_heads, mlp_ratios=mlp_ratios, qkv_bias=qkv_bias,
                    qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[j],
                    norm_layer=norm_layer, sr_ratio=sr_ratios, lif_bias=lif_bias, tau=tau, attn=(gating=='original'),
                    ssa=self.hippo_ssa, xattn=self.hippo_xattn, ssa_pe=self.ssa_pe, attn_bn=self.attn_bn,
                    xattn_mode=self.hippo_xattn_mode,                  # MODI 2026-10-26
                    attn_score=self.attn_score)                        # MODI 2026-11-18
                    for j in range(depths)])

        if self.neo_streams:
          self.time_block = _Stack(embed_dim, time_num_layers, K, lambda: StreamNeurons(kind, taus, embed_dim, self.T, _neo['alpha']),
                                   g, lif_bias)
        elif not self.hippo_ssa:
          self.time_block = TemporalBlock(T=self.T,
                                        num_layers=time_num_layers,
                                        patch_size=data_patch_size,
                                        embed_dim=self._bd_dim,        # MODI 2026-11-30: embed_dim unless neo_bidir_merge half
                                        lif_bias=lif_bias,
                                        num_heads=num_heads,
                                        tau=self.neo_tau,
                                        recurrent=self.neo_recurrent,
                                        rec_gate=self.neo_rec_gate,
                                        exact=self.neo_exact,
                                        mutual=False,
                                        neuron_fn=mlp_fn)              # nsmt_flif_v1
        if self.neo_bidir and self.neo_streams:                        # MODI 2026-10-24
            from layers import sj_lif
            self.time_block_rev = _Stack(embed_dim, time_num_layers, K, lambda: StreamNeurons(kind, taus, embed_dim, self.T, _neo['alpha']),
                                         g, lif_bias)
            from bix import StreamSpikeLinear
            self.neo_fuse = StreamSpikeLinear(3 * embed_dim, embed_dim, K, sj_lif(tau), bias=lif_bias, bn_layout='flat')
        elif self.neo_bidir:                                           # stage 6
            self.time_block_rev = TemporalBlock(T=self.T, num_layers=time_num_layers, patch_size=data_patch_size,
                                                embed_dim=embed_dim, lif_bias=lif_bias, num_heads=num_heads, tau=self.neo_tau,
                                                recurrent=self.neo_recurrent, rec_gate=self.neo_rec_gate, exact=self.neo_exact,
                                                mutual=False, neuron_fn=mlp_fn)
            
        # init_weight = torch.Tensor(self.T, embed_dim)
        # self.memory_slot = nn.parameter.Parameter(init_weight)
        # stdv = 1. / math.sqrt(self.memory_slot.size(1))
        # self.memory_slot.data.uniform_(-stdv, stdv)
        
        if ((self.train_mode == 'training') or (self.train_mode == 'pre_training')) and not self.hippo_ssa : 
            self.weak_decoder = Decoder(embed_dim=embed_dim, d_out=self.tok_dim, tau=tau, bias=lif_bias)
            
        self.head = nn.Linear(embed_dim, num_classes, bias=lif_bias) if num_classes > 0 else nn.Identity()
        self.dropout = nn.Dropout(drop_rate)
        if gating == 'ablation':
            self._init_ablation()

        self.apply(self._init_weights)
        self.tau_calibrated = False
        if self.neo_streams and kwargs.get('tau_calib', True):         # MODI 2026-10-23: layer-wise rate-matched gains (calibrate_nsmt_streams.py)
            self.tau_calibrated = apply_tau_calibration(self, 'myModel', neo_neuron,
                                                        f'xaT{self.T_h}' + ('_bimx' if self.neo_stream_fuse == 'mx' else ''), taus)
        for blk in self.data_block:                                    # MODI 2026-10-24: alignment order of the streams
            blk.stream_rev = self.stream_rev
            blk.neo_grad = self.neo_grad                               # MODI 2026-10-26
        # MODI 2026-10-29 (--neuron_all): the hippocampus neurons (embedding, SSA, MLP; T_h repeat steps) become the spikeDE
        # neuron too, so no spikingjelly LIF is left (Spikformer-style; the B form with a spikeDE neocortex). Default: unchanged.
        # MODI 2026-11-18 (SpikeDE-basis comparison, user decision 11-18 "(가)"): also the query form (hippo_xattn_mode 'query',
        # e.g. the msn base) -- every spikingjelly LIF of the hippocampus becomes the spikeDE neuron, the Neocortex keeps its own.
        self.neuron_all = str(kwargs.get('neuron_all', 'sj_lif'))
        if self.neuron_all != 'sj_lif':
            if self.neuron_all not in ('lif', 'flif', 'pop_lif', 'pop_flif'):
                raise ValueError('neuron_all in {sj_lif, lif, flif, pop_lif, pop_flif}')
            # MODI 2026-11-26 ((나) Sleep-EDF, user decision 11-25 "query form과 key/value form 둘다"): + the key / value form
            # (hippo_xattn_mode 'replace'), so both coupling forms can run on the same all-spikeDE basis; the check below that no
            # spikingjelly LIF is left still applies.
            if not (self.hippo_ssa or (self.hippo_xattn and self.hippo_xattn_mode in ('cat', 'query', 'replace') and neo_neuron != 'sj_lif' and not self.neo_streams)):
                raise NotImplementedError('neuron_all: Spikformer-style (hippo_ssa) or the B / query / key-value form with a spikeDE neocortex only')
            nh = swap_sj_neurons(self.encoding, self.neuron_all, self.T_h, **_neo) + swap_sj_neurons(self.data_block, self.neuron_all, self.T_h, **_neo)
            left = [n for n, m_ in self.named_modules() if isinstance(m_, MultiStepLIFNode)]
            if left:
                raise NotImplementedError(f'neuron_all: spikingjelly LIF left in {left}')
            self.n_swapped = nh

        # MODI 2026-11-08 (membrane shortcut, user request 11-08). res_mode 'ms': the hippocampus keeps a real-valued stream u that
        # starts at the embedding neuron's input current; each block adds BN(W_proj a) and BN(W_fc2 h) to it, and the proj / fc2
        # neurons fire on u (no IAND). neo_res 'ms': the Neocortex stream starts at its embedding neuron's input current and layer i
        # adds BN_i(W_i s) to it; layer i's neuron fires on u. Both reuse the existing modules (no new parameters or neurons);
        # 'iand' / 'none' = unchanged.
        self.res_mode, self.neo_res = str(kwargs.get('res_mode', 'iand')), str(kwargs.get('neo_res', 'none'))
        if self.res_mode not in ('iand', 'ms') or self.neo_res not in ('none', 'ms'):
            raise ValueError("res_mode in {iand, ms}, neo_res in {none, ms}")
        if self.res_mode == 'ms' and (not (self.hippo_ssa or self.hippo_xattn) or self.roll_mode != 'none' or self.neuron_all != 'sj_lif'):
            raise NotImplementedError('res_mode ms: hippo_ssa / hippo_xattn with roll_mode none and the spikingjelly hippocampus only')
        # MODI 2026-11-16 (input-length test): neo_memoryless / neo_shuffle are now allowed with neo_res ms (the controls of the msn
        # base model; neo_forward runs the same membrane-shortcut path on the 1-step / shuffled token sequence); not with neo_band.
        if self.neo_res == 'ms' and (self.hippo_ssa or self.no_neo or self.hippo_only or self.neo_streams or self.neo_bidir
                                     or neo_neuron == 'sj_lif' or not self.neo_exact or self.neo_recurrent
                                     or ((self.neo_memoryless or self.neo_shuffle is not None) and self.neo_band != 'none')):
            raise NotImplementedError('neo_res ms: a unidirectional single-stream Neocortex of passive NeoLayers with a spikeDE neuron only '
                                      '(neo_memoryless / neo_shuffle: without neo_band)')

        # MODI 2026-11-04 (H2, head test): attention pooling over the token axis in front of the head. A learned query q (score
        # layer Linear(D -> 1), no bias) scores every token of every T_h step, a = softmax_N(q . x_n / sqrt(D)), and the head
        # reads sum_n a_n x_n instead of the token mean. q starts at 0 (a = 1/N: exactly the mean head at init) and is built
        # after every other module with the CPU RNG forked, so the rest of the model is initialised as without it.
        self.head_pool = str(kwargs.get('head_pool', 'mean'))
        if self.head_pool not in ('mean', 'attn', 'last'):          # MODI 2026-11-26: last = the last token (Sleep-EDF target epoch)
            raise ValueError('head_pool in {mean, attn, last}')
        if self.head_pool == 'attn':
            with torch.random.fork_rng(devices=[]):
                self.head_score = nn.Linear(embed_dim, 1, bias=False)
            nn.init.zeros_(self.head_score.weight)
        # MODI 2026-12-10 (MIT-BIH with the ETT recipe, user 12-10 "(A) regularization 적용 후 실험"): dropout on the pooled feature
        # [T, B, D] that enters the classification head (the analogue of the forecasting Forecaster head_dropout on the flat head
        # input). Training only (identity at evaluation); no parameters, no buffers, built only when > 0, so 0 (default) leaves the
        # model, its state_dict and the RNG stream unchanged. Classification heads only (num_classes > 1).
        _chd = float(kwargs.get('cls_head_dropout', 0.0) or 0.0)
        if not (0.0 <= _chd < 1.0):
            raise ValueError(f'cls_head_dropout in [0, 1) (got {_chd})')
        if _chd > 0 and num_classes <= 1:
            raise ValueError('cls_head_dropout: classification heads only (num_classes > 1)')
        self.cls_head_drop = nn.Dropout(_chd) if _chd > 0 else None

        # MODI 2026-11-21 (4-2 coupling placement, user decision 11-20 "(가) + (나)"). neo_current 1 = (가): the Neocortex output
        # spikes x_neo [N, B, 1, D] (gradient share neo_grad), times a learned per-channel alpha [D] (init neo_current_init, a constant:
        # no RNG drawn, built after every other module), are added to the input current of the hippocampus EMBEDDING neuron at every
        # T_h step (hippo_encoding). The embedding is the only hippocampus neuron that can ADD spikes: every block output is
        # x (1 - f(x)), a subset of its input spikes. hippo_attn 0 = (나): additionally the hippocampus blocks have no attention
        # sub-block (x <- x (1 - MLP(x)), each token alone), so the Neocortex is the only path that mixes tokens; the attention
        # modules are built as usual (same RNG draws, so every other parameter starts as in (가)) and then deleted. Defaults (0 / 1):
        # no new parameter or module, unchanged. Query form only (hippo_xattn_mode query, iand hippocampus, one Neocortex stream).
        self.neo_current = int(kwargs.get('neo_current', 0))
        self.hippo_attn = int(kwargs.get('hippo_attn', 1))
        if self.neo_current not in (0, 1) or self.hippo_attn not in (0, 1):
            raise ValueError('neo_current in {0, 1}, hippo_attn in {0, 1}')
        if self.neo_current or not self.hippo_attn:
            if not (self.hippo_xattn and self.hippo_xattn_mode == 'query' and self.res_mode == 'iand' and self.roll_mode == 'none'
                    and not self.neo_streams and not self.neo_bidir and self.neo_band == 'none'):
                raise NotImplementedError('neo_current / hippo_attn 0: the query form (hippo_xattn_mode query) with the iand hippocampus, '
                                          'roll_mode none and one unidirectional Neocortex stream without neo_band only')
            if not self.neo_current:
                raise ValueError('hippo_attn 0 needs neo_current 1 (otherwise nothing of the Neocortex reaches the hippocampus)')
        if self.neo_current:
            self.neo_alpha_c = nn.Parameter(torch.full((embed_dim,), float(kwargs.get('neo_current_init', 1.0))))
        if not self.hippo_attn:
            for blk in self.data_block:
                del blk.ssa
                blk.no_attn = True

        # MODI 2026-11-27 (user decisions 11-27 "1. 진행", "2. 축적만 우선 진행"). neo_readout 'mem': the Neocortex output to the
        # hippocampus is the last NeoLayer's soma membrane before reset (real-valued) instead of its spikes; the queries are then
        # q_linear(membrane) -> BN -> LIF (still spikes), and q_linear runs once instead of once per T_h step (same values, one copy
        # expanded). aux_past 'rand': the past-reconstruction aux (_training_past; decoder built here, after every other module, with
        # the CPU RNG forked, so every other parameter starts as without it). Defaults ('spike' / 'none'): no new module, unchanged.
        self.neo_readout = str(kwargs.get('neo_readout', 'spike'))
        self.aux_past = str(kwargs.get('aux_past', 'none'))
        # MODI 2026-11-27 (approved plan 1-snuggly-galaxy.md, user decision 11-27 "1. 둘다"): neo_readout 'memd' = the same membrane used
        # directly as the queries: q = q_bn(membrane) (real-valued), no q_linear and no query LIF (both removed below, after every module is
        # built, so every other parameter starts as with 'mem'); the attention score q k^T then only adds the real q over the key spikes.
        # MODI 2026-12-13 (user request 12-12 item 3, readout comparison with the query path fixed to BatchNorm only): 'memr' = the last
        # layer's soma membrane AFTER its subtractive reset (charge - theta s), 'spkd' = the last layer's soma spikes (0 / 1); both go to
        # q_bn exactly as 'memd' (q_direct; q_linear / q_lif built, then removed), so the three differ only in the value read out.
        if self.neo_readout not in ('spike', 'mem', 'memd', 'memr', 'spkd') or self.aux_past not in ('none', 'rand'):
            raise ValueError("neo_readout in {spike, mem, memd, memr, spkd}, aux_past in {none, rand}")
        if self.neo_readout in ('memr', 'spkd') and not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.aux_past == 'none'):
            raise NotImplementedError('neo_readout memr / spkd: the pop LIF Neocortex (neo_where both), no aux_past')
        if self.neo_readout in ('mem', 'memd', 'memr', 'spkd') or self.aux_past != 'none':
            if not (self.hippo_xattn and self.hippo_xattn_mode == 'query' and getattr(self, 'neo_res', 'none') == 'ms' and not self.neo_streams
                    and not self.neo_bidir and self.neo_band == 'none' and not self.neo_current and neo_neuron in ('pop_lif', 'pop_flif', 'lif', 'flif', 'sel_flif')):
                raise NotImplementedError('neo_readout mem / aux_past: the query form with the Neocortex membrane shortcut, one unidirectional '
                                          'LIF / f-LIF / population-neuron Neocortex stream, no neo_band / neo_current')   # lif / flif: MODI 2026-11-27 (plain LIF batch)
        if self.neo_readout == 'mem':
            for blk in self.data_block:
                blk.ssa.q_once = True
        if self.neo_readout in ('memd', 'memr', 'spkd'):                # MODI 2026-12-13: + memr / spkd (same query path as memd)
            for blk in self.data_block:
                if not blk.ssa.q_from_kv or blk.ssa.score != 'dot' or blk.ssa.kv_cat:
                    raise NotImplementedError("neo_readout memd: queries from the Neocortex, score 'dot', no kv_cat")
                blk.ssa.q_direct = True
                blk.ssa.q_linear = None
                blk.ssa.q_lif = None
        if self.aux_past != 'none':
            with torch.random.fork_rng(devices=[]):
                self.aux_past_dec = nn.Sequential(nn.Linear(embed_dim + self.num_patches - 1, embed_dim), nn.GELU(),
                                                  nn.Linear(embed_dim, self.tok_dim))
        if self.neo_bidir_merge != 'none':                             # MODI 2026-11-30 (MUX-free bidirectional Neocortex)
            if (self.neo_readout != 'memd' or self.neo_bidir or self.neo_memoryless or self.neo_shuffle is not None or self.token_shuffle is not None
                    or self.aux_past != 'none' or neo_neuron not in ('lif', 'pop_lif', 'flif', 'pop_flif') or neo_where != 'both'
                    or self.encoding_neo.pos is not None):
                raise NotImplementedError('neo_bidir_merge: the memd query form (unidirectional controls, aux_past, old neo_bidir and '
                                          'position embeddings excluded), spikeDE Neocortex neuron with neo_where both')
            # built in a forked RNG after every other module: the global RNG state after construction is the one of the
            # unidirectional model (same data order); except for half (its forward layers are D/2 wide), every module the
            # unidirectional model has starts from the same values
            with torch.random.fork_rng(devices=[]):
                if self.neo_bidir_merge != 'half':
                    self.encoding_neo_bdlif = _bd_neuron()             # reverse embedding neuron on the shared input current
                self.time_block_bd = TemporalBlock(T=self.T, num_layers=time_num_layers, patch_size=data_patch_size,
                                                   embed_dim=self._bd_dim, lif_bias=lif_bias, num_heads=num_heads, tau=self.neo_tau,
                                                   recurrent=self.neo_recurrent, rec_gate=self.neo_rec_gate, exact=self.neo_exact,
                                                   mutual=False, neuron_fn=mlp_fn)
                self.time_block_bd.apply(self._init_weights)
            if self.neo_bidir_merge == 'bnsum':
                self.neo_bd_bn_f, self.neo_bd_bn_b = nn.BatchNorm1d(embed_dim), nn.BatchNorm1d(embed_dim)
            if self.neo_bidir_merge == 'gate':
                self.neo_bd_gate = nn.Parameter(torch.zeros(3, embed_dim))   # rows a, b, c of g = sigmoid(a m_f + b m_b + c)

        # MODI 2026-12-02 (neuron swap, plan 1-snuggly-galaxy.md part 1; user decisions 12-01 / 12-02): neo_dh 1 = the Neocortex
        # (encoding_neo + every time_block layer) becomes official DH-SNN layers (layers.DHNeoLayer: zero initial state, tokens in
        # order, official random mask kept), readout memd = the last DH layer's soma membrane before reset. The model is first built
        # exactly as the pop LIF memd query model (neo_neuron pop_lif, neo_res ms, neo_readout memd), so every other module starts from
        # the same values; the DH layers are then built in a forked CPU RNG after the global init (the official layer keeps its own
        # initialization; the global RNG state after construction, hence the data order, is that of the pop LIF model). The membrane
        # shortcut stream of neo_res ms is not used (DHEmbedding returns no stream). 0 (default): no change.
        self.neo_dh = bool(int(kwargs.get('neo_dh', 0)))
        # MODI 2026-12-02 (dhtau): the DH layers' initial time-constant range (layers.DH_TAU_INITS); 'official' (default) = unchanged
        self.dh_tau_init = kwargs.get('dh_tau_init', 'official') or 'official'
        if self.dh_tau_init not in DH_TAU_INITS or (self.dh_tau_init != 'official' and not self.neo_dh):
            raise ValueError(f'dh_tau_init {self.dh_tau_init!r}: one of {sorted(DH_TAU_INITS)}, non-official values need neo_dh 1')
        if self.neo_dh:
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                    and not self.neo_learn_tau and not self.neo_memoryless and self.neo_shuffle is None and self.token_shuffle is None
                    and self.neo_bidir_merge == 'none' and not self.neo_bidir and self.aux_past == 'none' and self.encoding_neo.pos is None):
                raise NotImplementedError('neo_dh: on the pop LIF memd query model only (neo_neuron pop_lif, neo_res ms, neo_readout memd; '
                                          'no learnable tau, controls, bidirectional Neocortex, aux_past or position embedding)')
            with torch.random.fork_rng(devices=[]):
                self.encoding_neo = DHEmbedding(self.tok_dim, embed_dim, self.dh_tau_init)
                self.time_block = DHTemporalBlock(embed_dim, time_num_layers, self.dh_tau_init)

        # MODI 2026-12-10 (user request 12-10 item 6, "Neocortex만 제거하는 ablation에서 query layer의 입력이 'membrane potential' 혹은
        # 'continuous emb'"; condition U, pre-registered in docs/MODI_PROJECT_LOG.md): neo_query_u0 1 = the Neocortex dynamics and layers
        # are removed but the query interface is kept: the queries are q_bn(u0), u0 = encoding_neo.current(token) = BN(emb_linear(token))
        # (the real-valued input current the Neocortex stream starts from), instead of q_bn(last Neocortex soma membrane). Neither the
        # embedding neuron nor any time_block layer runs. Every module is still built (no change in construction or RNG use), so every
        # parameter starts as in the pop LIF memd query model; the unused ones get no gradient. 0 (default): no change.
        self.neo_query_u0 = bool(int(kwargs.get('neo_query_u0', 0)))
        if self.neo_query_u0:
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                    and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau and not self.neo_memoryless
                    and self.neo_shuffle is None and self.token_shuffle is None and self.neo_bidir_merge == 'none' and not self.neo_bidir
                    and not self.neo_streams and self.neo_band == 'none' and not self.neo_current and not self.neo_dh
                    and self.aux_past == 'none' and self.encoding_neo.pos is None):
                raise NotImplementedError('neo_query_u0: on the pop LIF memd query model only (neo_neuron pop_lif, neo_res ms, neo_readout '
                                          'memd, query form; no learnable tau, controls, bidirectional / band / current / DH Neocortex, '
                                          'aux_past or position embedding)')

        # MODI 2026-12-11 (user requests 12-11 item 3, ideas A and B; pre-registered in docs/MODI_PROJECT_LOG.md). All three act on the
        # pop LIF memd query model only and default to off (no change in construction, RNG use or any output).
        #  neo_init 'first': every Neocortex population neuron starts its branches at its own token-0 input current (neurons.py
        #    init_first; soma 0). 'zero' (default): unchanged.
        #  neo_from_hippo 1 (idea A): the Neocortex embedding is removed; the Neocortex layers run on the hippocampus embedding output
        #    (spikes, and its input current as u0), every hippocampus step k as its own token sequence; the reset-before membrane of
        #    step k is the query of step k (SSA q_per_step). Needs one hippocampus block (the model never runs it twice).
        #  neo_kd_w > 0 (idea B): a small low-rank decoder (train only) maps the Neocortex last-layer spikes to the hippocampus output
        #    (T_h mean, detached); its MSE trains the decoder and the Neocortex only (train.py / train_forecast.py add neo_kd_w * loss).
        self.neo_init = str(kwargs.get('neo_init', 'zero'))
        self.neo_from_hippo = bool(int(kwargs.get('neo_from_hippo', 0) or 0))
        self.neo_kd_w = float(kwargs.get('neo_kd_w', 0.0) or 0.0)
        # MODI 2026-12-13 (user request 12-12 item 7, T = N ablation; design revised after the Codex design audit): neo_trep R >= 1 =
        # every Neocortex token runs alone (state 0 at each token), its input repeated R times (the usual SNN time steps; no state
        # carried from token to token); the reset-before membrane of the last repeat goes to q_bn and is copied to every hippocampus step
        # exactly as in the base model (same query path). R = 1 equals neo_memoryless (checked). Construction and RNG use unchanged.
        # kd (neo_kd_w > 0) may now be combined with the three token-axis controls (neo_memoryless / neo_shuffle / neo_trep):
        # neo_forward puts the kd spikes back on the token positions.
        self.neo_trep = int(kwargs.get('neo_trep', 0) or 0)
        if self.neo_trep < 0:
            raise ValueError('neo_trep: a whole number >= 0 (0 = off)')
        _ctl = [self.neo_memoryless, self.neo_shuffle is not None, self.neo_trep > 0]
        if sum(_ctl) > 1:
            raise NotImplementedError('neo_memoryless, neo_shuffle and neo_trep: one at a time')
        _kd_only = self.neo_kd_w > 0 and self.neo_init == 'zero' and not self.neo_from_hippo
        if self.neo_init not in ('zero', 'first') or not (math.isfinite(self.neo_kd_w) and self.neo_kd_w >= 0):
            raise ValueError('neo_init in {zero, first}; neo_kd_w a finite number >= 0')
        if self.neo_trep and not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                                  and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                                  and self.token_shuffle is None and self.neo_bidir_merge == 'none' and not self.neo_bidir
                                  and not self.neo_streams and self.neo_band == 'none' and not self.neo_current and not self.neo_dh
                                  and not self.neo_query_u0 and self.aux_past == 'none' and self.encoding_neo.pos is None
                                  and self.neo_init == 'zero' and not self.neo_from_hippo):
            raise NotImplementedError('neo_trep: on the pop LIF memd query model only (kd may be added; no other Neocortex option)')
        if self.neo_init != 'zero' or self.neo_from_hippo or self.neo_kd_w > 0:
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                    and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                    and (_kd_only or not any(_ctl))
                    and self.token_shuffle is None and self.neo_bidir_merge == 'none' and not self.neo_bidir
                    and not self.neo_streams and self.neo_band == 'none' and not self.neo_current and not self.neo_dh
                    and not self.neo_query_u0 and self.aux_past == 'none' and self.encoding_neo.pos is None):
                raise NotImplementedError('neo_init first / neo_from_hippo / neo_kd_w: on the pop LIF memd query model only (no learnable '
                                          'tau, controls, bidirectional / band / current / DH / u0 Neocortex, aux_past or position embedding)')
            if sum([self.neo_init != 'zero', self.neo_from_hippo, self.neo_kd_w > 0]) != 1:
                raise NotImplementedError('neo_init first, neo_from_hippo and neo_kd_w: one at a time')
        if self.neo_init == 'first':
            from neurons import LIFNeuron as _LIFN
            found = [m for mod in (self.encoding_neo, self.time_block) for m in mod.modules() if isinstance(m, _LIFN)]
            if len(found) != 1 + int(time_num_layers):
                raise RuntimeError(f'neo_init first: {len(found)} Neocortex neurons, expected {1 + int(time_num_layers)}')
            for m in found:
                m._check_init_first()
                m.init_first = True
        if self.neo_from_hippo:
            if len(self.data_block) != 1 or getattr(self, 'res_mode', 'iand') != 'iand':
                raise NotImplementedError('neo_from_hippo: one hippocampus block, res_mode iand')
            for blk in self.data_block:
                blk.ssa.q_per_step = True                              # q = q_bn(membrane of hippocampus step k) at step k
                blk.ssa.q_once = False
            del self.encoding_neo                                      # built (RNG order unchanged), then removed: no parameters
        if self.neo_kd_w > 0:
            rank = int(kwargs.get('neo_kd_rank', 0) or 0) or max(1, embed_dim // 8)
            drop = float(kwargs.get('neo_kd_drop', 0.1))
            if not (1 <= rank <= embed_dim and 0. <= drop < 1.):
                raise ValueError('neo_kd_rank in [1, embed_dim], neo_kd_drop in [0, 1)')
            with torch.random.fork_rng(devices=[]):                    # built last, CPU RNG forked: every other parameter starts as without it
                self.neo_kd_dec = nn.Sequential(nn.Dropout(drop), nn.Linear(embed_dim, rank, bias=False), nn.Linear(rank, embed_dim, bias=False))
                self.neo_kd_dec.apply(self._init_weights)
            self.time_block._keep_spk = True                           # TemporalBlock keeps the last-layer spikes (memd path)
            self._kd_loss = None
        # MODI 2026-12-13 (user request 12-12 item 6, MIT-BIH token count): attn_scale_mult m != 1 multiplies the hippocampus attention
        # score scale (dim^-0.5) by m (a plain float, no parameter; same construction and RNG use). 1 (default): unchanged.
        self.attn_scale_mult = float(kwargs.get('attn_scale_mult', 1.0) or 1.0)
        if not (math.isfinite(self.attn_scale_mult) and self.attn_scale_mult > 0):
            raise ValueError('attn_scale_mult: a finite number > 0')
        if self.attn_scale_mult != 1.0:
            if not (self.hippo_xattn and self.hippo_xattn_mode == 'query'):
                raise NotImplementedError('attn_scale_mult: the hippocampus query-form attention only')
            for blk in self.data_block:
                blk.ssa.scale = blk.ssa.scale * self.attn_scale_mult
        # MODI 2026-12-15 (user request 12-15 item 1 (가); pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-15; Codex discussion R, G):
        #  neo_late_fuse 1 = late additive fusion: every hippocampus attention block takes its queries from q_bn(u0) (u0 = the Neocortex
        #    embedding input current of the current token, the query of the Neocortex-removed control U) and receives the Neocortex state
        #    (the last layer's reset-before soma membrane, the base model's query source) after attention: its output projection neuron
        #    reads BN(W_proj a) + lf_bn(state) (layers.SSA_rel_scl; lf_bn = BatchNorm1d(D), default affine 1 / 0, as q_bn). With
        #    neo_memoryless the state is the memoryless one (every token alone).
        #  neo_qpos 1 (position-only control) = the memoryless model plus a learned absolute position vector per token (zeros at the
        #    start, [N, 1, 1, D]) added to the Neocortex membrane before q_bn: the query sees the current token and its position, no history.
        #    MODI 2026-12-29 (qa39 / E41): without neo_memoryless the same table is added to the carried state (NSMT + position vector).
        #  Both are built after every other module and use no RNG (zeros / BatchNorm defaults): every other parameter starts as in the
        #  pop LIF memd query model, and the data order is unchanged. 0 (default): no change.
        self.neo_late_fuse = bool(int(kwargs.get('neo_late_fuse', 0) or 0))
        self.neo_qpos = bool(int(kwargs.get('neo_qpos', 0) or 0))
        if self.neo_late_fuse or self.neo_qpos:
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                    and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                    and self.neo_tau_eps == 'none' and self.neo_shuffle is None and not self.neo_trep and self.token_shuffle is None
                    and self.neo_bidir_merge == 'none' and not self.neo_bidir and not self.neo_streams and self.neo_band == 'none'
                    and not self.neo_current and not self.neo_dh and not self.neo_query_u0 and self.aux_past == 'none'
                    and self.encoding_neo.pos is None and self.neo_init == 'zero' and not self.neo_from_hippo and self.neo_kd_w == 0
                    and self.attn_scale_mult == 1.0 and getattr(self, 'res_mode', 'iand') == 'iand'):
                raise NotImplementedError('neo_late_fuse / neo_qpos: on the pop LIF memd query model only (neo_memoryless allowed; no '
                                          'other Neocortex option, control, attention scale or hippocampus membrane shortcut)')
            if self.neo_late_fuse and self.neo_qpos:
                raise NotImplementedError('neo_late_fuse and neo_qpos: one at a time')
            if self.neo_qpos and not self.neo_memoryless and self.prefix_tokens:   # MODI 2026-12-29 (qa39): the carried state + the table is
                raise NotImplementedError('neo_qpos with the carried state: not with prefix_tokens')   # built in neo_forward only
        if self.neo_late_fuse:
            for blk in self.data_block:
                if not (blk.ssa.q_direct and blk.ssa.score == 'dot' and not blk.ssa.kv_cat):
                    raise NotImplementedError('neo_late_fuse: q_direct dot-score attention')
                blk.ssa.late_fuse = True
                blk.ssa.lf_bn = nn.BatchNorm1d(embed_dim)
        if self.neo_qpos:
            self.neo_qpos_table = nn.Parameter(torch.zeros(self.num_patches, 1, 1, embed_dim))
        # MODI 2026-12-15 (qa17 / E18): the prefix options are checked here (after every other module). prefix_attn: the Spikformer(DE)
        # model only. Neocortex prefix: the pop LIF memd query model (with neo_late_fuse / neo_memoryless / neo_qpos allowed; the
        # memoryless ones never read the prefix, forecast_wrap). Its Neocortex BatchNorms become TailStatBN (same parameters, buffers
        # and state_dict keys; no RNG): while a prefix runs, their training statistics come from the recent tokens only.
        if self.prefix_tokens:
            if self.prefix_attn:
                if not (self.hippo_ssa and self.token_shuffle is None and not self.pos_emb and getattr(self, 'res_mode', 'iand') == 'iand'):
                    raise NotImplementedError('prefix_attn: the Spikformer(DE) model (hippo_ssa, no token_shuffle / pos_emb / res_mode ms)')
            else:
                if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                        and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                        and self.neo_tau_eps == 'none' and self.neo_shuffle is None and not self.neo_trep and self.token_shuffle is None
                        and self.neo_bidir_merge == 'none' and not self.neo_bidir and not self.neo_streams and self.neo_band == 'none'
                        and not self.neo_current and not self.neo_dh and not self.neo_query_u0 and self.aux_past == 'none'
                        and self.encoding_neo.pos is None and self.neo_init == 'zero' and not self.neo_from_hippo and self.neo_kd_w == 0
                        and self.attn_scale_mult == 1.0 and getattr(self, 'res_mode', 'iand') == 'iand'):
                    raise NotImplementedError('prefix_tokens: the pop LIF memd query model only (neo_late_fuse / neo_memoryless / '
                                              'neo_qpos allowed; no other Neocortex option, control or attention scale)')
                self._prefix_bns = []
                for owner, name in [(self.encoding_neo, 'emb_bn')] + [(lay, 'bn') for lay in self.time_block.Mem]:
                    old = getattr(owner, name)
                    if type(old) is not nn.BatchNorm1d:
                        raise NotImplementedError(f'prefix_tokens: expected BatchNorm1d, got {type(old).__name__}')
                    new = TailStatBN(old.num_features, eps=old.eps, momentum=old.momentum, affine=old.affine,
                                     track_running_stats=old.track_running_stats).to(old.weight.device)
                    new.load_state_dict(old.state_dict())
                    setattr(owner, name, new)
                    self._prefix_bns.append(new)

        # MODI 2026-12-21 (multi-timescale query, user request 12-21 "multi-timescale query를 시도해보자"; qa22 / E24): the K branches
        # (tau 4 / 8 / 16 / 32) of the last Neocortex layer are given to K contiguous blocks of query channels, block k = units
        # [k D / K, (k + 1) D / K) (with H heads and H a multiple of K every head reads one branch; ETTh1 H = 2: two branches per head).
        #  neo_mtq 'member' (MQ-m): block k's query is branch k's state itself (non-resetting, already holding the token's input), through
        #    q_bn as memd (layers.NeoNeuron mode 'members_blk'). The last layer's soma still runs; its spikes stay unused, as with memd.
        #  neo_mtq 'soma' (MQ-s): the last layer's soma of unit d reads branch k(d) only (neurons.Soma.enable_block_mask: fixed 0 / 1 mask,
        #    the kept weight starts at the unit's weight sum); the query stays its reset-before membrane (memd).
        #  Both: pop LIF memd query model only, no other Neocortex option or control; set after every other module, no RNG, no new
        #  parameter (MQ-s adds the buffer blk_mask). 'none' (default): no change in construction, RNG use or any output.
        self.neo_mtq = kwargs.get('neo_mtq', 'none') or 'none'
        if self.neo_mtq not in ('none', 'member', 'soma'):
            raise ValueError(f"neo_mtq must be 'none', 'member' or 'soma', got {self.neo_mtq!r}")
        if self.neo_mtq != 'none':
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                    and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                    and self.neo_tau_eps == 'none' and self.neo_shuffle is None and not self.neo_trep and self.token_shuffle is None
                    and self.neo_bidir_merge == 'none' and not self.neo_bidir and not self.neo_streams and self.neo_band == 'none'
                    and not self.neo_current and not self.neo_dh and not self.neo_query_u0 and self.aux_past == 'none'
                    and self.encoding_neo.pos is None and self.neo_init == 'zero' and not self.neo_from_hippo and self.neo_kd_w == 0
                    and self.attn_scale_mult == 1.0 and getattr(self, 'res_mode', 'iand') == 'iand' and not self.neo_memoryless
                    and not self.neo_late_fuse and not self.neo_qpos and not self.prefix_tokens):
                raise NotImplementedError('neo_mtq: on the pop LIF memd query model only (no other Neocortex option, control, attention '
                                          'scale, prefix or hippocampus membrane shortcut)')
            n = getattr(getattr(self.time_block.Mem[-1], 'lif', None), 'neuron', None)
            if not (type(n).__name__ == 'PopulationFLIF' and n.has_soma and not n.members_fire and n.soma.reset_mode == 'subtract'
                    and embed_dim % n.num_members == 0):
                raise NotImplementedError('neo_mtq: the last Neocortex layer must be a population LIF with its subtractive soma, D % K = 0')
            if self.neo_mtq == 'member':
                self.time_block._mtq = 'member'
            else:
                n.soma.enable_block_mask()

        # MODI 2026-12-23 (qa29 X1): neo_key_neo 1 = QKs (SpikeWeave-inspired Q/K routing, not a SpikeWeave reproduction). On the spike-
        #   readout query model (rd_pop_lif_spk = Qs: q = q_lif(q_bn(q_linear(s))), s = the last Neocortex layer's soma spikes copied to
        #   every T_h step) the attention KEYS also come from s: k = k_lif(k_bn(k_linear(s))) at every T_h step (the same modules and the
        #   same T_h schedule as the hippocampus keys, only their input changes: K is replaced, not added); the values stay hippocampus.
        #   Only a flag on each attention block is set, after every other module: no new parameter, buffer or RNG use, so every parameter
        #   starts as in Qs and the data order is unchanged. 0 (default): no change in construction, RNG use or any output.
        _nk = kwargs.get('neo_key_neo', 0)                                 # Codex BB P2-4: the int 0 / 1 only (2, 1.0, True refused)
        _nk = 0 if _nk is None else _nk
        if type(_nk) is not int or _nk not in (0, 1):
            raise ValueError(f'neo_key_neo must be the int 0 or 1, got {_nk!r}')
        self.neo_key_neo = bool(_nk)
        if self.neo_key_neo:
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'spike' and self.neo_res == 'ms'
                    and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                    and self.neo_tau_eps == 'none' and self.neo_shuffle is None and not self.neo_trep and self.token_shuffle is None
                    and self.neo_bidir_merge == 'none' and not self.neo_bidir and not self.neo_streams and self.neo_band == 'none'
                    and not self.neo_current and not self.neo_dh and not self.neo_query_u0 and self.aux_past == 'none'
                    and self.encoding_neo.pos is None and self.neo_init == 'zero' and not self.neo_from_hippo and self.neo_kd_w == 0
                    and self.attn_scale_mult == 1.0 and getattr(self, 'res_mode', 'iand') == 'iand' and not self.neo_memoryless
                    and not self.neo_late_fuse and not self.neo_qpos and not self.prefix_tokens and self.neo_mtq == 'none'
                    and self.neuron_all == 'lif' and self.hippo_attn and not self.hippo_only):
                raise NotImplementedError('neo_key_neo: on the pop LIF spike-readout query model only (rd_pop_lif_spk; no other Neocortex '
                                          'option, control, attention scale, prefix or hippocampus membrane shortcut)')
            for blk in self.data_block:
                s = blk.ssa
                if not (s.q_from_kv and not s.kv_cat and s.score == 'dot' and not getattr(s, 'q_direct', False)
                        and not getattr(s, 'q_once', False) and not getattr(s, 'q_per_step', False)
                        and not getattr(s, 'late_fuse', False) and s.q_linear is not None and s.q_lif is not None):
                    raise NotImplementedError('neo_key_neo: spike-projected queries from the Neocortex (q_linear + q_bn + q_lif), dot score')
                s.k_from_kv = True

        # MODI 2026-12-23 (qa27 M_cal; pre-registration draft parallel_20261223/mcal): neo_mcal 1 = the memoryless control M with a
        #   fixed input gain per Neocortex spiking site (0-dim float32 buffer `cal_gain` on the embedding neuron and on each time_block
        #   layer neuron, start 1.0; layers.NeoNeuron multiplies its input current by it). mcal.calibrate (called by train.py before the
        #   optimizer is built) sets the gains once from training batches only, so that M's initial per-site firing matches the
        #   state-carrying model's initial firing under the same weights; they are never trained and never re-estimated. Buffers only
        #   (no parameter, no RNG); the pop LIF memd query model with --neo_memoryless only, no other Neocortex option or control.
        #   0 (default): nothing is registered, no change.
        self.neo_mcal = bool(int(kwargs.get('neo_mcal', 0) or 0))
        if self.neo_mcal:
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                    and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                    and self.neo_tau_eps == 'none' and self.neo_shuffle is None and not self.neo_trep and self.token_shuffle is None
                    and self.neo_bidir_merge == 'none' and not self.neo_bidir and not self.neo_streams and self.neo_band == 'none'
                    and not self.neo_current and not self.neo_dh and not self.neo_query_u0 and self.aux_past == 'none'
                    and self.encoding_neo.pos is None and self.neo_init == 'zero' and not self.neo_from_hippo and self.neo_kd_w == 0
                    and self.attn_scale_mult == 1.0 and getattr(self, 'res_mode', 'iand') == 'iand' and self.neo_memoryless
                    and not self.neo_late_fuse and not self.neo_qpos and self.neo_mtq == 'none' and not self.prefix_tokens
                    and not getattr(self, 'neo_key_neo', False)):                 # qa29 option (absent in older code)
                raise NotImplementedError('neo_mcal: the pop LIF memd query model with --neo_memoryless only (no other Neocortex option, '
                                          'control, attention scale, prefix or hippocampus membrane shortcut)')
            for _nm, _site in self.mcal_sites():
                _n = getattr(_site, 'neuron', None)
                if not (type(_site).__name__ == 'NeoNeuron' and type(_n).__name__ == 'PopulationFLIF' and _n.has_soma
                        and 'cal_gain' not in _site._buffers):
                    raise NotImplementedError(f'neo_mcal: site {_nm} must be a NeoNeuron around a population LIF with its soma')
                _site.register_buffer('cal_gain', torch.ones((), dtype=torch.float32, device=_n.tau.device))
        # MODI 2026-12-23 (qa27 M_cal) end

        # MODI 2026-12-23 (qa31 / E33; user request 12-23 "dendrite 제안의 1단계(Q0 / Q1 / Q2, MIT-BIH + SHD, 각 5 seed, 30 run)를 사전
        #   등록 / (가) + query에 spike 넣지 않음 마지막 LIF layer의 4개의 dendrite membrane potential을 Linear+BN 통과시킨 것으로 함"):
        #   neo_qform = the query of every hippocampus attention block of the pop LIF memd query model F (the soma stays at the three
        #   Neocortex sites; only the query readout changes):
        #     'soma_proj'        Q0  q = BN(W0 m)   m = the last Neocortex layer's reset-before soma membrane [D], W0 = Linear(D, D)
        #     'branch_proj'      Q1  q = BN(W1 r)   r = the last layer's K = 4 branch states u(t+1, k) (non-resetting, holding token
        #                            t), flattened branch-major [K D] (index k D + d; tau 4, 8, 16, 32), W1 = Linear(K D, D)
        #     'branch_proj_lif'  Q2  I = W1 r;  q = LIF_q(BN(I)) over the T_h steps (spikes; a fresh copy of the block's k_lif = the
        #                            same neuron kind and settings)
        #   The Linear and q_bn (the existing BatchNorm1d(D), affine 1 / 0) run once per token on one copy; Q0 / Q1 copy the graded
        #   query to the T_h steps, Q2's LIF integrates the same current over them. No bias (--no-bias). The new Linear (and Q2's LIF)
        #   are built here, after every other module, with the CPU RNG forked and _init_weights (trunc_normal std 0.02, the rule of
        #   every Linear): every other parameter starts as in F. The Neocortex output passed on after the attention blocks
        #   (reconstruction decoder, unused at --alpha 0) stays the soma membrane. Pop LIF memd query model only, no other Neocortex
        #   option or control. 'none' (default): no change in construction, RNG use or any output.
        self.neo_qform = kwargs.get('neo_qform', 'none') or 'none'
        if self.neo_qform not in ('none', 'soma_proj', 'branch_proj', 'branch_proj_lif'):
            raise ValueError(f"neo_qform must be 'none', 'soma_proj', 'branch_proj' or 'branch_proj_lif', got {self.neo_qform!r}")
        if self.neo_qform != 'none':
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                    and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                    and self.neo_tau_eps == 'none' and self.neo_shuffle is None and not self.neo_trep and self.token_shuffle is None
                    and self.neo_bidir_merge == 'none' and not self.neo_bidir and not self.neo_streams and self.neo_band == 'none'
                    and not self.neo_current and not self.neo_dh and not self.neo_query_u0 and self.aux_past == 'none'
                    and self.encoding_neo.pos is None and self.neo_init == 'zero' and not self.neo_from_hippo and self.neo_kd_w == 0
                    and self.attn_scale_mult == 1.0 and getattr(self, 'res_mode', 'iand') == 'iand' and not self.neo_memoryless
                    and not self.neo_late_fuse and not self.neo_qpos and self.neo_mtq == 'none' and not self.prefix_tokens
                    and not getattr(self, 'neo_key_neo', False) and not self.neo_mcal and self.hippo_attn and not self.hippo_only):
                raise NotImplementedError('neo_qform: on the pop LIF memd query model only (no other Neocortex option, control, attention '
                                          'scale, prefix or hippocampus membrane shortcut)')
            _n = getattr(getattr(self.time_block.Mem[-1], 'lif', None), 'neuron', None)
            if not (type(_n).__name__ == 'PopulationFLIF' and _n.has_soma and not _n.members_fire and _n.soma.reset_mode == 'subtract'):
                raise NotImplementedError('neo_qform: the last Neocortex layer must be a population LIF with its subtractive soma')
            _K = int(_n.num_members)
            import copy as _copy
            with torch.random.fork_rng(devices=[]):                    # built last, CPU RNG forked: every other parameter starts as in F
                for blk in self.data_block:
                    s = blk.ssa
                    if not (s.q_from_kv and getattr(s, 'q_direct', False) and s.q_linear is None and s.q_lif is None and s.score == 'dot'
                            and not s.kv_cat and not getattr(s, 'late_fuse', False) and not getattr(s, 'k_from_kv', False)
                            and not getattr(s, 'q_per_step', False)):
                        raise NotImplementedError('neo_qform: direct-query (memd) dot-score attention with q_linear / q_lif removed')
                    _lin = nn.Linear(embed_dim if self.neo_qform == 'soma_proj' else _K * embed_dim, embed_dim, bias=False)
                    self._init_weights(_lin)
                    s.q_linear = _lin
                    if self.neo_qform == 'branch_proj_lif':
                        s.q_lif = _copy.deepcopy(s.k_lif)
                    s.q_form = self.neo_qform
            self.neo_qform_K = _K
            if self.neo_qform != 'soma_proj':
                self.time_block._qform_branch = True               # TemporalBlock: [soma pre (D) ; K branch states (K D)]
        # MODI 2026-12-23 (qa31) end

        # MODI 2026-12-24 (qa32 / E34; user request 12-24 "지난번에 제안한 key = membrane 실험: SpikeWeave처럼 Q와 K 둘 다 기억에서 만드는
        #   graded 판이라, F가 그보다 싸고 정확도가 같으면 ①의 근거가 됩니다. => 진행"): neo_key_mem = the attention KEYS of every
        #   hippocampus attention block of the pop LIF memd query model F come from the tensor its direct query reads (the last
        #   Neocortex layer's reset-before soma membrane m, once per token; the query itself is unchanged, q = q_bn(m)):
        #     'graded'  K_m   k = k_bn(k_linear(m)) on one copy, copied to the T_h steps (graded keys; k_lif is not run)
        #     'lif'     K_ms  k = k_lif(the T_h copies of k_bn(k_linear(m))) (spikes)
        #   The existing k_linear / k_bn / k_lif are reused (K is replaced, not added): no new parameter, buffer or RNG use, so every
        #   parameter starts as in F and the parameter count is F's; the values stay hippocampus. Only a flag on each attention block is
        #   set, after every other module. Pop LIF memd query model only, no other Neocortex option, control or query readout.
        #   'none' (default): no change in construction, RNG use or any output. (SpikeWeave-inspired Q / K routing, not a reproduction.)
        self.neo_key_mem = kwargs.get('neo_key_mem', 'none') or 'none'
        if self.neo_key_mem not in ('none', 'graded', 'lif'):
            raise ValueError(f"neo_key_mem must be 'none', 'graded' or 'lif', got {self.neo_key_mem!r}")
        if self.neo_key_mem != 'none':
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                    and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                    and self.neo_tau_eps == 'none' and self.neo_shuffle is None and not self.neo_trep and self.token_shuffle is None
                    and self.neo_bidir_merge == 'none' and not self.neo_bidir and not self.neo_streams and self.neo_band == 'none'
                    and not self.neo_current and not self.neo_dh and not self.neo_query_u0 and self.aux_past == 'none'
                    and self.encoding_neo.pos is None and self.neo_init == 'zero' and not self.neo_from_hippo and self.neo_kd_w == 0
                    and self.attn_scale_mult == 1.0 and getattr(self, 'res_mode', 'iand') == 'iand' and not self.neo_memoryless
                    and not self.neo_late_fuse and not self.neo_qpos and self.neo_mtq == 'none' and not self.prefix_tokens
                    and not getattr(self, 'neo_key_neo', False) and not self.neo_mcal and self.neo_qform == 'none'
                    and self.hippo_attn and not self.hippo_only):
                raise NotImplementedError('neo_key_mem: on the pop LIF memd query model only (no other Neocortex option, control, query '
                                          'readout, attention scale, prefix or hippocampus membrane shortcut)')
            # Codex BQ P2-5: the membrane the keys read must exist: at least one Neocortex layer whose last neuron is a population
            # LIF with its subtractive soma (= the query source), and at least one attention block with its own key modules
            _mem = getattr(getattr(self, 'time_block', None), 'Mem', None)
            _n = getattr(getattr(_mem[-1], 'lif', None), 'neuron', None) if _mem is not None and len(_mem) > 0 else None
            if not (type(_n).__name__ == 'PopulationFLIF' and _n.has_soma and not _n.members_fire and _n.soma.reset_mode == 'subtract'):
                raise NotImplementedError('neo_key_mem: the last Neocortex layer must be a population LIF with its subtractive soma')
            if len(self.data_block) == 0:
                raise NotImplementedError('neo_key_mem: no attention block')
            for blk in self.data_block:
                s = blk.ssa
                if not (s.q_from_kv and getattr(s, 'q_direct', False) and s.q_linear is None and s.q_lif is None and s.score == 'dot'
                        and not s.kv_cat and not getattr(s, 'late_fuse', False) and not getattr(s, 'k_from_kv', False)
                        and not getattr(s, 'q_per_step', False) and getattr(s, 'q_form', 'none') == 'none'):
                    raise NotImplementedError('neo_key_mem: direct-query (memd) dot-score attention with q_linear / q_lif removed')
                if not (isinstance(getattr(s, 'k_linear', None), nn.Linear) and isinstance(getattr(s, 'k_bn', None), nn.BatchNorm1d)
                        and getattr(s, 'k_lif', None) is not None and getattr(s, 'q_bn', None) is not None):
                    raise NotImplementedError('neo_key_mem: the attention block lacks its own k_linear / k_bn / k_lif / q_bn')
                s.k_mem = self.neo_key_mem
        # MODI 2026-12-24 (qa32) end

        # MODI 2026-12-24 (qa33 / E35; Codex BP C-ii, user approval 12-24 "Codex BP 제안 C-i(0 run) / C-ii(10 run)"): attn_causal = 1
        #   keeps, in every hippocampus attention block, only key tokens j <= query token i: the existing PPG band (attn_window = -1,
        #   SSA_rel_scl._band) multiplied into the scores after the optional relative bias (no softmax, so no -inf mask: 0 x -inf = NaN).
        #   Only an attribute of each attention block is set, after every other module: no new parameter, buffer or RNG use.
        #   0 (default): no change in construction, RNG use or any output.
        self.attn_causal = int(kwargs.get('attn_causal', 0) or 0)
        if self.attn_causal not in (0, 1):
            raise ValueError(f'attn_causal must be 0 or 1, got {self.attn_causal!r}')
        if self.attn_causal:
            if len(self.data_block) == 0:
                raise NotImplementedError('attn_causal: no attention block')
            for blk in self.data_block:
                s = getattr(blk, 'ssa', None)
                if s is None or not hasattr(s, '_band') or getattr(s, 'attn_window', 0) or s.kv_cat or s.score != 'dot':
                    raise NotImplementedError('attn_causal: every block needs a dot-score SSA_rel_scl attention without kv_cat or a band')
                s.attn_window = -1
        # MODI 2026-12-24 (qa33) end

        # MODI 2026-12-24 (qa35, dendrite proposal stage 2; user request 12-23 "(가) + query에 spike 넣지 않음 마지막 LIF layer의 4개의
        #   dendrite membrane potential을 Linear+BN 통과시킨 것으로 함. (왜? : 시간 + 메모리 측면에서)"): neo_dend = the soma-free
        #   Neocortex built on the pop LIF memd query model F. At every Neocortex site (embedding, each time_block layer) the population
        #   neuron (4 non-resetting branches + soma) is replaced by neurons.DendriteLIF: the K = 4 branches (tau = F's 4 / 8 / 16 / 32,
        #   threshold 1, arctan 5) fire and reset (subtract theta) by themselves; no soma, no mixing weight. Streams [N, B, K, D]:
        #     embedding  u0 = emb_bn(emb_linear(token)) (F's modules), the same current to the K branches; s0, m0 = branches(u0)
        #     layer i    c_i = BN_i(W_i s_{i-1}) with F's W_i (D x D, shared by the K branch streams) and BN_i = BatchNorm1d(K D)
        #                (per-branch statistics and affine; replaces F's BatchNorm1d(D)); u_i = u_{i-1} + c_i (the membrane shortcut per
        #                branch, as --neo_res ms); s_i, m_i = branches_i(u_i)
        #     query      m = the last layer's K branch pre-reset membranes [K D] (branch-major, index k D + d, = Q1's layout) ->
        #                'graded' (S2): q = q_bn(W_q m) once per token, copied to the T_h steps (no spike); 'lif' (S2q): q = LIF_q(the
        #                T_h copies) (a copy of the block's k_lif, as Q2). W_q = Linear(K D, D), no bias.
        #   Built after every other module: the replaced neurons / BNs use no RNG; W_q is built with the CPU RNG forked and _init_weights
        #   (the qa31 rule), so every kept parameter -- and W_q -- starts as in F / Q1 for the same seed. Parameter count = Q1's (soma
        #   mixing weights 3 x K D removed, layer BNs + 2 x 2 (K - 1) D). Keys / values stay hippocampus. The decoder input passed on after
        #   the attention blocks (unused at --alpha 0) is the branch mean of m. Pop LIF memd query model only, no other Neocortex option,
        #   control, query readout, key source or linear recurrence (load_model refuses --neo_linrec: no population neuron is left).
        #   'none' (default): no change in construction, RNG use or any output.
        self.neo_dend = kwargs.get('neo_dend', 'none') or 'none'
        if self.neo_dend not in ('none', 'graded', 'lif'):
            raise ValueError(f"neo_dend must be 'none', 'graded' or 'lif', got {self.neo_dend!r}")
        if self.neo_dend != 'none':
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'memd' and self.neo_res == 'ms'
                    and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                    and self.neo_tau_eps == 'none' and self.neo_shuffle is None and not self.neo_trep and self.token_shuffle is None
                    and self.neo_bidir_merge == 'none' and not self.neo_bidir and not self.neo_streams and self.neo_band == 'none'
                    and not self.neo_current and not self.neo_dh and not self.neo_query_u0 and self.aux_past == 'none'
                    and self.encoding_neo.pos is None and self.neo_init == 'zero' and not self.neo_from_hippo and self.neo_kd_w == 0
                    and self.attn_scale_mult == 1.0 and getattr(self, 'res_mode', 'iand') == 'iand' and not self.neo_memoryless
                    and not self.neo_late_fuse and not self.neo_qpos and self.neo_mtq == 'none' and not self.prefix_tokens
                    and not getattr(self, 'neo_key_neo', False) and not self.neo_mcal and self.neo_qform == 'none'
                    and self.neo_key_mem == 'none' and self.hippo_attn and not self.hippo_only
                    and not self.attn_causal):   # MODI 2026-12-24 (qa35, on the qa33 base): no causal mask (not registered)
                raise NotImplementedError('neo_dend: on the pop LIF memd query model only (no other Neocortex option, control, query '
                                          'readout, key source, attention scale, prefix or hippocampus membrane shortcut)')
            _mem = getattr(getattr(self, 'time_block', None), 'Mem', None)
            _sites = [getattr(self.encoding_neo, 'emb_lif', None)] + ([lay.lif for lay in _mem] if _mem is not None else [])
            _ns = [getattr(n, 'neuron', None) for n in _sites]
            if (_mem is None or len(_mem) < 1 or any(type(n).__name__ != 'PopulationFLIF' or not n.has_soma or n.members_fire
                                                     or n.soma.reset_mode != 'subtract' for n in _ns)
                    or len({tuple(n.tau.tolist()) for n in _ns}) != 1 or any(not isinstance(lay.bn, nn.BatchNorm1d) for lay in _mem)):
                raise NotImplementedError('neo_dend: every Neocortex site must be a population LIF with its subtractive soma (one tau set)')
            if len(self.data_block) == 0:
                raise NotImplementedError('neo_dend: no attention block')
            from neurons import DendriteLIF
            _K, _taus, _D = int(_ns[0].num_members), tuple(float(t) for t in _ns[0].tau.tolist()), int(embed_dim)
            _th, _ka = float(_ns[0].threshold), float(_ns[0].surrogate_scale)
            self.encoding_neo.emb_lif = DendriteLIF(_D, tau=_taus, threshold=_th, surrogate_scale=_ka, reset='subtract')
            for lay in _mem:
                lay.lif = DendriteLIF(_D, tau=_taus, threshold=_th, surrogate_scale=_ka, reset='subtract')
                lay.bn = nn.BatchNorm1d(_K * _D)
            import copy as _copy
            with torch.random.fork_rng(devices=[]):                    # built last, CPU RNG forked (the qa31 rule): W_q starts as Q1's
                for blk in self.data_block:
                    s = blk.ssa
                    if not (s.q_from_kv and getattr(s, 'q_direct', False) and s.q_linear is None and s.q_lif is None and s.score == 'dot'
                            and not s.kv_cat and not getattr(s, 'late_fuse', False) and not getattr(s, 'k_from_kv', False)
                            and not getattr(s, 'q_per_step', False) and getattr(s, 'q_form', 'none') == 'none'
                            and (getattr(s, 'k_mem', 'none') or 'none') == 'none'):
                        raise NotImplementedError('neo_dend: direct-query (memd) dot-score attention with q_linear / q_lif removed')
                    _lin = nn.Linear(_K * embed_dim, embed_dim, bias=False)
                    self._init_weights(_lin)
                    s.q_linear = _lin
                    if self.neo_dend == 'lif':
                        s.q_lif = _copy.deepcopy(s.k_lif)
                    s.q_form = 'dend_proj' if self.neo_dend == 'graded' else 'dend_proj_lif'
            self.neo_dend_K = _K
        # MODI 2026-12-24 (qa35) end

        # MODI 2026-12-29 (qa40 / E42, low-rank membrane query; pre-registered in docs/MODI_PROJECT_LOG.md): neo_qrank r >= 1 acts on the
        #   projected membrane query of neo_readout 'mem' (q = LIF_q(BN(W m)), m = the last Neocortex layer's soma membrane before reset,
        #   W = Linear(D, D) without bias, run once per token on one copy and shared by the T_h steps, q_once): W becomes the product of two
        #   Linear layers without bias, W_up W_down (D -> r -> D, layers.LowRankLinear), nothing between them. q_bn, q_lif and the
        #   once-per-token rule stay those of 'mem'. r is used as given: r >= D puts no rank limit on the product, 2 D r >= D^2 saves no weight.
        #   Built after every other module with the CPU RNG forked and _init_weights (trunc_normal std 0.02, the rule of every Linear): every
        #   other parameter starts as in F (memd) and in 'mem', and the data order is unchanged. Parameters: F + 2 D r per attention block.
        #   0 (default): no change in construction, RNG use or any output.
        _nr = kwargs.get('neo_qrank', 0)
        _nr = 0 if _nr is None else _nr
        if type(_nr) is not int or _nr < 0:
            raise ValueError(f'neo_qrank must be an int >= 0, got {_nr!r}')
        self.neo_qrank = _nr
        if self.neo_qrank:
            if not (neo_neuron == 'pop_lif' and neo_where == 'both' and self.neo_readout == 'mem' and self.neo_res == 'ms'
                    and self.hippo_xattn and self.hippo_xattn_mode == 'query' and not self.neo_learn_tau
                    and self.neo_tau_eps == 'none' and self.neo_shuffle is None and not self.neo_trep and self.token_shuffle is None
                    and self.neo_bidir_merge == 'none' and not self.neo_bidir and not self.neo_streams and self.neo_band == 'none'
                    and not self.neo_current and not self.neo_dh and not self.neo_query_u0 and self.aux_past == 'none'
                    and self.encoding_neo.pos is None and self.neo_init == 'zero' and not self.neo_from_hippo and self.neo_kd_w == 0
                    and self.attn_scale_mult == 1.0 and getattr(self, 'res_mode', 'iand') == 'iand' and not self.neo_memoryless
                    and not self.neo_late_fuse and not self.neo_qpos and self.neo_mtq == 'none' and not self.prefix_tokens
                    and not self.neo_key_neo and not self.neo_mcal and self.neo_qform == 'none' and self.neo_key_mem == 'none'
                    and self.neo_dend == 'none' and not self.attn_causal and self.neuron_all == 'lif' and self.hippo_attn
                    and not self.hippo_only and str(kwargs.get('rr_mode', 'none') or 'none') == 'none'):
                raise NotImplementedError('neo_qrank: on the pop LIF membrane query model with the projected query only (neo_readout mem; no '
                                          'other Neocortex option, control, attention scale, prefix or hippocampus membrane shortcut)')
            _n = getattr(getattr(self.time_block.Mem[-1], 'lif', None), 'neuron', None)
            if not (type(_n).__name__ == 'PopulationFLIF' and _n.has_soma and not _n.members_fire and _n.soma.reset_mode == 'subtract'):
                raise NotImplementedError('neo_qrank: the last Neocortex layer must be a population LIF with its subtractive soma')
            if len(self.data_block) == 0:
                raise NotImplementedError('neo_qrank: no attention block')
            from layers import LowRankLinear
            with torch.random.fork_rng(devices=[]):                    # built last, CPU RNG forked: every other parameter starts as in F
                for blk in self.data_block:
                    s = blk.ssa
                    if not (s.q_from_kv and getattr(s, 'q_once', False) and not getattr(s, 'q_direct', False) and not s.kv_cat
                            and s.score == 'dot' and not getattr(s, 'q_per_step', False) and not getattr(s, 'late_fuse', False)
                            and not getattr(s, 'k_from_kv', False) and getattr(s, 'q_form', 'none') == 'none'
                            and (getattr(s, 'k_mem', 'none') or 'none') == 'none' and type(s.q_linear) is nn.Linear
                            and s.q_linear.bias is None and s.q_linear.weight.shape == (embed_dim, embed_dim)
                            and type(s.q_bn) is nn.BatchNorm1d and s.q_lif is not None):
                        raise NotImplementedError('neo_qrank: the once-projected membrane query (q_linear D x D without bias, q_bn, q_lif)')
                    _lr = LowRankLinear(embed_dim, self.neo_qrank)
                    self._init_weights(_lr.down)
                    self._init_weights(_lr.up)
                    s.q_linear = _lr
        # MODI 2026-12-29 (qa40) end

        # MODI 2026-12-27 (qa36 / E38, research question 1; to be pre-registered in docs/MODI_PROJECT_LOG.md): repeated retrieval
        #   (retrieval.py). rr_mode fb = input-anchored feedback U + alpha mean_T(H), nou = the same feedback without U, inj = one search
        #   with U + alpha mean_T(E); rr_r = the extra searches of training (fb / nou), rr_alpha = the fixed feedback gain (a float, not a
        #   parameter). No module, parameter or buffer is added; rr_eval_r (None) is set only by evaluation code. 'none' (default):
        #   nothing changes (forward never reaches retrieval.py).
        self.rr_mode = str(kwargs.get('rr_mode', 'none') or 'none')
        self.rr_r, self.rr_alpha, self.rr_eval_r = int(kwargs.get('rr_r', 1)), float(kwargs.get('rr_alpha', 0.25)), None
        if self.rr_mode != 'none':
            import retrieval as _rr
            if self.rr_mode not in _rr.RR_MODES:
                raise ValueError(f'rr_mode {self.rr_mode}: one of {_rr.RR_MODES}')
            if self.rr_mode in ('fb', 'nou') and self.rr_r < 1:
                raise ValueError('rr_mode fb / nou: rr_r >= 1 extra searches in training')
            if self.rr_mode == 'inj' and self.rr_r != 0:
                raise ValueError('rr_mode inj: rr_r 0 (one search with the injected current)')
            if not (0. < self.rr_alpha < float('inf')):
                raise ValueError('rr_alpha: a finite number > 0')
            _rr.check_model(self)
        # MODI 2026-12-27 (qa36) end

        if ((self.train_mode != 'training') and (self.train_mode != 'pre_training')):
            for module in self.modules():
                if isinstance(module, nn.BatchNorm1d):
                    module.eval()

    # MODI 2026-12-23 (qa27 M_cal): the Neocortex spiking sites in input order (embedding neuron, then the time_block layers)
    def mcal_sites(self):
        return [('emb', self.encoding_neo.emb_lif)] + [(f'L{i}', lay.lif) for i, lay in enumerate(self.time_block.Mem)]
    # MODI 2026-12-23 (qa27 M_cal) end

    def _pool(self, x):
        """x [T, B, N, D] -> [T, B, D]: token mean (default), the H2 attention pooling, or the last token (MODI 2026-11-26)."""
        if self.head_pool == 'mean':
            p = x.mean(2)
        elif self.head_pool == 'last':
            p = x[:, :, -1]
        else:
            a = torch.softmax(self.head_score(x).squeeze(-1) / x.shape[-1] ** 0.5, dim=2)   # [T, B, N]
            p = (a.unsqueeze(-1) * x).sum(2)
        cd = getattr(self, 'cls_head_drop', None)                    # MODI 2026-12-10: None (default) = unchanged
        return p if cd is None else cd(p)

    @torch.jit.ignore
    def _get_pos_embed(self, pos_embed, patch_embed, N):
        if N == self.patch_embed1.num_patches:
            return pos_embed
        else:
            return F.interpolate(
                pos_embed.reshape(1, patch_embed.H, patch_embed.W, -1).permute(0, 3, 1, 2),
                size=(N), mode="bilinear").reshape(1, -1, N).permute(0, 2, 1)

    def _init_weights(self, m):

        if getattr(m, '_skip_global_init', False):   # review 6.3: preserve RecurrentNeoLayer small W_rec init
            return

        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
            
    def _gen_mask(self, x, mask_ratio=0.6) -> tuple:
        """Generating boolean mask which have same dimension with `x`

        Args:
            x (torch.tensor): embedding matrix after PE ([T B N D])
            

        - Return:
            x_data (torch.tensor): input for hippo.
            temporal_emb (torch.tensor): input for neocortix.
            
        """
        T, B, N, D = x.shape
        
        x_masked, _, self.mask, _ = random_masking_3D(x.flatten(0, 1), mask_ratio=mask_ratio)
        self.mask = self.mask.float().reshape(T, B, -1).contiguous().unsqueeze(-1) #[TB N]
        x_masked = x_masked.reshape(T, B, N, -1).contiguous()
        
        # x_t = x.transpose(0, 2).contiguous().mean(2, keepdim=True) #[N B T D]
        # x_t_masked, _, self.time_mask, _ = random_masking_3D(x_t.transpose(0, 2).contiguous().flatten(0, 1), mask_ratio=mask_ratio)
        # self.time_mask = self.time_mask.float().reshape(-1, B, N).transpose(0, 2).contiguous().unsqueeze(-1) #[T B 1 1]
        # x_t_masked = x_t_masked.reshape(1, B, -1, D).transpose(0, 2).contiguous()
        x_t_masked = x_masked.transpose(0, 2).contiguous().mean(2, keepdim=True) #[N B T D]
        
        return x_masked, x_t_masked

    def _roll_T(self, base):
        # base [BC, N, P] -> [T, BC, N, P]. rolled[t] = roll(base, shift_sched[t]) along N (dim1).
        outs = [torch.roll(base, shifts=int(self.shift_sched[t]), dims=1) for t in range(self.T)]
        return torch.stack(outs, dim=0).contiguous()

    def _unroll(self, emb):
        # emb [T, BC, N, D] -> undo each step's shift (torch.roll = deterministic).
        T = emb.shape[0]
        outs = [torch.roll(emb[t], shifts=-int(self.shift_sched[t]), dims=1) for t in range(T)]
        return torch.stack(outs, dim=0)

    def forward(self, x):
        # [B, L, C]
        if x.dim() != 3 :
            x = x.unsqueeze(1)
        self.B, self.M, L = x.shape
        org_seq = x.clone().detach()
        # x = x.permute(0, 2, 1) #[B M L]

        # if self.keep_ratio > 0:
        #     low_freq_x, _, _ = lowpass_memory(x, keep_ratio=self.keep_ratio, time_dim=2, center=True, rebinarize=False)
            
        if self.in_channels > 1 or self.hippo_ssa or self.hippo_xattn:   # stage 9 path (multichannel and/or T_h != N); exact copies, no means
            patched_x, neo_in = self._tokens_mc(x)
        else:
          if self.spk_encoding:
            x = self.spk_encoder(x)
          else: 
            x = (x.unsqueeze(0)).repeat(self.T, 1, 1, 1) 
            
          # x = rearrange(x, 't b l c -> t b c l')
          x = rearrange(x, 't b c l -> t (b c) l', c=1) # [T BC N P] 
          x = self.padding_patch_layer(x)
          patched_x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride) 
          self.org_x = patched_x.clone().detach().transpose(0, 2).contiguous().mean(2, keepdim=True)
          neo_in = None
        
          if (self.train_mode == 'training') and (self.keep_ratio > 0) : 
            keep_ratio=self.keep_ratio
            low_freq_x, _, _ = lowpass_memory(x, keep_ratio=keep_ratio, time_dim=2, center=True, rebinarize=False) #[T BC D]
            patched_low_freq_x = low_freq_x.unfold(dimension=-1, size=self.patch_size, step=self.stride)
            self.org_x = patched_low_freq_x.clone().detach().transpose(0, 2).contiguous().mean(2, keepdim=True)
            
        if getattr(self, 'rr_mode', 'none') != 'none':      # MODI 2026-12-27 (qa36 / E38): repeated retrieval (retrieval.py; the
            from retrieval import rr_hippo                  # constructor checked F's form, so patched_x / neo_in come from _tokens_mc)
            x_hippo, x_neo = rr_hippo(self, patched_x, neo_in, org_seq)
            if self.train_mode == 'training':
                return self._training(x_hippo, x_neo)
            elif self.train_mode == 'testing':
                return self._testing(x_hippo)
            raise ValueError(f'rr_mode {self.rr_mode}: train_mode training / testing only')

        if getattr(self, 'neo_current', 0):                  # MODI 2026-11-21 (4-2): the Neocortex first, its output enters the
            _, x_neo = self.neo_forward(neo_in, org_seq)       # hippocampus embedding current (neo_in from _tokens_mc: query form only)
            x_hippo = self.hippo_blocks(self.hippo_encoding(patched_x, x_neo), x_neo)
            if self.train_mode == 'training':
                return self._training(x_hippo, x_neo)
            elif self.train_mode == 'testing':
                return self._testing(x_hippo)
            elif self.train_mode == 'visual':
                return self._visualization(x_hippo, x_neo)
            raise ValueError

        if getattr(self, 'neo_from_hippo', False):          # MODI 2026-12-11 (idea A): the Neocortex runs on the hippocampus embedding
            x_hippo, x_neo = self.hippo_fed_neo(patched_x, org_seq)
            x_hippo = self.hippo_blocks(x_hippo, x_neo)
            if self.train_mode == 'training':
                return self._training(x_hippo, x_neo)
            elif self.train_mode == 'testing':
                return self._testing(x_hippo)
            elif self.train_mode == 'visual':
                return self._visualization(x_hippo, x_neo)
            raise ValueError

        if self.roll_mode in ('sine', 'rand'):
            base = patched_x[0]                              # [BC, N, P] (all T identical after repeat)
            x_hippo = self._unroll(self.encoding(self._roll_T(base)))  # sine/rand roll, encode, realign
        else:
            x_hippo = self.encoding(patched_x, return_pre=(self.res_mode == 'ms'))   # MODI 2026-11-08: (spikes, stream) with ms

        if self.no_neo or self.hippo_only or self.hippo_ssa:   # nsmt_flif_v1: hippo_only / hippo_ssa have no neocortex path
            x_neo = None                                # ablation: no Neocortex path
        else:
            if neo_in is None:
                neo_in = patched_x.transpose(0, 2).contiguous().mean(2, keepdim=True)
            if getattr(self, 'aux_past', 'none') != 'none':   # MODI 2026-11-27: targets of the past-reconstruction aux (raw tokens)
                self._neo_in = neo_in
            _, x_neo = self.neo_forward(neo_in, org_seq)   # [N B 1 D]

        if getattr(self, 'neo_late_fuse', False):           # MODI 2026-12-15: [u0; state] to the attention blocks, the state alone onward
            x_hippo = self.hippo_blocks(x_hippo, x_neo)
            x_neo = x_neo[..., x_neo.shape[-1] // 2:]
        elif getattr(self, 'neo_qform', 'none') in ('branch_proj', 'branch_proj_lif'):   # MODI 2026-12-23 (qa31): [soma pre ; K branches]
            x_hippo = self.hippo_blocks(x_hippo, x_neo)                                  # to the attention blocks, the soma membrane onward
            x_neo = x_neo[..., :x_neo.shape[-1] // (1 + self.neo_qform_K)]
        elif (getattr(self, 'neo_dend', 'none') or 'none') != 'none':                   # MODI 2026-12-24 (qa35): [K branch membranes]
            x_hippo = self.hippo_blocks(x_hippo, x_neo)                                  # to the attention blocks, their branch mean onward
            x_neo = x_neo.reshape(*x_neo.shape[:-1], self.neo_dend_K, -1).mean(-2)
        else:
            x_hippo = self.hippo_blocks(x_hippo, x_neo)

        if self.train_mode == 'training':
            
            return self._training(x_hippo, x_neo) 
            
        elif self.train_mode == 'testing':

            return self._testing(x_hippo)
        
        elif self.train_mode == 'visual':

            return self._visualization(x_hippo, x_neo)
        
        else:
            raise ValueError
        
        
    def hippo_encoding(self, patched_x, x_neo):
        """MODI 2026-11-21 (4-2, --neo_current 1): the hippocampus embedding with alpha * x_neo added to its neuron's input current.
        patched_x [T_h, B, N, P]; x_neo [N, B, 1, D] (Neocortex output spikes); the same current at every T_h step. Used by forward and
        forecast_wrap.Forecaster.step_features (both run the Neocortex first in this mode)."""
        if not self.neo_current:
            raise RuntimeError('hippo_encoding: neo_current 0 uses self.encoding directly')
        g = self.neo_grad
        mx = g * x_neo + (1 - g) * x_neo.detach()
        return self.encoding(patched_x, extra=self.neo_alpha_c.view(1, 1, -1, 1) * mx.permute(2, 1, 3, 0))

    def hippo_fed_neo(self, patched_x, org_seq=None):
        """MODI 2026-12-11 (idea A, user request 12-11, neo_from_hippo 1): the hippocampus embedding output (spikes s [T_h, B, N, D] and
        the input current of its neuron, pre [T_h, B, N, D], equal at every step because the T_h inputs are exact repeats) takes the
        place of the Neocortex embedding's (spikes, u0). Every hippocampus step k is its own token sequence (T_h folded into the batch);
        the Neocortex layers are unchanged and the last layer's reset-before soma membrane of step k is the query of step k. Returns
        (s, queries [N, B, T_h, D]) -- the 'K streams = T_h steps' layout of Block.forward. Used by forward and
        forecast_wrap.Forecaster.step_features."""
        s, pre = self.encoding(patched_x, return_pre=True)
        T, B, N, D = s.shape
        m = self.time_block(s.permute(2, 0, 1, 3).reshape(N, T * B, 1, D), org_seq,
                            u0=pre.permute(2, 0, 1, 3).reshape(N, T * B, 1, D), readout='memd')   # [N, T_h * B, 1, D]
        return s, m.reshape(N, T, B, D).permute(0, 2, 1, 3).contiguous()

    def hippo_blocks(self, x_hippo, x_neo):
        """The hippocampus blocks on the embedding output; returns the last block's spikes [T_h, B, N, D].
        MODI 2026-11-08: res_mode 'ms' takes x_hippo = (spikes, stream) from encoding(..., return_pre=True)."""
        if getattr(self, 'res_mode', 'iand') == 'ms':
            x, u = x_hippo
            for dblk in self.data_block:
                x, u = dblk(x, x_neo, self_kv=self.hippo_only, u=u)
            return x
        for dblk in self.data_block:
            x_hippo = dblk(x_hippo, x_neo, self_kv=self.hippo_only)
        return x_hippo

    def _tokens_mc(self, x):
        """stage 9: x [B, C, L] -> hippocampus input [T_h, B, N, P*C] (exact repeats), neocortex input [N, B, 1, P*C] and the
        auxiliary target self.org_x [N, B, 1, P*C] (low-pass of each channel, patched the same way)."""
        B, C, L = x.shape
        xp = self.padding_patch_layer(x)                                       # [B, C, L + S]
        def patch(z):
            p = z.unfold(dimension=-1, size=self.patch_size, step=self.stride)    # [B, C, N, P]
            return p.permute(0, 2, 1, 3).reshape(B, p.shape[2], C * self.patch_size)   # [B, N, C*P] (channel-major)
        tok = patch(xp)
        if tok.shape[1] != self.num_patches:
            raise RuntimeError(f'{tok.shape[1]} tokens but the model was built for {self.num_patches}')
        self.org_x = tok.detach().transpose(0, 1).unsqueeze(2).contiguous()
        if (self.train_mode == 'training') and (self.keep_ratio > 0) and not self.hippo_ssa:
            low, _, _ = lowpass_memory(xp, keep_ratio=self.keep_ratio, time_dim=2, center=True, rebinarize=False)
            self.org_x = patch(low).detach().transpose(0, 1).unsqueeze(2).contiguous()
        hippo = tok.unsqueeze(0).expand(self.T_h, -1, -1, -1).contiguous()     # [T_h, B, N, C*P]
        neo = tok.transpose(0, 1).unsqueeze(2).contiguous()                    # [N, B, 1, C*P]
        band = getattr(self, 'neo_band', 'none')
        if band != 'none':                                                     # MODI 2026-11-13: [N, B, 1, C*P, K], slot k -> member k
            taus = self.encoding_neo.emb_lif.neuron.tau                        # member time constants, in member order
            K = taus.numel()
            if band == 'same':
                neo = neo.unsqueeze(-1).expand(*neo.shape, K).contiguous()
            elif band == 'stft':                                               # MODI 2026-11-13: list, member order[i] <- band i
                sig = stft_bands(xp, self.patch_size, self.stride, K)          # frames = the tokens; band 0 = lowest bins
                if sig[0].shape[0] != self.num_patches:
                    raise RuntimeError(f'{sig[0].shape[0]} STFT frames but {self.num_patches} tokens')
                order = stft_member_order(taus.tolist())                       # lowest band -> largest tau (equal taus: member i)
                neo = [None] * K
                for i, mth in enumerate(order):
                    neo[mth] = sig[i]
            else:
                bands = band_split(xp, K, time_dim=2)                          # [K, B, C, L + S], band 0 = lowest frequencies
                sig = torch.stack([patch(bands[i]) for i in range(K)], dim=-1).transpose(0, 1).unsqueeze(2)   # [N, B, 1, C*P, K]
                order = torch.argsort(taus, descending=(band == 'freq'))       # freq: band 0 -> largest tau; rev: band 0 -> smallest tau
                neo = torch.empty_like(sig)
                neo[..., order] = sig                                          # member order[i] receives band i
                neo = neo.contiguous()
        if getattr(self, 'token_shuffle', None) is not None:                   # MODI 2026-10-28: same order for both paths
            perm = self.token_shuffle.perms(B, tok.device, self.training)
            hippo, neo = permute_tokens(hippo, 2, perm), permute_tokens(neo, 0, perm)
        return hippo, neo

    def _neo_dend_forward(self, neo_in):
        """MODI 2026-12-24 (qa35, --neo_dend): the soma-free Neocortex on neo_in [N, B, 1, P] (see model.__init__). Returns (the
        embedding branch spikes [N, B, K, D], the query source = the last layer's K branch pre-reset membranes [N, B, 1, K D],
        branch-major)."""
        K = int(self.neo_dend_K)
        u0 = self.encoding_neo.current(neo_in)                          # [N, B, D, 1]: emb_bn(emb_linear(token)), as F's embedding
        if u0.ndim != 4 or u0.shape[-1] != 1:
            raise RuntimeError(f'neo_dend: embedding current {tuple(u0.shape)} (want [N, B, D, 1])')
        N, B, D = u0.shape[0], u0.shape[1], u0.shape[2]
        u = u0[..., 0].unsqueeze(2).expand(N, B, K, D)                  # the same current to the K branches
        s, m = self.encoding_neo.emb_lif(u.contiguous())                # [N, B, K, D] spikes / pre-reset membranes
        e = s
        for lay in self.time_block.Mem:
            c = lay.w_in(s)                                             # F's W_i (D x D) on every branch stream
            c = lay.bn(c.reshape(N * B, K * D)).reshape(N, B, K, D)     # per-branch BatchNorm1d(K D)
            u = u + c                                                   # membrane shortcut per branch
            s, m = lay.lif(u)
        return e, m.reshape(N, B, 1, K * D)

    def neo_forward(self, neo_in, org_seq=None):
        """Neocortex path on neo_in [N, B, 1, P] (token axis first). Returns (embedding spikes, output spikes), both
        [N, B, 1, D]. stage 6 bidirectional: the reversed token sequence goes through its own embedding + time_block,
        the result is flipped back and fused with the forward output by OR (torch.maximum)."""
        if (getattr(self, 'neo_dend', 'none') or 'none') != 'none':    # MODI 2026-12-24 (qa35): the soma-free Neocortex (model.__init__)
            return self._neo_dend_forward(neo_in)
        if getattr(self, 'neo_query_u0', False):                       # MODI 2026-12-10 (condition U): no Neocortex neuron runs; the
            u0 = self.encoding_neo.current(neo_in)                      # query source is the input current u0 [N, B, D, 1] -> [N, B, 1, D]
            return None, u0.transpose(-1, -2).contiguous()              # (no embedding spikes: None)
        keep = getattr(self.time_block, '_keep_spk', False)            # MODI 2026-12-13 (item 7): kd spikes back on the token positions
        if getattr(self, 'neo_trep', 0):                                # MODI 2026-12-13 (item 7, T = N ablation): every token alone
            N, B = neo_in.shape[0], neo_in.shape[1]                     # (branches and soma start at 0 for each token), its input repeated
            R = int(self.neo_trep)                                      # R times (the usual SNN time steps; no state carried from token
            rep = neo_in.reshape(1, N * B, *neo_in.shape[2:]).expand(R, -1, *neo_in.shape[2:]).contiguous()   # to token). The
            e, u0 = self.encoding_neo(rep, return_pre=True)             # reset-before membrane of the LAST repeat is the query source,
            m = self.time_block(e, org_seq, u0=u0, readout=getattr(self, 'neo_readout', 'spike'))   # copied to every hippocampus
            if keep:                                                    # step as in the base model (q_direct). kd: the last repeat's
                s = self.time_block._last_spk                           # last-layer spikes, back on the token positions [N, B, 1, D]
                self.time_block._last_spk = s[-1].reshape(N, B, *s.shape[2:])
            return e[-1].reshape(N, B, *e.shape[2:]), m[-1].reshape(N, B, *m.shape[2:])   # R = 1: the neo_memoryless path
        if getattr(self, 'neo_memoryless', False):                     # MODI 2026-10-26 (B control): each token alone, 1 step
            N, B = neo_in.shape[0], neo_in.shape[1]
            if getattr(self, 'neo_res', 'none') == 'ms':                   # MODI 2026-11-16: the msn path on 1-step sequences
                e, u0 = self.encoding_neo(neo_in.reshape(1, N * B, *neo_in.shape[2:]), return_pre=True)
                o = self.time_block(e, org_seq, u0=u0, readout=getattr(self, 'neo_readout', 'spike'))
                if keep:                                                # MODI 2026-12-13: kd spikes [1, N * B, 1, D] -> [N, B, 1, D]
                    s = self.time_block._last_spk
                    self.time_block._last_spk = s.reshape(N, B, *s.shape[2:])
                if getattr(self, 'neo_late_fuse', False):               # MODI 2026-12-15: [u0; memoryless state] [N, B, 1, 2D]
                    return e.reshape(N, B, *e.shape[2:]), torch.cat([u0.reshape(N, B, *u0.shape[2:]), o.reshape(N, B, *o.shape[2:])], dim=-1)
                if getattr(self, 'neo_qpos', False):                    # MODI 2026-12-15: + the learned position vector of each token
                    return e.reshape(N, B, *e.shape[2:]), o.reshape(N, B, *o.shape[2:]) + self.neo_qpos_table
                return e.reshape(N, B, *e.shape[2:]), o.reshape(N, B, *o.shape[2:])
            e = self.encoding_neo(neo_in.reshape(1, N * B, *neo_in.shape[2:]))
            o = self.time_block(e, org_seq)
            return e.reshape(N, B, *e.shape[2:]), o.reshape(N, B, *o.shape[2:])
        if getattr(self, 'neo_shuffle', None) is not None:                  # MODI 2026-11-02: Neocortex-only order control
            perm = self.neo_shuffle.perms(neo_in.shape[1], neo_in.device, self.training)
            if getattr(self, 'neo_res', 'none') == 'ms':                   # MODI 2026-11-16: the msn path on the shuffled sequence
                e, u0 = self.encoding_neo(permute_tokens_det(neo_in, perm), return_pre=True)
                o = self.time_block(e, org_seq, u0=u0, readout=getattr(self, 'neo_readout', 'spike'))
                inv = torch.argsort(perm, dim=1)
                if keep:                                                # MODI 2026-12-13: kd spikes back to the original token positions
                    self.time_block._last_spk = permute_tokens_det(self.time_block._last_spk, inv)
                return permute_tokens_det(e, inv), permute_tokens_det(o, inv)
            e = self.encoding_neo(permute_tokens_det(neo_in, perm))
            o = self.time_block(e, org_seq)
            inv = torch.argsort(perm, dim=1)                                 # back to the original token positions
            return permute_tokens_det(e, inv), permute_tokens_det(o, inv)
        if getattr(self, 'neo_bidir_merge', 'none') != 'none':              # MODI 2026-11-30: bidirectional, membranes merged
            return self._neo_bidir(neo_in, org_seq)
        if getattr(self, 'neo_res', 'none') == 'ms':                        # MODI 2026-11-08: Neocortex membrane shortcut
            e, u0 = self.encoding_neo(neo_in, return_pre=True)               # u0 = the embedding neuron's input current [N, B, 1, D]
            if getattr(self, 'neo_late_fuse', False):                       # MODI 2026-12-15: [u0; state] [N, B, 1, 2D] (query source, state)
                return e, torch.cat([u0, self.time_block(e, org_seq, u0=u0, readout=getattr(self, 'neo_readout', 'spike'))], dim=-1)
            if getattr(self, 'neo_qpos', False):                            # MODI 2026-12-29 (qa39): carried state + the vector of each token
                return e, self.time_block(e, org_seq, u0=u0, readout=getattr(self, 'neo_readout', 'spike')) + self.neo_qpos_table
            return e, self.time_block(e, org_seq, u0=u0, readout=getattr(self, 'neo_readout', 'spike'))
        e = self.encoding_neo(neo_in)
        if getattr(self, 'neo_streams', False):                        # MODI 2026-10-23: [N, B, K, D], stream k -> hippocampus step k
            if getattr(self, 'neo_stream_fuse', 'none') == 'mx':       # MODI 2026-10-24: both token directions, fused per stream
                _, hf = self.time_block.forward_charge(e)
                _, hr = self.time_block_rev.forward_charge(self.encoding_neo_rev(neo_in.flip(0)))
                hr = hr.flip(0)
                return e, self.neo_fuse(torch.cat([hf, hr, (hf - hr).abs()], dim=-1))
            return e, self.time_block(e)
        o = self.time_block(e, org_seq)
        if getattr(self, 'neo_bidir', False):
            e_r = self.encoding_neo_rev(neo_in.flip(0))
            o_r = self.time_block_rev(e_r, org_seq).flip(0)
            o = torch.maximum(o, o_r)
        return e, o

    def neo_prefix_forward(self, neo_in, n_pre, org_seq=None):
        """MODI 2026-12-15 (qa17 / E18): the Neocortex on [prefix; recent] tokens neo_in [Np + N, B, 1, P] (built with prefix_tokens =
        Np, prefix_attn 0); the state runs through the prefix into the recent tokens. The Neocortex BatchNorms take their training
        statistics from the N recent tokens (TailStatBN). Returns the output of the N recent tokens only, [N, B, 1, D] (late fusion:
        [N, B, 1, 2D]); the prefix outputs are dropped, so the prefix reaches the prediction only through the neuron state."""
        if not self.prefix_tokens or self.prefix_attn or self.neo_memoryless:
            raise RuntimeError('neo_prefix_forward: a Neocortex-prefix model with memory (prefix_tokens > 0, prefix_attn 0, not memoryless)')
        T = neo_in.shape[0]
        if n_pre != self.prefix_tokens or T != n_pre + self.num_patches:
            raise RuntimeError(f'neo_prefix_forward: {T} tokens with {n_pre} prefix; built for {self.prefix_tokens} + {self.num_patches}')
        for bn in self._prefix_bns:
            bn.tail = (T, n_pre)
        try:
            out = self.neo_forward(neo_in, org_seq)[1]
        finally:
            for bn in self._prefix_bns:
                bn.tail = None
        return out[n_pre:]

    def _neo_bidir(self, neo_in, org_seq=None):
        """MODI 2026-11-30 (user decision 11-30): MUX-free bidirectional Neocortex with the membrane readout (memd). The forward
        direction is the unidirectional msn path unchanged (m_f = last-layer soma membrane before reset); the reverse direction reads
        the same input current (encoding_neo's emb_linear + BN, shared) in reversed token order through its own embedding neuron and
        Neocortex layers (time_block_bd), and its membrane is flipped back (m_b). Returns (forward embedding spikes, merged membrane)
        [N, B, 1, D]; the merged membrane goes to q_bn as the unidirectional one did. half: one D-wide embedding neuron runs on the
        current whose channels :D/2 are in forward and D/2: in reversed token order (the neurons are channel-independent, so this is
        two D/2 neurons), then two D/2-wide Neocortex stacks; query = [m_f; m_b]."""
        enc, mode = self.encoding_neo, self.neo_bidir_merge
        if mode == 'half':
            h = self._bd_dim
            cur = enc.current(neo_in)                                        # [N, B, D, 1]
            mix = torch.cat([cur[:, :, :h], cur[:, :, h:].flip(0)], dim=2)
            e = enc.emb_lif(mix).transpose(-1, -2).contiguous()             # [N, B, 1, D]
            u = mix.transpose(-1, -2).contiguous()
            m_f = self.time_block(e[..., :h].contiguous(), org_seq, u0=u[..., :h].contiguous(), readout='memd')
            m_b = self.time_block_bd(e[..., h:].contiguous(), org_seq, u0=u[..., h:].contiguous(), readout='memd').flip(0)
            return e[..., :h], torch.cat([m_f, m_b], dim=-1)
        e, u0 = enc(neo_in, return_pre=True)                                 # forward direction: the unidirectional path
        m_f = self.time_block(e, org_seq, u0=u0, readout='memd')
        u_r = u0.flip(0)                                                     # [N, B, 1, D], reversed token order
        e_r = self.encoding_neo_bdlif(u_r.transpose(-1, -2).contiguous()).transpose(-1, -2).contiguous()
        m_b = self.time_block_bd(e_r, org_seq, u0=u_r, readout='memd').flip(0)
        if mode == 'mean':
            return e, (m_f + m_b) / 2
        if mode == 'sum':
            return e, m_f + m_b
        if mode == 'bnsum':
            bn = lambda b, x: b(x.reshape(-1, x.shape[-1])).reshape(x.shape)
            return e, bn(self.neo_bd_bn_f, m_f) + bn(self.neo_bd_bn_b, m_b)
        a, b, c = self.neo_bd_gate                                           # gate
        g = torch.sigmoid(a * m_f + b * m_b + c)
        return e, g * m_f + (1 - g) * m_b

    def aux_pair(self, rec_x, org_x):
        """MODI 2026-11-20 (aux-target memory check, user decision 11-20): pairs the reconstruction made from the Neocortex output of
        token i with the target token i - aux_shift along the token axis 0 of [N, B, 1, P]. 0 = the token itself (unchanged);
        s > 0 = the patch s tokens back (past recall; the first s outputs have no target and are dropped); s < 0 = the patch |s|
        tokens ahead (future; the last |s| outputs are dropped)."""
        s = int(getattr(self, 'aux_shift', 0))
        if s == 0:
            return rec_x, org_x
        if s > 0:
            return rec_x[s:], org_x[:-s]
        return rec_x[:s], org_x[-s:]

    def _training(self, x_hippo, x_neo):
        x_data = x_hippo.clone().detach().transpose(0, 2).contiguous().mean(2, keepdim=True)
        if x_neo is None:                               # no_neo: no reconstruction aux, no distill
            return self.head(self._pool(x_hippo)).mean(0), x_data, x_data, self.org_x, self.org_x
        if getattr(self, 'neo_kd_w', 0.) > 0:           # MODI 2026-12-11 (idea B): decoder(last-layer Neocortex spikes [N, B, 1, D]) vs the
            spk = self.time_block._last_spk             # hippocampus output, T_h mean, detached (x_data); train.py adds neo_kd_w * this
            self.time_block._last_spk = None            # (training forwards only: MIT-BIH validation also runs _training, under eval())
            if self.training:                           # MODI 2026-12-13 (Codex audit P2-12): no silent broadcasting
                pred_ = self.neo_kd_dec(spk)
                if pred_.shape != x_data.shape:
                    raise RuntimeError(f'kd: decoder output {tuple(pred_.shape)} != target {tuple(x_data.shape)}')
                self._kd_loss = ((pred_ - x_data) ** 2).mean()
            else:
                self._kd_loss = None
        if getattr(self, 'neo_from_hippo', False):      # MODI 2026-12-11 (idea A): no reconstruction aux (train.py: --alpha 0, mse = 0)
            return self.head(self._pool(x_hippo)).mean(0), x_data, x_neo, self.org_x, self.org_x
        if getattr(self, 'aux_past', 'none') == 'rand':  # MODI 2026-11-27: accumulation aux (Trinh et al. 2018 style, random anchor + lag)
            return self._training_past(x_hippo, x_neo, x_data)
        rec_x = self.weak_decoder(x_neo, x_hippo) #[T BxC 1 P]
        org_x = self.org_x
        if getattr(self, 'neo_streams', False):                        # MODI 2026-10-23: every stream reconstructs the same target
            org_x = org_x.expand_as(rec_x)

        assert org_x.shape == rec_x.shape, f"original x_time' shape is {org_x.shape}, and reconstructed x_time' shape is {rec_x.shape}"
        rec_x, org_x = self.aux_pair(rec_x, org_x)                     # MODI 2026-11-20: identity for aux_shift 0

        z = self.head(self._pool(x_hippo)).mean(0)

        return z, x_data, x_neo, org_x, rec_x

    
    def _training_past(self, x_hippo, x_neo, x_data):
        """MODI 2026-11-27 (user decision 11-27 "축적만 우선 진행"): every token t = 1..N-1 is an anchor; a lag d is drawn uniformly
        from {1..t}; from the Neocortex output at t (spikes, or the membrane with --neo_readout mem) and a one-hot of d, a small MLP
        (train only, not used at inference) reconstructs the raw input token t - d. Returns (z, x_data, x_neo, target, reconstruction);
        train_rhythm.py takes the MSE of the last two with weight alpha."""
        tgt, rec = self.past_pair(x_neo, self._neo_in)
        z = self.head(self._pool(x_hippo)).mean(0)
        return z, x_data, x_neo, tgt, rec

    def past_pair(self, x_neo, neo_in):
        """MODI 2026-11-27 (approved plan 1-snuggly-galaxy.md): the core of _training_past, shared with the ETT Forecaster
        (forecast_wrap.aux_past_loss). x_neo [N, B, 1, D] Neocortex output, neo_in [N, B, 1, tok_dim] its raw input tokens ->
        (target [N-1, B, tok_dim] = raw token t - d, detached; reconstruction [N-1, B, tok_dim]); same operations and RNG draw as before."""
        N, B = x_neo.shape[0], x_neo.shape[1]
        if x_neo.shape[2] != 1 or N < 2:
            raise ValueError('past aux: one Neocortex stream and at least 2 tokens')
        h = x_neo[1:, :, 0]                                                        # [N-1, B, D] states at t = 1..N-1
        t = torch.arange(1, N, device=h.device).view(-1, 1)
        d = (torch.rand(N - 1, B, device=h.device) * t).floor().long().clamp(max=N - 2) + 1   # d ~ U{1..t}
        d = torch.minimum(d, t.expand_as(d))
        rec = self.aux_past_dec(torch.cat([h, F.one_hot(d - 1, N - 1).to(h.dtype)], -1))   # [N-1, B, tok_dim]
        src = t - d                                                               # index of the target token, 0..t-1
        raw = neo_in[:, :, 0]                                                     # [N, B, tok_dim]
        tgt = raw.gather(0, src.unsqueeze(-1).expand(-1, -1, raw.shape[-1])).detach()
        self._aux_past_last = (t.expand_as(d).detach(), d.detach(), src.detach())   # for check_mem.py / check_rd.py
        return tgt, rec

    def _testing(self, x):
        
        if self.gating == 'ablation':
            return self.head(self._pool(x)).mean(0)
        else:
            return self.head(self._pool(x)).mean(0), x.clone().detach()
    

    # TODO
    def _init_ablation(self):
        
        delattr(self, 'time_block')
        # delattr(self, 'gate_attn')
        if hasattr(self, 'weak_decoder'): delattr(self, 'weak_decoder')
        if hasattr(self, 'replay') : delattr(self, 'replay')
    

@register_model
def mymodel(pretrained=False, **kwargs):
    model = myModel(pretrained=pretrained, **kwargs)
    model.default_cfg = _cfg()
    return model