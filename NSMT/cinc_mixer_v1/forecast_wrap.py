"""MODI 2026-10-27: the CinC models as ETT forecasters (generalization batch).

Forecaster(inner) keeps the token-mixing body of a classification model of this folder unchanged and swaps only the input
and output ends for the NSMT forecasting ones (nsmt_flif_v1/forecasting/ours.py):

    x [B, L, C]  ->  window normalisation (mean / std over L per channel, as ours.myModel; not learned)
                 ->  channel-independent rows [B*C, 1, L]  ->  the inner model's patching (P, stride P/2, end padding: N tokens)
    body         neoMixer: embedding + blocks over the token axis (T = N); token spikes h [N, B*C, 1, D]
                 myModel + hippo_ssa (Spikformer-style): each patch repeated T_h times, SSA blocks; spikes [T_h, B*C, N, D],
                 averaged over T_h (the classification readout also averages over T_h)
                 myModel + hippo_xattn (dual path, MODI 2026-10-29): the same hippocampus with the T = N neocortex output as
                 keys / values ('replace' = [NSMT hippocampus T=4], 'cat' = B form), averaged over T_h like 'ssa'
    head         Linear(N * D -> H) on the flattened per-token spikes (the NSMT forecasting head); output [B, H, C] after
                 undoing the window normalisation.

The inner classification head is replaced by nn.Identity (unused, no parameters). Loss / metrics are in train_forecast.py.
2026-12-01 (exp/f-lif-pop-v3, PROJECT_LOG "ETT token-mean head"; user 12-01 "(가)/(나) 진행"): head_kind 'mean' = Linear(D -> H) on
the token mean of the per-token spikes (an order-blind head: token order can reach the forecast only through the body). The
default 'flat' is the head above, unchanged.
The dual-path auxiliary decoder (weak_decoder) is never called here (plain forecasting loss), so it gets no gradient.

2026-10-31 (exp/f-lif-pop-v3, copied from exp/nsmt-flif-neo dcfdc4811, see ETT_PROVENANCE.md): + kind 'spkmix' for
spk_mixer.SpkMixer -- the block output h [T_h, B', N, D] of SpkMixer.forward_parts (0/1 under the IAND / OR residuals) is
step_features, averaged over T_h like 'ssa' before the head. The 'mixer' / 'ssa' / 'dual' paths are unchanged.
"""
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

from neo_mixer import NeoMixer
from model import myModel
from spk_mixer import SpkMixer
from head_mem import drop_classification_term, zero_linear              # 2026-11-03 H1

__all__ = ['Forecaster']


class Forecaster(nn.Module):
    def __init__(self, inner, embed_dim, pred_len, bias=False, head_kind='flat'):
        super().__init__()
        if head_kind not in ('flat', 'mean'):                              # 2026-12-01
            raise ValueError("head_kind must be 'flat' or 'mean'")
        self.head_kind = head_kind
        if isinstance(inner, NeoMixer):
            self.kind = 'mixer'
        elif isinstance(inner, myModel) and inner.hippo_ssa:
            self.kind = 'ssa'
        elif isinstance(inner, myModel) and inner.hippo_xattn and not (inner.no_neo or inner.hippo_only):
            self.kind = 'dual'                                             # MODI 2026-10-29
        elif isinstance(inner, SpkMixer):
            self.kind = 'spkmix'                                           # 2026-10-31 (exp/f-lif-pop-v3)
        else:
            raise NotImplementedError('Forecaster wraps neoMixer, myModel --hippo_ssa, myModel --hippo_xattn or spkMixer only')
        self.inner = inner
        self.inner.head = nn.Identity()
        self.num_patches, self.pred_len = inner.num_patches, int(pred_len)
        self.T = getattr(inner, 'T', None)
        self.head = nn.Linear(embed_dim * (1 if head_kind == 'mean' else self.num_patches), self.pred_len, bias=bias)
        trunc_normal_(self.head.weight, std=.02)
        if self.head.bias is not None:
            nn.init.constant_(self.head.bias, 0)
        if getattr(inner, '_pool_taps', None) is not None:                  # 2026-11-03 head input forms: classification only
            raise NotImplementedError('--head_pool is for the classification head only (head_pool.py)')
        self.tap = drop_classification_term(inner)                         # 2026-11-03 H1 (head_mem.py): None without --head_mem
        if self.tap is not None and head_kind != 'flat':
            raise NotImplementedError('--head_mem is implemented for the flat head only')
        if self.tap is not None:                                           # + Linear(N * D -> H) on the per-token charge, zero init
            self.mem_readout = zero_linear(embed_dim * self.num_patches, self.pred_len)

    @property
    def train_mode(self):
        return self.inner.train_mode

    @train_mode.setter
    def train_mode(self, v):
        self.inner.train_mode = v

    def step_features(self, z):
        """'ssa' / 'dual': z [B', 1, L] -> per-step hippocampus spikes [T_h, B', N, D] (the head input before the T_h mean).
        'spkmix': the SpkMixer block output [T_h, B', N, D]."""
        if self.kind == 'spkmix':                                          # 2026-10-31 (exp/f-lif-pop-v3)
            return self.inner.forward_parts(z)[4]
        m = self.inner
        patched, neo_in = m._tokens_mc(z)                                  # [T_h, B', N, P], [N, B', 1, P]
        if getattr(m, 'ms_shortcut', False):                               # 2026-11-08 membrane shortcut
            return m.ms_body(patched)
        xh = m.encoding(patched)
        x_neo = m.neo_forward(neo_in, z.clone().detach())[1] if self.kind == 'dual' else None   # [N, B', 1, D]
        for blk in m.data_block:
            xh = blk(xh, x_neo, self_kv=m.hippo_only)
        return xh

    def features(self, z):
        """z [B', 1, L] -> per-token spikes [B', N, D]."""
        if self.kind == 'mixer':
            h = self.inner.forward_parts(z)[4]                              # [N, B', 1, D]
            return h[:, :, 0].transpose(0, 1)
        return self.step_features(z).mean(0)                               # [B', N, D]

    def forward(self, x):
        B, L, C = x.shape
        means = x.mean(1, keepdim=True).detach()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x = x / stdev
        z = x.permute(0, 2, 1).reshape(B * C, 1, L)
        f = self.features(z)
        y = self.head(f.mean(1) if self.head_kind == 'mean' else f.reshape(B * C, -1))   # 2026-12-01: mean = token mean [B*C, D]
        if self.tap is not None:                                           # 2026-11-03 H1: the charge, pooled as the spikes
            y = y + self.mem_readout(self.tap.charge.mean(0).reshape(B * C, -1))
        y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)                # [B, H, C]
        return y * stdev + means
