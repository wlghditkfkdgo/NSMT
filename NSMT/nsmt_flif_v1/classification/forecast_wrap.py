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
MODI 2026-11-04 (H6, head test): head_kind 'h6' = a linear shortcut Linear(L -> H) on the normalised input row plus a small head
on the body: per-token Linear(D -> d) applied to every binary T_h step (identical to applying it to the T_h mean: linear, no bias
here; syops then counts it as spike-driven additions), averaged over T_h, flattened, Linear(N * d -> H). body_off = True drops the
body term (shortcut alone) to measure the body's share of a trained model. Default 'flat': unchanged.
MODI 2026-12-01 (order-blind head, user request 12-01 "head가 순서를 못 보게 하는 시험도 진행(m1 vs. m2)"): head_kind 'mean' =
Linear(D -> H) on the mean over the N tokens of the same per-token features the flat head reads. The head is then blind to the token
order: any use of the order must come through the body (Neocortex; without the relative position bias the attention is order-blind).
The dual-path auxiliary decoder (weak_decoder) is never called here (plain forecasting loss), so it gets no gradient.
MODI 2026-12-02 (S3 low-rank head, user request 12-02 "S3 low-rank head로 patch 8 실험해줘"): head_kind 'lowrank' = Linear(N * D -> r) then
Linear(r -> H) on the same flattened per-token features as the flat head, no nonlinearity in between (a rank-r linear head), r =
head_dim; both layers trunc_normal(0.02) like the other heads. Default 'flat': unchanged.
MODI 2026-11-19 (aux loss): with aux = True (train_forecast.py --aux_alpha > 0) the Neocortex output of each forward is kept and
aux_rec_loss() returns NSMT's reconstruction MSE through weak_decoder; aux = False (default): unchanged.
"""
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

from neo_mixer import NeoMixer
from model import myModel

__all__ = ['Forecaster']


class Forecaster(nn.Module):
    def __init__(self, inner, embed_dim, pred_len, bias=False, head_kind='flat', head_dim=8, seq_len=None, head_dropout=0.):
        super().__init__()
        if isinstance(inner, NeoMixer):
            self.kind = 'mixer'
        elif isinstance(inner, myModel) and inner.hippo_ssa:
            self.kind = 'ssa'
        elif isinstance(inner, myModel) and inner.hippo_xattn and not (inner.no_neo or inner.hippo_only):
            self.kind = 'dual'                                             # MODI 2026-10-29
        else:
            raise NotImplementedError('Forecaster wraps neoMixer, myModel --hippo_ssa or myModel --hippo_xattn only')
        self.inner = inner
        self.inner.head = nn.Identity()
        self.num_patches, self.pred_len = inner.num_patches, int(pred_len)
        self.T = getattr(inner, 'T', None)
        self.head_kind, self.body_off = head_kind, False
        self.aux, self._x_neo = False, None                                # MODI 2026-11-19 (aux loss): set by train_forecast.py
        self.aux_past, self._past = False, None                             # MODI 2026-11-27 (accumulation aux): set by train_forecast.py
        # MODI 2026-11-19 (overfitting test): dropout on the flat head's input (training only; no parameters). 0 (default): no module,
        # so the state_dict, the RNG use and every output are unchanged. 'flat' head only.
        if not 0. <= float(head_dropout) < 1.:
            raise ValueError('head_dropout in [0, 1)')
        if head_dropout > 0 and head_kind != 'flat':
            raise NotImplementedError('head_dropout: flat head only')
        self.head_drop = nn.Dropout(float(head_dropout)) if head_dropout > 0 else None
        if head_kind == 'flat':
            self.head = nn.Linear(embed_dim * self.num_patches, self.pred_len, bias=bias)
            heads = [self.head]
        elif head_kind == 'mean':                                          # MODI 2026-12-01 (order-blind head)
            self.head = nn.Linear(embed_dim, self.pred_len, bias=bias)
            heads = [self.head]
        elif head_kind == 'lowrank':                                       # MODI 2026-12-02 (S3 low-rank head): Linear(N*D -> r)
            if int(head_dim) < 1:                                          # then Linear(r -> H), no nonlinearity; r = head_dim
                raise ValueError('lowrank head: head_dim (the rank) >= 1')
            self.head_in = nn.Linear(embed_dim * self.num_patches, int(head_dim), bias=bias)
            self.head = nn.Linear(int(head_dim), self.pred_len, bias=bias)
            heads = [self.head_in, self.head]
        elif head_kind == 'h6':                                            # MODI 2026-11-04
            self.proj = nn.Linear(embed_dim, head_dim, bias=bias)
            self.head = nn.Linear(head_dim * self.num_patches, self.pred_len, bias=bias)
            self.shortcut = nn.Linear(int(seq_len), self.pred_len, bias=bias)
            heads = [self.proj, self.head, self.shortcut]
        else:
            raise ValueError('head_kind in {flat, h6, mean, lowrank}')
        for h in heads:
            trunc_normal_(h.weight, std=.02)
            if h.bias is not None:
                nn.init.constant_(h.bias, 0)

    @property
    def train_mode(self):
        return self.inner.train_mode

    @train_mode.setter
    def train_mode(self, v):
        self.inner.train_mode = v

    def step_features(self, z):
        """'ssa' / 'dual': z [B', 1, L] -> per-step hippocampus spikes [T_h, B', N, D] (the head input before the T_h mean)."""
        m = self.inner
        if getattr(m, 'neo_late_fuse', False):                             # MODI 2026-12-15: the MIT-BIH classification model only
            raise NotImplementedError('neo_late_fuse: not in the forecasting wrapper')
        patched, neo_in = m._tokens_mc(z)                                  # [T_h, B', N, P], [N, B', 1, P]
        if getattr(m, 'neo_from_hippo', False):                            # MODI 2026-12-11 (idea A): the Neocortex on the hippocampus
            xh, x_neo = m.hippo_fed_neo(patched, z.clone().detach())       # embedding, one query per hippocampus step
            return m.hippo_blocks(xh, x_neo)
        if getattr(m, 'neo_current', 0):                                   # MODI 2026-11-21 (4-2): the Neocortex first; its output
            x_neo = m.neo_forward(neo_in, z.clone().detach())[1]           # enters the hippocampus embedding current
            xh = m.hippo_encoding(patched, x_neo)
        else:
            xh = m.encoding(patched, return_pre=(getattr(m, 'res_mode', 'iand') == 'ms'))   # MODI 2026-11-08: (spikes, stream) with ms
            x_neo = m.neo_forward(neo_in, z.clone().detach())[1] if self.kind == 'dual' else None   # [N, B', 1, D]
        if self.aux:                                                       # MODI 2026-11-19: kept for aux_rec_loss()
            self._x_neo = x_neo
        if self.aux_past and self.training:                                # MODI 2026-11-27: kept for aux_past_loss()
            self._past = (x_neo, neo_in)
        if getattr(m, 'neo_kd_w', 0.) > 0 and self.training:              # MODI 2026-12-11 (idea B): kept for aux_kd_loss()
            out = m.hippo_blocks(xh, x_neo)
            self._kd = (m.time_block._last_spk, out)
            m.time_block._last_spk = None
            return out
        return m.hippo_blocks(xh, x_neo)

    def aux_kd_loss(self):
        """MODI 2026-12-11 (idea B, user request 12-11): MSE between myModel.neo_kd_dec(last-layer Neocortex spikes) and the hippocampus
        output of the last training forward (the head input before the T_h mean, here averaged over T_h, detached), [B', N, D]. Its
        gradient reaches only the decoder and the Neocortex. 'dual' with neo_kd_w > 0 only."""
        kd = getattr(self, '_kd', None)
        if self.kind != 'dual' or kd is None or getattr(self.inner, 'neo_kd_w', 0.) <= 0:
            raise RuntimeError('aux_kd_loss: needs a dual-path forecaster with neo_kd_w > 0 and a training forward first')
        spk, out = kd
        self._kd = None
        tgt = out.detach().mean(0)                                         # [B', N, D]
        pred = self.inner.neo_kd_dec(spk[:, :, 0].transpose(0, 1))         # [N, B', 1, D] -> [B', N, D]
        if pred.shape != tgt.shape:                                        # MODI 2026-12-13 (Codex audit P2-12): no silent broadcasting
            raise RuntimeError(f'aux_kd_loss: decoder output {tuple(pred.shape)} != target {tuple(tgt.shape)}')
        return ((pred - tgt) ** 2).mean()

    def aux_past_loss(self):
        """MODI 2026-11-27 (approved plan 1-snuggly-galaxy.md): the accumulation aux of the classification models on ETT -- from the
        Neocortex output at token t (spikes, or the membrane with --neo_readout mem / memd) and a one-hot of a random lag d in 1..t,
        myModel.aux_past_dec reconstructs the input token t - d (the window-normalised patch, myModel._tokens_mc). MSE of the last
        training forward. 'dual' with --aux_past rand only."""
        if self.kind != 'dual' or self._past is None or getattr(self.inner, 'aux_past', 'none') == 'none':
            raise RuntimeError('aux_past_loss: needs a dual-path forecaster with --aux_past rand and a training forward first')
        x_neo, neo_in = self._past
        self._past = None
        tgt, rec = self.inner.past_pair(x_neo, neo_in)
        return ((tgt - rec) ** 2).mean()

    def aux_rec_loss(self):
        """MODI 2026-11-19 (aux loss, user request 11-19): NSMT's reconstruction loss for the last forward -- the dual-path
        weak_decoder (one Linear D -> P on the Neocortex output spikes only) reconstructs the auxiliary target org_x of
        myModel._tokens_mc (in training mode with keep_ratio > 0: the DCT low-pass of each row, patched like the tokens);
        mean squared error as in nsmt_flif_v1/forecasting/train.py. 'dual' only."""
        if self.kind != 'dual' or self._x_neo is None:
            raise RuntimeError('aux_rec_loss: needs a dual-path forecaster with aux = True and a forward first')
        rec_x = self.inner.weak_decoder(self._x_neo)                       # [N, B', 1, P]
        org_x = self.inner.org_x
        if org_x.shape != rec_x.shape:
            raise RuntimeError(f'aux target {tuple(org_x.shape)} vs reconstruction {tuple(rec_x.shape)}')
        rec_x, org_x = self.inner.aux_pair(rec_x, org_x)                  # MODI 2026-11-20 (aux-target memory check); 0 = unchanged
        self._x_neo = None
        return ((org_x - rec_x) ** 2).mean()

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
        if self.head_kind == 'h6':
            y = self.shortcut(z[:, 0])
            if not self.body_off:
                p = self.proj(self.features(z)) if self.kind == 'mixer' else self.proj(self.step_features(z)).mean(0)   # [B', N, d]
                y = y + self.head(p.reshape(B * C, -1))
            y = y.reshape(B, C, self.pred_len).permute(0, 2, 1)
            return y * stdev + means
        f = self.features(z)
        if self.head_kind == 'lowrank':                                    # MODI 2026-12-02 (S3): [B', N*D] -> r -> H
            y = self.head(self.head_in(f.reshape(B * C, -1))).reshape(B, C, self.pred_len).permute(0, 2, 1)
            return y * stdev + means
        if self.head_kind == 'mean':                                       # MODI 2026-12-01: [B', N, D] -> token mean [B', D]
            y = self.head(f.mean(1)).reshape(B, C, self.pred_len).permute(0, 2, 1)
            return y * stdev + means
        if self.head_drop is not None:                                     # MODI 2026-11-19 (overfitting test)
            y = self.head(self.head_drop(f.reshape(B * C, -1))).reshape(B, C, self.pred_len).permute(0, 2, 1)
            return y * stdev + means
        y = self.head(f.reshape(B * C, -1)).reshape(B, C, self.pred_len).permute(0, 2, 1)   # [B, H, C]
        return y * stdev + means
