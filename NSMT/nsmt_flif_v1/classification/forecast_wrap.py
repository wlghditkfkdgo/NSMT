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
MODI 2026-12-15 (qa17 / E18, bounded attention + prefix; user request 12-15 item 3): prefix_len = Lp > 0 splits the input window
[B, Lp + Lr, C] into a prefix (the first Lp samples) and the recent window (the last Lr samples; the inner model is built for Lr).
The window normalisation then uses the recent window's statistics only, and the normalised prefix is clipped to +-sqrt(Lr - 1) (the
largest magnitude a normalised recent sample can take; 12-16, Codex plan audit W P1-1: with a near-constant recent window the
normalised ETTh2 prefix reached |z| ~ 1176 and the 1-epoch Spikformer(DE) prefix model collapsed to the recent-mean forecast). Prefix tokens: patch P / step S over the prefix without
padding (Np = (Lp - P) / S + 1; the last one ends at the boundary); recent tokens: the inner model's own patching of the recent
window. prefix_use: 'neo' (dual-path model) = the Neocortex reads the Np prefix tokens then the N recent tokens (myModel.
neo_prefix_forward; attention, query and head see the N recent tokens only); 'none' = the prefix is not read (the recent window alone,
= a state reset at the prefix boundary); 'all' (Spikformer(DE), hippo_ssa) = the attention reads all Np + N tokens and the head
reads the last N. prefix_mode ('neo' only): 'real'; 'blank' = every prefix token is 0 (a content-free prefix of the same length, in
training and evaluation); 'shuffle' = the prefix tokens in a per-sample random order in training and one fixed order in evaluation
(token_order.TokenShuffle). Flat head only; no aux losses. prefix_len 0 (default): unchanged.
MODI 2026-12-16 (qa18; user request 12-16 items 1 / 1': SpikF's temporal synchronization taken alone, for forecasting performance):
forward_steps(x) = the forecast of every hippocampus step [T_h, B, H, C] (the flat head on step k's flattened spikes, the window
normalisation undone), used only by the training loss of train_forecast.py --step_loss 1 (the mean of the T_h per-step L1 losses
against the same target, as SpikF's training loop with the target repeated T times). The head-input dropout uses one mask shared by
the T_h steps, drawn as head_drop(ones) of the shape forward() drops (the same random numbers as forward()), so with a linear head
the step mean equals forward() on the same random state. Evaluation, early stopping and model selection use forward() (unchanged).
'dual' / 'ssa' with the flat head, no prefix, no aux losses. Not called otherwise: every existing path is unchanged.
"""
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

from neo_mixer import NeoMixer
from model import myModel
from token_order import TokenShuffle, permute_tokens                # MODI 2026-12-15 (qa17 / E18)

__all__ = ['Forecaster']


class Forecaster(nn.Module):
    def __init__(self, inner, embed_dim, pred_len, bias=False, head_kind='flat', head_dim=8, seq_len=None, head_dropout=0.,
                 prefix_len=0, prefix_use='none', prefix_mode='real', shuffle_seed=0):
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
        # MODI 2026-12-15 (qa17 / E18): the prefix options (see the module docstring); checked after the heads (no RNG here).
        self.prefix_len, self.prefix_use, self.prefix_mode, self.n_prefix = int(prefix_len), str(prefix_use), str(prefix_mode), 0
        self.prefix_shuffle = None
        if self.prefix_len < 0 or self.prefix_use not in ('none', 'neo', 'all') or self.prefix_mode not in ('real', 'blank', 'shuffle'):
            raise ValueError('prefix_len >= 0, prefix_use in {none, neo, all}, prefix_mode in {real, blank, shuffle}')
        if self.prefix_len == 0:
            if self.prefix_use != 'none' or self.prefix_mode != 'real':
                raise ValueError('prefix_use / prefix_mode need prefix_len > 0')
        else:
            m = inner
            P, S = int(m.patch_size), int(m.stride)
            if self.prefix_len < P or (self.prefix_len - P) % S:
                raise ValueError(f'prefix_len {self.prefix_len}: >= patch {P} and (prefix_len - patch) a multiple of the step {S}')
            self.n_prefix = (self.prefix_len - P) // S + 1
            if head_kind != 'flat' or getattr(m, 'in_channels', 1) != 1 or getattr(m, 'token_lpad', 0):
                raise NotImplementedError('prefix: flat head, channel-independent rows, no token_lpad')
            if self.kind == 'ssa':
                if self.prefix_use not in ('none', 'all') or self.prefix_mode != 'real':
                    raise NotImplementedError("prefix on the Spikformer(DE) model: prefix_use none / all, prefix_mode real")
                want = (self.n_prefix, True) if self.prefix_use == 'all' else (0, False)
                if (m.prefix_tokens, m.prefix_attn) != want:
                    raise RuntimeError(f'prefix_use {self.prefix_use}: inner model built with prefix_tokens / prefix_attn '
                                       f'{(m.prefix_tokens, m.prefix_attn)}, expected {want}')
            elif self.kind == 'dual':
                if self.prefix_use not in ('none', 'neo') or (self.prefix_mode != 'real' and self.prefix_use != 'neo'):
                    raise NotImplementedError("prefix on the dual-path model: prefix_use none / neo; blank / shuffle with neo only")
                if (m.prefix_tokens, m.prefix_attn) != (self.n_prefix, False):
                    raise RuntimeError(f'inner model built with prefix_tokens / prefix_attn {(m.prefix_tokens, m.prefix_attn)}, '
                                       f'expected {(self.n_prefix, False)}')
                if self.prefix_use == 'neo' and m.neo_memoryless:
                    raise NotImplementedError('prefix_use neo: not with neo_memoryless (no state crosses tokens; use none)')
                if getattr(m, 'res_mode', 'iand') != 'iand' or getattr(m, 'neo_current', 0) or getattr(m, 'neo_from_hippo', False) \
                        or getattr(m, 'neo_kd_w', 0.) > 0:
                    raise NotImplementedError('prefix: not with res_mode ms / neo_current / neo_from_hippo / neo_kd_w')
            else:
                raise NotImplementedError('prefix: not for the Neo-mixer')
            if self.prefix_mode == 'shuffle':
                self.prefix_shuffle = TokenShuffle(self.n_prefix, shuffle_seed)

    def _prefix_tok(self, zp):
        """MODI 2026-12-15 (qa17 / E18): prefix rows zp [B', 1, Lp] -> prefix tokens [Np, B', 1, P] (no padding), after prefix_mode."""
        m = self.inner
        p = zp.unfold(-1, int(m.patch_size), int(m.stride))               # [B', 1, Np, P]
        if p.shape[2] != self.n_prefix:
            raise RuntimeError(f'{p.shape[2]} prefix tokens, expected {self.n_prefix}')
        tok = p.permute(2, 0, 1, 3).contiguous()                           # [Np, B', 1, P]
        if self.prefix_mode == 'blank':
            return torch.zeros_like(tok)
        if self.prefix_mode == 'shuffle':
            return permute_tokens(tok, 0, self.prefix_shuffle.perms(tok.shape[1], tok.device, self.training))
        return tok

    def _prefix_step_features(self, z):
        """MODI 2026-12-15 (qa17 / E18): step_features for prefix_len > 0; z [B', 1, Lp + Lr] -> [T_h, B', N, D] (recent tokens)."""
        m = self.inner
        if self.aux or self.aux_past:
            raise NotImplementedError('prefix: no aux losses')
        zp, zr = z[..., :self.prefix_len], z[..., self.prefix_len:]
        patched, neo_r = m._tokens_mc(zr)                                  # [T_h, B', N, P], [N, B', 1, P] (recent window)
        if self.kind == 'ssa':
            if self.prefix_use == 'all':
                tp = self._prefix_tok(zp)                                  # [Np, B', 1, P] -> [T_h, B', Np, P] (exact repeats)
                hp = tp[:, :, 0].transpose(0, 1).unsqueeze(0).expand(m.T_h, -1, -1, -1)
                out = m.hippo_blocks(m.encoding(torch.cat([hp, patched], 2)), None)
                return out[:, :, self.n_prefix:]
            return m.hippo_blocks(m.encoding(patched), None)
        xh = m.encoding(patched)
        if self.prefix_use == 'neo':
            x_neo = m.neo_prefix_forward(torch.cat([self._prefix_tok(zp), neo_r], 0), self.n_prefix, zr.clone().detach())
        else:
            x_neo = m.neo_forward(neo_r, zr.clone().detach())[1]
        return m.hippo_blocks(xh, x_neo)

    @property
    def train_mode(self):
        return self.inner.train_mode

    @train_mode.setter
    def train_mode(self, v):
        self.inner.train_mode = v

    def step_features(self, z):
        """'ssa' / 'dual': z [B', 1, L] -> per-step hippocampus spikes [T_h, B', N, D] (the head input before the T_h mean)."""
        m = self.inner
        if getattr(m, 'neo_late_fuse', False) and (self.aux or self.aux_past):   # MODI 2026-12-15 (qa17): late fusion in forecasting
            raise NotImplementedError('neo_late_fuse: not with the aux losses')    # ([u0; state] reaches hippo_blocks as in myModel.forward)
        if self.prefix_len:                                                # MODI 2026-12-15 (qa17 / E18)
            return self._prefix_step_features(z)
        patched, neo_in = m._tokens_mc(z)                                  # [T_h, B', N, P], [N, B', 1, P]
        if getattr(m, 'rr_mode', 'none') != 'none':                        # MODI 2026-12-27 (qa36 / E38): repeated retrieval
            if self.kind != 'dual' or self.aux or self.aux_past:            # (retrieval.py; no prefix: the prefix branch returned above)
                raise NotImplementedError('rr_mode: the dual-path forecaster without aux losses')
            from retrieval import rr_hippo
            return rr_hippo(m, patched, neo_in, z.clone().detach())[0]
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
        if self.prefix_len:                                                # MODI 2026-12-15 (qa17 / E18): recent-window statistics only
            if L <= self.prefix_len:
                raise RuntimeError(f'input length {L} <= prefix_len {self.prefix_len}')
            xr = x[:, self.prefix_len:]
            means = xr.mean(1, keepdim=True).detach()
            stdev = torch.sqrt(torch.var(xr - means, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
            x = (x - means) / stdev
            c = float(L - self.prefix_len - 1) ** 0.5                     # 12-16 (Codex W P1-1): the prefix within the recent range
            x = torch.cat([x[:, :self.prefix_len].clamp(-c, c), x[:, self.prefix_len:]], 1)
            z = x.permute(0, 2, 1).reshape(B * C, 1, L)
            f = self.features(z).reshape(B * C, -1)                        # flat head on the N recent tokens (as below)
            if self.head_drop is not None:
                f = self.head_drop(f)
            return self.head(f).reshape(B, C, self.pred_len).permute(0, 2, 1) * stdev + means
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

    def forward_steps(self, x):
        """MODI 2026-12-16 (qa18, see the module docstring): x [B, L, C] -> per-hippocampus-step forecasts [T_h, B, H, C]."""
        if self.kind not in ('dual', 'ssa') or self.head_kind != 'flat' or self.prefix_len or self.aux or self.aux_past \
                or getattr(self.inner, 'neo_kd_w', 0.) > 0:
            raise NotImplementedError('forward_steps: dual-path / Spikformer(DE) forecasters with the flat head, no prefix, no aux losses')
        B, L, C = x.shape
        means = x.mean(1, keepdim=True).detach()                          # the window normalisation of forward()
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
        x = x / stdev
        z = x.permute(0, 2, 1).reshape(B * C, 1, L)
        s = self.step_features(z)                                          # [T_h, B', N, D]
        T = s.shape[0]
        f = s.reshape(T, B * C, -1)                                        # [T_h, B', N*D]
        if self.head_drop is not None:                                     # one mask for all T_h steps (forward()'s random numbers)
            f = f * self.head_drop(torch.ones_like(f[0]))
        y = self.head(f).reshape(T, B, C, self.pred_len).permute(0, 1, 3, 2)   # [T_h, B, H, C]
        return y * stdev.unsqueeze(0) + means.unsqueeze(0)
