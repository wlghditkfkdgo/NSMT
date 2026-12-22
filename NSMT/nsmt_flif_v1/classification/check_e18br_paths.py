"""MODI 2026-12-23 (qa26 / E26; Codex plan audit AZ P1-1): the batch paths of e18br_eval.py (Cap, ett_pass, mb_pass) on synthetic
models, several batches and a last incomplete batch. No checkpoint, no data. GPU (DEV of e18br_eval).
  P1 ett_pass without f0 keeps the wanted forecasts of every batch (shape, order)
  P2 ett_pass with f0 and NO wanted forecast (the registered condition path that stopped before the fix): runs, P = 0 exactly for
     the same model, every row counted, batches = ceil(W / bs)
  P3 ett_pass with f0 and the forecast also wanted: the captured forecasts = f0, P = 0
  P4 a perturbed head: P = the direct mean of |f' - f| / |f|, the pooled ratio likewise, MSE = the direct MSE
  P5 zero reference rows are left out of P and counted
  P6 fail-closed: a wanted hook that never fires, a missing per-batch forecast, two forecasts in one batch, a reference of the wrong
     length all stop
  P7 hook calls: every hook once per batch
  P8 mb_pass: logits of every batch in order, the macro-F1 by the stored rule (top-1) = torcheval on all predictions, exact ties
usage (classification folder): python -B check_e18br_paths.py
"""
import math
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import e18br_eval as E  # noqa: E402

RES = []
DEV = E.DEV


def ok(name, cond, detail=''):
    RES.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}", flush=True)


def raises(fn, frag):
    try:
        fn()
    except RuntimeError as e:
        return frag in str(e)
    return False


class SSA(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_bn, self.k_lif, self.v_lif, self.attn_lif = nn.Identity(), nn.Identity(), nn.Identity(), nn.Identity()


class Fore(nn.Module):
    """[B, L, C] -> [B, H, C]; the head output is the 'normalised forecast' [B * C, H]"""
    def __init__(self, L, H, mode=None):
        super().__init__()
        self.ssa, self.pred_len, self.mode, self.calls = SSA(), H, mode, 0
        torch.manual_seed(0)
        self.head = nn.Linear(L, H)

    def forward(self, x):
        self.calls += 1
        B, L, Cc = x.shape
        z = x.permute(0, 2, 1).reshape(B * Cc, L)
        self.ssa.q_bn(z.unsqueeze(-1))
        self.ssa.k_lif((z.unsqueeze(0) > 0).float()); self.ssa.v_lif((z.unsqueeze(0) > 0).float()); self.ssa.attn_lif(z.unsqueeze(0))
        if self.mode == 'skip' and self.calls == 2:
            f = z[:, :self.pred_len] * 0.
        else:
            f = self.head(z)
            if self.mode == 'twice':
                f = self.head(z)
        return f.reshape(B, Cc, self.pred_len).permute(0, 2, 1)


class Cls(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.ssa = SSA()
        torch.manual_seed(1)
        self.lin = nn.Linear(D, 5)

    def forward(self, x):
        self.ssa.q_bn(x.unsqueeze(-1)); self.ssa.k_lif(x.unsqueeze(0)); self.ssa.v_lif(x.unsqueeze(0)); self.ssa.attn_lif(x.unsqueeze(0))
        z = self.lin(x)
        z[::7, 1] = z[::7, 0]                                        # planted exact top-2 ties (where 0 / 1 lead)
        return z


@torch.no_grad()
def main():
    W, L, H, Cc, bs = 3 * 64 + 5, 16, 12, 7, 64                       # 4 batches, the last with 5 windows
    g = torch.Generator().manual_seed(3)
    X, Y = torch.randn(W, L, Cc, generator=g), torch.randn(W, H, Cc, generator=g)
    m = Fore(L, H).to(DEV).eval()
    nb = math.ceil(W / bs)
    with E.Cap(m, m.ssa, [], t0=0) as cap:
        P, got, calls = E.ett_pass(m, X, Y, cap, want=('f',))
        f0 = got['f'].cpu()
        ref = torch.cat([m.head(X[s:s + bs].to(DEV).permute(0, 2, 1).reshape(-1, L)).cpu() for s in range(0, W, bs)])
        ok('P1 forecasts kept for every batch', f0.shape == (W * Cc, H) and torch.equal(f0, ref) and P['nb'] == nb, f'({tuple(f0.shape)}, {P["nb"]} batches)')
        P2, got2, calls2 = E.ett_pass(m, X, Y, cap, want=(), f0=f0)
        ok('P2 f0 without a wanted forecast: runs, P = 0, all rows', got2 == {} and P2['frel'] == 0. and P2['frel_n'] == W * Cc
           and P2['frel_zero'] == 0 and P2['mse'] == P['mse'] and P2['nb'] == nb, f'(frel {P2["frel"]}, rows {P2["frel_n"]})')
        P3, got3, _ = E.ett_pass(m, X, Y, cap, want=('f',), f0=f0)
        ok('P3 f0 with the forecast wanted: capture = f0, P = 0', torch.equal(got3['f'].cpu(), f0) and P3['frel'] == 0.)
        ok('P7 hook calls once per batch', all(calls2.get(k) == nb for k in ('q', 'k', 'v', 'z', 'f')) and set(calls2) == {'q', 'k', 'v', 'z', 'f'},
           str(calls2))
        m.head.weight.add_(0.05)
        P4, _, _ = E.ett_pass(m, X, Y, cap, f0=f0)
        f1 = torch.cat([m.head(X[s:s + bs].to(DEV).permute(0, 2, 1).reshape(-1, L)).cpu() for s in range(0, W, bs)]).double()
        dd = (f1 - f0.double()).norm(dim=-1)
        dn = f0.double().norm(dim=-1)
        o = torch.cat([(m(X[s:s + bs].to(DEV)) - Y[s:s + bs].to(DEV)).cpu() for s in range(0, W, bs)]).double()   # float32 difference,
        mse = float((o ** 2).mean())                                                                                 # as ett_pass
        e1, e2, e3 = abs(P4['frel'] - float((dd / dn).mean())), abs(P4['frel_pooled'] - float(dd.sum() / dn.sum())), abs(P4['mse'] - mse) / mse
        ok('P4 perturbed head: P, pooled P and MSE = direct', max(e1, e2, e3) <= 1e-12, f'(P {P4["frel"]:.4f}; errors {e1:.0e} {e2:.0e} {e3:.0e} <= 1e-12)')
        fz = f0.clone(); fz[3] = 0.; fz[W * Cc - 1] = 0.
        P5, _, _ = E.ett_pass(m, X, Y, cap, f0=fz)
        ok('P5 zero reference rows left out and counted', P5['frel_zero'] == 2 and P5['frel_n'] == W * Cc - 2 and P5['f_den_min'] == 0.)
        ok('P6 a wanted hook that never fires stops', raises(lambda: E.ett_pass(m, X, Y, cap, want=('tok',)), 'never called'))
        ok('P6 a reference of the wrong length stops', raises(lambda: E.ett_pass(m, X, Y, cap, f0=f0[:-Cc]), 'reference forecasts'))
    for md, frag in (('skip', 'no output in this batch'), ('twice', 'a second output')):
        mm = Fore(L, H, mode=md).to(DEV).eval()
        with E.Cap(mm, mm.ssa, [], t0=0) as cap:
            ok(f'P6 {md}: stops', raises(lambda: E.ett_pass(mm, X, Y, cap, f0=f0), frag))
    # P8 mb_pass
    N, D = 2 * 512 + 37, 20
    Xm = torch.randn(N, D, generator=g)
    Ym = torch.randint(0, 5, (N,), generator=g)
    c = Cls(D).to(DEV).eval()
    with E.Cap(c, c.ssa, [], t0=0) as cap:
        Pm, gm, cm = E.mb_pass(c, Xm, cap, want=('q',), Y=Ym)
    from torcheval.metrics.functional import multiclass_f1_score
    zg = torch.cat([c(Xm[s:s + 512].to(DEV)) for s in range(0, N, 512)])
    z = zg.cpu()
    pred = zg.topk(1, 1, True, True)[1].squeeze(-1).cpu()                     # the stored rule: top-1 on the GPU (ties: GPU order)
    pcpu = z.argmax(1)
    f1 = float(multiclass_f1_score(pred, Ym, num_classes=5, average='macro'))
    t2 = z.topk(2, 1).values
    ok('P8 mb_pass logits / F1 (stored rule) / ties / calls', torch.equal(Pm['z'], z.double()) and abs(Pm['f1'] - f1) <= 1e-7
       and Pm['ties'] == int((t2[:, 0] == t2[:, 1]).sum()) and Pm['nb'] == 3 and cm.get('q') == 3 and gm['q'].shape[0] == N,
       f'(ties {Pm["ties"]}, F1 {abs(Pm["f1"] - f1):.1e}; CPU argmax differs from GPU top-1 on {int((pcpu != pred).sum())} tied rows)')
    nf = sum(1 for x in RES if not x)
    print(f'{len(RES) - nf} PASS, {nf} FAIL')
    sys.exit(1 if nf else 0)


if __name__ == '__main__':
    main()
