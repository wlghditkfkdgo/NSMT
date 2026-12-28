"""MODI 2026-12-28 (qa37 / E39): build checks on random inputs (no data file is read; one GPU).

usage (from classification/): python -I -B check_qa37_build.py
  b1 TokenShuffle: fixed -1 = the previous implementation (training draws and the evaluation order); fixed k = one order, no random draw
  b2 --neo_shuffle_fixed: same initial parameters as F and S; in training mode every sample's Neocortex input is the k-order, the output
     is back on the original positions, the hippocampus input is untouched; k = 0 equals S in evaluation mode
  b3 decompose(): against a plain numpy loop; norms, directions, means; rows without deviation are left alone
  b4 control: the channel shift keeps the size per step, beat and token; tail() = block_out + head
"""
import os
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_qa37 as e37                                                # noqa: E402
import eval_qa36 as e36                                                # noqa: E402
import retrieval as rr                                                 # noqa: E402
from token_order import TokenShuffle                                   # noqa: E402
from load_model import LOAD_MODEL                                      # noqa: E402
from config import set_random_seed                                     # noqa: E402

FAIL = []


def ok(name, cond, info=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  ({info})' if info else ''), flush=True)
    if not cond:
        FAIL.append(name)


class OldShuffle:                                                      # the f8509ce61 implementation, copied
    def __init__(self, n, seed):
        self.n, self.seed = int(n), int(seed)
        self.gen = None
        self.eval_perm = torch.as_tensor(np.random.default_rng(0).permutation(self.n))

    def perms(self, B, device, training):
        if not training:
            return self.eval_perm.to(device).unsqueeze(0).expand(B, -1)
        if self.gen is None or self.gen.device != torch.device(device):
            self.gen = torch.Generator(device=device); self.gen.manual_seed(self.seed + 1)
        return torch.argsort(torch.rand(B, self.n, generator=self.gen, device=device), dim=1)


def b1():
    d = torch.device('cuda:0')
    a, b = TokenShuffle(24, 42), OldShuffle(24, 42)
    same = all(torch.equal(a.perms(B, d, t), b.perms(B, d, t)) for B, t in ((512, True), (512, True), (17, False), (361, True)))
    ok('b1 default = previous', same)
    st = torch.cuda.get_rng_state()
    for k in (0, 1, 2):
        f = TokenShuffle(24, 42, k)
        want = torch.as_tensor(np.random.default_rng(k).permutation(24))
        p = [f.perms(B, d, t).cpu() for B, t in ((5, True), (7, True), (3, False))]
        ok(f'b1 fixed {k}', all(torch.equal(q, want.unsqueeze(0).expand(len(q), -1)) for q in p) and f.gen is None)
    ok('b1 no random draw', torch.equal(st, torch.cuda.get_rng_state()))


def model(args, **kw):
    a = types.SimpleNamespace(**{**args, **kw})
    set_random_seed(42)
    return LOAD_MODEL[a.model](a, True).cuda()


def b2(cfg):
    x = torch.rand(6, 1, 187, device='cuda') * (torch.rand(6, 1, 187, device='cuda') > .3)
    f = model(cfg, neo_shuffle=False)
    s = model(cfg, neo_shuffle=True)
    for k in (0, 1, 2):
        m = model(cfg, neo_shuffle=True, neo_shuffle_fixed=k)
        sd = [z.state_dict() for z in (f, s, m)]
        ok(f'b2 same initial parameters (k {k})', all(list(z) == list(sd[0]) and all(torch.equal(z[q], sd[0][q]) for q in z) for z in sd[1:]))
        perm = np.random.default_rng(k).permutation(24)
        got = {}
        h = m.encoding_neo.register_forward_pre_hook(lambda mod, inp: got.__setitem__('in', inp[0].detach().clone()))
        for train in (True, False):
            m.train(train)
            m.train_mode = 'training' if train else 'testing'
            with torch.no_grad():
                p, n = m._tokens_mc(x)
                bn = {q: v.clone() for q, v in m.state_dict().items()}
                e, o = m.neo_forward(n, x)
                ok(f'b2 k {k} train {train}: every sample in the fixed order', torch.equal(got['in'], n[torch.as_tensor(perm).cuda()]))
                m.load_state_dict(bn)                                  # the running statistics of the first call are put back
                e2, u0 = m.encoding_neo(n[torch.as_tensor(perm).cuda()], return_pre=True)
                o2 = m.time_block(e2, x, u0=u0, readout='memd')
                inv = torch.as_tensor(np.argsort(perm)).cuda()
                ok(f'b2 k {k} train {train}: output on the original positions', torch.equal(o, o2[inv]) and torch.equal(e, e2[inv]))
                m.load_state_dict(bn)
        h.remove()
        if k == 0:
            s.load_state_dict(m.state_dict())
            for z in (s, m):
                z.eval(); z.train_mode = 'testing'
            with torch.no_grad():
                a_, b_ = s(x), m(x)
            a_, b_ = [z[0] if isinstance(z, tuple) else z for z in (a_, b_)]
            ok('b2 k 0 = S in evaluation mode', torch.equal(a_, b_))
    try:
        model(cfg, neo_shuffle=False, neo_shuffle_fixed=1)
        ok('b2 fixed without neo_shuffle refused', False)
    except ValueError:
        ok('b2 fixed without neo_shuffle refused', True)


def b3():
    g = torch.Generator().manual_seed(0)
    S = torch.randn(3, 4, 24, generator=g) * 2 + .7
    S2 = S + torch.randn(3, 4, 24, generator=g) * .5 - .2
    S[0, 0], S2[1, 1], S[2, 2], S2[2, 2] = 1.5, -.25, 0., 0.           # constant rows: no deviation
    st, okm, _ = e37.decompose(S, S2)
    bad = 0.
    for i in range(3):
        for j in range(4):
            a, b = S[i, j].numpy().astype(np.float64), S2[i, j].numpy().astype(np.float64)
            m1, m2 = a.mean(), b.mean()
            d1, d2 = a - m1, b - m2
            n1, n2 = np.sqrt((d1 ** 2).sum()), np.sqrt((d2 ** 2).sum())
            zero = min(n1, n2) < 1e-6
            want = dict(full=b, dev=m1 + d2, mean=m2 + d1, dir=a if zero else m1 + n1 * d2 / n2, mag=a if zero else m1 + n2 * d1 / n1,
                        rdir=b if zero else m2 + n2 * d1 / n1, rmag=b if zero else m2 + n1 * d2 / n2)
            if bool(okm[i, j, 0]) == zero:
                bad = 9.
            for k, v in want.items():
                bad = max(bad, float(np.abs(st[k][i, j].numpy() - v).max()))
    ok('b3 decompose = the numpy loop', bad < 5e-7, f'max |diff| {bad:.1e}')
    ok('b3 whole replacement is exact', torch.equal(st['full'], S2))
    st, okm, _ = e37.decompose(S, S.clone())
    ok('b3 no change -> every state = the original', all(torch.equal(v, S) for v in st.values()))


def b4(cfg):
    m = model(cfg, neo_shuffle=False, ssa_pe=0).eval()
    m.train_mode = 'testing'
    x = torch.rand(6, 1, 187, device='cuda')
    T = types.SimpleNamespace(inner=m, head=lambda H, ctx: m.head(m._pool(H)).mean(0))
    with torch.no_grad():
        p, n = m._tokens_mc(x)
        E, x_neo, K, V = e36.hippo_F(m, p, n, x)
        S, A, H = e36.attend(m, E, x_neo, K, V)
        out, sp = e37.tail(T, E, A)
        own = m(x)
        own = own[0] if isinstance(own, tuple) else own
        ok('b4 tail = block_out + head = the model', torch.equal(out, T.head(H, None)) and torch.equal(out, own))
        dA = torch.randn_like(A)
        for s in e37.SHIFTS:
            r = torch.roll(dA, s, dims=-1)
            hd = lambda z: (z.reshape(*z.shape[:-1], 8, 48) ** 2).sum(-1)
            ok(f'b4 shift {s}: same size, whole heads moved', torch.allclose((r ** 2).sum(-1), (dA ** 2).sum(-1), rtol=1e-6)
               and torch.equal(hd(r), torch.roll(hd(dA), s // 48, dims=-1)))


if __name__ == '__main__':
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    torch.use_deterministic_algorithms(True)
    run = [l[4:].strip() for l in open(os.path.join(HERE, 'results/flif-v1-qa36/runs/mit-c8s8-F-s42/run_dir.txt')) if l.startswith('run ')][0]
    cfg = torch.load(os.path.join(run, 'model_state', 'config.pt'), map_location='cpu')
    cfg['device'] = torch.device('cuda:0')
    b1(); b3()
    for pe in (0, 1):
        print(f'-- ssa_pe {pe}'); b2(dict(cfg, ssa_pe=pe))
    b4(cfg)
    print('ALL PASS' if not FAIL else f'FAILED: {FAIL}')
    sys.exit(bool(FAIL))
