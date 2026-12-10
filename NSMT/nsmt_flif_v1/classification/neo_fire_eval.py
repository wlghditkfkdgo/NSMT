"""MODI 2026-12-10 (user 12-10 "2. MIT-BH에서 patch32/slide16 설정, 그리고 patch 개수 11개는 너무 적은 것 아니야? Neocortex의 발화율이
유의미한지 측정해줘."; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-10): no-training measurement of the Neocortex spikes of the
trained pop LIF (나) (rd_pop_lif_memd) on MIT-BIH at 11 / 23 / 46 tokens, with the model / data / metric code of order_eval_rand.py
(imported, not copied).

Models (weights = the tested ones, model_state/best+model.pt):
  N11  patch 32 / stride 16   classification/results/flif-v1-mitbih-rd                  seeds 42 / 7 / 2026
  N23  patch 16 / stride 8    classification/results/flif-v1-mitbih-nswap  (patch=16)   seeds 42 / 7 / 2026
  N46  patch 8 / stride 4     classification/results/flif-v1-mitbih-nswap  (patch=8)    seeds 42 / 7 / 2026
What the Neocortex passes on (model.py NeoLayer.forward_ms, TemporalBlock.forward with readout memd): the stream starts at the
embedding current u0 = BN(emb_linear(token)); layer i adds c_i = BN_i(W_i s_i) with s_0 = the embedding LIF spikes and s_1 = the
Mem.0 spikes; the query is the Mem.1 soma membrane (before reset) driven by u = u0 + c_0 + c_1. The Mem.1 spikes are not used.
1. Firing (test set): per layer (embedding LIF, Mem.0, Mem.1) the rate, the rate per token position, the share of silent channels
   (no spike on the whole test set) and of channels firing at > 0.5.
2. Share of the stream that the spikes drive: over all test tokens, per channel variance of c = c_0 + c_1 and of u, summed over
   channels: var share = sum Var(c) / sum Var(u); also sum Var(u0) / sum Var(u).
3. Test-time interventions on the spikes the Neocortex uses (s_0 and s_1, i.e. the outputs of encoding_neo.emb_lif and Mem.0):
     zero_all   both set to 0 (the BN of a zero input still adds its constant)
     mean_all   both replaced by their mean over the test set per token position and channel (real-valued; keeps the average drive,
                removes what differs between samples)
     rand_all   both replaced by Bernoulli spikes at that mean (binary; generator seeded 1000 + r, r = 0 .. R-1)
     swap_all   both taken from another sample of the same batch (batch rolled by r + 1, r = 0 .. R-1)
     mean_emb / mean_mem0   mean replacement of one layer only
     zero_mem1  (check) the unused Mem.1 spikes set to 0: the predictions must not change
   drop = normal - variant test macro-F1 (%p; positive = worse), averaged over R = 3 repeats for rand / swap.
Checks (fail-closed): normal reproduces the logged f1 (|diff| <= 1e-6); config pop_lif / memd / neo_res ms / not memoryless /
no neo_shuffle / ssa_pe 0; zero_mem1 predictions identical to normal; normal metric and predictions restored exactly after the
variants; every value finite; complete and unique rows.
Reading (pre-registered, MIT-BIH clear-difference threshold): "relies" = mean drop >= 0.5 %p and drop > 0 in >= 2 of 3 seeds, else
"barely relies".
usage (classification folder): python neo_fire_eval.py --shard 0/3 | --summarize | --smoke
Rows go to results/flif-v1-mitbih-neofire/shard<i>of<k>.jsonl (an existing file is refused).
"""
import argparse
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from spikingjelly.clock_driven import functional  # noqa: E402

import order_eval_rand as OR  # noqa: E402

RES = os.path.join(HERE, 'results')
OUTD = os.path.join(RES, 'flif-v1-mitbih-neofire')
SEEDS = (42, 7, 2026)
GROUPS = (('N11', 'flif-v1-mitbih-rd', None), ('N23', 'flif-v1-mitbih-nswap', '16'), ('N46', 'flif-v1-mitbih-nswap', '8'))
R = 3
VARIANTS = ('zero_all', 'mean_all', 'rand_all', 'swap_all', 'mean_emb', 'mean_mem0')


def kv(ln):
    return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)


def runs():
    out = []
    for g, suite, patch in GROUPS:
        got = {}
        for ln in open(os.path.join(RES, suite, 'raw.txt')):
            if ln.startswith('SKIP'):
                raise RuntimeError(f'{suite}: SKIP line')
            if not ln.startswith('RESULT'):
                continue
            d = kv(ln)
            if d['cond'] != 'rd_pop_lif_memd' or d.get('patch') != patch:
                continue
            if d.get('lr') != '0.01' or d.get('val') != '0' or d.get('pe') != '0' or d.get('wdx') != '1' or d.get('epochs_run') != '30':
                raise RuntimeError(f'{suite} {g}: unexpected row (lr {d.get("lr")}, val {d.get("val")}, pe {d.get("pe")})')
            if 'stride' in d or 'hwd' in d or 'hdrop' in d:
                raise RuntimeError(f'{suite} {g}: unexpected stride / hwd / hdrop')
            k = int(d['seed'])
            if k in got:
                raise RuntimeError(f'{suite} {g}: duplicate seed {k}')
            got[k] = d
        if sorted(got) != sorted(SEEDS):
            raise RuntimeError(f'{suite} {g}: seeds {sorted(got)}')
        out += [(g, s, got[s]) for s in SEEDS]
    return out


class Probe:
    """Forward hooks: spike statistics, stream currents, and the interventions on s_0 (embedding LIF) / s_1 (Mem.0)."""
    def __init__(self, m):
        self.m = m
        self.mods = {'emb': m.encoding_neo.emb_lif, 'mem0': m.time_block.Mem[0].lif, 'mem1': m.time_block.Mem[1].lif}
        self.bns = {'u0': m.encoding_neo.emb_bn, 'c0': m.time_block.Mem[0].bn, 'c1': m.time_block.Mem[1].bn}
        self.mode = None            # None | ('stats',) | (kind, layers, r)
        self.handles = [mod.register_forward_hook(self._spk(k)) for k, mod in self.mods.items()]
        self.handles += [mod.register_forward_hook(self._cur(k)) for k, mod in self.bns.items()]
        self.reset_stats()
        self.mean = {}
        self.gen = None

    def reset_stats(self):
        self.sp = {}      # layer -> dict(sum_t [T], cnt_t, chan [D])
        self.cur = {}     # name -> rows [rows, D] of the current batch
        self.acc = None   # per-channel sums for the variance share

    def _spk(self, key):
        def fn(mod, inp, out):
            mode = self.mode
            if mode is None:
                return None
            o = out
            if mode[0] == 'stats':
                tdim_rest = tuple(range(1, o.dim()))
                st = self.sp.setdefault(key, dict(sum_t=torch.zeros(o.shape[0], dtype=torch.float64, device=o.device), cnt_t=0,
                                                  chan=None, msum=None, mcnt=0))
                st['sum_t'] += o.double().sum(dim=tdim_rest)
                st['cnt_t'] += o[0].numel()
                ch = o.double().transpose(1, 0)          # [B, T, ...]
                ch = ch.sum(dim=(0, 1))                  # [D, N'] or [N', D]
                st['chan'] = ch if st['chan'] is None else st['chan'] + ch
                ms = o.double().sum(dim=1, keepdim=True)
                st['msum'] = ms if st['msum'] is None else st['msum'] + ms
                st['mcnt'] += o.shape[1]
                return None
            kind, layers, r = mode
            if key not in layers:
                return None
            if kind == 'zero':
                return torch.zeros_like(o)
            mu = self.mean[key].to(o.dtype)
            if kind == 'mean':
                return mu.expand_as(o).contiguous()
            if kind == 'rand':
                return torch.bernoulli(mu.expand_as(o).contiguous().clamp(0, 1), generator=self.gen)
            if kind == 'swap':
                return o.roll(r + 1, dims=1)
            raise ValueError(kind)
        return fn

    def _cur(self, key):
        def fn(mod, inp, out):
            if self.mode is None or self.mode[0] != 'stats':
                return None
            o = out.detach()
            if key == 'u0':                              # [T*B, D, N'] -> rows (t, b, n') x D
                o = o.permute(0, 2, 1).reshape(-1, o.shape[1])
            self.cur[key] = o.double()
            if key == 'c1':                              # the last one of a forward: accumulate
                u0, c = self.cur['u0'], self.cur['c0'] + self.cur['c1']
                if not (u0.shape == c.shape):
                    raise RuntimeError(f'stream shapes {tuple(u0.shape)} vs {tuple(c.shape)}')
                u = u0 + c
                a = self.acc or {k: [0., 0., 0] for k in ('u0', 'c', 'u')}
                for k, v in (('u0', u0), ('c', c), ('u', u)):
                    a[k][0] = a[k][0] + v.sum(0); a[k][1] = a[k][1] + (v * v).sum(0); a[k][2] += v.shape[0]
                self.acc = a
            return None
        return fn

    def finish_stats(self):
        out = {}
        for k, st in self.sp.items():
            rate_t = (st['sum_t'] / st['cnt_t']).tolist()
            chan = st['chan'].reshape(-1)
            tot = st['cnt_t'] * len(rate_t) / chan.numel()           # elements per channel
            cr = chan / tot
            out[k] = dict(rate=float(sum(st['sum_t']) / (st['cnt_t'] * len(rate_t))), rate_t=rate_t,
                          silent=float((chan == 0).double().mean()), hi=float((cr > 0.5).double().mean()))
            self.mean[k] = (st['msum'] / st['mcnt']).float()
        var = {k: float(((v[1] / v[2]) - (v[0] / v[2]) ** 2).sum()) for k, v in self.acc.items()}
        out['var_share_spikes'] = var['c'] / var['u']
        out['var_share_u0'] = var['u0'] / var['u']
        return out

    def close(self):
        for h in self.handles:
            h.remove()


def check_cfg(a, d):
    bad = []
    for k, v in (('neo_neuron', 'pop_lif'), ('neo_readout', 'memd'), ('neo_res', 'ms')):
        if getattr(a, k, None) != v:
            bad.append(f'{k}={getattr(a, k, None)}')
    if getattr(a, 'neo_memoryless', False) or getattr(a, 'neo_shuffle', False) or int(getattr(a, 'ssa_pe', 1)) != 0:
        bad.append('memoryless / shuffle / ssa_pe')
    if bad:
        raise RuntimeError(f'{d["dir"]}: config {bad}')


def one_run(g, seed, d, reps=R):
    t0 = time.time()
    m, body, a = OR.build('mb', d['dir'])
    check_cfg(a, d)
    pr = Probe(m)
    f0, _, p0 = OR.evaluate('mb', m, a)
    if abs(f0 - float(d['f1'])) > 1e-6:
        raise RuntimeError(f'{g} seed {seed}: normal f1 {f0} != logged {d["f1"]}')
    pr.mode = ('stats',)
    fs, _, ps = OR.evaluate('mb', m, a)
    pr.mode = None
    if not torch.equal(ps, p0):
        raise RuntimeError(f'{g} seed {seed}: the statistics pass changed the predictions')
    stats = pr.finish_stats()
    row = dict(group=g, seed=seed, f1_logged=float(d['f1']), f1_normal=f0, rho_neo_logged=float(d['rho_neo']), stats=stats, drops={},
               changed={})
    plan = {'zero_all': ('zero', ('emb', 'mem0'), 1), 'mean_all': ('mean', ('emb', 'mem0'), 1), 'rand_all': ('rand', ('emb', 'mem0'), reps),
            'swap_all': ('swap', ('emb', 'mem0'), reps), 'mean_emb': ('mean', ('emb',), 1), 'mean_mem0': ('mean', ('mem0',), 1)}
    for v, (kind, layers, n) in plan.items():
        ds, ch = [], []
        for r in range(n):
            pr.gen = torch.Generator(device='cuda'); pr.gen.manual_seed(1000 + r)
            pr.mode = (kind, layers, r)
            fv, _, pv = OR.evaluate('mb', m, a)
            pr.mode = None
            ds.append(100 * (f0 - fv)); ch.append(float((pv != p0).double().mean()))
        row['drops'][v] = ds; row['changed'][v] = ch
    pr.mode = ('zero', ('mem1',), 0)
    _, _, pz = OR.evaluate('mb', m, a)
    pr.mode = None
    if not torch.equal(pz, p0):
        raise RuntimeError(f'{g} seed {seed}: the Mem.1 spikes changed the predictions (they should be unused)')
    f1b, _, pb = OR.evaluate('mb', m, a)
    if f1b != f0 or not torch.equal(pb, p0):
        raise RuntimeError(f'{g} seed {seed}: normal not restored after the variants')
    pr.close()
    vals = [row['f1_normal']] + [x for v in row['drops'].values() for x in v] + [stats['var_share_spikes'], stats['var_share_u0']]
    vals += [stats[k]['rate'] for k in ('emb', 'mem0', 'mem1')]
    if not all(math.isfinite(x) for x in vals):
        raise RuntimeError(f'{g} seed {seed}: non-finite value')
    row['time_s'] = time.time() - t0
    return row


def shard_main(shard, smoke=False):
    i, k = (int(x) for x in shard.split('/'))
    todo = runs()
    if smoke:
        todo = [todo[0]]
    mine = [t for j, t in enumerate(todo) if j % k == i]
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, ('smoke' if smoke else f'shard{i}of{k}') + '.jsonl')
    if os.path.exists(path):
        raise SystemExit(f'{path} exists')
    with open(path, 'w') as f:
        for g, s, d in mine:
            row = one_run(g, s, d, reps=1 if smoke else R)
            f.write(json.dumps(row) + '\n'); f.flush()
            print(f"{g} seed {s}: normal {row['f1_normal']:.6f}, drops " +
                  ', '.join(f"{v} {sum(x) / len(x):+.2f}" for v, x in row['drops'].items()) + f", {row['time_s']:.0f} s", flush=True)
    print('all checks passed', flush=True)


def reading(ds):
    m = sum(ds) / len(ds)
    return 'relies' if (m >= 0.5 and sum(x > 0 for x in ds) >= 2) else 'barely relies'


def summarize():
    rows = []
    for fn in sorted(os.listdir(OUTD)):
        if fn.startswith('shard') and fn.endswith('.jsonl'):
            rows += [json.loads(x) for x in open(os.path.join(OUTD, fn)) if x.strip()]
    keys = [(g, s) for g, _, _ in GROUPS for s in SEEDS]
    got = {(r['group'], r['seed']): r for r in rows}
    if len(rows) != len(keys) or set(got) != set(keys):
        raise SystemExit(f'rows {len(rows)}, keys {sorted(got)}')
    J = {'groups': {}}
    L = ['# Neocortex spikes of the trained pop LIF (나) on MIT-BIH: firing, stream share, test-time interventions (no training)', '',
         'See neo_fire_eval.py. Seeds 42 / 7 / 2026 (in this order). drop = normal - variant macro-F1 (%p; positive = worse); rand / swap: mean of R = 3.',
         'Reading: relies = mean drop >= 0.5 %p and > 0 in >= 2 / 3 seeds.', '',
         '## Firing and the share of the query stream driven by spikes', '',
         '| tokens | normal macro-F1 | rho emb LIF | rho Mem.0 | rho Mem.1 (unused) | silent channels emb / Mem.0 / Mem.1 | channels > 0.5 emb / Mem.0 / Mem.1 | var share spikes | var share u0 |',
         '|---|---|---|---|---|---|---|---|---|']
    for g, _, _ in GROUPS:
        R_ = [got[(g, s)] for s in SEEDS]
        def ms(f):
            v = [f(r) for r in R_]
            return v, sum(v) / len(v)
        def fmt(f, p='{:.4f}'):
            v, m_ = ms(f)
            return p.format(m_) + ' (' + ' / '.join(p.format(x) for x in v) + ')'
        def avg(f):
            return sum(f(r) for r in R_) / len(R_)
        L.append(f"| {g[1:]} | {fmt(lambda r: 100 * r['f1_normal'], '{:.2f}')} | {fmt(lambda r: r['stats']['emb']['rate'])} | "
                 f"{fmt(lambda r: r['stats']['mem0']['rate'])} | {fmt(lambda r: r['stats']['mem1']['rate'])} | "
                 + ' / '.join(f"{100 * avg(lambda r, k=k: r['stats'][k]['silent']):.1f} %" for k in ('emb', 'mem0', 'mem1')) + ' | '
                 + ' / '.join(f"{100 * avg(lambda r, k=k: r['stats'][k]['hi']):.1f} %" for k in ('emb', 'mem0', 'mem1')) + ' | '
                 + f"{fmt(lambda r: r['stats']['var_share_spikes'])} | {fmt(lambda r: r['stats']['var_share_u0'])} |")
        J['groups'][g] = {'seeds': R_}
    L += ['', '## Firing rate per token position (mean of 3 seeds)', '']
    for g, _, _ in GROUPS:
        R_ = [got[(g, s)] for s in SEEDS]
        for k in ('emb', 'mem0', 'mem1'):
            n = len(R_[0]['stats'][k]['rate_t'])
            rt = [sum(r['stats'][k]['rate_t'][t] for r in R_) / 3 for t in range(n)]
            L.append(f"- {g} {k}: " + ' '.join(f'{x:.3f}' for x in rt))
    L += ['', '## Test-time interventions on the spikes the Neocortex passes on (s_0 = embedding LIF, s_1 = Mem.0)', '',
          '| tokens | variant | drop %p (42 / 7 / 2026) | mean | reading | predictions changed % |', '|---|---|---|---|---|---|']
    for g, _, _ in GROUPS:
        for v in VARIANTS:
            per = [sum(got[(g, s)]['drops'][v]) / len(got[(g, s)]['drops'][v]) for s in SEEDS]
            chg = [sum(got[(g, s)]['changed'][v]) / len(got[(g, s)]['changed'][v]) for s in SEEDS]
            L.append(f"| {g[1:]} | {v} | " + ' / '.join(f'{x:+.2f}' for x in per) + f" | {sum(per) / 3:+.2f} | {reading(per)} | {100 * sum(chg) / 3:.2f} |")
            J.setdefault('readings', {})[f'{g} {v}'] = dict(drops=per, mean=sum(per) / 3, reading=reading(per))
    L += ['', 'Checks passed in every run: normal = logged f1; Mem.1 spikes unused (zero_mem1 predictions identical); normal restored after the variants.']
    open(os.path.join(RES, 'flif-v1-mitbih-neofire.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(J, open(os.path.join(RES, 'flif-v1-mitbih-neofire.json'), 'w'), indent=1)
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard'); ap.add_argument('--summarize', action='store_true'); ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.summarize:
        summarize()
    elif a.smoke:
        shard_main('0/1', smoke=True)
    elif a.shard:
        shard_main(a.shard)
    else:
        ap.error('--shard i/k | --summarize | --smoke')


if __name__ == '__main__':
    main()
