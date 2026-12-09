"""MODI 2026-12-09 (user 12-09 "AD aux를 기존 NSMT 것으로 하는 것에 대해서 ... 발화가 어떻게 달라지는 지 실험을 통해 분석해줘"; report only, no
training, pre-registered in docs/MODI_PROJECT_LOG.md): firing of the trained pop LIF (나) models without aux / with the accumulation aux /
with NSMT's AD aux (SMD / PSM x seeds 42 / 7 / 2026, cap 100; the run folders summarize_adnsaux.py --part nsaux loads, with all its
checks). For every run: the best-validation weights (model_state/best+model.pt, strict load) on the first --batches test batches
(loader order, no shuffle), forward hooks on every spiking neuron module:
  Neocortex layers (encoding_neo, time_block; outputs [N tokens, rows, 1, D]): firing rate per token position, overall rate, and the
    share of silent units (the D features of the layer that never fire in the subset) and of always-firing units (rate > 0.9);
  hippocampus layers: overall rate and share of silent / always-firing features (last axis);
  the Neocortex readout (membrane before reset, what the hippocampus queries and what NSMT's decoder reads): mean |value| per token.
Per model x dataset: the mean over the 3 seeds. Output: results/flif-v1-ad-nsaux-firing.md / .json.
usage (anomaly_detection folder): python diag_nsaux_firing.py [--root <nsmt_flif_v1 folder>] [--batches 20]
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_adnsaux as SN   # noqa: E402

C = os.path.join(os.path.dirname(HERE), 'classification')
sys.path.insert(0, C)
sys.path.append(os.path.join(os.path.dirname(HERE), 'forecasting'))
import torch                                          # noqa: E402
from types import SimpleNamespace as NS               # noqa: E402
from spikingjelly.clock_driven import functional      # noqa: E402
from load_model import LOAD_MODEL                     # noqa: E402
from forecast_wrap import Forecaster                  # noqa: E402
from energy import FiringRateRecorder, NEO_PREFIXES   # noqa: E402
from data_provider.data_factory import data_provider  # noqa: E402


def runs(root):
    """the 18 run folders, loaded with every check of summarize_adnsaux.py --part nsaux."""
    B = SN.build_nsaux(root)
    return {c: {k: B['M'][c][k]['dir'] for k in SN.K6} for c in ('none', 'acc', 'nsaux')}


def build(d):
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cuda'))
    torch.manual_seed(0)
    body = LOAD_MODEL[a.model](a, True)
    m = Forecaster(body, a.embed_dim, a.seq_len, bias=a.bias, seq_len=a.seq_len)
    sd = torch.load(os.path.join(d, 'model_state', 'best+model.pt'), map_location='cpu')
    m.load_state_dict(sd)                                                  # strict
    m = m.cuda().eval(); m.train_mode = 'testing'
    return m, body, a


@torch.no_grad()
def measure(d, batches):
    m, body, a = build(d)
    types = FiringRateRecorder.TYPES
    S = {}

    def hook(name):
        def fn(mod, inp, out):
            o = (out[0] if isinstance(out, tuple) else out).detach().float()
            s = S.setdefault(name, dict(neo=name.startswith(NEO_PREFIXES), tok=None, n=0, feat=None, cnt=0))
            if s['neo']:
                t = o.reshape(o.shape[0], -1).mean(1)                       # per token position
                s['tok'] = t.double().cpu() * o[0].numel() if s['tok'] is None else s['tok'] + t.double().cpu() * o[0].numel()
            f = o.reshape(-1, o.shape[-1])
            s['feat'] = f.sum(0).double().cpu() if s['feat'] is None else s['feat'] + f.sum(0).double().cpu()
            s['cnt'] += f.shape[0]
            s['n'] += o[0].numel()
        return fn
    hs = [mod.register_forward_hook(hook(n)) for n, mod in body.named_modules() if isinstance(mod, types) or getattr(mod, '_fr_record', False)]
    rd = dict(tok=None, n=0)
    orig = body.neo_forward

    def wrap(*aa, **kk):
        r = orig(*aa, **kk)
        x = r[1].detach().float()
        t = x.abs().reshape(x.shape[0], -1).mean(1).double().cpu() * x[0].numel()
        rd['tok'] = t if rd['tok'] is None else rd['tok'] + t
        rd['n'] += x[0].numel()
        return r
    body.neo_forward = wrap
    da = NS(data=a.data, task_name='anomaly_detection', root_path=a.root_path, seq_len=a.seq_len, batch_size=a.batch_size, num_workers=0,
            embed='timeF', freq='h')
    _, dl = data_provider(da, 'test')
    functional.reset_net(m)
    nb = 0
    try:
        for x, _ in dl:
            m(x.float().cuda()); functional.reset_net(m)
            nb += 1
            if nb >= batches:
                break
    finally:
        del body.neo_forward
        for h in hs:
            h.remove()
    out = {}
    for name, s in S.items():
        rate = s['feat'] / s['cnt']
        r = dict(path='neo' if s['neo'] else 'hippo', rate=float(s['feat'].sum() / (s['cnt'] * rate.numel())),
                 silent=float((rate == 0).double().mean()), always=float((rate > 0.9).double().mean()), D=int(rate.numel()))
        if s['neo']:
            r['per_token'] = [float(v) for v in (s['tok'] / s['n'])]
        for v in (r['rate'], r['silent'], r['always'], *r.get('per_token', [])):
            if not math.isfinite(v):
                raise SystemExit(f'{d}: non-finite firing value for {name}')
        out[name] = r
    out['_readout_abs_per_token'] = [float(v) for v in (rd['tok'] / rd['n'])]
    return out, nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(HERE))
    ap.add_argument('--batches', type=int, default=20)
    a = ap.parse_args()
    R = runs(a.root)
    J = {}
    for c, G in R.items():
        for (ds, s), d in G.items():
            r, nb = measure(d, a.batches)
            J.setdefault(c, {}).setdefault(ds, {})[s] = dict(dir=d, batches=nb, layers=r)
            print(f'{c} {ds} {s}: {nb} batches, ' + ', '.join(f"{k.split('.')[0]}..{k.split('.')[-2] if '.' in k else ''} {v['rate']:.4f}"
                                                              for k, v in r.items() if not k.startswith('_')), flush=True)
    names = {'none': 'no aux', 'acc': 'accumulation aux', 'nsaux': 'NSMT aux'}
    L = [f'# AD firing diagnostic: pop LIF (나) no aux / accumulation aux / NSMT aux (first {a.batches} test batches, mean of seeds 42 / 7 / 2026)', '']
    for ds in SN.DS2:
        mods = [k for k in J['none'][ds]['42']['layers'] if not k.startswith('_')]
        L += [f'## {ds}', '', '| layer | ' + ' | '.join(f'{names[c]}: rate / silent / >0.9' for c in names) + ' |', '|---|---|---|---|']
        for k in mods:
            cells = []
            for c in names:
                v = [J[c][ds][s]['layers'][k] for s in SN.SEEDS]
                cells.append(f"{st.mean(x['rate'] for x in v):.4f} / {st.mean(x['silent'] for x in v):.3f} / {st.mean(x['always'] for x in v):.3f}")
            L.append(f'| {k} | ' + ' | '.join(cells) + ' |')
        L += ['', f'### {ds}: Neocortex firing rate per token position (first, middle, last token; last Neocortex layer and embedding)', '']
        neo = [k for k in mods if J['none'][ds]['42']['layers'][k]['path'] == 'neo']
        for k in (neo[0], neo[-1]):
            L += [f'{k}:', '', '| model | ' + ' | '.join(f't{i}' for i in range(len(J['none'][ds]['42']['layers'][k]['per_token']))) + ' |',
                  '|---|' + '---|' * len(J['none'][ds]['42']['layers'][k]['per_token'])]
            for c in names:
                pt = [st.mean(J[c][ds][s]['layers'][k]['per_token'][i] for s in SN.SEEDS)
                      for i in range(len(J[c][ds]['42']['layers'][k]['per_token']))]
                L.append(f'| {names[c]} | ' + ' | '.join(f'{x:.3f}' for x in pt) + ' |')
            L.append('')
        L += [f'### {ds}: Neocortex readout mean |value| per token (what the hippocampus queries and NSMT\'s decoder reads)', '',
              '| model | ' + ' | '.join(f't{i}' for i in range(len(J['none'][ds]['42']['layers']['_readout_abs_per_token']))) + ' |',
              '|---|' + '---|' * len(J['none'][ds]['42']['layers']['_readout_abs_per_token'])]
        for c in names:
            n = len(J[c][ds]['42']['layers']['_readout_abs_per_token'])
            pt = [st.mean(J[c][ds][s]['layers']['_readout_abs_per_token'][i] for s in SN.SEEDS) for i in range(n)]
            L.append(f'| {names[c]} | ' + ' | '.join(f'{x:.3f}' for x in pt) + ' |')
        L.append('')
    res = os.path.join(a.root, 'anomaly_detection', 'results')
    open(os.path.join(res, 'flif-v1-ad-nsaux-firing.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(J, open(os.path.join(res, 'flif-v1-ad-nsaux-firing.json'), 'w'), indent=1)
    print('\n'.join(L))


if __name__ == '__main__':
    main()
