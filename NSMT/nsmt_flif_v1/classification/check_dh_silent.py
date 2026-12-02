"""MODI 2026-12-02 (nswap results, report only; no training): does the DH-SNN Neocortex readout depend on the input?
For every DH run of flif-v1-ett-nswap / flif-v1-mitbih-nswap (the tested weights), one pass over the whole test set with a forward hook
on the Neocortex time block (readout memd = the last DH layer's soma membrane, [N tokens, B', 1, D]): per token position, the largest
difference between any test sample's readout and the first sample's (input dependence), and the largest difference between token
positions of the first sample (position dependence). Also counts the spikes of each DH layer on the same pass. A run whose DH layer
before the readout layer never spikes must have an input-independent readout (difference exactly 0): that is checked, not assumed.
Writes forecasting/results/flif-v1-nswap-dhsilent.{md,json}.
usage (classification folder): python check_dh_silent.py
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import order_eval_p32 as OE   # noqa: E402
import order_eval_rand as OR  # noqa: E402
import order_eval_nswap as N  # noqa: E402

OUT = os.path.join(OE.FC, 'flif-v1-nswap-dhsilent')


def one(task, k, d):
    if task == 'ett':
        m, body, a = OE.build(d['dir'])
    else:
        m, body, a = OR.build('mb', d['dir'])
    N.check_config(task, 'dh', a, body, f'{task} dh {k}')
    st = dict(ref=None, in_diff=0., pos_diff=None, n=0)
    spikes = {}

    def hook_tb(mod, inp, out):
        o = out.detach().double()                                  # [N, B', 1, D]
        if st['ref'] is None:
            st['ref'] = o[:, :1].clone()
            st['pos_diff'] = float((o[:, 0] - o[:1, 0]).abs().max())
        st['in_diff'] = max(st['in_diff'], float((o - st['ref']).abs().max()))
        st['n'] += o.shape[1]

    def hook_layer(name):
        def fn(mod, inp, out):
            spikes[name] = spikes.get(name, 0.) + float(out.detach().sum())
        return fn

    hs = [body.time_block.register_forward_hook(hook_tb)]
    for name, mod in body.named_modules():
        if type(mod).__name__ == 'DHNeoLayer':
            hs.append(mod.register_forward_hook(hook_layer(name)))
    if task == 'ett':
        v, _ = OE.evaluate(m, a)
        ok = abs(v - float(d['mse'])) <= 2e-6
    else:
        v, _, _ = OR.evaluate('mb', m, a)
        ok = abs(v - float(d['f1'])) <= 1e-6
    for h in hs:
        h.remove()
    if not ok:
        raise RuntimeError(f'{task} {k}: metric {v} != logged')
    if sorted(spikes) != ['encoding_neo.layer', 'time_block.Mem.0', 'time_block.Mem.1']:
        raise RuntimeError(f'{task} {k}: DH layers {sorted(spikes)}')
    upstream_silent = spikes['time_block.Mem.0'] == 0
    if upstream_silent and st['in_diff'] != 0.:
        raise RuntimeError(f'{task} {k}: layer 0 silent but readout differs across samples by {st["in_diff"]}')
    del m, body
    torch.cuda.empty_cache()
    return dict(task=task, key=list(k), spikes=spikes, readout_input_diff=st['in_diff'], readout_position_diff=st['pos_diff'],
                samples=st['n'], layer0_silent=upstream_silent)


def main():
    rows = [one(t, k, d) for t, m, k, d in N.runs() if m == 'dh']
    if len(rows) != 15:
        raise RuntimeError(f'{len(rows)} DH runs')
    L = ['# DH-SNN Neocortex: does the readout depend on the input? (test set, tested weights; report only)', '',
         'readout = memd of the last DH layer. input diff = largest |readout(sample) − readout(first sample)| over all test samples, '
         'token positions and units; position diff = largest |readout(token t) − readout(token 0)| of the first sample. spikes = total '
         'spike count of the DH layer over the test pass.', '',
         '| task | run | spikes input / layer 0 / layer 1 | input diff | position diff | layer 0 silent |', '|---|---|---|---|---|---|']
    for r in rows:
        s = r['spikes']
        L.append(f"| {'ETT' if r['task'] == 'ett' else 'MIT-BIH'} | {' '.join(map(str, r['key']))} | {s['encoding_neo.layer']:.0f} / "
                 f"{s['time_block.Mem.0']:.0f} / {s['time_block.Mem.1']:.0f} | {r['readout_input_diff']:.3g} | {r['readout_position_diff']:.3g} | "
                 f"{'yes' if r['layer0_silent'] else 'no'} |")
    n_ind = sum(r['readout_input_diff'] == 0 for r in rows if r['task'] == 'ett')
    L += ['', f'ETT runs whose readout is identical for every test sample: {n_ind} / 12 (checked: every run with a silent layer 0 is one).']
    json.dump(rows, open(OUT + '.json', 'w'), indent=1)
    open(OUT + '.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('all checks passed')


if __name__ == '__main__':
    main()
