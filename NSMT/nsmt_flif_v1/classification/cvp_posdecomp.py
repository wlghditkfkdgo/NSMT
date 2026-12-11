"""Post-hoc (not pre-registered), 2026-12-12: split the 'pos' recovery of cvp_eval.py into a position-constant part and a
position-varying part. delta = mu_t^base - mu_t^memoff [N, D] (the same training sample as cvp_eval).
  posconst: memoff output + mean_t(delta)            (the average level only, the same for every token position)
  posvar:   memoff output + (delta - mean_t(delta))   (only the part of the profile that changes with the position)
memoff and pos are recomputed and must equal the stored cvp rows (fail-closed). No training; reuses cvp_eval.py unchanged.
Output rows: results/flif-v1-cvp-posdecomp/pd_<task>_<model>[_<shard>].jsonl (the run wrote them into this folder, then moved).
usage: python cvp_posdecomp.py <task mb|ett> <model base|fill> <shard> <nshard> <out.jsonl>
"""
import json
import os
import sys

import torch

CLS = os.path.dirname(os.path.abspath(__file__))   # the 2026-12-12 run used the absolute path of this folder in the wt-nsmt-fabk worktree
sys.path.insert(0, CLS)
os.chdir(CLS)
import cvp_eval as C  # noqa: E402


class Add(C.Variant):
    pass


@torch.no_grad()
def main(task, model, shard, nshard, out):
    stored = {}
    for ln in C.load_rows(task, model):
        stored[tuple(ln['key'])] = ln
    for key, d in C.runs(task, model)[shard::nshard]:
        m, body, a = C.build(task, d)
        X, Y = C.test_arrays(task, m, a)
        if task == 'mb':
            f0, _ = C.evaluate(task, m, body, a, X, Y)
            loss = lambda v: 100. * (f0 - v[0])  # noqa: E731
        else:
            mse0, _ = C.evaluate(task, m, body, a, X, Y)
            loss = lambda v: 100. * (v[0] / mse0 - 1.)  # noqa: E731
        Xf = C.train_sample(task, a, C.NFIT_MB if task == 'mb' else C.NFIT_ETT)
        _, Ff = C.outputs(task, m, body, Xf)
        _, Mf = C.outputs(task, m, body, Xf, memoff=True)
        delta = (Ff.mean(0) - Mf.mean(0)).float()
        const = delta.mean(0, keepdim=True).expand_as(delta).contiguous()
        var = (delta - const).contiguous()
        res = {}
        for name, dl in (('memoff', None), ('pos', delta), ('posconst', const), ('posvar', var)):
            with C.Variant(body, 'memoff' if dl is None else 'pos', delta=None if dl is None else dl.to(C.DEV)) as v:
                res[name] = loss(C.evaluate(task, m, body, a, X, Y, v))
        s = stored[tuple(key)]
        for k in ('memoff', 'pos'):
            if abs(res[k] - s['d_' + k]) > 1e-3:
                raise RuntimeError(f'{key}: {k} {res[k]} != stored {s["d_" + k]}')
        row = dict(task=task, model=model, key=list(key), d_memoff=res['memoff'], d_pos=res['pos'], d_posconst=res['posconst'],
                   d_posvar=res['posvar'], const_norm=float(const[0].norm()), var_norm=float(var.norm(dim=1).mean()),
                   delta_norm=float(delta.norm(dim=1).mean()))
        with open(out, 'a') as f:
            f.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
