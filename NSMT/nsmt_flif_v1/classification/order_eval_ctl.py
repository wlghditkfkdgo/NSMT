"""MODI 2026-11-30 (user decision 11-30 "1. [16 run + 학습 없는 의존도 평가] 진행"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-11-30):
no-training order / memory reliance of the base pop LIF (나) on MIT-BIH and Sleep-EDF, with the variants of order_eval_p32.py (11-29) and
the MIT-BIH model / data / metric code of order_eval_rand.py (imported, not copied).

Models (weights = the tested ones):
  mb base  rd_pop_lif_memd       classification/results/flif-v1-mitbih-rd   seeds 42 / 7 / 2026   model_state/best+model.pt (last epoch)
  mb nml   rd_pop_lif_memd_nml   classification/results/flif-v1-mitbih-ctl  (checks only)
  sl base  q_pop_lif_memd        classification/results/flif-v1-sleep5      folds 0-4, lr 0.003   model_state/checkpoint.pth (best val)
  sl nml   q_pop_lif_memd_nml    classification/results/flif-v1-sleep-ctl   (checks only)
Variants (random order: every sample of a batch gets its own permutation of the N tokens (MIT-BIH 11 beat patches, Sleep 16 epochs:
the target and the 15 before it), torch.argsort(torch.rand(rows, N)) from a CPU generator seeded 1000 + r, r = 0 .. R-1, R = 5;
the test loaders do not shuffle):
  normal  true order; must reproduce the logged test macro-F1 (|diff| <= 1e-6), else stop
  body    the same permutation for the hippocampus and the Neocortex input; the hippocampus output put back before the head
  all     as body, not put back (MIT-BIH: the head averages the tokens, so all = body (check); Sleep: the head reads the last position,
          now a random epoch -- reference only)
  neo     (base) only the Neocortex reads the tokens in the random order (the model's neo_shuffle hook), outputs put back
  memoff  (base, deterministic) the Neocortex runs every token alone (the neo_memoryless path)
drop = (normal - variant) macro-F1 in %p, averaged over the R repeats (positive = worse when shuffled / memory off).
Checks (fail-closed, any failure stops): normal reproduces the log; config: pop_lif Neocortex, readout memd, ssa_pe 0, neo_memoryless
matches the model, no neo_shuffle; base body = neo and nml body = normal (identical predictions on >= TOL_AGREE of the test samples:
no position bias, so the hippocampus is order-blind and the Neocortex is the only order channel); MIT-BIH all = body (>= TOL_AGREE);
the normal metric and predictions are restored exactly after the variants; every value finite; complete and unique rows.
Reading (pre-registered, the clear-difference thresholds of each task): "relies" = mean drop >= 0.5 %p and drop > 0 in >= 2 of 3 seeds
(MIT-BIH), >= 1.0 %p and > 0 in >= 4 of 5 folds (Sleep); else "barely relies". Reliance is not gain (gain = the retrained controls).
usage (classification folder):
  python order_eval_ctl.py --shard 0/4        (one process per GPU; CUDA_VISIBLE_DEVICES picks the GPU)
  python order_eval_ctl.py --summarize        -> results/flif-v1-cls-ctl-order.{json,md}
  python order_eval_ctl.py --smoke            (R = 1; base mb seed 42 / sl fold 0 and the nml models of the smoke suites; checks only)
Rows go to results/flif-v1-cls-ctl-order/shard<i>of<k>.jsonl (an existing file is refused).
"""
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import order_eval_rand as OR  # noqa: E402

RES = os.path.join(HERE, 'results')
OUTD = os.path.join(RES, 'flif-v1-cls-ctl-order')
SEEDS = (42, 7, 2026)
FOLDS = (0, 1, 2, 3, 4)
# (task, model) -> (suite, cond, kind)
MODELS = {('mb', 'base'): ('flif-v1-mitbih-rd', 'rd_pop_lif_memd', 'pop'),
          ('mb', 'nml'): ('flif-v1-mitbih-ctl', 'rd_pop_lif_memd_nml', 'nml'),
          ('sl', 'base'): ('flif-v1-sleep5', 'q_pop_lif_memd', 'pop'),
          ('sl', 'nml'): ('flif-v1-sleep-ctl', 'q_pop_lif_memd_nml', 'nml')}
SMOKE = {'flif-v1-mitbih-ctl': 'smoke-ctl-mitbih-20261130', 'flif-v1-sleep-ctl': 'smoke-ctl-sleep-20261130'}
NAMES = {'base': 'pop LIF (나)', 'nml': 'pop LIF (나), memoryless Neocortex (retrained)'}
TASKN = {'mb': 'MIT-BIH', 'sl': 'Sleep-EDF'}
RULE = {'mb': (0.5, 2), 'sl': (1.0, 4)}
NTOK = {'mb': 11, 'sl': 16}
R = 5
TOL_AGREE = {'mb': 0.9999, 'sl': 0.9995}


def kv(ln):
    return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)


def runs(smoke=False):
    """[(task, model, unit, RESULT dict)] in a fixed order; exactly one row per key (unit = seed for MIT-BIH, fold for Sleep)."""
    out = []
    for (task, model), (suite, cond, kind) in MODELS.items():
        if smoke and suite in SMOKE:
            suite = SMOKE[suite]
        got = {}
        for ln in open(os.path.join(RES, suite, 'raw.txt')):
            if ln.startswith('SKIP'):
                raise RuntimeError(f'{suite}: SKIP line')
            if not ln.startswith('RESULT'):
                continue
            d = kv(ln)
            if d['cond'] != cond:
                continue
            if task == 'mb':
                if d.get('lr') != '0.01' or d.get('val') != '0' or d.get('pe') != '0' or d.get('wdx') != '1':
                    raise RuntimeError(f'{suite} {cond}: unexpected row (lr {d.get("lr")}, val {d.get("val")}, pe {d.get("pe")})')
                k = int(d['seed'])
            else:
                if d.get('lr') != '0.003' or d.get('seed') != '42' or d.get('bs') != '64':
                    raise RuntimeError(f'{suite} {cond}: unexpected row (lr {d.get("lr")}, seed {d.get("seed")}, bs {d.get("bs")})')
                k = int(d['fold'])
            if k in got:
                raise RuntimeError(f'{suite} {cond}: duplicate {k}')
            got[k] = d
        keys = (SEEDS if task == 'mb' else FOLDS)
        if smoke:
            keys = (42,) if task == 'mb' else (0,)
        miss = [k for k in keys if k not in got]
        if miss or (not smoke and len(got) != len(keys)):
            raise RuntimeError(f'{suite} {cond}: {len(got)} rows, missing {miss}')
        out += [(task, model, k, got[k]) for k in keys]
    return out


# ------------------------------------------------------------------------------------------------------------- Sleep-EDF
def build_sl(d):
    from load_model import LOAD_MODEL
    cfg = torch.load(os.path.join(d, 'model_state', 'config.pt'), map_location='cpu')
    a = NS(**dict(cfg, device='cuda'))
    torch.manual_seed(0)
    m = LOAD_MODEL[a.model](a, True)
    w = torch.load(os.path.join(d, 'model_state', 'checkpoint.pth'), map_location='cpu')
    r = m.load_state_dict(w, strict=False)
    if r.missing_keys or not all('weak_decoder' in k for k in r.unexpected_keys):
        raise RuntimeError(f'{d}: weights do not fit (missing {r.missing_keys[:3]}, unexpected {r.unexpected_keys[:3]})')
    m = m.cuda().eval()
    m.train_mode = 'testing'
    return m, m, a


_SL = {}


def sl_test(a):
    key = (int(a.fold), int(a.ctx_epochs))
    if key not in _SL:
        import rhythm_data as rd
        _SL[key] = rd.build(a, a.seed)['test']
    return _SL[key]


def evaluate_sl(m, a):
    import rhythm_eval as re_
    P, Y, _ = re_.predict(m, sl_test(a), 'cuda', bs=int(a.eval_bs))
    met, _ = re_.metrics(P, Y, a.data)                              # (metrics dict, confusion) as in train_rhythm.py
    return met['macro_f1'], torch.from_numpy(P.argmax(1))


# ------------------------------------------------------------------------------------------------------------- both
def build(task, d):
    if task == 'mb':
        return OR.build('mb', d)
    return build_sl(d)


def evaluate(task, m, a):
    if task == 'mb':
        f1, _, p = OR.evaluate('mb', m, a)
        return f1, p
    return evaluate_sl(m, a)


def logged(task, d):
    return float(d['f1'] if task == 'mb' else d['macro_f1'])


def one_run(task, model, unit, d, reps=None):
    reps = R if reps is None else reps
    t0 = time.time()
    suite, cond, kind = MODELS[(task, model)]
    m, body, a = build(task, d['dir'])
    key = f'{task} {model} {unit}'
    if (a.neo_neuron != 'pop_lif' or getattr(a, 'neo_readout', None) != 'memd' or int(a.ssa_pe) != 0
            or bool(getattr(a, 'neo_memoryless', False)) != (kind == 'nml') or bool(getattr(a, 'neo_shuffle', False))):
        raise RuntimeError(f'{key}: config neo {a.neo_neuron} readout {getattr(a, "neo_readout", None)} ssa_pe {a.ssa_pe} '
                           f'memoryless {getattr(a, "neo_memoryless", None)} shuffle {getattr(a, "neo_shuffle", None)}')
    n_tok = int(body.num_patches)
    if n_tok != NTOK[task]:
        raise RuntimeError(f'{key}: {n_tok} tokens, expected {NTOK[task]}')
    if (kind == 'nml') != bool(getattr(body, 'neo_memoryless', False)) or getattr(body, 'neo_shuffle', None) is not None:
        raise RuntimeError(f'{key}: model neo_memoryless {getattr(body, "neo_memoryless", None)}, neo_shuffle {getattr(body, "neo_shuffle", None)}')
    v0, p0 = evaluate(task, m, a)
    if not abs(v0 - logged(task, d)) <= 1e-6:
        raise RuntimeError(f'{key}: normal macro-F1 {v0:.6f} != logged {logged(task, d)}')
    row = dict(task=task, model=model, cond=cond, unit=unit, n_tokens=n_tok, n_test=int(p0.numel()), normal=v0, sha=d.get('sha'), rep={})
    if kind == 'pop':
        body.neo_memoryless = True
        mo, pm = evaluate(task, m, a)
        body.neo_memoryless = False
        row['memoff'] = dict(val=mo, changed=float((pm != p0).float().mean()))
    variants = ('body', 'all') + (('neo',) if kind == 'pop' else ())
    for r in range(reps):
        rep, pr = {}, {}
        for v in variants:
            gen = torch.Generator().manual_seed(1000 + r)
            if v == 'neo':
                body.neo_shuffle = OR.RandPerms(n_tok, gen)
                val, p = evaluate(task, m, a)
                body.neo_shuffle = None
            else:
                undo = OR.install(body, v, gen)
                val, p = evaluate(task, m, a)
                undo()
            rep[v] = dict(val=val, changed=float((p != p0).float().mean()))
            pr[v] = p
        tol = TOL_AGREE[task]
        if kind == 'pop':
            ag = float((pr['body'] == pr['neo']).float().mean())
            if not ag >= tol:
                raise RuntimeError(f'{key} r{r}: body / neo agree on {ag:.4%} only')
            rep['agree_body_neo'] = ag
        else:
            ag = float((pr['body'] == p0).float().mean())
            if not ag >= tol:
                raise RuntimeError(f'{key} r{r}: memoryless model body / normal agree on {ag:.4%} only')
            rep['agree_body_normal'] = ag
        if task == 'mb':
            ag = float((pr['body'] == pr['all']).float().mean())
            if not ag >= tol:
                raise RuntimeError(f'{key} r{r}: MIT-BIH all / body agree on {ag:.4%} only')
        for v, x in rep.items():
            for xx in (x.values() if isinstance(x, dict) else [x]):
                if not math.isfinite(xx):
                    raise RuntimeError(f'{key} r{r} {v}: non-finite')
        row['rep'][r] = rep
    if 'memoff' in row and not all(math.isfinite(x) for x in row['memoff'].values()):
        raise RuntimeError(f'{key}: non-finite memoff')
    vb, pb = evaluate(task, m, a)
    if vb != v0 or not torch.equal(pb, p0):
        raise RuntimeError(f'{key}: normal metric not restored ({vb} vs {v0})')
    row['time_s'] = round(time.time() - t0, 1)
    del m, body
    torch.cuda.empty_cache()
    return row


def shard_main(shard):
    i, k = (int(x) for x in shard.split('/'))
    if not 0 <= i < k:
        raise ValueError('--shard i/k with 0 <= i < k')
    todo = runs()[i::k]
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f'shard{i}of{k}.jsonl')
    if os.path.exists(path) or os.path.exists(path + '.part'):
        raise RuntimeError(f'{path} exists (refusing to overwrite)')
    with open(path + '.part', 'w') as f:
        for task, model, unit, d in todo:
            row = one_run(task, model, unit, d)
            f.write(json.dumps(row) + '\n'); f.flush()
            print(f'done {task} {model} {unit} normal {row["normal"]:.6f} ({row["time_s"]} s)', flush=True)
    os.rename(path + '.part', path)
    print(f'shard {i}/{k}: {len(todo)} runs -> {path}; all checks passed', flush=True)


def mean(xs):
    xs = list(xs)
    if not xs or any(not math.isfinite(x) for x in xs):
        raise RuntimeError('mean of nothing / non-finite')
    return sum(xs) / len(xs)


def reading(task, drops):
    thr, k = RULE[task]
    return 'relies' if mean(drops) >= thr and sum(x > 0 for x in drops) >= k else 'barely relies'


def summarize():
    rows = []
    for fn in sorted(os.listdir(OUTD)):
        if fn.endswith('.part'):
            raise RuntimeError(f'unfinished shard {fn}')
        if fn.endswith('.jsonl'):
            rows += [json.loads(ln) for ln in open(os.path.join(OUTD, fn))]
    want = {(t, m, u) for t, m, u, _ in runs()}
    got = [(r['task'], r['model'], r['unit']) for r in rows]
    if len(got) != len(set(got)) or set(got) != want:
        raise RuntimeError(f'{len(got)} rows ({len(set(got))} unique), {len(want)} expected')
    for r in rows:
        if sorted(int(x) for x in r['rep']) != list(range(R)):
            raise RuntimeError(f'{r["task"]} {r["model"]} {r["unit"]}: repeats {sorted(r["rep"])}')

    def drop(r, v):
        if v == 'memoff':
            return 100 * (r['normal'] - r['memoff']['val'])
        return mean(100 * (r['normal'] - r['rep'][str(k)][v]['val']) for k in range(R))

    def changed(r, v):
        if v == 'memoff':
            return 100 * r['memoff']['changed']
        return mean(100 * r['rep'][str(k)][v]['changed'] for k in range(R))

    L = ['# Test-time order / memory reliance of pop LIF (나) on MIT-BIH and Sleep-EDF (no training)', '',
         f'See order_eval_ctl.py. R = {R}; drop = normal − changed test macro-F1 (%p; positive = worse). body: tokens shuffled for both paths, '
         'hippocampus output put back; neo: only the Neocortex reads the shuffled tokens; memoff: the Neocortex runs every token alone; all: as '
         'body, not put back (MIT-BIH = body; Sleep: the head reads a random epoch). changed = share of test samples whose prediction changes.', '',
         '| task | model | normal macro-F1 | body drop %p (per unit) | mean | order reading | memoff drop %p (per unit) | mean | memory reading | '
         'body changed % | all drop %p |', '|---|---|---|---|---|---|---|---|---|---|---|']
    out = {'R': R, 'rule': {t: list(v) for t, v in RULE.items()}, 'models': {}}
    for (task, model), (suite, cond, kind) in MODELS.items():
        units = SEEDS if task == 'mb' else FOLDS
        g = sorted([r for r in rows if r['task'] == task and r['model'] == model], key=lambda r: units.index(r['unit']))
        b = [drop(r, 'body') for r in g]; al = [drop(r, 'all') for r in g]
        res = dict(units=list(units), normal=[r['normal'] for r in g], body=b, all=al)
        cell = [TASKN[task], NAMES[model], f"{100 * mean(r['normal'] for r in g):.2f}", ' / '.join(f'{x:+.2f}' for x in b), f'{mean(b):+.2f}']
        if kind == 'pop':
            mo = [drop(r, 'memoff') for r in g]
            ob, om = reading(task, b), reading(task, mo)
            cell += [ob, ' / '.join(f'{x:+.2f}' for x in mo), f'{mean(mo):+.2f}', om]
            res.update(memoff=mo, neo=[drop(r, 'neo') for r in g], order_reading=ob, memory_reading=om)
        else:
            cell += ['— (check: body = normal)', '—', '—', '—']
        cell += [f"{mean(changed(r, 'body') for r in g):.2f}", f'{mean(al):+.2f}']
        L.append('| ' + ' | '.join(cell) + ' |')
        out['models'][f'{task} {model}'] = res
    L += ['', 'Units: MIT-BIH seeds 42 / 7 / 2026, Sleep-EDF folds 0 / 1 / 2 / 3 / 4 (in this order).',
          f"run time per model: {min(r['time_s'] for r in rows):.0f}-{max(r['time_s'] for r in rows):.0f} s"]
    json.dump(out, open(os.path.join(RES, 'flif-v1-cls-ctl-order.json'), 'w'), indent=1)
    open(os.path.join(RES, 'flif-v1-cls-ctl-order.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('all checks passed')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default=None)
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ag = ap.parse_args()
    if ag.summarize:
        summarize()
    elif ag.smoke:
        for x in runs(smoke=True):
            row = one_run(*x, reps=1)
            extra = {k: v for k, v in row['rep'][0].items() if k.startswith('agree')}
            print(f'smoke {x[0]} {x[1]} {x[2]}: checks passed, normal {row["normal"]:.6f}, body drop '
                  f'{100 * (row["normal"] - row["rep"][0]["body"]["val"]):+.2f} %p, {extra}, {row["time_s"]} s', flush=True)
        print('smoke: all checks passed')
    elif ag.shard:
        shard_main(ag.shard)
    else:
        raise SystemExit('--shard i/k, --summarize or --smoke')
