"""MODI 2026-12-02 (pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-02 03:05 as REPORT ONLY; run after the nswap pool): no-training
order reliance of the new Neocortex neurons of suites flif-v1-ett-nswap / flif-v1-mitbih-nswap, with the variants and checks of
order_eval_p32.py (ETT, its one_run unchanged) and order_eval_ctl.py (MIT-BIH, its one_run re-stated here with the model check widened
from pop LIF to these neurons; build / evaluate / install / RandPerms are order_eval_rand.py's, imported).

Models (weights = the tested ones: ETT model_state/checkpoint.pth = best validation, MIT-BIH model_state/best+model.pt = last epoch):
  dh     DH-SNN Neocortex                       rd_dh_memd                     patch 32 / stride 16  ETT 6 tokens, MIT-BIH 11
  tl     pop LIF (나) learnable tau, tau lr .02  rd_pop_lif_memd_ltau taulr 0.02  patch 32 / stride 16  6 / 11
  sel8   memory+f-LIF (SelectiveFLIF q .5)      rd_selflif_memd                patch 8 / stride 4    24 / 46
  q1_8   f-LIF q = 1 (alpha 0.7)                rd_flif7_memd                  patch 8 / stride 4    24 / 46
  sel16  memory+f-LIF                           rd_selflif_memd                patch 16 / stride 8   12 / 23
  q1_16  f-LIF q = 1 (alpha 0.7)                rd_flif7_memd                  patch 16 / stride 8   12 / 23
ETT = ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026 (12 runs per model); MIT-BIH = seeds 42 / 7 / 2026 (3 runs per model); 90 runs.

Variants (per-row random token order, generator seed 1000 + r, r = 0 .. R-1, R = 5): body (both paths shuffled, hippocampus output put
back), neo (only the Neocortex reads the shuffled tokens), all (as body, not put back; reference). memoff (the Neocortex runs every
token alone, deterministic) is computed by the reused one_run too; it was NOT pre-registered for this batch -> reported as an extra.
Checks (fail closed): normal reproduces the logged test metric (ETT MSE / MAE 2e-6, MIT-BIH macro-F1 1e-6); config of every model
(Neocortex neuron, DH flag, tau lr, alpha, q, readout memd, ssa_pe 0, patch) and its token count; body = neo (ETT |MSE ratio - 1| <= 1e-4,
MIT-BIH identical predictions on >= 99.99 % of the test samples: without the position bias the hippocampus is order-blind, so the
Neocortex is the body's only order channel); MIT-BIH all = body (>= 99.99 %; the head averages the tokens); the normal metric is
restored exactly; every value finite; complete and unique rows.
Extra pass for sel8 / sel16 (pre-registered report item "memory+f-LIF가 남긴 과거 step"): one more normal test pass with every
SelectiveFLIF recording its keep mask m(t, j) (axis 'shared': one 0/1 decision per sample, step t and past step j < t); the metric
must equal the normal one exactly. Kept share by lag t - j and by step t, per Neocortex neuron.
Reading (as 11-29 / 11-30): ETT "relies" = mean r >= +0.5 % and r > 0 in >= 10 of 12 runs; MIT-BIH "relies" = mean drop >= 0.5 %p
and drop > 0 in >= 2 of 3 seeds; else "barely relies". Reliance is not gain.
usage (classification folder):
  python order_eval_nswap.py --shard 0/8      (one process per slot; CUDA_VISIBLE_DEVICES picks the GPU)
  python order_eval_nswap.py --summarize      -> forecasting/results/flif-v1-nswap-order.{json,md}
  python order_eval_nswap.py --smoke          (R = 1, ETT ETTh1 H96 seed 42 and MIT-BIH seed 42 of every model; checks and times only)
Rows go to forecasting/results/flif-v1-nswap-order/shard<i>of<k>.jsonl (an existing file is refused).
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import order_eval_p32 as OE   # noqa: E402  (ETT one_run / build / evaluate)
import order_eval_rand as OR  # noqa: E402  (MIT-BIH build / evaluate / install / RandPerms)
import neurons as NR          # noqa: E402

FC = OE.FC
RES = os.path.join(HERE, 'results')
OUTD = os.path.join(FC, 'flif-v1-nswap-order')
SUITE = {'ett': (FC, 'flif-v1-ett-nswap'), 'mb': (RES, 'flif-v1-mitbih-nswap')}
SEEDS = (42, 7, 2026)
CELLS = (('ETTh1', 96), ('ETTh1', 720), ('ETTm1', 96), ('ETTm1', 720))
# model -> (cond, ETT patch key of the RESULT row (None = absent; MIT-BIH: absent for 32, else str(patch_size)), taulr key, patch_size, ETT tokens, MIT-BIH tokens, neo_neuron, neo_dh,
#           tau_lr, neo_alpha (None = not checked), neo_sel_q (None = not a selective neuron))
MODELS = {'dh': ('rd_dh_memd', '32', None, 32, 6, 11, 'pop_lif', 1, 0.02, None, None),
          'tl': ('rd_pop_lif_memd_ltau', '32', '0.02', 32, 6, 11, 'pop_lif', 0, 0.02, None, None),
          'sel8': ('rd_selflif_memd', None, None, 8, 24, 46, 'sel_flif', 0, 0., 0.7, 0.5),
          'q1_8': ('rd_flif7_memd', None, None, 8, 24, 46, 'flif', 0, 0., 0.7, None),
          'sel16': ('rd_selflif_memd', '16', None, 16, 12, 23, 'sel_flif', 0, 0., 0.7, 0.5),
          'q1_16': ('rd_flif7_memd', '16', None, 16, 12, 23, 'flif', 0, 0., 0.7, None)}
NAMES = {'dh': 'DH-SNN Neocortex, patch 32', 'tl': 'pop LIF (나) learnable tau, tau lr 0.02, patch 32',
         'sel8': 'memory+f-LIF, patch 8 / 4', 'q1_8': 'f-LIF q = 1 (alpha 0.7), patch 8 / 4',
         'sel16': 'memory+f-LIF, patch 16 / 8', 'q1_16': 'f-LIF q = 1 (alpha 0.7), patch 16 / 8'}
R = 5
TOL_AGREE = 0.9999
RULE = {'ett': (0.5, 10), 'mb': (0.5, 2)}


def kv(ln):
    return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)


def runs(smoke=False):
    """[(task, model, key, RESULT dict)], key = (ds, pl, seed) for ETT, (seed,) for MIT-BIH; exactly one row per key."""
    out = []
    for task in ('ett', 'mb'):
        root, suite = SUITE[task]
        rows = []
        for ln in open(os.path.join(root, suite, 'raw.txt')):
            if ln.startswith('SKIP'):
                raise RuntimeError(f'{suite}: SKIP line')
            if ln.startswith('RESULT'):
                rows.append(kv(ln))
        for m, (cond, patch, taulr, ps, *_r) in MODELS.items():
            if task == 'mb':                                           # MIT-BIH rows carry patch= only for a non-default patch (32)
                patch = None if ps == 32 else str(ps)
            got = {}
            for d in rows:
                if d['cond'] != cond or d.get('patch') != patch or d.get('taulr') != taulr:
                    continue
                if d.get('pe') != '0' or d.get('wdx') != '1' or 'stride' in d:
                    raise RuntimeError(f'{suite} {m}: unexpected row (pe {d.get("pe")}, wdx {d.get("wdx")}, stride {d.get("stride")})')
                k = (d['ds'], int(d['pl']), int(d['seed'])) if task == 'ett' else (int(d['seed']),)
                if k in got:
                    raise RuntimeError(f'{suite} {m}: duplicate {k}')
                got[k] = d
            keys = [(ds, pl, s) for ds, pl in CELLS for s in SEEDS] if task == 'ett' else [(s,) for s in SEEDS]
            if smoke:
                keys = keys[:1]
            miss = [k for k in keys if k not in got]
            if miss or (not smoke and len(got) != len(keys)):
                raise RuntimeError(f'{suite} {m}: {len(got)} rows, missing {miss}')
            out += [(task, m, k, got[k]) for k in keys]
    return out


def check_config(task, model, a, body, key):
    cond, patch, taulr, ps, nt_ett, nt_mb, neuron, dh, tlr, alpha, q = MODELS[model]
    bad = []
    if a.neo_neuron != neuron: bad.append(f'neo_neuron {a.neo_neuron}')
    if int(getattr(a, 'neo_dh', 0)) != dh: bad.append(f'neo_dh {getattr(a, "neo_dh", None)}')
    if abs(float(getattr(a, 'tau_lr', 0.)) - tlr) > 1e-12: bad.append(f'tau_lr {getattr(a, "tau_lr", None)}')
    if alpha is not None and abs(float(a.neo_alpha) - alpha) > 1e-12: bad.append(f'neo_alpha {a.neo_alpha}')
    if q is not None and (abs(float(a.neo_sel_q) - q) > 1e-12 or a.neo_sel_stat != 'pearson' or a.neo_sel_axis != 'shared'):
        bad.append(f'sel {a.neo_sel_q} {a.neo_sel_stat} {a.neo_sel_axis}')
    if int(getattr(a, 'neo_learn_tau', 0)) != (1 if model == 'tl' else 0): bad.append(f'neo_learn_tau {getattr(a, "neo_learn_tau", None)}')
    if getattr(a, 'neo_readout', None) != 'memd' or int(a.ssa_pe) != 0 or int(a.patch_size) != ps:
        bad.append(f'readout {getattr(a, "neo_readout", None)} ssa_pe {a.ssa_pe} patch {a.patch_size}')
    if int(body.num_patches) != (nt_ett if task == 'ett' else nt_mb): bad.append(f'{body.num_patches} tokens')
    if bool(getattr(body, 'neo_memoryless', False)) or getattr(body, 'neo_shuffle', None) is not None: bad.append('memoryless / shuffle on')
    if dh and not any(type(x).__name__ == 'DHNeoLayer' for x in body.modules()): bad.append('no DH layer')
    sel = [x for x in body.modules() if type(x) is NR.SelectiveFLIF]
    if (q is not None) != bool(sel) or any(abs(x.q - q) > 1e-12 for x in sel if q is not None): bad.append(f'{len(sel)} SelectiveFLIF')
    if neuron == 'flif' and not any(type(x) is NR.FLIFNeuron and abs(x.alpha - 0.7) < 1e-12 for x in body.modules()):
        bad.append('no FLIFNeuron alpha 0.7')
    if bad:
        raise RuntimeError(f'{key}: config {bad}')


# ------------------------------------------------------------------------------------------------------------- ETT
_OE_BUILD = OE.build


def ett_build(d):
    m, body, a = _OE_BUILD(d)
    _CUR['cfg'] = (a, body)
    return m, body, a


_CUR = {}


def ett_one(model, k, d, reps):
    ds, pl, seed = k
    cond, patch, _, ps, ntok, *_r = MODELS[model]
    OE.MODELS = {model: (SUITE['ett'][1], cond, patch, ntok, 'pop')}     # 'pop': memoff + neo variants, body = neo check
    OE.build = ett_build
    try:
        row = OE.one_run(model, ds, pl, seed, d, reps=reps)
    finally:
        OE.build = _OE_BUILD
    a, body = _CUR.pop('cfg')
    check_config('ett', model, a, body, f'ett {model} {k}')
    row['task'] = 'ett'
    return row


# ------------------------------------------------------------------------------------------------------------- MIT-BIH
def mb_one(model, k, d, reps):
    """order_eval_ctl.one_run (11-30) for MIT-BIH with check_config in place of its pop-LIF-only check."""
    t0 = time.time()
    seed = k[0]
    key = f'mb {model} {seed}'
    m, body, a = OR.build('mb', d['dir'])
    check_config('mb', model, a, body, key)
    n_tok = int(body.num_patches)
    v0, _, p0 = OR.evaluate('mb', m, a)
    if not abs(v0 - float(d['f1'])) <= 1e-6:
        raise RuntimeError(f'{key}: normal macro-F1 {v0:.6f} != logged {d["f1"]}')
    row = dict(task='mb', model=model, cond=d['cond'], seed=seed, n_tokens=n_tok, n_test=int(p0.numel()), normal=v0, sha=d.get('sha'), rep={})
    body.neo_memoryless = True
    mo, _, pm = OR.evaluate('mb', m, a)
    body.neo_memoryless = False
    row['memoff'] = dict(val=mo, changed=float((pm != p0).float().mean()))
    for r in range(reps):
        rep, pr = {}, {}
        for v in ('body', 'all', 'neo'):
            gen = torch.Generator().manual_seed(1000 + r)
            if v == 'neo':
                body.neo_shuffle = OR.RandPerms(n_tok, gen)
                val, _, p = OR.evaluate('mb', m, a)
                body.neo_shuffle = None
            else:
                undo = OR.install(body, v, gen)
                val, _, p = OR.evaluate('mb', m, a)
                undo()
            rep[v] = dict(val=val, changed=float((p != p0).float().mean()))
            pr[v] = p
        ag = float((pr['body'] == pr['neo']).float().mean())
        if not ag >= TOL_AGREE:
            raise RuntimeError(f'{key} r{r}: body / neo agree on {ag:.4%} only')
        rep['agree_body_neo'] = ag
        ag = float((pr['body'] == pr['all']).float().mean())
        if not ag >= TOL_AGREE:
            raise RuntimeError(f'{key} r{r}: all / body agree on {ag:.4%} only')
        rep['agree_body_all'] = ag
        for v, x in rep.items():
            for xx in (x.values() if isinstance(x, dict) else [x]):
                if not math.isfinite(xx):
                    raise RuntimeError(f'{key} r{r} {v}: non-finite')
        row['rep'][r] = rep
    if not all(math.isfinite(x) for x in row['memoff'].values()):
        raise RuntimeError(f'{key}: non-finite memoff')
    vb, _, pb = OR.evaluate('mb', m, a)
    if vb != v0 or not torch.equal(pb, p0):
        raise RuntimeError(f'{key}: normal metric not restored ({vb} vs {v0})')
    row['time_s'] = round(time.time() - t0, 1)
    del m, body
    torch.cuda.empty_cache()
    return row


# ------------------------------------------------------------------------------------------------------------- kept past steps
class KeepRecorder:
    """Wraps SelectiveFLIF.history_coefficients and neurons.select_mask: per neuron, kept[t][j] = number of samples that kept past
    step j at step t, n[t] = number of samples (axis 'shared': the decision is the same for every unit of a sample)."""
    def __init__(self, body):
        self.names = {id(x): n for n, x in body.named_modules() if type(x) is NR.SelectiveFLIF}
        if not self.names:
            raise RuntimeError('no SelectiveFLIF to record')
        self.kept, self.n, self.cur = {}, {}, None
        self._hc, self._sm = NR.SelectiveFLIF.history_coefficients, NR.select_mask

    def __enter__(self):
        rec = self

        def hc(neuron, t, start, *args, **kw):
            rec.cur = (rec.names[id(neuron)], int(t), int(start))
            try:
                return rec._hc(neuron, t, start, *args, **kw)
            finally:
                rec.cur = None

        def sm(xi, xi_hist, q, stat='pearson', axis='shared', generator=None):
            m, sim = rec._sm(xi, xi_hist, q, stat, axis, generator)
            if rec.cur is None or axis != 'shared':
                raise RuntimeError('select_mask outside a recorded SelectiveFLIF step / not axis shared')
            name, t, start = rec.cur
            if not torch.equal(m, m[:, :1, :].expand_as(m)):
                raise RuntimeError(f'{name} t{t}: shared mask differs across units')
            k = m[:, 0, :].double().sum(0).cpu()                           # [J], J = t - start
            if start != 0 or k.numel() != t:
                raise RuntimeError(f'{name} t{t}: history start {start}, {k.numel()} slots (full history expected)')
            self_k = rec.kept.setdefault(name, {}); self_n = rec.n.setdefault(name, {})
            self_k[t] = self_k.get(t, torch.zeros(t, dtype=torch.float64)) + k
            self_n[t] = self_n.get(t, 0) + int(m.shape[0])
            return m, sim

        NR.SelectiveFLIF.history_coefficients = hc
        NR.select_mask = sm
        return self

    def __exit__(self, *exc):
        NR.SelectiveFLIF.history_coefficients = self._hc
        NR.select_mask = self._sm
        return False

    def result(self):
        out = {}
        for name in sorted(self.kept):
            ts = sorted(self.kept[name])
            out[name] = {str(t): dict(n=self.n[name][t], kept=[float(x) for x in self.kept[name][t]]) for t in ts}
        return out


def keep_pass(task, model, k, d):
    """one normal test pass with the recorder (memory+f-LIF models only); the metric must equal the logged one."""
    if task == 'ett':
        m, body, a = OE.build(d['dir'])
        with KeepRecorder(body) as rec:
            v, mae = OE.evaluate(m, a)
        if not (abs(v - float(d['mse'])) <= 2e-6 and abs(mae - float(d['mae'])) <= 2e-6):
            raise RuntimeError(f'{task} {model} {k}: recorded pass mse {v} != logged {d["mse"]}')
    else:
        m, body, a = OR.build('mb', d['dir'])
        with KeepRecorder(body) as rec:
            v, _, _ = OR.evaluate('mb', m, a)
        if not abs(v - float(d['f1'])) <= 1e-6:
            raise RuntimeError(f'{task} {model} {k}: recorded pass f1 {v} != logged {d["f1"]}')
    res = rec.result()
    del m, body
    torch.cuda.empty_cache()
    return res


def one(task, model, k, d, reps=None):
    reps = R if reps is None else reps
    row = ett_one(model, k, d, reps) if task == 'ett' else mb_one(model, k, d, reps)
    if MODELS[model][10] is not None:
        t0 = time.time()
        row['keep'] = keep_pass(task, model, k, d)
        row['keep_time_s'] = round(time.time() - t0, 1)
    row['key'] = list(k)
    return row


def shard_main(shard):
    i, n = (int(x) for x in shard.split('/'))
    if not 0 <= i < n:
        raise ValueError('--shard i/k with 0 <= i < k')
    todo = sorted(runs(), key=lambda x: -MODELS[x[1]][4 if x[0] == 'ett' else 5] * (4 if x[0] == 'mb' else 1))[i::n]   # long first
    os.makedirs(OUTD, exist_ok=True)
    path = os.path.join(OUTD, f'shard{i}of{n}.jsonl')
    if os.path.exists(path) or os.path.exists(path + '.part'):
        raise RuntimeError(f'{path} exists (refusing to overwrite)')
    with open(path + '.part', 'w') as f:
        for task, model, k, d in todo:
            row = one(task, model, k, d)
            f.write(json.dumps(row) + '\n'); f.flush()
            print(f'done {task} {model} {k} normal {row["normal"]:.6f} ({row["time_s"]} s)', flush=True)
    os.rename(path + '.part', path)
    print(f'shard {i}/{n}: {len(todo)} runs -> {path}; all checks passed', flush=True)


# ------------------------------------------------------------------------------------------------------------- summary
def mean(xs):
    xs = list(xs)
    if not xs or any(not math.isfinite(x) for x in xs):
        raise RuntimeError('mean of nothing / non-finite')
    return sum(xs) / len(xs)


def eff(task, r, v):
    """ETT: r = changed MSE / normal - 1 (%), positive = worse; MIT-BIH: drop = normal - changed macro-F1 (%p), positive = worse."""
    if v == 'memoff':
        x = r['memoff']['val']
        return 100 * (x / r['normal'] - 1) if task == 'ett' else 100 * (r['normal'] - x)
    xs = [r['rep'][str(i)][v]['val'] for i in range(R)]
    return mean(100 * (x / r['normal'] - 1) for x in xs) if task == 'ett' else mean(100 * (r['normal'] - x) for x in xs)


def reading(task, xs):
    thr, kk = RULE[task]
    return 'relies' if mean(xs) >= thr and sum(x > 0 for x in xs) >= kk else 'barely relies'


def keep_stats(rows):
    """per Neocortex neuron, pooled over the runs: kept share by lag (t - j) over all steps t >= 2, the share expected without
    preference (round(q J) / J pooled the same way), and the mean kept lag against the mean lag of all past steps."""
    out = {}
    for name in sorted(rows[0]['keep']):
        kl, nl, km, ex = {}, {}, 0., 0.
        lag_k = lag_all = 0.
        for r in rows:
            for t, e in r['keep'][name].items():
                t = int(t)
                if t < 2:
                    continue
                n = e['n']
                keep = max(1, int(round(0.5 * t)))
                for j, c in enumerate(e['kept']):
                    lag = t - j
                    kl[lag] = kl.get(lag, 0.) + c; nl[lag] = nl.get(lag, 0) + n
                    lag_k += lag * c; lag_all += lag * n * keep / t
                km += sum(e['kept']); ex += n * keep
        if abs(km - ex) > 1e-6 * max(1., ex):
            raise RuntimeError(f'{name}: kept {km} != expected count {ex}')
        out[name] = dict(share_by_lag={str(g): kl[g] / nl[g] for g in sorted(kl)}, mean_kept_lag=lag_k / km, mean_lag_if_uniform=lag_all / ex)
    return out


def summarize():
    rows = []
    for fn in sorted(os.listdir(OUTD)):
        if fn.endswith('.part'):
            raise RuntimeError(f'unfinished shard {fn}')
        if fn.endswith('.jsonl'):
            rows += [json.loads(ln) for ln in open(os.path.join(OUTD, fn))]
    want = {(t, m, tuple(k)) for t, m, k, _ in runs()}
    got = [(r['task'], r['model'], tuple(r['key'])) for r in rows]
    if len(got) != len(set(got)) or set(got) != want:
        raise RuntimeError(f'{len(got)} rows ({len(set(got))} unique), {len(want)} expected')
    for r in rows:
        if sorted(int(x) for x in r['rep']) != list(range(R)):
            raise RuntimeError(f'{r["task"]} {r["model"]} {r["key"]}: repeats {sorted(r["rep"])}')
    L = ['# Test-time order reliance of the nswap models (no training; report only)', '',
         f'See order_eval_nswap.py. R = {R}. ETT: r = changed test MSE / normal − 1 (%), positive = worse; MIT-BIH: drop = normal − changed '
         'test macro-F1 (%p), positive = worse. body: tokens shuffled for both paths, hippocampus output put back (= neo, checked); all: '
         'as body, not put back (ETT: the flat head reads tokens at wrong positions; MIT-BIH = body, checked). memoff (not pre-registered; '
         'extra): the Neocortex runs every token alone.', '',
         '| task | model | normal (mean) | body per unit | body mean | runs > 0 | order reading | memoff mean | runs > 0 | memoff reading | all mean |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    out = {'R': R, 'rule': {t: list(v) for t, v in RULE.items()}, 'models': {}}
    for task in ('ett', 'mb'):
        for model in MODELS:
            g = [r for r in rows if r['task'] == task and r['model'] == model]
            order = ([(ds, pl, s) for ds, pl in CELLS for s in SEEDS] if task == 'ett' else [(s,) for s in SEEDS])
            g.sort(key=lambda r: order.index(tuple(r['key'])))
            b = [eff(task, r, 'body') for r in g]; mo = [eff(task, r, 'memoff') for r in g]; al = [eff(task, r, 'all') for r in g]
            nrm = mean(r['normal'] for r in g)
            per = (' / '.join(f'{x:+.2f}' for x in b) if task == 'mb' else
                   '; '.join(f"{ds} H{pl} " + ' / '.join(f'{x:+.2f}' for x in b[i * 3:(i + 1) * 3]) for i, (ds, pl) in enumerate(CELLS)))
            L.append(f"| {'ETT' if task == 'ett' else 'MIT-BIH'} | {NAMES[model]} | {nrm if task == 'ett' else 100 * nrm:.4f} | {per} | "
                     f"{mean(b):+.2f} | {sum(x > 0 for x in b)}/{len(b)} | {reading(task, b)} | {mean(mo):+.2f} | {sum(x > 0 for x in mo)}/{len(mo)} | "
                     f"{reading(task, mo)} | {mean(al):+.2f} |")
            res = dict(keys=[r['key'] for r in g], normal=[r['normal'] for r in g], body=b, memoff=mo, all=al,
                       order_reading=reading(task, b), memoff_reading=reading(task, mo))
            if MODELS[model][10] is not None:
                res['keep'] = keep_stats(g)
            out['models'][f'{task} {model}'] = res
    L += ['', 'Units: ETT cells ETTh1 H96, H720, ETTm1 H96, H720 with seeds 42 / 7 / 2026 each; MIT-BIH seeds 42 / 7 / 2026.', '',
          '## memory+f-LIF: which past steps are kept (q 0.5, Pearson over all units; pooled over runs, steps t >= 2)', '',
          'lag = t − j (1 = the step just before). "share kept" = kept / offered at that lag. Without any preference every past step '
          'would be kept with share round(J / 2) / J (about 0.5). mean kept lag vs the mean lag a uniform choice would give.', '',
          '| task | model | neuron | share kept, lag 1 | lag 2 | lag 3 | largest lag | mean kept lag | uniform | ratio |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for task in ('ett', 'mb'):
        for model in ('sel8', 'sel16'):
            for name, s in out['models'][f'{task} {model}']['keep'].items():
                sh = s['share_by_lag']; big = max(int(x) for x in sh)
                L.append(f"| {'ETT' if task == 'ett' else 'MIT-BIH'} | {NAMES[model]} | {name} | {sh['1']:.3f} | {sh.get('2', float('nan')):.3f} | "
                         f"{sh.get('3', float('nan')):.3f} | {big}: {sh[str(big)]:.3f} | {s['mean_kept_lag']:.2f} | {s['mean_lag_if_uniform']:.2f} | "
                         f"{s['mean_kept_lag'] / s['mean_lag_if_uniform']:.3f} |")
    L += ['', f"run time per evaluation: {min(r['time_s'] for r in rows):.0f}-{max(r['time_s'] for r in rows):.0f} s"]
    json.dump(out, open(os.path.join(FC, 'flif-v1-nswap-order.json'), 'w'), indent=1)
    open(os.path.join(FC, 'flif-v1-nswap-order.md'), 'w').write('\n'.join(L) + '\n')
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
            row = one(*x, reps=1)
            print(f"smoke {x[0]} {x[1]} {x[2]}: checks passed, normal {row['normal']:.6f}, r0 body {row['rep'][0]['body']['val']:.6f}, "
                  f"memoff {row['memoff']['val']:.6f}, {row['time_s']} s"
                  + (f", keep pass {row['keep_time_s']} s, neurons {sorted(row['keep'])}" if 'keep' in row else ''), flush=True)
        print('smoke: all checks passed')
    elif ag.shard:
        shard_main(ag.shard)
    else:
        raise SystemExit('--shard i/k, --summarize or --smoke')
