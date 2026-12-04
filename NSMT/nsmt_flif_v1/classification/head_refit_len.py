"""MODI 2026-12-04 (input-length test at patch 8 / stride 4; user decisions 12-04 "결정 1 (나)" = pop LIF (나) with the wd3 head refit vs
Spikformer(DE) with its trained head, "결정 2 (나) ETTh1/m1 으로 진행" = the input-length test with the current model on ETTh1 / ETTm1).
Analysis only, no network training: the body-frozen head refit with weight decay 3 (head_refit.l1_fit restricted to b = 3: linear head
without bias on the frozen TRAIN features, data-scale L1, AdamW lr 1e-3, batch 4096 rows, zero init, decoupled weight decay 3, at most 30
epochs, epoch by validation L1 with patience 3; the same code path as the "wd3" rows of flif-v1-ett-hwd3grid; the other b values and the
report-only ridge fits are skipped -- each b runs from its own zero init and generator, so the b = 3 row does not depend on them, checked
by check_lenp8_refit.py against a stored hwd3grid row).
Runs: pop LIF (나) rd_pop_lif_memd at the runner default patch 8 / stride 4, ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026, input
  96   flif-v1-ett-nswap (12 stored runs, no patch field)      336  flif-v1-ett-lenp8-336      720  flif-v1-ett-lenp8-720
Missing / duplicate rows, SKIP lines, other overrides, pe != 0, wrong seq_len / patch, or a trained head that does not reproduce the logged
test MSE / MAE (|diff| <= 2e-6) stop before any output.
usage (classification folder): python head_refit_len.py --out <dir> [--shard i/k] [--lengths 96,336,720] [--only L:ds:pl:seed] [--list]
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.getcwd())
import head_refit as HR  # noqa: E402

COND = 'rd_pop_lif_memd'
SOURCES = {96: 'flif-v1-ett-nswap', 336: 'flif-v1-ett-lenp8-336', 720: 'flif-v1-ett-lenp8-720'}
OVERRIDES = ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs', 'head', 'hrank', 'pt', 'taulr', 'dhtau', 'dhlr', 'patch', 'stride')
WD = 3.0
BS = 64   # windows per feature-collection batch (head_refit.loader uses 512: at 180 tokens the hippocampus attention of 512 x 7 rows
#           needs about 14 GB more and ran out of memory in the 12-04 size check; 64 = the training batch). Eval mode, every row alone.


def loader(a, flag):
    from torch.utils.data import DataLoader
    from train_forecast import data_args
    from data_provider.data_factory import data_provider
    ds, _ = data_provider(data_args(a, a), flag)
    return DataLoader(ds, batch_size=BS, shuffle=False, num_workers=0, drop_last=False)


def stored(L, suite=None):
    """(ds, pl, seed) -> RESULT dict of the pop LIF (나) P8/S4 rows at input L; any SKIP or duplicate stops."""
    suite = suite or SOURCES[L]
    out = {}
    for ln in open(os.path.join(HR.FC, suite, 'raw.txt')):
        if ln.startswith('SKIP'):
            raise SystemExit(f'STOP: {suite} has a SKIP line')
        if not ln.startswith('RESULT'):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        if d['cond'] != COND or any(k in d for k in OVERRIDES) or d['ds'] not in ('ETTh1', 'ETTm1'):
            continue
        if d.get('seq_len') != str(L) or d.get('pe') != '0' or d.get('wdx') != '1' or d.get('vpe') != '4':
            raise SystemExit(f'STOP: {suite} row {d["ds"]} {d["pl"]} {d["seed"]}: seq_len {d.get("seq_len")} pe {d.get("pe")} '
                             f'wdx {d.get("wdx")} vpe {d.get("vpe")}')
        k = (d['ds'], int(d['pl']), int(d['seed']))
        if k in out:
            raise SystemExit(f'STOP: duplicate {k} in {suite}')
        out[k] = d
    return out


def runs(lengths):
    todo = []
    for L in lengths:
        st = stored(L)
        for ds, pl in HR.C1:
            for seed in HR.SEEDS:
                if (ds, pl, seed) not in st:
                    raise SystemExit(f'STOP: missing input {L} {ds} H{pl} seed {seed} in {SOURCES[L]}')
                todo.append((L, ds, pl, seed, st[(ds, pl, seed)]))
        extra = set(st) - {(ds, pl, s) for ds, pl in HR.C1 for s in HR.SEEDS}
        if extra:
            raise SystemExit(f'STOP: unexpected rows in {SOURCES[L]}: {sorted(extra)}')
    return todo


def fit(d, pl, L=None):
    """wd3 refit of one stored run (RESULT dict d). Returns the record (trained head reproduced, else stop)."""
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    model, body, a = HR.OE.build(d['dir'])
    ts, tp = getattr(a, 'token_step', 0), getattr(a, 'token_pad', 0)     # older configs (before 11-29) have neither: default path
    if L is not None and (int(a.seq_len) != L or int(a.patch_size) != 8 or ts not in (0, None) or tp not in (0, None)):
        raise SystemExit(f'STOP: {d["dir"]}: seq_len {a.seq_len} patch {a.patch_size} token_step {ts} token_pad {tp}')
    split = {}
    for flag in ('train', 'val', 'test'):
        f, x, mu, sd, y, p = HR.collect(model, loader(a, flag), pl)
        split[flag] = dict(f=f, mu=mu, sd=sd, y=y, p=p)
        del x
    te_head = HR.err(split['test']['p'], split['test']['y'])
    if abs(te_head[0] - float(d['mse'])) > 2e-6 or abs(te_head[1] - float(d['mae'])) > 2e-6:
        raise SystemExit(f'STOP: {d["dir"]}: trained head test {te_head} vs logged {d["mse"]} / {d["mae"]}')
    HR.BETAS = [WD]
    _, rows = HR.l1_fit(split['train'], split['val'], split['test'], pl)
    wd3 = rows[0]
    assert wd3['beta'] == WD
    out = dict(ds=d['ds'], pl=int(d['pl']), seed=int(d['seed']), seq_len=int(a.seq_len), dir=d['dir'],
               logged=(float(d['mse']), float(d['mae'])), feat_dim=int(split['train']['f'].shape[1]),
               rows=[int(split[k]['f'].shape[0]) for k in ('train', 'val', 'test')],
               head=dict(train=HR.err(split['train']['p'], split['train']['y']), val=HR.err(split['val']['p'], split['val']['y']), test=te_head),
               wd3=wd3, syn_energy_uJ=float(d['syn_energy_uJ']), learn=HR.learn(d['dir']),
               peak_gpu_gb=torch.cuda.max_memory_allocated() / 2 ** 30, time_s=time.time() - t0)
    del split, model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--lengths', default='96,336,720')
    ap.add_argument('--only', default=None)        # L:ds:pl:seed
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    todo = runs([int(x) for x in a.lengths.split(',')])
    if a.only:
        L, ds, pl, s = a.only.split(':')
        todo = [t for t in todo if t[:4] == (int(L), ds, int(pl), int(s))]
    # longest first: input 720 ETTm1, then the rest
    todo.sort(key=lambda t: (-t[0], t[1] != 'ETTm1', -t[2], t[3]))
    if a.list:
        for t in todo:
            print(*t[:4], t[4]['dir'])
        print(f'{len(todo)} runs')
        return
    os.makedirs(a.out, exist_ok=True)
    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    i, k = map(int, a.shard.split('/'))
    for j, (L, ds, pl, seed, d) in enumerate(todo):
        if j % k != i:
            continue
        fn = os.path.join(a.out, f'run_L{L}_{ds}_{pl}_{seed}.json')
        if os.path.exists(fn):
            continue
        r = fit(d, pl, L)
        r.update(suite=SOURCES[L], sha=sha)
        json.dump(r, open(fn, 'w'), indent=1)
        w = r['wd3']
        print(f"L{L} {ds} H{pl} {seed}: head {r['head']['test'][0]:.5f}/{r['head']['test'][1]:.5f} wd3 {w['test'][0]:.5f}/{w['test'][1]:.5f} "
              f"(ep {w['epoch']}) feat {r['feat_dim']} peak {r['peak_gpu_gb']:.1f} GB {r['time_s']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
