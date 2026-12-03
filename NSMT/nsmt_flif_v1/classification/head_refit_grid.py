"""MODI 2026-12-04 (user request 12-04 "patch 32가 아닌 다른 patch 길이와 slide 조합에 대해서 wd 3을 적용해보고 싶은데"): analysis only, no
network training. The 12-02 head refit (head_refit.py: body frozen, linear head without bias refitted on the TRAIN split with our training
loss, data-scale L1, AdamW lr 1e-3, decoupled weight decay b in {0, 0.06, 0.3, 1, 3, 10}, epoch by validation L1) applied to every stored
patch x stride combination of pop LIF (나) on ETTh2 / ETTm2 (11-29 grid flif-v1-ett-pgrid + memdtune + rd) and to the stored
Spikformer(DE) combinations. The quantity of interest is the refit with b = 3 (the other session's 12-02 "head wd 3"); the row with the
validation-chosen b is kept as well (head_refit.l1_fit already returns one row per b).

Groups (cells ETTh2 / ETTm2 x H96 / H720 x seeds 42 / 7 / 2026 unless noted):
  pop_p<P>_s<S>  rd_pop_lif_memd, 19 (patch, stride) combinations: 4/2 8/2 8/4 8/8 12/3 12/6 12/12 16/4 16/8 16/16 24/6 24/12 24/24 32/8
                 32/16 32/32 48/12 48/24 48/48 (stride = patch / 2 when the RESULT line has no stride field: the runner default)
  sf_p8_s4, sf_p32_s16   spkall_lif, 12 runs each (flif-v1-ett-r1, flif-v1-ett-p32)
  sf_p12_s12 (ETTh2 only, 6 runs), sf_p32_s8 (ETTm2 only, 6 runs)   spkall_lif, flif-v1-ett-pgrid (the 11-29 validation choices)
Runs with any other override (emb / tl / lr / wd / drop / bs / wu / auxs / head / pt / taulr / dhtau / dhlr) are not used. Missing or
duplicate runs, pe != 0 or seq_len != 96 stop before any computation. Each run must reproduce its logged test MSE / MAE with the stored
head (head_refit.one, |diff| <= 2e-6), else it stops.
usage (classification folder): python head_refit_grid.py --shard i/k --out <dir> [--only group:ds:pl:seed] [--groups a,b] [--list]
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.getcwd())
import head_refit as HR  # noqa: E402

POP_GRID = ((4, 2), (8, 2), (8, 4), (8, 8), (12, 3), (12, 6), (12, 12), (16, 4), (16, 8), (16, 16), (24, 6), (24, 12), (24, 24),
            (32, 8), (32, 16), (32, 32), (48, 12), (48, 24), (48, 48))
SF_GROUPS = (((8, 4), HR.C2), ((32, 16), HR.C2), ((12, 12), HR.C2[:2]), ((32, 8), HR.C2[2:]))
SOURCES = {'rd_pop_lif_memd': ('flif-v1-ett-pgrid', 'flif-v1-ett-memdtune', 'flif-v1-ett-rd'),
           'spkall_lif': ('flif-v1-ett-pgrid', 'flif-v1-ett-p32', 'flif-v1-ett-r1')}
DEFAULT_PATCH = {'flif-v1-ett-rd': 8, 'flif-v1-ett-r1': 8}       # these suites ran the ETTh2 / ETTm2 runner default (patch 8, stride 4)
OVERRIDES = ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs', 'head', 'hrank', 'pt', 'taulr', 'dhtau', 'dhlr')


def groups():
    g = {f'pop_p{p}_s{s}': ('rd_pop_lif_memd', p, s, HR.C2) for p, s in POP_GRID}
    g.update({f'sf_p{p}_s{s}': ('spkall_lif', p, s, cells) for (p, s), cells in SF_GROUPS})
    return g


def stored():
    """(cond, patch, stride, ds, pl, seed) -> (suite, RESULT dict) over the source suites; duplicates stop."""
    out = {}
    for cond, suites in SOURCES.items():
        for suite in suites:
            for ln in open(os.path.join(HR.FC, suite, 'raw.txt')):
                if ln.startswith('SKIP'):
                    raise SystemExit(f'STOP: {suite} has a SKIP line')
                if not ln.startswith('RESULT'):
                    continue
                d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
                if d['cond'] != cond or any(k in d for k in OVERRIDES):
                    continue
                p = d.get('patch', DEFAULT_PATCH.get(suite))
                if p is None:
                    continue
                p = int(p); s = int(d.get('stride', p // 2))
                k = (cond, p, s, d['ds'], int(d['pl']), int(d['seed']))
                if k in out:
                    raise SystemExit(f'STOP: duplicate {k} in {out[k][0]} and {suite}')
                out[k] = (suite, d)
    return out


def runs():
    st = stored()
    todo = []
    for gname, (cond, p, s, cells) in groups().items():
        for ds, pl in cells:
            for seed in HR.SEEDS:
                k = (cond, p, s, ds, pl, seed)
                if k not in st:
                    raise SystemExit(f'STOP: missing stored run {k}')
                suite, d = st[k]
                if d.get('pe') != '0' or d.get('seq_len') != '96' or d.get('wdx') != '1' or d.get('vpe') != '4':
                    raise SystemExit(f'STOP: {k}: pe {d.get("pe")} seq_len {d.get("seq_len")} wdx {d.get("wdx")} vpe {d.get("vpe")}')
                todo.append((gname, ds, pl, seed, suite, d))
    return todo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', default=None)        # group:ds:pl:seed
    ap.add_argument('--groups', default=None)      # comma list
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    todo = runs()
    if a.groups:
        todo = [t for t in todo if t[0] in a.groups.split(',')]
    if a.only:
        g, ds, pl, s = a.only.split(':')
        todo = [t for t in todo if t[:4] == (g, ds, int(pl), int(s))]
    if a.list:
        for t in todo:
            print(*t[:5])
        print(f'{len(todo)} runs')
        return
    os.makedirs(a.out, exist_ok=True)
    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    i, k = map(int, a.shard.split('/'))
    for j, (g, ds, pl, seed, suite, d) in enumerate(todo):
        if j % k != i:
            continue
        fn = os.path.join(a.out, f'run_{g}_{ds}_{pl}_{seed}.json')
        if os.path.exists(fn):
            continue
        r = HR.one(g, ds, pl, seed, d)
        cond, p, s, _ = groups()[g]
        r.update(group=g, cond=cond, patch=p, stride=s, suite=suite, syn_energy_uJ=float(d['syn_energy_uJ']), sha=sha)
        json.dump(r, open(fn, 'w'), indent=1)
        b3 = [x for x in r['l1_rows'] if x['beta'] == 3.0][0]
        print(f"{g} {ds} H{pl} {seed}: head {r['head']['test'][0]:.5f}/{r['head']['test'][1]:.5f} wd3 {b3['test'][0]:.5f}/{b3['test'][1]:.5f} "
              f"(ep {b3['epoch']}) l1* {r['l1']['test'][0]:.5f}/{r['l1']['test'][1]:.5f} (b {r['l1']['beta']:g}) feat {r['feat_dim']} "
              f"{r['time_s']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
