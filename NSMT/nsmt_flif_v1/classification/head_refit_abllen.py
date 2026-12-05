"""MODI 2026-12-05 (Neocortex-removal ablation at long inputs; user decision 12-05 "(가) 진행해보자"). Analysis only, no training.
wd3 head refits (head_refit_len.fit: body frozen, linear head without bias, data-scale L1, AdamW lr 1e-3, weight decay 3, epoch by
validation L1; checks seq_len and patch 8 and that the trained head reproduces the logged test MSE / MAE within 2e-6) of the stored
w/o-Neocortex runs spkall_lif (= pop LIF (나) with the Neocortex removed, see head_refit_abl.py) at patch 8 / stride 4:
  input 336  flif-v1-ett-lenp8-336   ETTh1 / ETTm1 x H96 / H720 x seeds 42 / 7 / 2026   (12)
  input 720  flif-v1-ett-lenp8-720   the same                                          (12)
  input 96   flif-v1-ett-nswap       ETTh1 / ETTm1 x H96 x seeds (6; the H720 rows are in flif-v1-ett-ablneo-refit)
The full-model (rd_pop_lif_memd) wd3 refits of the same suites are in flif-v1-ett-lenp8-refit (12-05).
usage (classification folder): python head_refit_abllen.py --out <dir> [--shard i/k] [--list]
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.getcwd())
import head_refit_len as HL  # noqa: E402

HR = HL.HR
COND = 'spkall_lif'
JOBS = {96: ('flif-v1-ett-nswap', (96,)), 336: ('flif-v1-ett-lenp8-336', (96, 720)), 720: ('flif-v1-ett-lenp8-720', (96, 720))}
DSS, SEEDS = ('ETTh1', 'ETTm1'), (42, 7, 2026)


def stored(L):
    suite, pls = JOBS[L]
    out = {}
    for ln in open(os.path.join(HR.FC, suite, 'raw.txt')):
        if ln.startswith('SKIP'):
            raise SystemExit(f'STOP: {suite} has a SKIP line')
        if not ln.startswith('RESULT'):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)
        if d['cond'] != COND or d['ds'] not in DSS or int(d['pl']) not in pls or any(k in d for k in HL.OVERRIDES):
            continue
        if d.get('seq_len') != str(L) or d.get('pe') != '0' or d.get('wdx') != '1' or d.get('vpe') != '4':
            raise SystemExit(f'STOP: {suite} {d["ds"]} {d["pl"]} {d["seed"]}: seq_len {d.get("seq_len")} pe {d.get("pe")} '
                             f'wdx {d.get("wdx")} vpe {d.get("vpe")}')
        k = (d['ds'], int(d['pl']), int(d['seed']))
        if k in out:
            raise SystemExit(f'STOP: duplicate {k} in {suite}')
        out[k] = d
    want = {(ds, pl, s) for ds in DSS for pl in pls for s in SEEDS}
    if set(out) != want:
        raise SystemExit(f'STOP: {suite} rows {sorted(out)} != {sorted(want)}')
    return out


def runs():
    todo = []
    for L in JOBS:
        for k, d in sorted(stored(L).items()):
            if '+patch_size+8+' not in d['dir'] or not d['dir'].endswith('_ssaT4_nope_nalif_wdx_vpe4'):
                raise SystemExit(f'STOP: {d["dir"]}: not patch 8 / spkall_lif')
            todo.append((L,) + k + (d,))
    return todo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    todo = runs()
    todo.sort(key=lambda t: (-t[0], t[1] != 'ETTm1', -t[2], t[3]))   # longest input, ETTm1 first
    if a.list:
        for t in todo:
            print(*t[:4], t[4]['dir'])
        print(f'{len(todo)} runs')
        return
    os.makedirs(a.out, exist_ok=True)
    sha = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    i, k = map(int, a.shard.split('/'))
    for j, (L, ds, pl, s, d) in enumerate(todo):
        if j % k != i:
            continue
        fn = os.path.join(a.out, f'run_sf_L{L}_{ds}_{pl}_{s}.json')
        if os.path.exists(fn):
            continue
        r = HL.fit(d, pl, L)
        r.update(group=f'sf_L{L}', cond=COND, suite=JOBS[L][0], sha=sha)
        json.dump(r, open(fn, 'w'), indent=1)
        w = r['wd3']
        print(f"sf L{L} {ds} H{pl} {s}: head {r['head']['test'][0]:.5f}/{r['head']['test'][1]:.5f} wd3 {w['test'][0]:.5f}/{w['test'][1]:.5f} "
              f"(ep {w['epoch']}) feat {r['feat_dim']} peak {r['peak_gpu_gb']:.1f} GB {r['time_s']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
