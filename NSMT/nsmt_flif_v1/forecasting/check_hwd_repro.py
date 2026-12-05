"""MODI 2026-12-05 (head weight decay; pre-registered in docs/MODI_PROJECT_LOG.md): reproduction gate of hwd_driver.sh (stage 0), the code
with --head_wd unset. Suite flif-v1-ett-hwd-repro must hold exactly three RESULT rows, H96 seed 42, input 96, patch 8 / stride 4 (no override
field, no hwd field): pop LIF (나) rd_pop_lif_memd ETTh1 and Spikformer(DE) spkall_lif ETTh1 (stored: flif-v1-ett-nswap) and pop LIF (나)
ETTh2 (stored: flif-v1-ett-rd), each string-identical to its stored run in every field except time_s / sha / dir. Any SKIP, missing / extra
row or difference: exit 1.  usage (forecasting folder): python check_hwd_repro.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = 'flif-v1-ett-hwd-repro'
WANT = {('rd_pop_lif_memd', 'ETTh1'): 'flif-v1-ett-nswap', ('spkall_lif', 'ETTh1'): 'flif-v1-ett-nswap', ('rd_pop_lif_memd', 'ETTh2'): 'flif-v1-ett-rd'}
OVERRIDES = ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs', 'head', 'hrank', 'pt', 'taulr', 'dhtau', 'dhlr', 'patch', 'stride', 'hwd')


def stop(msg):
    print(f'STOP: {msg}')
    sys.exit(1)


def rows(suite):
    out = []
    for ln in open(os.path.join(HERE, 'results', suite, 'raw.txt')):
        if ln.startswith('SKIP'):
            stop(f'{suite}: SKIP line')
        if ln.startswith('RESULT'):
            out.append(dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t))
    return out


def plain(d):
    return d['pl'] == '96' and d['seed'] == '42' and d.get('seq_len') == '96' and not any(k in d for k in OVERRIDES)


def main():
    got = rows(SUITE)
    if sorted((d['cond'], d['ds']) for d in got) != sorted(WANT) or not all(plain(d) for d in got):
        stop(f'{SUITE}: expected {sorted(WANT)} (H96 seed 42, input 96, no override), got {[(d["cond"], d["ds"], d["pl"], d["seed"]) for d in got]}')
    for d in got:
        suite = WANT[(d['cond'], d['ds'])]
        ref = [r for r in rows(suite) if r['cond'] == d['cond'] and r['ds'] == d['ds'] and plain(r)]
        if len(ref) != 1:
            stop(f'{suite}: {len(ref)} reference rows for {d["cond"]} {d["ds"]}')
        r = ref[0]
        diff = sorted(k for k in set(d) | set(r) if k not in ('time_s', 'sha', 'dir') and d.get(k) != r.get(k))
        if diff:
            stop(f'{d["cond"]} {d["ds"]} differs from the stored run in {diff}: ' + '; '.join(f'{k} {r.get(k)} -> {d.get(k)}' for k in diff[:8]))
        print(f'PASS {d["cond"]} {d["ds"]} H96 seed 42: {len(set(d) - {"time_s", "sha", "dir"})} fields identical to {suite} (mse {d["mse"]}, '
              f'mae {d["mae"]}, sha {r["sha"]} -> {d["sha"]})')
    print('reproduction gate PASS')


if __name__ == '__main__':
    main()
