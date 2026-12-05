"""MODI 2026-12-06 (head weight decay stage 1b; pre-registered in docs/MODI_PROJECT_LOG.md): reproduction gate of hwd5_driver.sh. The code
after the 12-06 finite-value fix (audit NF-006-HWD-FINITE) must reproduce stage 1 (sha fe3f6f103) on the head-wd path: suite
flif-v1-ett-hwd5-repro must hold exactly two RESULT rows, pop LIF (나) rd_pop_lif_memd HWD=3, ETTh1 and ETTh2, H96 seed 42, input 96, no
other override, each string-identical to its stage-1 row in flif-v1-ett-hwd in every field except time_s / sha / dir. Any SKIP, missing
/ extra row or difference: exit 1.  usage (forecasting folder): python check_hwd5_repro.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE, REF = 'flif-v1-ett-hwd5-repro', 'flif-v1-ett-hwd'
WANT = {('rd_pop_lif_memd', 'ETTh1'), ('rd_pop_lif_memd', 'ETTh2')}
OVERRIDES = ('emb', 'tl', 'lr', 'wd', 'drop', 'bs', 'wu', 'auxs', 'head', 'hrank', 'pt', 'taulr', 'dhtau', 'dhlr', 'patch', 'stride')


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
    return d['pl'] == '96' and d['seed'] == '42' and d.get('seq_len') == '96' and d.get('hwd') == '3' and not any(k in d for k in OVERRIDES)


def main():
    got = rows(SUITE)
    if sorted((d['cond'], d['ds']) for d in got) != sorted(WANT) or not all(plain(d) for d in got):
        stop(f'{SUITE}: expected {sorted(WANT)} (HWD 3, H96 seed 42, input 96), got {[(d["cond"], d["ds"], d["pl"], d["seed"], d.get("hwd")) for d in got]}')
    for d in got:
        ref = [r for r in rows(REF) if r['cond'] == d['cond'] and r['ds'] == d['ds'] and plain(r)]
        if len(ref) != 1:
            stop(f'{REF}: {len(ref)} reference rows for {d["cond"]} {d["ds"]}')
        r = ref[0]
        diff = sorted(k for k in set(d) | set(r) if k not in ('time_s', 'sha', 'dir') and d.get(k) != r.get(k))
        if diff:
            stop(f'{d["cond"]} {d["ds"]} differs from the stage-1 run in {diff}: ' + '; '.join(f'{k} {r.get(k)} -> {d.get(k)}' for k in diff[:8]))
        print(f'PASS {d["cond"]} {d["ds"]} HWD 3 H96 seed 42: {len(set(d) - {"time_s", "sha", "dir"})} fields identical to {REF} (mse {d["mse"]}, '
              f'mae {d["mae"]}, sha {r["sha"]} -> {d["sha"]})')
    print('reproduction gate PASS')


if __name__ == '__main__':
    main()
