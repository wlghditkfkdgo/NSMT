"""MODI 2026-12-04 (pre-registered in docs/MODI_PROJECT_LOG.md): reproduction gate of the input-length batch (stage 1 of lenp8_driver.sh).
Suite flif-v1-ett-lenp8-repro must hold exactly two RESULT rows, pop LIF (나) rd_pop_lif_memd and Spikformer(DE) spkall_lif, ETTh1 H96
seed 42, input 96, patch 8 / stride 4 (no patch field), each string-identical to the stored run in flif-v1-ett-nswap in every field
except time_s / sha / dir. Any SKIP, missing / extra row or difference: exit 1.  usage (forecasting folder): python check_lenp8_repro.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_lenp8 as S  # noqa: E402

SUITE = 'flif-v1-ett-lenp8-repro'


def rows(suite):
    out = []
    for ln in open(os.path.join(HERE, 'results', suite, 'raw.txt')):
        if ln.startswith('SKIP'):
            S.stop(f'{suite}: SKIP line')
        if ln.startswith('RESULT'):
            out.append(dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t))
    return out


def main():
    got = rows(SUITE)
    if sorted((d['cond'], d['ds'], d['pl'], d['seed'], d.get('seq_len')) for d in got) != sorted(
            [(S.POP, 'ETTh1', '96', '42', '96'), (S.SF, 'ETTh1', '96', '42', '96')]) or any(k in d for d in got for k in S.OVERRIDES):
        S.stop(f'{SUITE}: expected the two ETTh1 H96 seed 42 input-96 rows, got {[(d["cond"], d["ds"], d["pl"], d["seed"]) for d in got]}')
    ref = {}
    for d in rows(S.SUITES[96]):
        if d['cond'] in (S.POP, S.SF) and not any(k in d for k in S.OVERRIDES) and (d['ds'], d['pl'], d['seed']) == ('ETTh1', '96', '42'):
            if d['cond'] in ref:
                S.stop(f'{S.SUITES[96]}: two reference rows for {d["cond"]}')
            ref[d['cond']] = d
    for d in got:
        r = ref.get(d['cond'])
        if r is None:
            S.stop(f'no reference row for {d["cond"]}')
        diff = sorted(k for k in set(d) | set(r) if k not in ('time_s', 'sha', 'dir') and d.get(k) != r.get(k))
        if diff:
            S.stop(f'{d["cond"]} differs from the stored run in {diff}: ' + '; '.join(f'{k} {r.get(k)} -> {d.get(k)}' for k in diff[:8]))
        print(f'PASS {d["cond"]} ETTh1 H96 seed 42: {len(set(d) - {"time_s", "sha", "dir"})} fields identical (mse {d["mse"]}, mae {d["mae"]}, '
              f'sha {r["sha"]} -> {d["sha"]})')
    print('reproduction gate PASS')


if __name__ == '__main__':
    main()
