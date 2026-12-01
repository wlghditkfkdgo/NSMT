"""MODI 2026-12-02 (pre-registered in docs/MODI_PROJECT_LOG.md): reproduction gate of the nswap batch (stage 1 of nswap_driver.sh).
Suites flif-v1-ett-nswap-repro and flif-v1-mitbih-nswap-repro must each hold exactly one RESULT row, rd_pop_lif_memd ETTh1 H96 seed 42
patch 32 and MIT-BIH seed 42, string-identical to the stored run (flif-v1-ett-m1 / flif-v1-mitbih-rd) in every field except
time_s / sha / dir. Any SKIP, missing / extra row or difference: exit 1.  usage (forecasting folder): python check_nswap_repro.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_nswap as S  # noqa: E402


def main():
    root = os.path.dirname(HERE)
    for task, suite, ref_suite, keep, want in (
            ('ett', S.SUER, 'flif-v1-ett-m1', lambda d: d['cond'] == S.C['pop'] and S.ett_plain(d, '32'), ('ETTh1', '96', '42')),
            ('mit', S.SUMR, 'flif-v1-mitbih-rd', lambda d: d['cond'] == S.C['pop'] and S.mit_plain(d), ('42',))):
        rows = S.read(root, task, suite)
        if len(rows) != 1 or rows[0]['cond'] != S.C['pop'] or S.key(task, rows[0]) != want:
            S.stop(f'{suite}: expected one {S.C["pop"]} row {want}, got {[(d["cond"], S.key(task, d)) for d in rows]}')
        ref = S.pick(task, S.read(root, task, ref_suite), f'{ref_suite} reference', keep)[want]
        d = rows[0]
        if task == 'ett':
            S.ett_setting(d, suite)
        else:
            S.mit_setting(d, suite)
        diff = sorted(k for k in set(d) | set(ref) if k not in ('time_s', 'sha', 'dir') and d.get(k) != ref.get(k))
        if diff:
            S.stop(f'{suite} differs from the stored run in {diff}: ' + '; '.join(f'{k} {ref.get(k)} -> {d.get(k)}' for k in diff[:8]))
        print(f'PASS reproduction {suite}: {len(d)} fields identical except time_s / sha / dir '
              f"({'mse ' + d['mse'] if task == 'ett' else 'f1 ' + d['f1']})")
    print('ALL PASS')


if __name__ == '__main__':
    main()
