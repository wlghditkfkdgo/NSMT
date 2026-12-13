"""MODI 2026-12-13 (user requests 12-12 items 1, 3, 5, 6, 7; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-13, driver
scripts/qa13_driver.sh). This file holds the reproduction gate of the batch (--gate-only), the same rule as summarize_fabk.py:
  gate  flif-v1-ett-qa13-repro (rd_pop_lif_memd ETTh1 H720 seed 42) and flif-v1-mitbih-qa13-repro (rd_pop_lif_memd seed 42): each row
        string-identical to its stored row (flif-v1-ett-hdrop0.1 / flif-v1-mitbih-rd) in every field except time_s / sha / dir; one sha
        over the two. Otherwise STOP (nothing judged).
The judgments of the batch (pre-registered rules) are in summarize_qa13_judge.py, written while the pool runs (no pool code imports it).
usage (forecasting folder): python summarize_qa13.py --gate-only [--res results] [--cls ../classification/results]
"""
import argparse
import os
import sys

import summarize_fabk as FB

HERE = os.path.dirname(os.path.abspath(__file__))
GE, GM = 'flif-v1-ett-qa13-repro', 'flif-v1-mitbih-qa13-repro'


def gate(res, cls):
    FB.GE, FB.GM = GE, GM                     # the fabk gate rule, on this batch's gate suites
    return FB.gate(res, cls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=os.path.join(HERE, 'results'))
    ap.add_argument('--cls', default=os.path.join(HERE, '..', 'classification', 'results'))
    ap.add_argument('--gate-only', action='store_true')
    a = ap.parse_args()
    if not a.gate_only:
        raise SystemExit('summarize_qa13.py: only --gate-only (the judgments are in summarize_qa13_judge.py)')
    g = gate(a.res, a.cls)
    print('GATE PASS: ' + ', '.join(f'{k} {v["fields"]} fields' for k, v in g.items() if k != 'sha') + f', sha {g["sha"]}')


if __name__ == '__main__':
    sys.exit(main())
