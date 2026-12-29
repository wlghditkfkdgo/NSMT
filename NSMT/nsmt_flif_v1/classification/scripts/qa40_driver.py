"""MODI 2026-12-29 (qa40 / E42; pre-registered in docs/MODI_PROJECT_LOG.md): the job queue of qa40 = qa38_driver.py (same options, state folder, restart
and retry rules) with the ETT job kind and the checks of qa40_checks.py.

usage (from NSMT/ of the run checkout, in tmux):
  python3 -I -B nsmt_flif_v1/classification/scripts/qa40_driver.py --manifest <json> --manifest_sha <sha256> --state <dir> [--gpus 0,1,2,3] [--per_gpu 4]
          [--mem_cap 44000] [--min_disk 15] [--max_attempts 3]
kind 'e': run_ett_dual.sh of this checkout, one RESULT row in <attempt>/res/raw.txt; logs in forecasting/log/<suite>/<id>/a<k>. The runner reads
<checkout>/NSMT/forecasting/dataset/ETT-small (a local link in the run checkout, checked at the start).
"""
import os
import shlex
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa38_driver as b                                                # noqa: E402
import qa40_checks                                                     # noqa: E402

V1 = os.path.abspath(os.path.join(HERE, '..', '..'))


def body_e(d, j, att, lr, gpu):
    env = dict(kv.split('=', 1) for kv in j['env'].split())
    env.update(PY=b.PY, SUITE=j['suite'], RES=os.path.join(att, 'res'), LOG=lr, THREADS='4')
    run = ['env'] + [f'{k}={v}' for k, v in env.items()] + ['bash', os.path.join(V1, 'forecasting', 'scripts', 'run_ett_dual.sh'), j['dataset'], j['pred_len'], j['seed'], gpu]
    return (f'{b.Q(run)} > runner.stdout 2>&1; RC=$?; cat {shlex.quote(lr)}/ett_*.stdout > console.txt; '
            f'sed -n "s/^RESULT .* dir=//p" res/raw.txt > run_dir.txt')


def checks():
    return dict(qa40_checks.CHECK)


class Driver(b.Driver):
    def __init__(self, a):
        super().__init__(a)
        want = os.path.realpath(self.ph['{ETTDATA}'])
        have = os.path.realpath(os.path.join(V1, 'forecasting', 'dataset', 'ETT-small'))
        if have != want or any(not os.path.exists(os.path.join(want, f'{x}.csv')) for x in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')):
            raise SystemExit(f'ETT data: {have} is not {want}')

    def lroot(self, j, k):
        return os.path.join(V1, 'classification' if j['part'] == 'mit' else 'forecasting', 'log', j['suite'], j['id'], f'a{k}')


b.BODY = {'t': b.body_t, 'e': body_e}
b.checks, b.Driver = checks, Driver

if __name__ == '__main__':
    b.main()
