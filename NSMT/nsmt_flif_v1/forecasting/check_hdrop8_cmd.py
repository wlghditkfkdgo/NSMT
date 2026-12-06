"""MODI 2026-12-06 (head dropout 0.1 at H96): command-line check of the hdrop8_driver.sh queue with a fake python (no training); uses
check_hdrop_cmd.run.
  e1  queue: 14 lines = G2 (HWD=10 DROP=0.1 ETTh1 720 42) + G1 (HWD=10 ETTh1 96 42) in suite flif-v1-ett-hdrop8-repro, then DROP=0.1
      HWD=10 x 4 datasets x H96 x seeds 42 / 7 / 2026 in suite flif-v1-ett-hdrop0.1h96
  e2  each line: arguments = the same line without DROP (the stage-1b head wd 10 command: --head_wd 10, tag rd_pop_lif_memd_hwd10) +
      '--head_dropout 0.1' for DROP lines; G1 = the line without DROP itself
  e3  every line distinct in (log folder, stdout name) and in (log folder, tag, dataset, horizon, seed)
usage (forecasting folder): python check_hdrop8_cmd.py --queue <QONLY file> --tmp <dir>
"""
import argparse
import os
import re
import shlex
import shutil

from check_hdrop_cmd import run

N_OK = [0]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--queue', required=True)
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    shutil.rmtree(a.tmp, ignore_errors=True); os.makedirs(a.tmp)
    fake = os.path.join(a.tmp, 'fakepy'); rec = os.path.join(a.tmp, 'call.txt')
    open(fake, 'w').write(f'#!/usr/bin/env bash\n( IFS=$\'\\t\'; echo "$PWD	$*" ) > {rec}\nexit 1\n')
    os.chmod(fake, 0o755)
    parsed = []
    for ln in [x.strip() for x in open(a.queue) if x.strip()]:
        w = shlex.split(ln)
        i = w.index('bash')
        env = dict(x.split('=', 1) for x in w[:i])
        ok(f'e1 line shape: {ln[:95]}', w[i + 1].endswith('scripts/run_ett_dual.sh') and len(w) == i + 5 and env.get('COND') == 'rd_pop_lif_memd'
           and env.get('HWD') == '10' and set(env) <= {'COND', 'SUITE', 'HWD', 'DROP'})
        parsed.append((env, *w[i + 2:i + 5]))
    got = [(e['SUITE'], e.get('DROP'), ds, pl, s) for e, ds, pl, s in parsed]
    want = [('flif-v1-ett-hdrop8-repro', '0.1', 'ETTh1', '720', '42'), ('flif-v1-ett-hdrop8-repro', None, 'ETTh1', '96', '42')] + \
           [('flif-v1-ett-hdrop0.1h96', '0.1', ds, '96', s) for ds in ('ETTm1', 'ETTm2', 'ETTh1', 'ETTh2') for s in ('42', '7', '2026')]
    ok(f'e1 queue = G2, G1, 12 H96 dropout lines in order ({len(got)} lines)', got == want)
    seen_out, seen_run = set(), set()
    for env, ds, pl, s in parsed:
        args, out = run(env, ds, pl, s, a.tmp, fake, rec)
        bargs, bout = run({k: v for k, v in env.items() if k != 'DROP'}, ds, pl, s, a.tmp, fake, rec)
        k = f'{env["SUITE"]} {ds} H{pl} seed {s} DROP {env.get("DROP")}'
        ok(f'e2 {k}: base = --head_wd 10, tag rd_pop_lif_memd_hwd10, no --head_dropout', bargs is not None and '--head_wd' in bargs
           and bargs[bargs.index('--head_wd') + 1] == '10' and bargs[bargs.index('--tag') + 1] == 'rd_pop_lif_memd_hwd10'
           and '--head_dropout' not in bargs)
        if 'DROP' in env:
            i = args.index('--head_dropout') if args and '--head_dropout' in args else -1
            ok(f'e2 {k}: arguments = base + --head_dropout 0.1, same stdout name',
               i >= 0 and args[i + 1] == '0.1' and args[:i] + args[i + 2:] == bargs and out == bout)
        else:
            ok(f'e2 {k}: G1 arguments = base', args == bargs and out == bout)
        lg = os.path.join(a.tmp, 'log', env['SUITE'])
        seen_out.add((lg, re.sub(r'_[0-9a-f]*\.stdout$', '.stdout', os.path.basename(out))))
        seen_run.add((lg, args[args.index('--tag') + 1], ds, pl, s))
    ok(f'e3 distinct (log folder, stdout name): {len(seen_out)} / 14; (log folder, tag, ds, pl, seed): {len(seen_run)} / 14',
       len(seen_out) == 14 and len(seen_run) == 14)
    shutil.rmtree(a.tmp, ignore_errors=True)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
