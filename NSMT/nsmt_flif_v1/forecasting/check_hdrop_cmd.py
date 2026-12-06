"""MODI 2026-12-06 (head dropout, light test): command-line check of the hdrop_driver.sh queue with a fake python that records its
arguments (no training).
  d0  the runner's default folders are $W/results/$SUITE and $W/log/$SUITE (so separate suites give separate run folders / stdout files)
  d1  queue: 25 lines = gate (HWD=10 ETTh1 720 42, no DROP, suite flif-v1-ett-hdrop-repro) + DROP 0.1 / 0.3 x 4 datasets x H720 x
      seeds 42 / 7 / 2026, each value in its own suite flif-v1-ett-hdrop<p>, HWD=10 on every line
  d2  each DROP line: arguments = the same line without DROP + '--head_dropout <p>' (nothing else changes: same --tag, same stdout name
      inside its suite folder); the line without DROP carries --head_wd 10 and the tag rd_pop_lif_memd_hwd10 (stage 1b command)
  d3  every queue line distinct in (log folder, stdout name) and in (log folder, tag, dataset, horizon, seed)
usage (forecasting folder): python check_hdrop_cmd.py --queue <QONLY file> --tmp <dir>
"""
import argparse
import os
import re
import shlex
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, 'scripts', 'run_ett_dual.sh')
N_OK = [0]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def run(env, ds, pl, seed, tmp, fake, rec):
    if os.path.exists(rec):
        os.remove(rec)
    e = dict(os.environ, PY=fake, RES=os.path.join(tmp, 'res', env['SUITE']), LOG=os.path.join(tmp, 'log', env['SUITE']), **env)
    for k in ('HEAD', 'HRANK', 'PATCH', 'STRIDE', 'EMB', 'TL', 'LR', 'BS', 'WD', 'WDX', 'TAULR', 'SEQ', 'AUXS'):
        e.pop(k, None)
    if 'DROP' not in env:
        e.pop('DROP', None)
    p = subprocess.run(['bash', RUNNER, ds, pl, seed, '0'], env=e, capture_output=True, text=True)
    args = open(rec).read().rstrip('\n').split('\t') if os.path.exists(rec) else None
    out = next((w.split('=', 1)[1] for w in p.stdout.split() if w.startswith('out=')), None)
    return args, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--queue', required=True)
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    shutil.rmtree(a.tmp, ignore_errors=True); os.makedirs(a.tmp)
    fake = os.path.join(a.tmp, 'fakepy'); rec = os.path.join(a.tmp, 'call.txt')
    open(fake, 'w').write(f'#!/usr/bin/env bash\n( IFS=$\'\\t\'; echo "$PWD	$*" ) > {rec}\nexit 1\n')
    os.chmod(fake, 0o755)
    src = open(RUNNER).read()
    ok('d0 runner default folders RES=${RES:-$W/results/$SUITE}, LOG=${LOG:-$W/log/$SUITE}',
       'RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}' in src)
    lines = [ln.strip() for ln in open(a.queue) if ln.strip()]
    parsed = []
    for ln in lines:
        w = shlex.split(ln)
        i = w.index('bash')
        env = dict(x.split('=', 1) for x in w[:i])
        ok(f'd1 line shape: {ln[:90]}', w[i + 1].endswith('scripts/run_ett_dual.sh') and len(w) == i + 5 and env.get('COND') == 'rd_pop_lif_memd'
           and env.get('HWD') == '10' and set(env) <= {'COND', 'SUITE', 'HWD', 'DROP'})
        parsed.append((env, *w[i + 2:i + 5]))
    want = {('flif-v1-ett-hdrop-repro', None, 'ETTh1', '720', '42')} | {(f'flif-v1-ett-hdrop{p}', p, ds, '720', s) for p in ('0.1', '0.3')
                                                                      for ds in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2') for s in ('42', '7', '2026')}
    got = [(e['SUITE'], e.get('DROP'), ds, pl, s) for e, ds, pl, s in parsed]
    ok(f'd1 queue = gate + 2 x 4 x 3 ({len(got)} lines, distinct, as wanted)', len(got) == 25 and set(got) == want and len(set(got)) == 25)
    seen_out, seen_run = set(), set()
    for env, ds, pl, s in parsed:
        args, out = run(env, ds, pl, s, a.tmp, fake, rec)
        base = {k: v for k, v in env.items() if k != 'DROP'}
        bargs, bout = run(base, ds, pl, s, a.tmp, fake, rec)
        k = f'{env["SUITE"]} {ds} H{pl} seed {s} DROP {env.get("DROP")}'
        ok(f'd2 {k}: base command has --head_wd 10, tag rd_pop_lif_memd_hwd10', bargs is not None and '--head_wd' in bargs
           and bargs[bargs.index('--head_wd') + 1] == '10' and bargs[bargs.index('--tag') + 1] == 'rd_pop_lif_memd_hwd10'
           and '--head_dropout' not in bargs)
        if 'DROP' in env:
            i = args.index('--head_dropout') if args and '--head_dropout' in args else -1
            ok(f'd2 {k}: arguments = base + --head_dropout {env["DROP"]}, same stdout name',
               i >= 0 and args[i + 1] == env['DROP'] and args[:i] + args[i + 2:] == bargs and out == bout)
        else:
            ok(f'd2 {k}: gate arguments = base', args == bargs and out == bout)
        lg = os.path.join(a.tmp, 'log', env['SUITE'])
        name = re.sub(r'_[0-9a-f]*\.stdout$', '.stdout', os.path.basename(out))
        seen_out.add((lg, name)); seen_run.add((lg, args[args.index('--tag') + 1], ds, pl, s))
    ok(f'd3 distinct (log folder, stdout name): {len(seen_out)} / 25; (log folder, tag, ds, pl, seed): {len(seen_run)} / 25',
       len(seen_out) == 25 and len(seen_run) == 25)
    shutil.rmtree(a.tmp, ignore_errors=True)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
