"""MODI 2026-12-08 (head wd 10 + head dropout 0.1: stage 2 + Neocortex ablation): command-line check of the hd01_driver.sh queues with a
fake python that records its arguments (no training).
  k1  queue: 62 lines = G1 (pop, HWD 10 DROP 0.1, ETTh1 H96 42) and G2 (spkall_lif, no HWD / DROP, ETTh1 H96 42) in suite
      flif-v1-ett-hd01-repro, then exactly the 60 planned lines (suite, cond, SEQ, dataset, horizon, seed); env keys only COND / SUITE /
      HWD / DROP / SEQ; rd_pop_lif_memd on run_ett_dual.sh, spkall_lif on run_ett_mixer.sh
  k2  each line's arguments: --data / --pred_len / --seed / --seq_len as the line says;
      pop lines = the stage-1b head wd 10 command of the same cell (COND SUITE HWD=10, input 96) + '--head_dropout 0.1', with only the
      --seq_len value changed; spkall_lif lines = the stored Spikformer(DE) command of the same cell (COND SUITE, no HWD) +
      '--head_wd 10' + '--head_dropout 0.1', tag spkall_lif -> spkall_lif_hwd10, only --seq_len changed; G2 = the stored command itself;
      every line keeps the runner default patch 8 (--patch_size 8, no --token_step)
  k3  every line distinct in (log folder, stdout name) and in (log folder, tag, dataset, horizon, seed)
usage (forecasting folder): python check_hd01_cmd.py --queue <QONLY file> --tmp <dir>
"""
import argparse
import os
import re
import shlex
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = {'rd_pop_lif_memd': os.path.join(HERE, 'scripts', 'run_ett_dual.sh'), 'spkall_lif': os.path.join(HERE, 'scripts', 'run_ett_mixer.sh')}
CLEAR = ('HEAD', 'HRANK', 'PATCH', 'STRIDE', 'EMB', 'TL', 'LR', 'BS', 'WD', 'WDX', 'VPE', 'PE', 'TAULR', 'SEQ', 'AUXS', 'DROP', 'HWD',
         'WU', 'PT', 'DHTAU', 'DHLR', 'EPOCHS', 'PATIENCE')
N_OK = [0]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def run(env, ds, pl, seed, tmp, fake, rec):
    if os.path.exists(rec):
        os.remove(rec)
    e = {k: v for k, v in os.environ.items() if k not in CLEAR}
    e.update(PY=fake, RES=os.path.join(tmp, 'res', env['SUITE']), LOG=os.path.join(tmp, 'log', env['SUITE']), **env)
    p = subprocess.run(['bash', RUN[env['COND']], ds, pl, seed, '0'], env=e, capture_output=True, text=True)
    args = open(rec).read().rstrip('\n').split('\t') if os.path.exists(rec) else None
    out = next((w.split('=', 1)[1] for w in p.stdout.split() if w.startswith('out=')), None)
    return args, out


def val(args, flag):
    return args[args.index(flag) + 1] if args and flag in args else None


def without(args, *pairs):
    a = list(args)
    for flag, v in pairs:
        i = a.index(flag)
        if a[i + 1] != v:
            return None
        del a[i:i + 2]
    return a


def setval(args, flag, v):
    a = list(args)
    a[a.index(flag) + 1] = v
    return a


def wanted():
    out = [('flif-v1-ett-hd01-repro', 'rd_pop_lif_memd', '0.1', '96', 'ETTh1', '96', '42'),
           ('flif-v1-ett-hd01-repro', 'spkall_lif', None, '96', 'ETTh1', '96', '42')]
    plan = set()
    for ds in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'):
        for pl in ('192', '336'):
            plan |= {('flif-v1-ett-hd01-mid', 'rd_pop_lif_memd', '0.1', '96', ds, pl, s) for s in ('42', '7', '2026')}
        plan |= {('flif-v1-ett-hd01-wo96', 'spkall_lif', '0.1', '96', ds, '720', s) for s in ('42', '7', '2026')}
    for ds in ('ETTh1', 'ETTm1'):
        for L in ('336', '720'):
            plan |= {(f'flif-v1-ett-hd01-full{L}', 'rd_pop_lif_memd', '0.1', L, ds, '720', s) for s in ('42', '7', '2026')}
            plan |= {(f'flif-v1-ett-hd01-wo{L}', 'spkall_lif', '0.1', L, ds, '720', s) for s in ('42', '7', '2026')}
    return out, plan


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
        ok(f'k1 line shape: {ln[:100]}', len(w) == i + 5 and set(env) <= {'COND', 'SUITE', 'HWD', 'DROP', 'SEQ'}
           and env.get('COND') in RUN and os.path.basename(w[i + 1]) == os.path.basename(RUN[env['COND']]))
        parsed.append((env, *w[i + 2:i + 5]))
    got = [(e['SUITE'], e['COND'], e.get('DROP'), e.get('SEQ', '96'), ds, pl, s) for e, ds, pl, s in parsed]
    gates, plan = wanted()
    ok(f'k1 queue: {len(got)} lines = 2 gate lines first + the 60 planned lines, all distinct',
       len(got) == 62 and got[:2] == gates and set(got[2:]) == plan and len(set(got)) == 62)
    ok('k1 HWD 10 on every line but G2; SEQ only on input 336 / 720 lines',
       all((e.get('HWD') == '10') == (k != gates[1]) and ('SEQ' in e) == (k[3] != '96') for (e, *_), k in zip(parsed, got)))
    seen_out, seen_run = set(), set()
    for (env, ds, pl, s), k in zip(parsed, got):
        args, out = run(env, ds, pl, s, a.tmp, fake, rec)
        name = f'{env["SUITE"]} {env["COND"]} SEQ {k[3]} {ds} H{pl} seed {s}'
        ok(f'k2 {name}: data / horizon / seed / input / patch 8', args is not None and val(args, '--data') == ds and val(args, '--pred_len') == pl
           and val(args, '--seed') == s and val(args, '--seq_len') == k[3] and val(args, '--patch_size') == '8' and '--token_step' not in args)
        if env['COND'] == 'rd_pop_lif_memd':
            base = {'COND': env['COND'], 'SUITE': env['SUITE'], 'HWD': '10'}
            bargs, bout = run(base, ds, pl, s, a.tmp, fake, rec)
            ok(f'k2 {name}: = stage-1b head wd 10 command + --head_dropout 0.1 (tag rd_pop_lif_memd_hwd10), only --seq_len changed',
               val(bargs, '--head_wd') == '10' and val(bargs, '--tag') == 'rd_pop_lif_memd_hwd10' and '--head_dropout' not in bargs
               and without(args, ('--head_dropout', '0.1')) == setval(bargs, '--seq_len', k[3]) and out == bout)
        elif 'HWD' in env:
            base = {'COND': env['COND'], 'SUITE': env['SUITE']}
            bargs, bout = run(base, ds, pl, s, a.tmp, fake, rec)
            rest = without(args, ('--head_wd', '10'), ('--head_dropout', '0.1'))
            ok(f'k2 {name}: = Spikformer(DE) command + --head_wd 10 + --head_dropout 0.1, tag spkall_lif_hwd10, only --seq_len changed',
               val(bargs, '--tag') == 'spkall_lif' and '--head_wd' not in bargs and '--head_dropout' not in bargs and rest is not None
               and val(args, '--tag') == 'spkall_lif_hwd10' and setval(rest, '--tag', 'spkall_lif') == setval(bargs, '--seq_len', k[3])
               and os.path.basename(out) != os.path.basename(bout))
        else:
            ok(f'k2 {name}: G2 = the stored Spikformer(DE) command (tag spkall_lif, no head wd / dropout)',
               val(args, '--tag') == 'spkall_lif' and '--head_wd' not in args and '--head_dropout' not in args)
        lg = os.path.join(a.tmp, 'log', env['SUITE'])
        seen_out.add((lg, re.sub(r'_[0-9a-f]*\.stdout$', '.stdout', os.path.basename(out))))
        seen_run.add((lg, val(args, '--tag'), ds, pl, s))
    ok(f'k3 distinct (log folder, stdout name): {len(seen_out)} / 62; (log folder, tag, ds, pl, seed): {len(seen_run)} / 62',
       len(seen_out) == 62 and len(seen_run) == 62)
    shutil.rmtree(a.tmp, ignore_errors=True)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
