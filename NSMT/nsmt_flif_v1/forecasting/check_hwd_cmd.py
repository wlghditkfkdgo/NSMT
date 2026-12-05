"""MODI 2026-12-05 (head weight decay, user decision 12-05): command-line check of run_ett_dual.sh / run_ett_mixer.sh after the HWD change,
with a fake python that records its arguments (no training).
  c1  old vs new runner, HWD unset (other env combinations, several conditions): identical arguments and identical stdout names
  c2  HWD=v (0.3 / 1 / 3): arguments = the HWD-unset arguments + '--head_wd v', the --tag (run folder) gains _hwd<v>, stdout name gains
      _hwd<v>; the RESULT line gains hwd=v (checked by the smoke, not here)
  c3  refusals before python: HWD -1 / x / empty-looking, HWD with WDX=0, HWD with HEAD=mean or HEAD=lowrank
  2026-12-06 (audit NF-006-HWD-FINITE; --old = the runners of fe3f6f103): c2 also for HWD 5 / 10, and for HWD 0.3 / 1 / 3 the new runner
      gives the old runner's arguments and stdout name (stage-1 commands unchanged); c3 also refuses 1e999, 1e-3, 1E2, inf, nan, 1., 01e1
  c4  the driver queue (QONLY): every line distinct in stdout name and run folder tag
usage (forecasting folder of the new tree): python check_hwd_cmd.py --old <tree with the old runners> --tmp <dir> [--queue <file>]
"""
import argparse
import itertools
import os
import re
import shlex
import shutil
import subprocess
import sys

N_OK = [0]
HERE = os.path.dirname(os.path.abspath(__file__))
DUAL = ['rd_pop_lif_memd', 'rd_pop_lif_memd_ltau', 'rd_dh_memd', 'nsmt4q_pop_lif_msn', 'spkneo_lif', 'rd_flif7_memd']
MIX = ['spkall_lif']
ENVS = [{}, {'PATCH': '32'}, {'HEAD': 'mean'}, {'PATCH': '32', 'HEAD': 'mean'}, {'EMB': '32', 'TL': '2'}, {'PATCH': '16', 'STRIDE': '4'},
        {'LR': '0.001', 'BS': '32'}, {'HEAD': 'lowrank', 'HRANK': '16'}, {'SEQ': '336'}, {'WD': '0.1'}]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def run(tree, runner, cond, ds, pl, env, tmp, fake, rec, seed='42'):
    if os.path.exists(rec):
        os.remove(rec)
    e = dict(os.environ, PY=fake, RES=os.path.join(tmp, 'res'), LOG=os.path.join(tmp, 'log'), COND=cond, **env)
    for k in ('HEAD', 'HRANK', 'PATCH', 'STRIDE', 'EMB', 'TL', 'LR', 'BS', 'DROP', 'HWD', 'SEQ', 'WD', 'WDX', 'TAULR'):
        if k not in env:
            e.pop(k, None)
    p = subprocess.run(['bash', os.path.join(tree, 'forecasting', 'scripts', runner), ds, str(pl), str(seed), '0'], env=e, capture_output=True, text=True)
    args = open(rec).read().rstrip('\n').split('\t') if os.path.exists(rec) else None
    if args is not None:
        args = [a.replace(tree, '<TREE>') for a in args]
    out = next((w.split('=', 1)[1] for w in p.stdout.split() if w.startswith('out=')), None)
    # the stdout name ends with _<git sha of the tree>.stdout; the old-runner copy lives outside git (empty sha), so the sha is
    # replaced by <SHA> on both sides (MODI 2026-12-03: first repo run failed c1 only on this suffix, arguments identical)
    name = re.sub(r'_[0-9a-f]*\.stdout$', '_<SHA>.stdout', os.path.basename(out)) if out else None
    return p.returncode, args, name, p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', required=True)
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--queue', default=None)
    a = ap.parse_args()
    new = os.path.dirname(HERE)
    shutil.rmtree(a.tmp, ignore_errors=True); os.makedirs(a.tmp)
    fake = os.path.join(a.tmp, 'fakepy'); rec = os.path.join(a.tmp, 'call.txt')
    open(fake, 'w').write(f'#!/usr/bin/env bash\n( IFS=$\'\\t\'; echo "$PWD	$*" ) > {rec}\nexit 1\n')
    os.chmod(fake, 0o755)
    combos = [('run_ett_dual.sh', c) for c in DUAL] + [('run_ett_mixer.sh', c) for c in MIX]
    for (runner, cond), ds, pl, env in itertools.product(combos, ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'), (96, 720), ENVS):
        ro, ao, so, _ = run(a.old, runner, cond, ds, pl, env, a.tmp, fake, rec)
        rn, an, sn, _ = run(new, runner, cond, ds, pl, env, a.tmp, fake, rec)
        ok(f'c1 {runner} {cond} {ds} H{pl} {env}: same arguments and stdout name', ao is not None and ao == an and so == sn and ro == rn)
        if 'HEAD' not in env:
            for v in ('0.3', '1', '3', '5', '10'):
                rh, ah, sh, _ = run(new, runner, cond, ds, pl, dict(env, HWD=v), a.tmp, fake, rec)
                if v in ('0.3', '1', '3'):
                    rq, aq, sq, _ = run(a.old, runner, cond, ds, pl, dict(env, HWD=v), a.tmp, fake, rec)
                    ok(f'c1b {runner} {cond} {ds} H{pl} {env} HWD={v}: old = new arguments and stdout name', aq is not None and aq == ah and sq == sh)
                i = ah.index('--head_wd') if ah and '--head_wd' in ah else -1
                rest = ah[:i] + ah[i + 2:] if i >= 0 else None
                an2 = list(an)
                j = an2.index('--tag'); an2[j + 1] = an2[j + 1] + f'_hwd{v}'       # the tag (and run folder) gains _hwd<v>
                ok(f'c2 {runner} {cond} {ds} H{pl} {env} HWD={v}: + --head_wd {v}, tag and stdout _hwd{v}',
                   i >= 0 and ah[i:i + 2] == ['--head_wd', v] and rest == an2 and bool(sh) and f'_hwd{v}_' in sh
                   and sh.replace(f'_hwd{v}', '', 1) == sn)
    for env, name in (({'HWD': '-1'}, 'HWD -1'), ({'HWD': 'x'}, 'HWD x'), ({'HWD': '1e'}, 'HWD 1e'), ({'HWD': '1', 'WDX': '0'}, 'HWD with WDX=0'),
                      ({'HWD': '1e999'}, 'HWD 1e999'), ({'HWD': '1e-3'}, 'HWD 1e-3'), ({'HWD': '1E2'}, 'HWD 1E2'), ({'HWD': 'inf'}, 'HWD inf'),
                      ({'HWD': 'nan'}, 'HWD nan'), ({'HWD': '1.'}, 'HWD 1.'), ({'HWD': '01e1'}, 'HWD 01e1'),
                      ({'HWD': '1', 'HEAD': 'mean'}, 'HWD with HEAD=mean'), ({'HWD': '1', 'HEAD': 'lowrank', 'HRANK': '16'}, 'HWD with HEAD=lowrank')):
        for runner, cond in (('run_ett_dual.sh', 'rd_pop_lif_memd'), ('run_ett_mixer.sh', 'spkall_lif')):
            r_, a_, s_, out = run(new, runner, cond, 'ETTh2', 96, env, a.tmp, fake, rec)
            ok(f'c3 {runner} refuses {name} before python (rc {r_}: {out.strip()[:70]})', r_ != 0 and a_ is None)
    if a.queue:
        seen_o, seen_t = set(), set()
        lines = [l for l in open(a.queue).read().splitlines() if l.strip()]
        for l in lines:
            w = shlex.split(l)
            env = dict(x.split('=', 1) for x in w if '=' in x and not x.startswith('-') and x.split('=', 1)[0].isupper())
            runner = os.path.basename(next(x for x in w if x.endswith('.sh')))
            ds, pl, seed = w[-3], w[-2], w[-1]
            cond = env.pop('COND'); env.pop('SUITE', None)
            r_, a_, s_, out = run(new, runner, cond, ds, pl, env, a.tmp, fake, rec, seed=seed)
            key_t = (a_[a_.index('--log_dir') + 1], a_[a_.index('--tag') + 1], a_[a_.index('--tag') + 2])
            ok(f'c4 queue line distinct: {runner} {cond} {ds} {pl} {seed} {env}', s_ not in seen_o and key_t not in seen_t)
            seen_o.add(s_); seen_t.add(key_t)
        ok(f'c4 queue lines: {len(lines)}', len(lines) == len(seen_o))
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
