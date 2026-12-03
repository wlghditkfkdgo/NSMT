"""MODI 2026-12-02 (S3 low-rank head): command-line check of run_ett_dual.sh / run_ett_mixer.sh after the HEAD=lowrank / HRANK change, with
a fake python that records its arguments (no training).
  c1  old vs new runner, HEAD unset or HEAD=mean (and other env combinations): identical arguments and identical stdout names
  c2  HEAD=lowrank HRANK=r: arguments = the HEAD-unset arguments + '--fc_head lowrank --fc_head_dim r'; stdout name gains _hlowrank<r>;
      the RESULT line gains head=lowrank hrank=r (checked on the SKIP-free path by the smoke, not here)
  c3  refusals before python: HEAD=lowrank without HRANK, HRANK 0 / x, HRANK without HEAD, HRANK with HEAD=mean, HEAD=lowrank with DROP,
      HEAD=other
  c4  the driver queue (QONLY): every line distinct in stdout name and run folder tag
usage (forecasting folder of the new tree): python check_lowrank_cmd.py --old <tree with the old runners> --tmp <dir> [--queue <file>]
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
DUAL = ['rd_pop_lif_memd', 'rd_pop_lif_memd_acc', 'rd_dh_memd', 'nsmt4q_pop_lif_msn', 'spkneo_lif', 'rd_pop_lif_memd_nml']
MIX = ['spkall_lif']
ENVS = [{}, {'PATCH': '32'}, {'HEAD': 'mean'}, {'PATCH': '32', 'HEAD': 'mean'}, {'EMB': '32', 'TL': '2'}, {'PATCH': '16', 'STRIDE': '4'},
        {'LR': '0.001', 'BS': '32'}]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def run(tree, runner, cond, ds, pl, env, tmp, fake, rec, seed='42'):
    if os.path.exists(rec):
        os.remove(rec)
    e = dict(os.environ, PY=fake, RES=os.path.join(tmp, 'res'), LOG=os.path.join(tmp, 'log'), COND=cond, **env)
    for k in ('HEAD', 'HRANK', 'PATCH', 'STRIDE', 'EMB', 'TL', 'LR', 'BS', 'DROP'):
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
        if env in ({}, {'PATCH': '32'}):
            for r in (16, 64):
                rl, al, sl, _ = run(new, runner, cond, ds, pl, dict(env, HEAD='lowrank', HRANK=str(r)), a.tmp, fake, rec)
                i = al.index('--fc_head') if al and '--fc_head' in al else -1
                rest = al[:i] + al[i + 4:] if i >= 0 else None
                an2 = list(an)
                j = an2.index('--tag'); an2[j + 1] = an2[j + 1] + f'_hlowrank{r}'   # the tag (and run folder) gains _hlowrank<r>
                tag = al[al.index('--tag') + 1] if al else ''
                ok(f'c2 {runner} {cond} {ds} H{pl} {env} r{r}: + --fc_head lowrank --fc_head_dim {r}, stdout _hlowrank{r}',
                   i >= 0 and al[i:i + 4] == ['--fc_head', 'lowrank', '--fc_head_dim', str(r)] and rest == an2 and sl and f'_hlowrank{r}_' in sl
                   and f'_hlowrank{r}' in tag)
    for env, name in (({'HEAD': 'lowrank'}, 'HEAD=lowrank without HRANK'), ({'HEAD': 'lowrank', 'HRANK': '0'}, 'HRANK 0'),
                      ({'HEAD': 'lowrank', 'HRANK': 'x'}, 'HRANK x'), ({'HRANK': '16'}, 'HRANK without HEAD'),
                      ({'HEAD': 'mean', 'HRANK': '16'}, 'HRANK with HEAD=mean'), ({'HEAD': 'lowrank', 'HRANK': '16', 'DROP': '0.1'}, 'lowrank + DROP'),
                      ({'HEAD': 'h6'}, 'HEAD=h6')):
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
