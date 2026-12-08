"""MODI 2026-12-08 (AD recipe test: head wd 10 + head dropout 0.1 with NSMT's epoch caps): command-line check of scripts/run_ad_dual.sh
before / after the HWD / DROP change, with a fake python that records its arguments (no training).
  c1  unset HWD / DROP: for every COND x dataset x seed x EPOCHS / PATIENCE / RELIANCE setting below, the new runner's arguments,
      working folder and stdout name equal the old runner's (the old file is given with --old)
  c2  HWD=10 DROP=0.1: arguments = the unset command + '--head_wd 10' + '--head_dropout 0.1' (just before --tag), tag
      <cond>_ep<E>_pt<P>_hwd10_hdrop0.1, stdout name with the same tag; HWD alone / DROP alone add only their own option and suffix
  c3  refusals (no python call, exit != 0): HWD -1 / nan / inf / 1e3 / '' with spaces, DROP 0 / 1 / 1.5 / -0.1 / nan / abc
  c4  the planned queue (--queue, QONLY file of adhd01_driver.sh): each line = run_ad_dual.sh with rd_pop_lif_memd, its dataset /
      seed, -e = the NSMT cap (SMD / MSL / PSM 100, SMAP 50; gate line 10), patience 3, reliance 1, --head_wd 10 --head_dropout 0.1
      exactly on the flif-v1-ad-hd01 lines; every line distinct in (log folder, stdout name) and in (log folder, tag, dataset, seed)
usage (anomaly_detection folder): python check_adhd01_cmd.py --old <copy of the old run_ad_dual.sh> --tmp <dir> [--queue <file>]
"""
import argparse
import os
import re
import shlex
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = os.path.join(HERE, 'scripts', 'run_ad_dual.sh')
CLEAR = ('HWD', 'DROP', 'EPOCHS', 'PATIENCE', 'RELIANCE', 'SUITE', 'RES', 'LOG', 'PY', 'THREADS', 'COND')
N_OK = [0]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def run(script, env, ds, seed, tmp, fake, rec, data_root):
    if os.path.exists(rec):
        os.remove(rec)
    e = {k: v for k, v in os.environ.items() if k not in CLEAR}
    e.update(PY=fake, RES=os.path.join(tmp, 'res', env['SUITE']), LOG=os.path.join(tmp, 'log', env['SUITE']), DATA_ROOT=data_root, **env)
    p = subprocess.run(['bash', script, ds, seed, '0'], env=e, capture_output=True, text=True)
    called = os.path.exists(rec)
    rows = open(rec).read().rstrip('\n').split('\t') if called else None
    out = next((w.split('=', 1)[1] for w in p.stdout.split() if w.startswith('out=')), None)
    return (rows[0] if rows else None), (rows[1:] if rows else None), out, p.returncode, called


def val(args, flag):
    return args[args.index(flag) + 1] if args and flag in args else None


def strip_sha(out):
    return re.sub(r'_[0-9]{8}_[0-9a-f]*\.stdout$', '.stdout', os.path.basename(out or ''))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', required=True)
    ap.add_argument('--tmp', required=True)
    ap.add_argument('--queue', default=None)
    ap.add_argument('--data_root', required=True)
    a = ap.parse_args()
    shutil.rmtree(a.tmp, ignore_errors=True); os.makedirs(a.tmp)
    # the old runner must sit at the same place as the new one (it derives its folders from its own path)
    old = os.path.join(HERE, 'scripts', '_old_run_ad_dual.sh'); shutil.copy(a.old, old)
    fake = os.path.join(a.tmp, 'fakepy'); rec = os.path.join(a.tmp, 'call.txt')
    open(fake, 'w').write(f'#!/usr/bin/env bash\n( IFS=$\'\\t\'; echo "$PWD	$*" ) > {rec}\nexit 1\n')
    os.chmod(fake, 0o755)
    try:
        sets = [{}, {'EPOCHS': '100'}, {'EPOCHS': '50'}, {'EPOCHS': '100', 'PATIENCE': '3'}, {'RELIANCE': '0'}]
        for cond in ('rd_pop_lif_memd', 'rd_pop_lif_memd_acc', 'spkall_lif'):
            for ds in ('SMD', 'MSL', 'SMAP', 'PSM'):
                for s in ('42', '7', '2026'):
                    for extra in sets:
                        env = {'COND': cond, 'SUITE': 'chk', **extra}
                        cw0, a0, o0, r0, c0 = run(old, env, ds, s, a.tmp, fake, rec, a.data_root)
                        cw1, a1, o1, r1, c1 = run(NEW, env, ds, s, a.tmp, fake, rec, a.data_root)
                        ok(f'c1 {cond} {ds} {s} {extra}: unset HWD / DROP = old command, folder, stdout name',
                           c0 and c1 and a0 == a1 and cw0 == cw1 and o0 == o1 and '--head_wd' not in a1 and '--head_dropout' not in a1)
                        if not c1:
                            continue
                        E = extra.get('EPOCHS', '10'); P = extra.get('PATIENCE', '3')
                        for hx, flags, sfx in (({'HWD': '10', 'DROP': '0.1'}, ['--head_wd', '10', '--head_dropout', '0.1'], '_hwd10_hdrop0.1'),
                                               ({'HWD': '10'}, ['--head_wd', '10'], '_hwd10'),
                                               ({'DROP': '0.1'}, ['--head_dropout', '0.1'], '_hdrop0.1')):
                            cw2, a2, o2, r2, c2 = run(NEW, {**env, **hx}, ds, s, a.tmp, fake, rec, a.data_root)
                            i = a1.index('--tag')
                            want = a1[:i] + flags + a1[i:]
                            want[want.index('--tag') + 1] = f'{cond}_ep{E}_pt{P}{sfx}'
                            ok(f'c2 {cond} {ds} {s} {extra} {hx}: + {" ".join(flags)}, tag suffix {sfx}, stdout name with the tag',
                               c2 and a2 == want and cw2 == cw1 and strip_sha(o2) == f'ad_{ds}_{cond}_ep{E}_pt{P}{sfx}_seed{s}.stdout'
                               and strip_sha(o1) == f'ad_{ds}_{cond}_ep{E}_pt{P}_seed{s}.stdout')
        for hx in ({'HWD': '-1'}, {'HWD': 'nan'}, {'HWD': 'inf'}, {'HWD': '1e3'}, {'HWD': '1 0'}, {'DROP': '0'}, {'DROP': '1'},
                   {'DROP': '1.5'}, {'DROP': '-0.1'}, {'DROP': 'nan'}, {'DROP': 'abc'}, {'DROP': '0.0'}):
            _, _, _, r, c = run(NEW, {'COND': 'rd_pop_lif_memd', 'SUITE': 'chk', **hx}, 'SMD', '42', a.tmp, fake, rec, a.data_root)
            ok(f'c3 refused before training: {hx}', r != 0 and not c)
        if a.queue:
            lines = [x.strip() for x in open(a.queue) if x.strip()]
            seen_out, seen_run = set(), set()
            for ln in lines:
                w = shlex.split(ln); i = w.index('bash')
                env = dict(x.split('=', 1) for x in w[:i]); ds, s = w[i + 2], w[i + 3]
                cw, ar, o, r, c = run(NEW, env, ds, s, a.tmp, fake, rec, a.data_root)
                rec_line = 'HWD' in env
                cap = {'SMD': '100', 'MSL': '100', 'SMAP': '50', 'PSM': '100'}[ds] if env['SUITE'] != 'flif-v1-ad-hd01-repro' else '10'
                ok(f'c4 queue line: runner, data / seed, -e = cap {cap}, patience 3, recipe flags only on recipe lines: {ln[:100]}',
                   c and os.path.basename(w[i + 1]) == 'run_ad_dual.sh' and val(ar, '--data') == ds and val(ar, '--seed') == s
                   and val(ar, '-e') == cap and val(ar, '--patience') == '3' and val(ar, '--reliance') == '1'
                   and (val(ar, '--head_wd') == '10' and val(ar, '--head_dropout') == '0.1') == rec_line
                   and (rec_line or ('--head_wd' not in ar and '--head_dropout' not in ar))
                   and rec_line == (env['SUITE'] == 'flif-v1-ad-hd01') and env.get('COND') == 'rd_pop_lif_memd')
                lg = os.path.join(a.tmp, 'log', env['SUITE'])
                seen_out.add((lg, strip_sha(o))); seen_run.add((lg, val(ar, '--tag'), ds, s))
            ok(f'c4 distinct (log folder, stdout name) {len(seen_out)} / {len(lines)}; (log folder, tag, ds, seed) {len(seen_run)} / {len(lines)}',
               len(seen_out) == len(lines) and len(seen_run) == len(lines))
    finally:
        os.remove(old)
        shutil.rmtree(a.tmp, ignore_errors=True)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
