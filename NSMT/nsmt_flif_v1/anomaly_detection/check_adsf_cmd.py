"""MODI 2026-12-03 (AD, Spikformer(DE) PE off): command-line check of scripts/run_ad_dual.sh after adding COND=spkall_lif, and of
scripts/adsf_driver.sh, with a fake python that records its arguments (no training).
  c1  old vs new runner, rd_pop_lif_memd / rd_pop_lif_memd_acc x 4 datasets x env sets: identical arguments, stdout names (git sha masked:
      the old-runner copy lives outside git) and return codes
  c2  spkall_lif: arguments = the rd_pop_lif_memd arguments with the model flags replaced by run_ett_mixer.sh's spkall_lif flags
      (--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif), --reliance 0 and the tag spkall_lif_ep<E>_pt<P>; nothing else differs
      (dataset flags, training flags, --ssa_pe 0, --wd_exclude_1d 1, data paths, log folder)
  c3  refusals before python: spkall_lif with RELIANCE=1, other conditions, RELIANCE 2
  c4  the driver queue (QONLY): 22 lines (gate rd_pop_lif_memd SMD 42 in suite flif-v1-ad-sfde-repro; spkall_lif x 4 datasets x 3
      seeds in flif-v1-ad-sfde; the epoch-cap pilot rd_pop_lif_memd / _acc / spkall_lif x SMD x 3 seeds with EPOCHS=100 PATIENCE=3 in
      flif-v1-ad-ep100, whose arguments carry -e 100 --patience 3); every line distinct in stdout name and run folder (log dir, tag);
      no queue file left behind
usage (from the folder that holds nsmt_flif_v1/ and scripts/gpu_pool2.sh):
  python nsmt_flif_v1/anomaly_detection/check_adsf_cmd.py --old <tree holding the old run_ad_dual.sh> --data <AD dataset root> --tmp <dir>
"""
import argparse
import itertools
import os
import re
import shlex
import shutil
import subprocess

N_OK = [0]
RUNNER = 'nsmt_flif_v1/anomaly_detection/scripts/run_ad_dual.sh'
DRIVER = 'nsmt_flif_v1/anomaly_detection/scripts/adsf_driver.sh'
POP_MODEL = ('--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query '
             '--neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd')
SF_MODEL = '--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif'
ENVS = [{}, {'EPOCHS': '20'}, {'RELIANCE': '0'}, {'PATIENCE': '5'}, {'EPOCHS': '30', 'PATIENCE': '5', 'RELIANCE': '0'}]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def pairs(argv):
    """flag -> value string (flags without a value -> '')."""
    out, i = {}, 0
    while i < len(argv):
        a = argv[i]
        if a.startswith('-') and not a.lstrip('-').replace('.', '').isdigit():
            vals, j = [], i + 1
            while j < len(argv) and not (argv[j].startswith('-') and not argv[j].lstrip('-').replace('.', '').isdigit()):
                vals.append(argv[j]); j += 1
            if a in out:
                raise SystemExit(f'flag {a} given twice')
            out[a] = ' '.join(vals)
            i = j
        else:
            i += 1
    return out


def run(tree, cmd_env, args_, T, fake, rec, data):
    if os.path.exists(rec):
        os.remove(rec)
    e = dict(os.environ, PY=fake, RES=os.path.join(T, 'res'), LOG=os.path.join(T, 'log'), DATA_ROOT=data)
    for k in ('EPOCHS', 'PATIENCE', 'RELIANCE', 'COND', 'SUITE'):
        e.pop(k, None)
    e.update(cmd_env)
    p = subprocess.run(['bash', os.path.join(tree, RUNNER)] + list(args_), env=e, capture_output=True, text=True)
    argv = open(rec).read().rstrip('\n').split('\t') if os.path.exists(rec) else None
    if argv is not None:
        argv = ['<TREE>' if a == tree else a.replace(tree + os.sep, '<TREE>' + os.sep) for a in argv]   # path components only
    out = next((w.split('=', 1)[1] for w in p.stdout.split() if w.startswith('out=')), None)
    name = re.sub(r'_[0-9a-f]*\.stdout$', '_<SHA>.stdout', os.path.basename(out)) if out else None
    return p.returncode, argv, name, p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    new, old = os.path.realpath(os.getcwd()), os.path.realpath(a.old)
    T = os.path.realpath(a.tmp)
    if any(T == t or T.startswith(t + os.sep) for t in (new, old)):
        raise SystemExit('--tmp must lie outside both trees (the tree path is masked in the recorded arguments)')
    shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
    fake, rec = os.path.join(T, 'fakepy'), os.path.join(T, 'call.txt')
    open(fake, 'w').write(f'#!/usr/bin/env bash\n( IFS=$\'\\t\'; echo "$PWD	$*" ) > {rec}\nexit 1\n')
    os.chmod(fake, 0o755)
    for cond, ds, env in itertools.product(('rd_pop_lif_memd', 'rd_pop_lif_memd_acc'), ('SMD', 'MSL', 'SMAP', 'PSM'), ENVS):
        ro, ao, so, _ = run(old, dict(env, COND=cond), (ds, '42', '0'), T, fake, rec, a.data)
        rn, an, sn, _ = run(new, dict(env, COND=cond), (ds, '42', '0'), T, fake, rec, a.data)
        ok(f'c1 {cond} {ds} {env}: same arguments, stdout name, rc', ao is not None and ao == an and so == sn and ro == rn)
    for ds, env in itertools.product(('SMD', 'MSL', 'SMAP', 'PSM'), [x for x in ENVS if x.get('RELIANCE') != '1']):
        e = {k: v for k, v in env.items() if k != 'RELIANCE'}
        rp, ap_, sp, _ = run(new, dict(e, COND='rd_pop_lif_memd'), (ds, '7', '0'), T, fake, rec, a.data)
        rs, as_, ss, _ = run(new, dict(env, COND='spkall_lif'), (ds, '7', '0'), T, fake, rec, a.data)
        fp, fs = pairs(ap_[2:]), pairs(as_[2:])
        E, P = e.get('EPOCHS', '10'), e.get('PATIENCE', '3')
        want = {k: v for k, v in fp.items() if k not in pairs(shlex.split(POP_MODEL))}
        want.update(pairs(shlex.split(SF_MODEL)))
        want['--reliance'] = '0'
        want['--tag'] = f'spkall_lif_ep{E}_pt{P} seed7'
        diff = {k: (fs.get(k), want.get(k)) for k in set(fs) | set(want) if fs.get(k) != want.get(k)}
        ok(f'c2 spkall_lif {ds} {env}: = pop LIF (나) arguments with the Spikformer(DE) model flags, reliance 0, tag {want["--tag"]} {diff or ""}',
           as_[0] == ap_[0] and as_[1] == './train_ad.py' and not diff and fs.get('--ssa_pe') == '0' and fs.get('--wd_exclude_1d') == '1'
           and '--hippo_xattn' not in fs and '--neo_neuron' not in fs and '--aux_past' not in fs)
        ok(f'c2 spkall_lif {ds} {env}: stdout name {ss}', ss == f'ad_{ds}_spkall_lif_ep{E}_pt{P}_seed7_' + ss.split('_seed7_')[1] and ss != sp)
    for env, name in (({'COND': 'spkall_lif', 'RELIANCE': '1'}, 'spkall_lif RELIANCE=1'), ({'COND': 'spkall_flif'}, 'COND spkall_flif'),
                      ({'COND': 'rd_pop_lif_memd_nml'}, 'COND rd_pop_lif_memd_nml'), ({'COND': 'spkall_lif', 'RELIANCE': '2'}, 'RELIANCE 2'),
                      ({'COND': 'spkall_lif', 'EPOCHS': '0'}, 'EPOCHS 0')):
        r_, a_, s_, out = run(new, env, ('SMD', '42', '0'), T, fake, rec, a.data)
        ok(f'c3 refuses {name} before python (rc {r_}: {out.strip()[:70]})', r_ != 0 and a_ is None)
    q = os.path.join(T, 'queue.txt')
    p = subprocess.run(['bash', DRIVER], env=dict(os.environ, QONLY=q), capture_output=True, text=True)
    ok(f'c4 driver QONLY rc 0 ({p.stdout.strip()[-60:]})', p.returncode == 0 and os.path.exists(q))
    ok('c4 no queue file left in scripts/queues', not any(f.startswith('adsf-') for f in os.listdir('nsmt_flif_v1/anomaly_detection/scripts/queues')))
    lines = [l for l in open(q).read().splitlines() if l.strip()]
    ok(f'c4 queue: 22 lines ({len(lines)})', len(lines) == 22)
    seen_o, seen_t, cells = set(), set(), set()
    for i, l in enumerate(lines):
        w = shlex.split(l)
        env = dict(x.split('=', 1) for x in w if '=' in x and x.split('=', 1)[0].isupper())
        ds, seed = w[-2], w[-1]
        r_, a_, s_, out = run(new, env, (ds, seed, '0'), T, fake, rec, a.data)
        f = pairs(a_[2:])
        key_t = (f['--log_dir'], f['--tag'])
        ok(f'c4 line {i} {env} {ds} {seed}: distinct stdout and run folder', s_ not in seen_o and key_t not in seen_t)
        E = env.get('EPOCHS', '10')
        ok(f'c4 line {i}: -e {f.get("-e")} --patience {f.get("--patience")} (want {E} / 3), tag {f["--tag"]}',
           f.get('-e') == E and f.get('--patience') == '3' and f['--tag'].startswith(f"{env['COND']}_ep{E}_pt3 "))
        seen_o.add(s_); seen_t.add(key_t); cells.add((env['COND'], env['SUITE'], ds, seed, E))
    want_cells = ({('rd_pop_lif_memd', 'flif-v1-ad-sfde-repro', 'SMD', '42', '10')}
                  | {('spkall_lif', 'flif-v1-ad-sfde', ds, s, '10') for ds in ('SMD', 'MSL', 'SMAP', 'PSM') for s in ('42', '7', '2026')}
                  | {(c, 'flif-v1-ad-ep100', 'SMD', s, '100') for c in ('rd_pop_lif_memd', 'rd_pop_lif_memd_acc', 'spkall_lif') for s in ('42', '7', '2026')})
    ok('c4 queue cells = gate + 12 Spikformer(DE) runs + 9 pilot runs', cells == want_cells)
    ok('c4 first line is the gate', 'COND=rd_pop_lif_memd' in lines[0] and 'flif-v1-ad-sfde-repro' in lines[0])
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
