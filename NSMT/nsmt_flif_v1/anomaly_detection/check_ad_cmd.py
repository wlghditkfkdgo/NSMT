"""MODI 2026-12-02 (AD batch): command-line check of scripts/run_ad_dual.sh and scripts/ad_driver.sh without training. A fake python
records its arguments; every one of the 24 queue lines of the driver (QONLY) is run through the runner and checked: the dataset flags
(NSMT AD scripts), the model flags (rd_pop_lif_memd of run_ett_dual.sh; + the accumulation aux for _acc), the base training flags,
epochs 10 / patience 3 / reliance 1; stdout names and run-folder tags distinct; invalid inputs refused before python.
usage (NSMT folder): python nsmt_flif_v1/anomaly_detection/check_ad_cmd.py <scratch dir>
"""
import os
import shlex
import shutil
import subprocess
import sys

N_OK = [0]
RUNNER = 'nsmt_flif_v1/anomaly_detection/scripts/run_ad_dual.sh'
DRIVER = 'nsmt_flif_v1/anomaly_detection/scripts/ad_driver.sh'
DSF = {'SMD': '--patch_size 8 -emb 32 -nh 8 --mlp_ratios 4 --time_layers 2 -lr 0.0005 -bs 128 --anomaly_ratio 0.5',
       'MSL': '--patch_size 12 -emb 64 -nh 8 --mlp_ratios 4 --time_layers 4 -lr 0.0005 -bs 128 --anomaly_ratio 1',
       'SMAP': '--patch_size 8 -emb 128 -nh 8 --mlp_ratios 2 --time_layers 2 -lr 0.0005 -bs 64 --anomaly_ratio 1',
       'PSM': '--patch_size 16 -emb 64 -nh 8 --mlp_ratios 4 --time_layers 4 -lr 0.0001 -bs 256 --anomaly_ratio 1'}
MODEL = ('--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query '
         '--neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd')
TRAIN = ('-s -nd 0 --gating attn --no-bias --scheduler reduce -e 10 --warm_up_epoch 0 --layers 1 --tau 2.0 --weight_decay 0.06 '
         '--patience 3 --reliance 1 --seq_len 100 --ssa_pe 0 --wd_exclude_1d 1')


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def pairs(argv):
    """flag -> value list (flags without a value -> '')."""
    out, i = {}, 0
    while i < len(argv):
        a = argv[i]
        if a.startswith('-') and not a.lstrip('-').replace('.', '').isdigit():
            vals = []
            j = i + 1
            while j < len(argv) and not (argv[j].startswith('-') and not argv[j].lstrip('-').replace('.', '').isdigit()):
                vals.append(argv[j]); j += 1
            out[a] = ' '.join(vals)
            i = j
        else:
            i += 1
    return out


def main():
    T = os.path.abspath(sys.argv[1])
    shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
    fake = os.path.join(T, 'fakepy')
    rec = os.path.join(T, 'calls.txt')
    open(fake, 'w').write(f'#!/usr/bin/env bash\nprintf "%s\\t" "$PWD" "$@" >> {rec}\necho >> {rec}\nexit 1\n')
    os.chmod(fake, 0o755)
    q = os.path.join(T, 'queue.txt')
    p = subprocess.run(['bash', DRIVER], env=dict(os.environ, QONLY=q), capture_output=True, text=True)
    ok(f'driver QONLY rc 0 ({p.stdout.strip()[-60:]})', p.returncode == 0 and os.path.exists(q))
    lines = [l for l in open(q).read().splitlines() if l.strip()]
    ok(f'queue: 24 lines ({len(lines)})', len(lines) == 24)
    ok('queue: no file left in scripts/queues by QONLY', not any(f.startswith('ad-') and f.endswith('.txt')
                                                               for f in os.listdir('nsmt_flif_v1/anomaly_detection/scripts/queues')))
    seen_out, seen_tag = set(), set()
    for i, l in enumerate(lines):
        env = dict(os.environ, PY=fake, RES=os.path.join(T, 'res'), LOG=os.path.join(T, 'log'))
        p = subprocess.run(['bash', '-c', l + ' 0'], env=env, capture_output=True, text=True)
        calls = open(rec).read().splitlines() if os.path.exists(rec) else []
        ok(f'line {i}: python called once, SKIP written', len(calls) == i + 1 and 'SKIP(rc=1' in p.stdout)
        argv = calls[-1].rstrip('\t').split('\t')
        cwd, args = argv[0], argv[1:]
        words = shlex.split(l)
        cond = next(w.split('=', 1)[1] for w in words if w.startswith('COND='))
        ds, seed = words[-2], words[-1]
        f = pairs(args)
        ok(f'line {i} {ds} {cond} {seed}: cwd classification, train_ad.py', cwd.endswith('nsmt_flif_v1/classification') and args[0] == './train_ad.py')
        want = pairs(shlex.split(DSF[ds] + ' ' + MODEL + ' ' + TRAIN))
        bad = {k: (f.get(k), v) for k, v in want.items() if f.get(k) != v}
        ok(f'line {i}: dataset / model / training flags {"" if not bad else bad}', not bad)
        acc = cond.endswith('_acc')
        ok(f'line {i}: accumulation aux {"on" if acc else "off"}',
           (f.get('--aux_past') == 'rand' and f.get('--past_aux_w') == '0.1') if acc else ('--aux_past' not in f and '--past_aux_w' not in f))
        ok(f'line {i}: data {ds}, root .../anomaly_detection/dataset/{ds}, seed {seed}, tag', f.get('--data') == ds
           and f.get('--root_path', '').endswith(f'/NSMT/anomaly_detection/dataset/{ds}') and f.get('--seed') == seed
           and f.get('--tag') == f'{cond}_ep10_pt3 seed{seed}')
        extra = set(f) - set(want) - {'--aux_past', '--past_aux_w', '--data', '--root_path', '--seed', '--tag', '--log_dir'}
        ok(f'line {i}: no other flags {sorted(extra)}', not extra)
        so = [x for x in p.stdout.split() if x.startswith('out=')][0]
        tag = (f['--log_dir'], f['--tag'])
        ok(f'line {i}: stdout name and run folder distinct', so not in seen_out and tag not in seen_tag)
        seen_out.add(so); seen_tag.add(tag)
    n0 = len(open(rec).read().splitlines())
    for name, cmd in (('bad cond', 'COND=rd_pop_lif_memd_nml bash %s SMD 42 0'), ('bad dataset', 'COND=rd_pop_lif_memd bash %s SWaT 42 0'),
                      ('bad seed', 'COND=rd_pop_lif_memd bash %s SMD x 0'), ('EPOCHS 0', 'EPOCHS=0 COND=rd_pop_lif_memd bash %s SMD 42 0'),
                      ('PATIENCE x', 'PATIENCE=x COND=rd_pop_lif_memd bash %s SMD 42 0'),
                      ('RELIANCE 2', 'RELIANCE=2 COND=rd_pop_lif_memd bash %s SMD 42 0'),
                      ('no data folder', 'DATA_ROOT=/nonexistent COND=rd_pop_lif_memd bash %s SMD 42 0')):
        env = dict(os.environ, PY=fake, RES=os.path.join(T, 'res'), LOG=os.path.join(T, 'log'))
        p = subprocess.run(['bash', '-c', cmd % RUNNER], env=env, capture_output=True, text=True)
        n1 = len(open(rec).read().splitlines())
        ok(f'refused before python: {name} (rc {p.returncode}: {p.stdout.strip()[:60]})', p.returncode != 0 and n1 == n0)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
