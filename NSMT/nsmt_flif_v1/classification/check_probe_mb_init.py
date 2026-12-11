"""MODI 2026-12-11 (probe (c), MIT-BIH part; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-11): checks that
probe_mb.build_init gives the network the training code starts from. For each of the 3 F runs (pop LIF (나) rd_pop_lif_memd,
seeds 42 / 7 / 2026) the runner (classification/scripts/run_mitbih4.sh with COND=rd_pop_lif_memd) is called with a fake python that
only records its arguments; train.py's main block then runs with those arguments in a fresh interpreter until make_adamw, where the
model's state_dict is captured (no optimizer step, no forward) and the process stops. PASS if, for every run, that state (sha256
over every tensor) equals probe_mb.build_init(<stored run folder>) built in this process after the trained model of the same run
(as probe_mb.run_p does). Fail closed.
usage (from NSMT/): python nsmt_flif_v1/classification/check_probe_mb_init.py --tmp <scratch dir>
"""
import argparse
import os
import pickle
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NSMT = os.path.dirname(os.path.dirname(HERE))
RUNNER = 'nsmt_flif_v1/classification/scripts/run_mitbih4.sh'


class Stop(Exception):
    pass


def worker(argv, out):
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    sys.argv = ['train.py'] + argv
    import train as mod
    import probe_ab
    got = {}

    def mwrap(model, *a, **k):
        got['state'] = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        raise Stop()
    mod.make_adamw = mwrap
    try:                                       # train.py's __main__ block
        config = mod.parse_arguments()
        args = mod.Config()
        args.set_args(config)
        mod.set_random_seed(args.seed)
        args.print_info()
        mod.train(args)
    except Stop:
        pass
    open(out, 'w').write(probe_ab.state_digest(got['state']) + f' {len(got["state"])}\n')


def runner_argv(tmp, seed):
    fb = os.path.join(tmp, 'fakebin')
    os.makedirs(fb, exist_ok=True)
    py = os.path.join(fb, 'python')
    open(py, 'w').write('#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n')
    os.chmod(py, 0o755)
    d = os.path.join(tmp, f'run_{seed}')
    os.makedirs(os.path.join(d, 'res'), exist_ok=True)
    os.makedirs(os.path.join(d, 'log'), exist_ok=True)
    env = dict(os.environ, PY=py, RES=os.path.join(d, 'res'), LOG=os.path.join(d, 'log'), COND='rd_pop_lif_memd', SUITE='x')
    for k in ('PATCH', 'STRIDE', 'HWD', 'DROP', 'TAULR', 'BS', 'WU', 'AUXS', 'LR', 'VAL', 'PE', 'WDX', 'EPOCHS'):
        env.pop(k, None)
    subprocess.run(['bash', RUNNER, str(seed), '0'], cwd=NSMT, env=env, capture_output=True, text=True)
    outs = [f for f in os.listdir(os.path.join(d, 'log')) if f.endswith('.stdout')]
    if len(outs) != 1:
        raise RuntimeError(f'seed {seed}: {len(outs)} stdout files')
    lines = [ln for ln in open(os.path.join(d, 'log', outs[0])) if ln.startswith('ARGV ')]
    if len(lines) != 1:
        raise RuntimeError(f'seed {seed}: {len(lines)} ARGV lines')
    argv = lines[0].split()[1:]
    if os.path.basename(argv[0]) != 'train.py':
        raise RuntimeError(f'seed {seed}: script {argv[0]}')
    argv.pop(0)
    argv[argv.index('--log_dir') + 1] = os.path.join(d, 'trainlog')
    if argv[argv.index('--seed') + 1] != str(seed) or argv[argv.index('--tag') + 1] != 'rd_pop_lif_memd_lr0.01_v0_wdx':
        raise RuntimeError(f'seed {seed}: unexpected runner arguments {argv}')
    return argv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp'); ap.add_argument('--worker-argv'); ap.add_argument('--out')
    a = ap.parse_args()
    if a.worker_argv:
        worker(pickle.loads(bytes.fromhex(a.worker_argv)), a.out)
        return
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    import torch
    import probe_ab
    import probe_mb
    fails = 0
    runs = [x for x in probe_mb.runs() if x[0] == 'F']
    for _, seed, d in runs:
        argv = runner_argv(a.tmp, seed)
        out = os.path.join(a.tmp, f'init_{seed}.txt')
        r = subprocess.run([sys.executable, '-B', os.path.abspath(__file__), '--worker-argv', pickle.dumps(argv).hex(), '--out', out],
                           cwd=HERE, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(out):
            print(f'FAIL seed {seed}: worker rc {r.returncode}\n{r.stderr[-2000:]}')
            fails += 1
            continue
        want, n = open(out).read().split()
        m, body, aa, f0, p0 = probe_mb.build_trained('F', seed, d)      # as probe_mb.run_p: the trained model first
        del m, body
        mi, bi, ai, s0 = probe_mb.build_init(d['dir'])
        got = probe_ab.state_digest(s0)
        ok = got == want and int(n) == len(s0)
        print(f"{'PASS' if ok else 'FAIL'} seed {seed}: runner initial state {want} ({n} tensors), build_init {got} ({len(s0)} tensors)", flush=True)
        fails += (not ok)
        del mi, bi
        torch.cuda.empty_cache()
    print(f'ALL PASS ({len(runs)})' if fails == 0 else f'{fails} FAIL')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
