"""MODI 2026-12-29 (qa40 / E42; registered with qa40, run after the queue has finished): measured cost of the low-rank membrane query on one idle GPU.

usage (from NSMT/): <env python> -I -B nsmt_flif_v1/classification/bench_qa40.py --manifest <json> --state <qa40 state> --out <new json> [--gpu 0] [--rounds 3]
                    [--secs 5]
Cells: MIT-BIH (F, mem, r16, r32, r64), ETTh1 H96, ETTm2 H96, ETTm2 H720 (F, r16, r32, r64); seed 42, trained weights, one training batch as the input (no
test row is opened). Every measurement has its own process; the conditions of a cell are measured in a new random order in every round.
  infer1  one window per forward     inferB  the training batch size (MIT-BIH 512, ETT 64) per forward     train  forward, backward and optimizer step
Reported per window: wall time (torch.cuda.synchronize around loops of at least --secs seconds after a warm-up), GPU energy (NVML total energy counter over the
same loop, idle power included), and the peak of torch.cuda.max_memory_allocated. The median over the rounds and its ratio to F.
Limits: this PyTorch code on one RTX A6000 (dense tensors: zeros cost as much as spikes); it says nothing about neuromorphic hardware and is not the syops
energy estimate. --state "" uses the initial weights (smoke).
"""
import argparse
import ctypes
import json
import os
import pickle
import random
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = [('MIT', None, ('F', 'mem', 'r16', 'r32', 'r64'))] + [(d, h, ('F', 'r16', 'r32', 'r64')) for d, h in (('ETTh1', 96), ('ETTm2', 96), ('ETTm2', 720))]


def energy_mj(gpu):
    lib = ctypes.CDLL('libnvidia-ml.so.1')
    h, v = ctypes.c_void_p(), ctypes.c_ulonglong()
    if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(gpu, ctypes.byref(h)) or lib.nvmlDeviceGetTotalEnergyConsumption(h, ctypes.byref(v)):
        raise SystemExit('NVML')
    return v.value


def worker(f):
    w = pickle.load(open(f, 'rb'))
    sys.path.insert(0, HERE)
    import check_qa40_build as B
    mod = B.boot(w['task'], w['argv'], HERE, w['data'])
    import torch
    from spikingjelly.clock_driven import functional
    got = B.build(w['task'], mod)
    m, opt = got['model'], got['opt']
    dev = next(m.parameters()).device
    if w['weights']:
        m.load_state_dict(torch.load(w['weights'], map_location=dev))
    size = 512 if w['task'] == 'mit' else 64
    x, y = B.batch(w['task'], got, size, dev)
    crit = B.loss_fn(w['task'], w['H'])
    out = dict(params=sum(p.numel() for p in m.parameters() if p.requires_grad))

    def infer(n):
        def f():
            with torch.no_grad():
                m(x[:n])
            functional.reset_net(m)
        return f

    def train():
        loss = crit(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        functional.reset_net(m)
    functional.reset_net(m)
    for name, fn, n in (('infer1', infer(1), 1), ('inferB', infer(size), size), ('train', train, size)):
        (m.train if name == 'train' else m.eval)()
        m.train_mode = 'training' if name == 'train' else 'testing'
        t = time.time()
        while time.time() - t < 1.5:                                   # warm-up
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        k, e0, t0 = 0, energy_mj(w['gpu']), time.perf_counter()
        while time.perf_counter() - t0 < w['secs']:
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
            k += 10
        s, e = time.perf_counter() - t0, energy_mj(w['gpu']) - e0
        out[name] = dict(ms=1e3 * s / k / n, mJ=e / k / n, ms_step=1e3 * s / k, steps=k, peak_MiB=torch.cuda.max_memory_allocated() / 2 ** 20)
    json.dump(out, open(w['out'], 'w'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker')
    ap.add_argument('--manifest'); ap.add_argument('--state'); ap.add_argument('--out')
    ap.add_argument('--gpu', type=int, default=0); ap.add_argument('--rounds', type=int, default=3); ap.add_argument('--secs', type=float, default=5.)
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists')
    sys.path.insert(0, os.path.join(HERE, 'scripts'))
    import qa36_jobs as q36
    man = json.load(open(a.manifest))
    jobs = {(j['dataset'], j['pred_len'], f"r{j['rank']}"): j for j in man['jobs'] if j['seed'] == 42}
    rng, rec = random.Random(0), []
    with tempfile.TemporaryDirectory(prefix='qa40bench.') as tmp:
        for rnd in range(a.rounds):
            for d, h, conds in CELLS:
                mit, order = d == 'MIT', list(conds)
                rng.shuffle(order)
                for c in order:
                    if c in ('F', 'mem'):
                        env = f"COND=rd_pop_lif_{'memd' if c == 'F' else 'mem'} " + ('TLAST=1' if mit else 'HWD=10 DROP=0.1 NW=0')
                        run = man['stored'][f'{c}|{d}|{h}|42']['row']['dir']
                    else:
                        j = jobs[d, h, c]
                        env = j['env']
                        if a.state:
                            p = os.path.join(a.state, 'jobs', j['id'])
                            run = open(os.path.join(p, json.load(open(os.path.join(p, 'DONE')))['attempt'], 'run_dir.txt')).read().strip()
                    argv = q36.capture(env + ' SUITE=qa40bench', q36.RM if mit else q36.RD, [42, 0] if mit else [d, h, 42, 0], tmp)
                    argv[argv.index('--log_dir') + 1] = tempfile.mkdtemp(dir=tmp)
                    argv[argv.index('--root_path') + 1] = q36.MITDATA if mit else q36.ETTDATA
                    f, o = os.path.join(tmp, 'w.pkl'), os.path.join(tmp, 'o.json')
                    pickle.dump(dict(task='mit' if mit else 'ett', argv=argv, H=h, data=q36.MITDATA, gpu=a.gpu, secs=a.secs, out=o,
                                     weights=os.path.join(run, 'model_state', 'best+model.pt' if mit else 'checkpoint.pth') if a.state else None), open(f, 'wb'))
                    busy = subprocess.run(['nvidia-smi', '-i', str(a.gpu), '--query-compute-apps=pid', '--format=csv,noheader'], stdout=subprocess.PIPE, text=True).stdout.strip()
                    if busy:
                        raise SystemExit(f'GPU {a.gpu} is in use: {busy}')
                    p = subprocess.run([sys.executable, '-I', '-B', os.path.abspath(__file__), '--worker', f], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), OMP_NUM_THREADS='4'))
                    if p.returncode:
                        raise SystemExit(p.stdout[-3000:])
                    rec.append(dict(round=rnd, data=d, horizon=h, cond=c, time=time.strftime('%Y-%m-%dT%H:%M:%S%z'), **json.load(open(o))))
                    print(rnd, d, h, c, 'measured', flush=True)
    med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2
    summ = {}
    for d, h, conds in CELLS:
        t = summ[d if h is None else f'{d}-{h}'] = {}
        for c in conds:
            q = [r for r in rec if (r['data'], r['horizon'], r['cond']) == (d, h, c)]
            t[c] = {f'{p} {k}': med([r[p][k] for r in q]) for p in ('infer1', 'inferB', 'train') for k in ('ms', 'mJ', 'peak_MiB')}
        for c in conds:
            t[c]['ratio'] = {k: t[c][k] / t['F'][k] for k in t['F'] if k != 'ratio'}
    gpu = subprocess.run(['nvidia-smi', '-i', str(a.gpu), '--query-gpu=name,driver_version', '--format=csv,noheader'], stdout=subprocess.PIPE, text=True).stdout.strip()
    json.dump(dict(gpu=gpu, rounds=a.rounds, secs=a.secs, summary=summ, records=rec), open(a.out, 'w'), indent=1)
    for cell, t in summ.items():
        for c, v in t.items():
            print(cell, c, ' '.join(f'{k} {x:.4g} (x{v["ratio"][k]:.3f})' for k, x in v.items() if k != 'ratio'))


if __name__ == '__main__':
    main()
