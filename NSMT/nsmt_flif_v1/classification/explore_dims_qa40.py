"""MODI 2026-12-30 (qa40 / E42): exploratory (not registered, no verdict): how many directions the query uses, measured on one training batch.

usage (from NSMT/): <env python> -I -B nsmt_flif_v1/classification/explore_dims_qa40.py --manifest <json> --state <qa40 state> --out <new json>
                    [--gpus 0,1,2,3] [--per_gpu 2]
Why: explore_qa40.py part C looks at the weights of the projection alone, which ignores how large the membrane is in each direction. Here the trained
weights (MIT-BIH last epoch, ETT lowest validation L1) read one training batch (MIT-BIH 512 beats, ETT 64 windows x 7 variates; no test row is opened) in
evaluation mode. Two signals, rows = windows x patches:
  membrane  what the query path reads (last Neocortex soma, before the reset)
  query     the BatchNorm output: the query itself in NSMT, the input of the query LIF with a projection
Per signal: participation ratio (sum l)^2 / sum l^2 of the eigenvalues l of the covariance, directions for 90 % of the variance, and the share of the variance
that the patch position alone explains (variance of the per-position means / total variance). All horizons 96 and 720, all seeds.
"""
import argparse
import json
import os
import pickle
import queue
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
S3, S5 = (42, 7, 2026), (42, 7, 2026, 123, 1024)


def worker(f):
    w = pickle.load(open(f, 'rb'))
    sys.path.insert(0, HERE)
    import check_qa40_build as B
    mod = B.boot(w['task'], w['argv'], HERE, w['data'])
    import torch
    got = B.build(w['task'], mod)
    m = got['model']
    dev = next(m.parameters()).device
    m.load_state_dict(torch.load(w['weights'], map_location=dev))
    m.eval()
    m.train_mode = 'testing'
    x, _ = B.batch(w['task'], got, 512 if w['task'] == 'mit' else 64, dev)
    cap, ssa = {}, [q for n, q in m.named_modules() if n.endswith('data_block.0.ssa')]
    assert len(ssa) == 1
    ssa = ssa[0]
    ssa.q_bn.register_forward_hook(lambda _, i, o: cap.update(bn_in=i[0].detach(), bn_out=o.detach()))
    direct = ssa.q_linear is None
    if not direct:
        ssa.q_linear.register_forward_hook(lambda _, i, o: cap.update(mem=i[0].detach()))
    with torch.no_grad():
        m(x)
    mem = cap['bn_in'].transpose(1, 2) if direct else cap['mem']          # [rows, N, D]
    q = cap['bn_out'].transpose(1, 2)
    n = mem.shape[0]
    if not direct:
        assert q.shape[0] == 4 * n and all(torch.equal(q[:n], q[k * n:(k + 1) * n]) for k in range(1, 4))    # the same values in the four steps
        q = q[:n]
    assert mem.shape == q.shape

    def dirs(z):
        z = z.double()
        mu = z.mean((0, 1), keepdim=True)
        e = torch.linalg.eigvalsh(torch.einsum('bni,bnj->ij', z - mu, z - mu)).clamp(min=0).flip(0)
        pos = ((z.mean(0) - mu[0]) ** 2).sum() * z.shape[0]
        return dict(pr=float(e.sum() ** 2 / (e ** 2).sum()), n90=int((torch.cumsum(e, 0) / e.sum() < .9).sum()) + 1, pos=float(pos / e.sum()))
    json.dump(dict(shape=list(mem.shape), membrane=dirs(mem), query=dirs(q)), open(w['out'], 'w'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker')
    for k in ('manifest', 'state', 'out'):
        ap.add_argument('--' + k)
    ap.add_argument('--gpus', default='0,1,2,3')
    ap.add_argument('--per_gpu', type=int, default=2)
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    if os.path.exists(a.out):
        raise SystemExit(f'{a.out} exists')
    sys.path.insert(0, os.path.join(HERE, 'scripts'))
    import qa36_jobs as q36
    man = json.load(open(a.manifest))
    jobs = {(j['dataset'], j['pred_len'], f"r{j['rank']}", j['seed']): j for j in man['jobs']}
    todo = [('MIT', None, c, s) for c in ('F', 'r16', 'r32', 'r64', 'mem') for s in (S3 if c == 'mem' else S5)]
    todo += [(d, h, c, s) for d in ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2') for h in (96, 720) for c in ('F', 'r16', 'r32', 'r64') for s in S3]
    rec, err, q = [], [], queue.Queue()
    with tempfile.TemporaryDirectory(prefix='qa40dims.') as tmp:
        for n, (d, h, c, s) in enumerate(todo):
            mit = d == 'MIT'
            if c in ('F', 'mem'):
                env, run = f"COND=rd_pop_lif_{'memd' if c == 'F' else 'mem'} " + ('TLAST=1' if mit else 'HWD=10 DROP=0.1 NW=0'), man['stored'][f'{c}|{d}|{h}|{s}']['row']['dir']
            else:
                j = jobs[d, h, c, s]
                p = os.path.join(a.state, 'jobs', j['id'])
                env, run = j['env'], open(os.path.join(p, json.load(open(os.path.join(p, 'DONE')))['attempt'], 'run_dir.txt')).read().strip()
            argv = q36.capture(env + ' SUITE=qa40dims', q36.RM if mit else q36.RD, [s, 0] if mit else [d, h, s, 0], tmp)
            argv[argv.index('--log_dir') + 1] = tempfile.mkdtemp(dir=tmp)
            argv[argv.index('--root_path') + 1] = q36.MITDATA if mit else q36.ETTDATA
            f, o = os.path.join(tmp, f'w{n}.pkl'), os.path.join(tmp, f'o{n}.json')
            pickle.dump(dict(task='mit' if mit else 'ett', argv=argv, data=q36.MITDATA, out=o,
                             weights=os.path.join(run, 'model_state', 'best+model.pt' if mit else 'checkpoint.pth')), open(f, 'wb'))
            q.put((d, h, c, s, f, o))

        def slot(gpu):
            while not err:
                try:
                    d, h, c, s, f, o = q.get_nowait()
                except queue.Empty:
                    return
                p = subprocess.run([sys.executable, '-I', '-B', os.path.abspath(__file__), '--worker', f], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS='4'))
                if p.returncode:
                    err.append(f'{d} {h} {c} {s}\n{p.stdout[-3000:]}')
                    return
                rec.append(dict(data=d, horizon=h, cond=c, seed=s, **json.load(open(o))))
        T = [threading.Thread(target=slot, args=(g,)) for g in a.gpus.split(',') for _ in range(a.per_gpu)]
        [t.start() for t in T]
        [t.join() for t in T]
    if err or len(rec) != len(todo):
        raise SystemExit('\n'.join(err) or f'{len(rec)} of {len(todo)}')
    json.dump(sorted(rec, key=str), open(a.out, 'w'), indent=1)
    mean = lambda v: sum(v) / len(v)
    print('mean [min, max] over runs; pr = participation ratio, n90 = directions for 90 % of the variance, pos = share of the variance explained by the patch position')
    for d in ('MIT', 'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'):
        for c in ('F', 'r16', 'r32', 'r64', 'mem'):
            k = [r for r in rec if (r['data'], r['cond']) == (d, c)]
            if k:
                print(f"{d:6s} {c:4s} n {len(k):2d} D {k[0]['shape'][2]:3d}  " + '  '.join(
                    f"{sig} pr {mean([r[sig]['pr'] for r in k]):5.2f} [{min(r[sig]['pr'] for r in k):.2f}, {max(r[sig]['pr'] for r in k):.2f}] n90 {mean([r[sig]['n90'] for r in k]):5.1f} pos {mean([r[sig]['pos'] for r in k]):.2f}"
                    for sig in ('membrane', 'query')))


if __name__ == '__main__':
    main()
