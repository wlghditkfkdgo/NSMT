"""MODI 2026-12-28 (qa38 / E40 part 2): what the three anomaly-detection models are, checked on the models that the runner's own command lines
build (made-up input; no dataset file is opened).

usage (classification folder): <env python> -B check_qa38_ad_build.py --gpu 0 [--out <txt>]

For SMD / MSL / SMAP / PSM: F (NSMT), R (state reset at every patch), D (Spikformer(DE)).
  1. command lines: the model / training options are those of run_ad_dual.sh; R = F + --neo_memoryless.
  2. F and R: same modules, parameters, initial values, optimizer groups and random state after construction.
  3. state: changing the Neocortex input of the first half of the patches changes the query of the later patches in F (training mode and
     evaluation mode) and leaves them bit-identical in R; Neocortex steps per call: number of patches in F, 1 in R.
  4. nothing is carried from one batch to the next (training step and evaluation), for all three.
  5. D has no Neocortex.
"""
import argparse
import os
import shlex
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
AD = os.path.abspath(os.path.join(HERE, '..', 'anomaly_detection'))
CONDS = {'F': 'rd_pop_lif_memd', 'R': 'rd_pop_lif_memd_nml', 'D': 'spkall_lif'}
PARAMS = {'SMD': (95296, 93184), 'MSL': (169344, 153600), 'SMAP': (474880, 454144), 'PSM': (144512, 128256)}
TOK = {'SMD': 25, 'MSL': 16, 'SMAP': 25, 'PSM': 12}
CH = {'SMD': 38, 'MSL': 55, 'SMAP': 25, 'PSM': 25}
CAP = {'SMD': 100, 'MSL': 100, 'SMAP': 50, 'PSM': 100}
LOG, BAD = [], []


def ok(name, cond, note=''):
    LOG.append(f"{'PASS' if cond else 'FAIL'}  {name}{'  ' + str(note) if note != '' else ''}")
    print(LOG[-1], flush=True)
    if not cond:
        BAD.append(name)


def capture(script, ds, cond, env):
    """the python command line of a runner (a fake python writes its arguments)."""
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f'{d}/env/bin'); os.makedirs(f'{d}/data/{ds}')
        py = f'{d}/env/bin/python'
        open(py, 'w').write('#!/bin/bash\n[ "$1" = - ] && exit 0\nprintf "%s\\0" "$@" > ' + f'{d}/argv; exit 1\n'); os.chmod(py, 0o755)
        e = dict(PATH='/usr/bin:/bin', HOME='/nonexistent', COND=cond, PY=py, RES=f'{d}/res', LOG=f'{d}/log', DATA_ROOT=f'{d}/data', **env)
        subprocess.run(['bash', os.path.join(AD, 'scripts', script), ds, '42', '0'], env=e, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not os.path.exists(f'{d}/argv'):
            return None
        return [x.replace(d, '{T}').replace(os.path.realpath(d), '{T}') for x in open(f'{d}/argv').read().split('\0')[:-1]]


def opts(argv):
    """[--key, values...] -> sorted list of (key, values), without the options that belong to the run and not to the model / training."""
    out, i = [], 1
    while i < len(argv):
        j = i + 1
        while j < len(argv) and not (argv[j].startswith('-') and not argv[j][1:2].isdigit()):
            j += 1
        out.append((argv[i], tuple(argv[i + 1:j]))); i = j
    return sorted(o for o in out if o[0] not in ('--log_dir', '--tag', '--split', '--reliance', '--anomaly_ratio'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--gpu', default='0'); ap.add_argument('--out', default=''); a = ap.parse_args()
    lines = {}
    for ds in TOK:
        for m, c in CONDS.items():
            lines[ds, m] = capture('run_ad_split.sh', ds, c, {})
            if m != 'R':
                old = capture('run_ad_dual.sh', ds, c, dict(EPOCHS=str(CAP[ds]), PATIENCE='3', RELIANCE='0'))
                ok(f'{ds} {m}: model and training options = run_ad_dual.sh (cap {CAP[ds]}, patience 3)', opts(old) == opts(lines[ds, m]) and old[0] == './train_ad.py'
                   and lines[ds, m][0] == './train_ad_split.py')
        f, r = opts(lines[ds, 'F']), opts(lines[ds, 'R'])
        ok(f'{ds} R = F + --neo_memoryless', sorted(f + [('--neo_memoryless', ())]) == r)
        ok(f'{ds}: clean split, no test-time change of the model', all('--split' in lines[ds, m] and lines[ds, m][lines[ds, m].index('--split') + 1] == 'clean'
                                                                       and '--reliance' not in lines[ds, m] for m in CONDS))
    for env, why in ((dict(EPOCHS='0'), 'EPOCHS=0'), (dict(SPLIT='both'), 'SPLIT=both'), (dict(PATIENCE='x'), 'PATIENCE=x')):
        ok(f'the runner refuses {why}', capture('run_ad_split.sh', 'SMD', CONDS['F'], env) is None)
    ok('the runner refuses an unknown condition and dataset', capture('run_ad_split.sh', 'SMD', 'rd_pop_lif_memd_nshuf', {}) is None and capture('run_ad_split.sh', 'SWAT', CONDS['F'], {}) is None)
    ok('SPLIT=legacy is passed on (gate)', (lambda v: v[v.index('--split') + 1])(capture('run_ad_split.sh', 'SMD', CONDS['F'], dict(SPLIT='legacy', EPOCHS='10'))) == 'legacy')

    os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu
    import torch
    import train_ad
    from ad_split import neo_steps_hook
    from config import Config, parse_arguments, set_random_seed
    from spikingjelly.clock_driven import functional
    from train_ad_split import build_model
    from utils import make_adamw
    dev = torch.device('cuda:0')
    tmp = tempfile.mkdtemp()

    def make(ds, m):
        v, keep = list(lines[ds, m][1:]), []
        i = 0
        while i < len(v):                                              # options of train_ad_split.py itself
            if v[i] in ('--split', '--patience', '--num_workers'):
                i += 2; continue
            keep.append(v[i].replace('{T}', tmp)); i += 1
        sys.argv = ['x'] + keep
        args = Config(); args.set_args(parse_arguments())
        args.device = dev
        set_random_seed(args.seed)
        model = build_model(args)
        functional.reset_net(model)
        return args, model, torch.get_rng_state().clone()

    for ds in TOK:
        M = {m: make(ds, m) for m in CONDS}
        N, C = TOK[ds], CH[ds]
        (af, F, rf), (ar, R, rr), (ad, D, _) = M['F'], M['R'], M['D']
        n = {m: sum(p.numel() for p in M[m][1].parameters() if p.requires_grad) for m in M}
        ok(f'{ds}: parameters F = R = {PARAMS[ds][0]}, D = {PARAMS[ds][1]}, {N} patches', n == dict(F=PARAMS[ds][0], R=PARAMS[ds][0], D=PARAMS[ds][1]) and F.num_patches == R.num_patches == D.num_patches == N)
        sf, sr = F.state_dict(), R.state_dict()
        ok(f'{ds}: F and R start from the same tensors ({len(sf)}) and leave the same random state', list(sf) == list(sr) and all(torch.equal(sf[k], sr[k]) for k in sf) and torch.equal(rf, rr))
        ok(f'{ds}: only the reset switch differs', F.inner.neo_memoryless is False and R.inner.neo_memoryless is True and
           {k: v for k, v in vars(af).items() if k not in ('save_result_path', 'save_log_path', 'save_model_state_path', 'date')} ==
           {k: v for k, v in dict(vars(ar), neo_memoryless=False).items() if k not in ('save_result_path', 'save_log_path', 'save_model_state_path', 'date')})
        gr = [[(len(g['params']), g['lr'], g['weight_decay']) for g in make_adamw(x, af.lr, af.weight_decay, True).param_groups] for x in (F, R)]
        ok(f'{ds}: same optimizer groups', gr[0] == gr[1], gr[0])
        ok(f'{ds}: D has no Neocortex', D.kind == 'ssa' and not neo_steps_hook(D)[1] and F.kind == R.kind == 'dual')
        g = torch.Generator().manual_seed(5)
        x = torch.randn(4, 100, C, generator=g).cumsum(1).to(dev)
        y = torch.randn(4, 100, C, generator=g).cumsum(1).to(dev)
        for name, mod in (('F', F), ('R', R)):
            seen, handles = neo_steps_hook(mod)
            for mode in ('training', 'testing'):
                mod.train(mode == 'training'); mod.train_mode = mode
                z = (x - x.mean(1, keepdim=True)).permute(0, 2, 1).reshape(4 * C, 1, 100)
                _, neo = mod.inner._tokens_mc(z)
                neo2 = neo.clone(); h = N // 2
                neo2[:h] = neo2[:h].flip(1) * 1.7 + .3                 # other content in the first half of the patches
                q = []
                bn = {k: v.clone() for k, v in mod.state_dict().items()}
                for t in (neo, neo2):
                    mod.load_state_dict(bn)
                    if mode == 'training':                              # the input normalisation would mix the changed patches into the statistics of all
                        for b in mod.modules():
                            if isinstance(b, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                                b.eval()
                    functional.reset_net(mod); seen.clear()
                    with torch.no_grad():
                        q.append(mod.inner.neo_forward(t, z.clone())[1].clone())
                functional.reset_net(mod); mod.load_state_dict(bn)
                late, early = (q[0][h:] != q[1][h:]).any().item(), (q[0][:h] != q[1][:h]).any().item()
                ok(f"{ds} {name} ({mode}): the first {h} patches {'change' if name == 'F' else 'do not change'} the query of the later ones; steps per call {sorted(seen)}",
                   early and late == (name == 'F') and sorted(seen) == ([N] if name == 'F' else [1]))
            for hh in handles:
                hh.remove()
        for name, (args, mod, _) in M.items():
            mod.eval(); mod.train_mode = 'testing'
            with torch.no_grad():
                functional.reset_net(mod); a1 = mod(y).clone(); functional.reset_net(mod)
                mod(x); functional.reset_net(mod); a2 = mod(y).clone(); functional.reset_net(mod)
            one = train_ad.evaluate(mod, [(y.cpu(), 0)], dev)['loss']
            two = train_ad.evaluate(mod, [(x.cpu(), 0), (y.cpu(), 0)], dev)['loss'] * 2 - train_ad.evaluate(mod, [(x.cpu(), 0)], dev)['loss']
            ok(f'{ds} {name}: a batch before does not change the output of the next one', torch.equal(a1, a2) and abs(one - two) < 1e-9 * one)
            opt = make_adamw(mod, args.lr, args.weight_decay, True)
            seen, handles = neo_steps_hook(mod)
            before = {k: v.clone() for k, v in mod.state_dict().items()}
            res = [train_ad.train_epoch(mod, [(x.cpu(), 0), (y.cpu(), 0)], opt, dev)['loss']]
            mod.load_state_dict(before); opt = make_adamw(mod, args.lr, args.weight_decay, True)
            res.append(train_ad.train_epoch(mod, [(x.cpu(), 0), (y.cpu(), 0)], opt, dev)['loss'])
            ok(f"{ds} {name}: two training steps repeat bit by bit; Neocortex steps in training {sorted(seen)}", res[0] == res[1]
               and sorted(seen) == dict(F=[N], R=[1], D=[])[name])
        del M, F, R, D
        torch.cuda.empty_cache()
    LOG.append(f'{len(LOG)} checks, {len(BAD)} failed')
    print(LOG[-1])
    if a.out:
        open(a.out, 'w').write('\n'.join(LOG) + '\n')
    sys.exit(bool(BAD))


if __name__ == '__main__':
    main()
