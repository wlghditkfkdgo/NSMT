"""MODI 2026-12-23 (qa28 X+): training entry for the synthetic known-address retrieval task (xplus_data.py). The MIT-BIH entry train.py,
the model code and config.py are not changed; the model is built by the same LOAD_MODEL path from the same option parser, then
xplus_data.Masks installs the cue-path masks on the instance (hippocampus token 0 -> 0, K / V column 0 -> 0, Neocortex value dims -> 0).

Recipe = the MIT-BIH F / M / L recipe of scripts/run_mitbih4.sh (rd_pop_lif_memd [_nml | _lf]: lr 0.01, cosine with the framework's timm
warmup, AdamW, weight decay 1e-4 without decay on BN / bias (--wd_exclude_1d 1), --alpha 0, relative position bias off, one attention
block, 2 Neocortex layers, T_h = 4) except: width (-emb), tokens (8 x 32 samples, --patch_size 32 --token_step 32), the readout at the
query position (--head_pool last), plain cross-entropy (the classes are balanced by construction), the RNG seeded once and epoch e
shuffled with seed * 1000 + e, and the last epoch kept (as train.py). Validation = a separate synthetic split (per-epoch accuracy, report
only; no model selection). Test = 2048 counterfactual pairs (4096 sequences) from the test split.
X+ options (parsed here, the rest goes to config.parse_arguments): --xp_data_seed (registered 1; pilot 9), --xp_ntrain, --xp_nval,
--xp_npairs. Outputs (AGENTS.md layout): log/best_log_0.csv, log/train_0, log/val_0, logargs.txt, log/final+result.csv,
model_state/{config.pt, best+model.pt}; the stdout ends with one 'RESULT k=v ...' line.
usage (classification folder): python train_xplus.py --xp_data_seed 1 <run_mitbih4-style options>  (see scripts/qa28_xplus_driver.sh)
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from spikingjelly.clock_driven import functional

from config import Config, parse_arguments, set_random_seed
from load_model import LOAD_MODEL
from utils import EpochLog, get_scheduler, make_adamw
import xplus_data as XD


def xp_args(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--xp_data_seed', type=int, required=True)
    p.add_argument('--xp_ntrain', type=int, default=32768)
    p.add_argument('--xp_nval', type=int, default=4096)
    p.add_argument('--xp_npairs', type=int, default=2048)
    return p.parse_known_args(argv)


def code_state():
    """(short-9 HEAD commit, True if any X+ file or the shared model files differ from HEAD) of this checkout"""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    r = subprocess.run(['git', '-C', here, 'rev-parse', '--short=9', 'HEAD'], capture_output=True, text=True)
    sha = r.stdout.strip() if r.returncode == 0 else None
    files = ['xplus_data.py', 'xplus_eval.py', 'train_xplus.py', 'model.py', 'layers.py', 'neurons.py', 'config.py', 'load_model.py', 'utils.py']
    d = subprocess.run(['git', '-C', here, 'status', '--porcelain', '--untracked-files=all', '--', *files], capture_output=True, text=True)
    return sha, (d.returncode != 0 or bool(d.stdout.strip()))


def check_args(a):
    want = dict(num_classes=XD.N_VALS, num_channels=1, seq_len=XD.N_TOK * XD.P, patch_size=XD.P, token_step=XD.P, token_pad=0,
                head_pool='last', alpha=0.0, ssa_pe=0, num_layers=1, hippo_xattn=True, hippo_xattn_mode='query', neo_readout='memd',
                neo_res='ms', neo_neuron='pop_lif')
    for k, v in want.items():
        if getattr(a, k, None) != v:
            raise ValueError(f'X+: --{k} must be {v} (got {getattr(a, k, None)})')


@torch.no_grad()
def predict(model, x, device, bs=1024):
    model.eval()
    model.train_mode = 'testing'
    out = []
    for s in range(0, len(x), bs):
        functional.reset_net(model)
        z = model(torch.from_numpy(x[s:s + bs]).to(device))
        functional.reset_net(model)
        out.append((z[0] if isinstance(z, tuple) else z).detach().double().cpu())
    model.train_mode = 'training'
    return torch.cat(out, 0)


def pair_stats(z, d):
    """accuracy over all sequences; pair accuracy = both members correct, over the pairs with v_a != v_b (the denominator; cue-blind
    models: exactly 0); the sample cue-blind ceiling 1 - n_pairs_diff / (2 n_pairs) (AY P2-3)."""
    pred = z.argmax(1).numpy()
    y = d['y']
    ok = pred == y
    m0, m1 = ok[0::2], ok[1::2]
    diff = d['v_a'][0::2] != d['v_b'][0::2]
    same_out = (pred[0::2] == pred[1::2])
    return dict(acc=float(ok.mean()), pair_acc=float((m0 & m1)[diff].mean()), n_pairs_diff=int(diff.sum()),
                same_pred_diff=float(same_out[diff].mean()), n=int(len(y)), cue_blind_ceiling=XD.sample_ceiling(d))


def main():
    xa, rest = xp_args(sys.argv[1:])
    sys.argv = [sys.argv[0]] + rest
    cfg = parse_arguments()
    check_args(cfg)
    args = Config()
    args.set_args(cfg)
    for k, v in vars(xa).items():
        setattr(args, k, v)
    set_random_seed(args.seed)
    t0 = time.time()
    tr = XD.make(xa.xp_ntrain, xa.xp_data_seed, 'train')
    va = XD.make(xa.xp_nval, xa.xp_data_seed, 'val')
    te = XD.make(xa.xp_npairs, xa.xp_data_seed, 'test', pairs=True)
    h = hashlib.sha256()
    for d in (tr, va, te):
        h.update(d['x'].tobytes()); h.update(d['y'].tobytes())
    args.xp_data_sha = h.hexdigest()[:16]
    XD.mask_config(args)                                               # MODI 2026-12-23 (AY P2-2): mask record in config.pt
    args.xp_train_sha, args.xp_train_dirty = code_state()
    args.print_info()
    model = LOAD_MODEL[args.model](args, True).to(args.device)
    XD.Masks(model).install()
    functional.reset_net(model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'creating model >> number of parameters : {n_params}  tokens {model.num_patches}', flush=True)
    args.model_params = n_params
    crit = nn.CrossEntropyLoss().to(args.device)
    opt = make_adamw(model, args.lr, args.weight_decay, bool(int(getattr(args, 'wd_exclude_1d', 0))))
    sched = get_scheduler(args.scheduler, opt, max_lr=args.max_lr, min_lr=min(1e-6, args.lr * 1e-2), max_epochs=args.epoch)
    if args.scheduler == 'cosine':
        sched.step(0)
    logger = EpochLog(args.save_log_path, kids=0)
    X = torch.from_numpy(tr['x'])
    Y = torch.from_numpy(tr['y'])
    for epoch in range(args.epoch):
        model.train()
        model.train_mode = 'training'
        g = torch.Generator().manual_seed(int(args.seed) * 1000 + epoch)
        perm = torch.randperm(len(X), generator=g)
        tot, n, cor = 0., 0, 0
        for s in range(0, len(X), args.batch_size):
            idx = perm[s:s + args.batch_size]
            xb, yb = X[idx].to(args.device), Y[idx].to(args.device)
            out = model(xb)
            z = out[0] if isinstance(out, tuple) else out
            loss = crit(z, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            functional.reset_net(model)
            tot += loss.item() * len(idx); n += len(idx); cor += int((z.argmax(1) == yb).sum())
        zv = predict(model, va['x'], args.device)
        val_acc = float((zv.argmax(1).numpy() == va['y']).mean())
        val_ce = float(nn.functional.cross_entropy(zv, torch.from_numpy(va['y'])))
        if args.scheduler == 'cosine':
            sched.step(epoch + 1)
        else:
            sched.step()
        logger.write(epoch=epoch, lr=opt.param_groups[0]['lr'], train_result={'ce': tot / n, 'acc': cor / n},
                     val_result={'ce': val_ce, 'acc': val_acc})
        print(f'epoch {epoch} train ce {tot / n:.4f} acc {cor / n:.4f} | val ce {val_ce:.4f} acc {val_acc:.4f} | {time.time() - t0:.0f}s',
              flush=True)
    torch.save(model.state_dict(), os.path.join(args.save_model_state_path, 'best+model.pt'))   # framework name: last epoch (as train.py)
    args.save_arg()
    logger.close()
    zt = predict(model, te['x'], args.device)
    st = pair_stats(zt, te)
    st.update(val_acc=val_acc, train_acc=cor / n, epochs=int(args.epoch), time_s=round(time.time() - t0, 1),
              peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if torch.cuda.is_available() else 0.)
    import pandas as pd
    pd.DataFrame([st]).to_csv(os.path.join(args.save_log_path, 'final+result.csv'), index=False, float_format='%.17g')
    cond = 'L' if int(getattr(args, 'neo_late_fuse', 0)) else ('M' if args.neo_memoryless else 'F')
    print('RESULT ' + ' '.join(f'{k}={v!r}' if isinstance(v, str) else f'{k}={v}' for k, v in
                               dict(cond=cond, seed=args.seed, data_seed=xa.xp_data_seed, data_sha=args.xp_data_sha, emb=args.embed_dim,
                                    train_sha=args.xp_train_sha, train_dirty=args.xp_train_dirty,
                                    params=n_params, dir=args.save_result_path, **st).items()), flush=True)


if __name__ == '__main__':
    main()
