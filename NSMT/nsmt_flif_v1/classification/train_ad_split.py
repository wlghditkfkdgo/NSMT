"""MODI 2026-12-28 (qa38 / E40 part 2; pre-registered in docs/MODI_PROJECT_LOG.md): training of one anomaly-detection model on the clean split
of ad_split.py. The test files are never opened by this process (DataGuard); eval_ad_split.py scores the test file later.

Model, loss, optimizer, schedule, early stopping and epoch loop = train_ad.py (its train_epoch / evaluate are imported): the pop LIF membrane
query model or Spikformer(DE) as a reconstruction model of its own 100-row window, MSE, AdamW, ReduceLROnPlateau on the validation MSE, early
stopping on the validation MSE (--patience), the weights of the lowest validation MSE are kept. Only the data differ:
  --split clean   (default) first 80 % of the training file = training, the rest = validation, scaler on the first part
  --split legacy  the stored protocol (everything trained on, validation = its last 20 %): reproduction gate only
Validation windows are read in order (legacy: shuffled, as stored).

Outputs in the run folder: log/best_log_0.csv, train_0 / val_0 events, logargs.txt, log/val_history.json (full precision, the state of the
random generator and the Neocortex steps of every epoch), log/scaler.npz, model_state/{config.pt, best+model.pt} and, last, log/selection.json
(best epoch, sha256 of the weights, split, files opened).
usage: python train_ad_split.py --data MSL --root_path <dataset/MSL> --seq_len 100 --model myModel ... (scripts/run_ad_split.sh)
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
from spikingjelly.clock_driven import functional

import train_ad                                                        # train_epoch / evaluate (unchanged); opens no data by itself
from ad_split import DataGuard, SPECS, TRAIN_FILE, WIN, array_sha, index_report, loader, neo_steps_hook, read_train, sha256, split, starts
from config import Config, parse_arguments, set_random_seed
from forecast_wrap import Forecaster
from load_model import LOAD_MODEL
from utils import EpochLog, get_scheduler, make_adamw


def split_args():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--split', choices=['clean', 'legacy'], default='clean')
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--num_workers', type=int, default=2)
    fc, rest = ap.parse_known_args()
    sys.argv = sys.argv[:1] + rest
    return fc


def build_model(args):
    args.num_classes, args.num_channels = 1, 1                        # channel-independent rows; the classification head is dropped
    model = Forecaster(LOAD_MODEL[args.model](args, True), args.embed_dim, args.seq_len, bias=args.bias, seq_len=args.seq_len,
                       head_dropout=0.).to(args.device)
    if model.kind not in ('dual', 'ssa'):
        raise SystemExit(f'the dual-path model or Spikformer(DE) only (got {model.kind})')
    if model.kind == 'dual' and bool(model.inner.neo_memoryless) != bool(args.neo_memoryless):
        raise SystemExit('neo_memoryless did not reach the model')
    return model


def write_json(p, d):
    with open(p + '.tmp', 'w') as f:
        json.dump(d, f, indent=1)
    os.replace(p + '.tmp', p)


def main():
    argv = list(sys.argv[1:])
    fc = split_args()
    cfg = parse_arguments()
    ds, root = cfg.data, os.path.realpath(cfg.root_path)
    if ds not in SPECS or os.path.basename(root) != ds or int(cfg.seq_len) != WIN:
        raise SystemExit(f'data {ds} / {root} / window {cfg.seq_len}')
    train_file = os.path.join(root, TRAIN_FILE[ds])
    guard = DataGuard(os.path.dirname(root), [train_file])            # every other file of the dataset folder is refused from here on
    args = Config(); args.set_args(cfg)
    if args.scheduler != 'reduce' or int(getattr(args, 'val_per_epoch', 1)) != 1 or float(getattr(args, 'lr_warmup', -1.0)) >= 0 \
            or getattr(args, 'head_wd', None) is not None or getattr(args, 'aux_past', 'none') != 'none' or int(getattr(args, 'neo_dh', 0) or 0):
        raise SystemExit('train_ad_split.py: the stored recipe only (reduce, one validation per epoch, no warmup / head wd / aux / DH)')
    args.patience, args.split = fc.patience, fc.split
    args.num_classes, args.num_channels = 1, 1                        # as train_ad.py: set before the options are logged
    set_random_seed(args.seed)
    t0 = time.time()
    x = read_train(root, ds)
    sp, step = split(x, fc.split), SPECS[ds]['step']
    rep = index_report(len(x), sp['cut'], step) if fc.split == 'clean' else None
    if rep is not None and (rep['rows_in_both'] or rep['train_last_row'] >= rep['cut'] or rep['val_first_row'] < rep['cut']):
        raise SystemExit(f'training and validation rows overlap: {rep}')
    legacy = fc.split == 'legacy'
    train_dl = loader(sp['train'], starts(len(sp['train']), step, False), args.batch_size, fc.num_workers, True)
    val_dl = loader(sp['val'], starts(len(sp['val']), step, False), args.batch_size, fc.num_workers, legacy)
    print(f'split {fc.split}: rows {len(x)} cut {sp["cut"]} train windows {len(train_dl.dataset)} val windows {len(val_dl.dataset)} {rep}', flush=True)
    args.print_info()
    model = build_model(args)
    functional.reset_net(model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'creating model >> number of parameters : {n_params}  tokens {model.num_patches}  T {model.T}'
          f'  T_h {getattr(model.inner, "T_h", model.T)}  channels {x.shape[1]}', flush=True)
    args.model_params, args.num_data_channels = n_params, int(x.shape[1])
    seen, _ = neo_steps_hook(model)
    opt = make_adamw(model, args.lr, args.weight_decay, bool(int(getattr(args, 'wd_exclude_1d', 0))),
                     tau_lr=float(getattr(args, 'tau_lr', 0.) or 0.), head_wd=None)
    sched = get_scheduler(args.scheduler, opt, max_lr=args.lr, min_lr=min(1e-6, args.lr * 1e-2), max_epochs=args.epoch)
    set_random_seed(args.seed)
    logger = EpochLog(args.save_log_path, kids=0)
    best, best_epoch, wait, epochs_run, hist, why = float('inf'), -1, 0, 0, [], 'cap'
    ckpt = os.path.join(args.save_model_state_path, 'best+model.pt')
    for epoch in range(args.epoch):                                    # the loop of train_ad.main
        rng = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()[:16]   # the order of the training windows comes from it
        seen.clear()
        tr = train_ad.train_epoch(model, train_dl, opt, args.device)
        st = sorted(seen); seen.clear()
        va = train_ad.evaluate(model, val_dl, args.device)
        sv = sorted(seen)
        sched.step(va['loss'])
        logger.write(epoch=epoch, lr=opt.param_groups[0]['lr'], train_result=tr, val_result={'loss': va['loss']})
        epochs_run = epoch + 1
        if va['loss'] < best:
            best, best_epoch, wait = va['loss'], epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
        hist.append(dict(epoch=epoch, lr=opt.param_groups[0]['lr'], train_loss=tr['loss'], val_loss=va['loss'], rng=rng, neo_steps_train=st,
                         neo_steps_val=sv, seconds=round(time.time() - t0, 1)))
        write_json(os.path.join(args.save_log_path, 'val_history.json'), hist)
        print(f"epoch {epoch} (lr={opt.param_groups[0]['lr']:.3e}) train {tr['loss']:.6f} val MSE {va['loss']:.6f} (best {best:.6f} @ {best_epoch})"
              f" {time.time() - t0:.0f}s", flush=True)
        if not math.isfinite(va['loss']) or not math.isfinite(tr['loss']):
            raise SystemExit('non-finite loss')
        if wait >= fc.patience:
            print('Early stopping', flush=True)
            why = 'patience'
            break
    args.best_epoch, args.best_val_loss, args.epochs_run = best_epoch, best, epochs_run
    args.save_arg(); logger.close()
    with open(os.path.join(args.save_log_path, 'best_epoch.txt'), 'w') as f:
        f.write(f'{best_epoch} {best:.6f} {epochs_run}\n')
    sc = sp['scaler']
    np.savez(os.path.join(args.save_log_path, 'scaler.npz'), mean=sc.mean_, scale=sc.scale_)
    if guard.refused or guard.opened != [train_file]:
        raise SystemExit(f'files opened {guard.opened}, refused {guard.refused}')
    src = subprocess.run(['git', '-C', os.path.dirname(os.path.abspath(__file__)), 'rev-parse', 'HEAD'], stdout=subprocess.PIPE, text=True).stdout.strip()
    write_json(os.path.join(args.save_log_path, 'selection.json'), dict(
        data=ds, seed=int(args.seed), split=fc.split, kind=model.kind, neo_memoryless=bool(getattr(model.inner, 'neo_memoryless', False)),
        best_epoch=best_epoch, best_val_mse=best, epochs_run=epochs_run, cap=int(args.epoch), patience=fc.patience, stop=why, params=n_params,
        tokens=int(model.num_patches), cut=sp['cut'], step=step, index=rep, scaler_sha=array_sha(np.stack([sc.mean_, sc.scale_])),
        train_file_sha=sha256(train_file), files_opened=guard.opened, weights_sha=sha256(ckpt), source=src, argv=argv,
        seconds=round(time.time() - t0, 1), peak_mem_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if torch.cuda.is_available() else None,
        finished=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    print(f'training done in {time.time() - t0:.0f}s, weights of epoch {best_epoch} fixed; run {args.save_result_path}', flush=True)


if __name__ == '__main__':
    main()
