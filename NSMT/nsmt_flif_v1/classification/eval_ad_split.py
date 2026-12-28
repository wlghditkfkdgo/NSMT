"""MODI 2026-12-28 (qa38 / E40 part 2; pre-registered in docs/MODI_PROJECT_LOG.md): the test of one finished run of train_ad_split.py, in its own
process. Order: weights fixed (selection.json, sha256 of the weights) -> the validation MSE is computed again and must be the selected one ->
scores of every validation row -> threshold written to log/threshold.json -> only then the test and label files may be opened (DataGuard) ->
scores of every test row, metrics, synaptic energy.

Per-row scores: ad_split.point_scores. Main metric: average precision over the test rows. The threshold is the (100 - anomaly ratio) percentile
of the validation rows' scores; F1 without and with point adjustment are separate columns. No test-time change of the model (no --reliance).
Energy: syops estimate (AC 0.9 pJ, MAC 4.6 pJ) per window (all channels) over the non-overlapping test windows, the same windows for every model.
--gate 1 (reproduction gate only): a stored run of train_ad.py (no selection.json), legacy scaler, no window at the end of the file; the metrics
are those of the rows the stored windows cover (SMD: windows do not overlap, so AP / ROC-AUC must equal the stored ones).
usage: python eval_ad_split.py --run <run folder> --root_path <dataset/DS> [--out <folder>]
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time
import types

import numpy as np
import torch
from spikingjelly.clock_driven import functional
from syops import get_model_complexity_info
from syops.ops import LIF_syops_counter_hook

import train_ad
from ad_split import (DataGuard, SPECS, TEST_FILES, TRAIN_FILE, WIN, array_sha, loader, neo_steps_hook, point_metrics, point_scores, read_test, read_train,
                      sha256, split, starts)
from config import set_random_seed
from energy import FiringRateRecorder
from neurons import FLIFNeuron, LIFNeuron
from train_ad_split import build_model, write_json
from utils import get_energy_consumption


def energy(model, dl, device, out):
    """as train_ad.final_test: firing rates (FiringRateRecorder) and the syops count over the loader."""
    rec = FiringRateRecorder(model.inner)
    model.eval(); model.train_mode = 'testing'
    functional.reset_net(model)
    with torch.no_grad():
        for x, _ in dl:
            model(x.float().to(device))
            rec.add_samples(x.shape[0])
            functional.reset_net(model)
    rec.detach()
    x0 = next(iter(dl))[0]
    with open(os.path.join(out, 'model+info+per+layer.txt'), 'w', encoding='utf-8') as fo:
        ops, params, fr = get_model_complexity_info(model=model, input_res=(tuple(x0.shape[1:]),), dataloader=dl, as_strings=False,
                                                    print_per_layer_stat=True, verbose=False, ost=fo,
                                                    custom_modules_hooks={LIFNeuron: LIF_syops_counter_hook, FLIFNeuron: LIF_syops_counter_hook})
    en = rec.summary(syn_energy_J=get_energy_consumption(O_ac=ops[1], O_mac=ops[2]) * 1e-12)
    rec.write_layers(os.path.join(out, 'neuron_energy.csv'))
    d = dict(total_op_M=ops[0] / 1e6, AC_op_M=ops[1] / 1e6, MAC_op_M=ops[2] / 1e6, params_M=params / 1e6, syops_firing_rate=float(fr),
             syn_energy_uJ=float(get_energy_consumption(O_ac=ops[1], O_mac=ops[2], unit='u')), energy_windows=len(dl.dataset))
    d.update(zip(en['columns'], en['values']))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--root_path', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--gate', type=int, default=0)
    ap.add_argument('--num_workers', type=int, default=2)
    a = ap.parse_args()
    t0 = time.time()
    root, out = os.path.realpath(a.root_path), a.out or os.path.join(a.run, 'log')
    ds = os.path.basename(root)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, 'eval.json')):
        raise SystemExit(f'{out}: already evaluated')
    ckpt = os.path.join(a.run, 'model_state', 'best+model.pt')
    train_file, test_files = os.path.join(root, TRAIN_FILE[ds]), [os.path.join(root, f) for f in TEST_FILES[ds]]
    guard = DataGuard(os.path.dirname(root), [train_file])            # the test files are added after the threshold is written
    args = types.SimpleNamespace(**torch.load(os.path.join(a.run, 'model_state', 'config.pt'), map_location='cpu'))
    args.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if args.data != ds or int(args.seq_len) != WIN:
        raise SystemExit(f'run of {args.data} / window {args.seq_len} on {ds}')
    mode = 'legacy' if a.gate else 'clean'
    if a.gate:
        sel = dict(best_val_mse=args.best_val_loss, best_epoch=args.best_epoch, epochs_run=args.epochs_run, weights_sha=sha256(ckpt))
    else:
        sel = json.load(open(os.path.join(a.run, 'log', 'selection.json')))
        if sel['split'] != 'clean' or sel['data'] != ds or sel['weights_sha'] != sha256(ckpt):
            raise SystemExit('selection.json does not belong to these weights')
    set_random_seed(args.seed)
    model = build_model(args)
    model.load_state_dict(torch.load(ckpt, map_location=args.device), strict=True)
    seen, handles = neo_steps_hook(model)
    sp, step, ar = split(read_train(root, ds), mode), SPECS[ds]['step'], SPECS[ds]['ar']
    sc = sp['scaler']
    if not a.gate and array_sha(np.stack([sc.mean_, sc.scale_])) != sel['scaler_sha']:
        raise SystemExit('the scaler is not the one of the training')
    vm = train_ad.evaluate(model, loader(sp['val'], starts(len(sp['val']), step, False), args.batch_size, a.num_workers, False), args.device)['loss']
    if abs(vm - sel['best_val_mse']) > 1e-7 * sel['best_val_mse']:
        raise SystemExit(f"validation MSE {vm!r}, selected {sel['best_val_mse']!r}")
    val_s, val_c = point_scores(model, sp['val'], step, args.batch_size, a.num_workers, args.device)
    steps_val = sorted(seen); seen.clear()
    thr = float(np.percentile(val_s, 100 - ar))
    if guard.refused or guard.opened != [train_file]:
        raise SystemExit(f'files opened before the threshold: {guard.opened}, refused {guard.refused}')
    write_json(os.path.join(out, 'threshold.json'), dict(thr_val=thr, anomaly_ratio=ar, val_rows=len(val_s), val_mse_repeat=vm, weights_sha=sel['weights_sha'],
                                                         files_opened=list(guard.opened), time=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    guard.allowed |= {os.path.realpath(p) for p in test_files}        # ---- the test part starts here
    xt, y, same_time = read_test(root, ds)
    xt = sc.transform(xt)
    test_s, test_c = point_scores(model, xt, step, args.batch_size, a.num_workers, args.device, tail=not a.gate)
    steps_test = sorted(seen)
    for h in handles:
        h.remove()
    on = test_c > 0
    met = point_metrics(val_s, test_s[on], y[on], ar)
    if met['thr_val'] != thr:
        raise SystemExit('the threshold changed')
    np.savez_compressed(os.path.join(out, 'scores.npz'), val_score=val_s, val_count=val_c, test_score=test_s, test_count=test_c, label=y)
    en = energy(model, loader(xt, starts(len(xt), WIN, False), args.batch_size, a.num_workers, False), args.device, out)
    if guard.refused or sorted(guard.opened) != sorted([train_file] + test_files):
        raise SystemExit(f'files opened {guard.opened}, refused {guard.refused}')
    res = dict(data=ds, seed=int(args.seed), gate=a.gate, kind=model.kind, neo_memoryless=bool(getattr(model.inner, 'neo_memoryless', False)),
               val_mse_best=sel['best_val_mse'], val_mse_repeat=vm, best_epoch=sel['best_epoch'], epochs_run=sel['epochs_run'], **met,
               rows=len(y), rows_scored=int(on.sum()), count_min=int(test_c.min()), count_max=int(test_c.max()), windows=len(starts(len(xt), step, not a.gate)),
               neo_steps_val=steps_val, neo_steps_test=steps_test, label_time_equal=same_time, label_sha=array_sha(y), **en,
               test_file_sha=sha256(test_files[0]), label_file_sha=sha256(test_files[1]), train_file_sha=sha256(train_file), weights_sha=sel['weights_sha'],
               scores_sha=sha256(os.path.join(out, 'scores.npz')), seconds=round(time.time() - t0, 1), finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    if sha256(ckpt) != sel['weights_sha']:
        raise SystemExit('the weights changed during the evaluation')
    ok = all(math.isfinite(float(v)) for k, v in res.items() if isinstance(v, (int, float)) and not isinstance(v, bool)) and res['syn_energy_uJ'] > 0
    skip = {'neo_steps_val', 'neo_steps_test', 'test_file_sha', 'label_file_sha', 'train_file_sha', 'weights_sha', 'scores_sha', 'label_sha', 'finished', 'gate'}
    cols = [k for k in res if k not in skip]
    with open(os.path.join(out, 'final+result.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols + ['check'])
        w.writerow([f'{res[k]:.6f}' if isinstance(res[k], float) else str(res[k]) for k in cols] + ['ok' if ok else 'FAIL'])
    write_json(os.path.join(out, 'eval.json'), dict(res, check='ok' if ok else 'FAIL'))
    print(f"[test] {ds} ap={res['ap']:.6f} auroc={res['auroc']:.6f} raw_f1={res['raw_f1']:.6f} pa_f1={res['pa_f1']:.6f} syn_uJ={res['syn_energy_uJ']:.4f} "
          f"rows {res['rows_scored']} / {res['rows']} in {res['seconds']:.0f}s (check {'ok' if ok else 'FAIL'})", flush=True)
    if not ok:
        raise SystemExit('non-finite metric or energy')


if __name__ == '__main__':
    main()
