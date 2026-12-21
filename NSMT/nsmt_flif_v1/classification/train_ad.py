"""MODI 2026-12-02 (AD batch; user request 12-02 "AD 데이터셋(SwaT 제외)에 대해서 Pop LIF (나)와 pop LIF (나) + aux 모델을 실험해줘. 그리고
test 결과를 공유해줘"): reconstruction anomaly detection with the dual-path models of this folder, NSMT's AD protocol.

Model: forecast_wrap.Forecaster with pred_len = seq_len (= 100): the ETT forecaster of pop LIF (나) unchanged -- window normalisation,
channel-independent rows [B*C, 1, L], the model's patching (P, stride P / 2, end padding), flat head Linear(N * D -> L) -- whose output
is the reconstruction of its own input window. This is the layout of NSMT's own AD model (nsmt_base/anomaly_detection/model.py
_testing: channel-independent rows, flat head N * D -> seq_len, window normalisation undone).
Data: the TSLib AD loaders of nsmt_flif_v1/forecasting/data_provider (byte-identical to nsmt_base's): StandardScaler fit on the training
file, window 100, step 1 (SMD: 100), validation = the last 20 % of the training file (TSLib / NSMT; those windows are also training
windows), labels only in the test file.
Training: MSE reconstruction loss (NSMT's AD score loss); with --past_aux_w w > 0 (needs --aux_past rand) the accumulation aux of the rd
batch (Forecaster.aux_past_loss): loss = (1 - w) MSE + w aux. AdamW (make_adamw, --wd_exclude_1d as the base), ReduceLROnPlateau on the
validation MSE, early stopping on the validation MSE (--patience, NSMT's EarlyStopping default 3), one validation per epoch; the
best-validation weights (model_state/best+model.pt) are tested. Selection never looks at labels.
Test (ad_metrics.py, NSMT test.py): per-step score = channel mean of the squared error; threshold = (100 - anomaly_ratio) percentile of
train + test scores; point-adjusted P / R / F1 (NSMT Table 9), raw F1, AUC-PR, AUC-ROC. Energy as the forecasting runs (syops synaptic
energy over the test loader, FiringRateRecorder per layer), per window (all channels).
--reliance 1 (report only, no training): the same weights tested with (a) memoff: the Neocortex runs every token alone (the model's
neo_memoryless path, no state crosses tokens), (b) neoshuf: the Neocortex reads the tokens in a random order per row (CPU generator
seeded 1000; outputs put back, the model's neo_shuffle hook) and (c) neozero: the Neocortex readout replaced by zeros (lesion; the
hippocampus blocks x <- x (1 - attention spikes) start with a silent attention neuron, so an untrained Neocortex does not reach the
output at all -- found in the 12-02 smoke); AUC-PR / AUC-ROC only (threshold-free), plus the largest change of a step score (dmax) and
the share of test steps whose score changed (fchg).
Outputs: log/best_log_0.csv, train_0 / val_0 TensorBoard events, logargs.txt, best_epoch.txt, final+result.csv,
model_state/{config.pt, best+model.pt}.
MODI 2026-12-03 (user request 12-03 "SF-DE 모델(PE없음)과 비교하면 성능 차이가 어떻게 되는지 popLIF(나)와 그것의 +aux 모델 기준으로
비교해줘"): Spikformer(DE) (myModel --hippo_ssa, Forecaster kind 'ssa'; no Neocortex) is accepted as well, with --reliance 0 and no aux
(both need the Neocortex; refused before training). The dual-path models are unchanged (same code path, same RNG use).
MODI 2026-12-08 (AD recipe test, user 12-08 "2. ETT에서 정한 recipe을 적용하고 성능 변화를 지켜보자"): --head_wd v (config.py; head weight
decay group of make_adamw, as train_forecast.py) and --head_dropout p (this file; Forecaster head_dropout) now reach the optimizer and the
model. Before this change --head_wd was accepted (and named in the run folder, _hwd<v>) but not passed to make_adamw, and --head_dropout
was refused. Neither given: model, parameter groups and RNG use unchanged.
MODI 2026-12-09 (user request 12-09 "AD aux를 기존 NSMT 것으로 하는 것에 대해서: 설계상 논리적으로 타당한지 검증해줘. 발화가 어떻게
달라지는 지 실험을 통해 분석해줘."): --nsmt_aux_w a (0 < a < 1, dual-path models only, not with the accumulation aux) adds NSMT's own AD
auxiliary loss (nsmt_base/anomaly_detection: model._training + train.py): the dual-path weak_decoder (one Linear D -> P, the same module
the model has always built in training mode, unused until now) reads the Neocortex output that goes to the hippocampus (with
--neo_readout memd: the last Neocortex layer's soma membrane before reset; in NSMT: its spikes) at token t and reconstructs token t
itself (--keep_ratio 0: the raw window-normalised patch; > 0: the patch of the DCT low-pass of the window, NSMT lowpass_memory); training
loss = (1 - a) MSE(reconstruction of the window) + a MSE(aux) (NSMT: score * (1 - alpha) + rec * alpha). Validation, the lr scheduler,
early stopping and model selection stay on the window-reconstruction MSE (NSMT stops on the combined loss: a deviation, kept so that every
AD row is selected the same way). The decoder is not used at test time. 0 (default): unchanged code path and RNG use.
MODI 2026-12-21 (qa21 / E23; user request 12-21 "ETT 남은 12칸과 AD를 (b)로 재학습해줘"): --test_last 1 also tests the weights where
training stopped (rule (b) = the original NSMT AD procedure, nsmt_base/anomaly_detection/train.py: EarlyStopping patience 3, the final
model tested). After the epoch loop the current (last-epoch) weights are saved to model_state/last+model.pt and tested first into
log/last/final+result.csv (weights 'last'; the test-time Neocortex variants of --reliance are not run for them); then the best-validation
weights are loaded and tested exactly as before (log/final+result.csv). Training, selection and the best-weight test are unchanged.
0 (default): unchanged code path.
usage: python train_ad.py --data MSL --root_path <dataset/MSL> --seq_len 100 --anomaly_ratio 1 --model myModel ... (scripts/run_ad_dual.sh)
"""
import argparse
import csv
import math
import os
import sys
import time
import types

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from spikingjelly.clock_driven import functional
from syops import get_model_complexity_info
from syops.ops import LIF_syops_counter_hook

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, '..', 'forecasting'))             # after this folder: only `data_provider` is taken from there

from config import Config, parse_arguments, set_random_seed
from load_model import LOAD_MODEL
from utils import EpochLog, get_scheduler, get_energy_consumption, make_adamw
from energy import FiringRateRecorder
from neurons import LIFNeuron, FLIFNeuron
from forecast_wrap import Forecaster
from ad_metrics import ad_metrics, free_metrics
from data_provider.data_factory import data_provider


def split_args():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--anomaly_ratio', type=float, required=True)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--num_workers', type=int, default=2)
    ap.add_argument('--past_aux_w', type=float, default=0.0)        # accumulation aux weight (rd _acc: 0.1); 0 = none
    ap.add_argument('--reliance', type=int, choices=[0, 1], default=0)
    # MODI 2026-12-08 (AD recipe test, user 12-08 "ETT에서 정한 recipe을 적용"): dropout p on the flat head's input during training, as
    # train_forecast.py --head_dropout (Forecaster head_dropout); 0 = unchanged (no dropout module).
    ap.add_argument('--head_dropout', type=float, default=0.0)
    # MODI 2026-12-09: NSMT's own AD aux loss weight (see the docstring); 0 = none (unchanged).
    ap.add_argument('--nsmt_aux_w', type=float, default=0.0)
    # MODI 2026-12-21 (qa21): also test the last-epoch weights (rule (b)); 0 = unchanged.
    ap.add_argument('--test_last', type=int, choices=[0, 1], default=0)
    fc, rest = ap.parse_known_args()
    sys.argv = sys.argv[:1] + rest
    return fc


def data_args(args, fc):
    return types.SimpleNamespace(data=args.data, task_name='anomaly_detection', root_path=args.root_path, seq_len=args.seq_len,
                                 batch_size=args.batch_size, num_workers=fc.num_workers, embed='timeF', freq='h')


class RandPerms:
    """stands in for token_order.TokenShuffle as the model's neo_shuffle: a random permutation of the N tokens per row, also in
    evaluation (as order_eval_p32.RandPerms), from a seeded CPU generator."""
    def __init__(self, n, gen):
        self.n, self.gen = int(n), gen

    def perms(self, B, device, training):
        return torch.argsort(torch.rand(B, self.n, generator=self.gen), dim=1).to(device)


def train_epoch(model, dl, opt, device, w=0.0, ns=0.0):
    model.train(); model.train_mode = 'training'
    crit = nn.MSELoss()
    tot = tt = ta = 0.; n = 0
    if ns > 0:                                                         # MODI 2026-12-09: NSMT's AD aux (weak_decoder, token t itself)
        for x, _ in dl:
            x = x.float().to(device)
            task = crit(model(x), x)
            aux = model.aux_rec_loss()
            loss = task * (1. - ns) + aux * ns
            opt.zero_grad(); loss.backward(); opt.step()
            functional.reset_net(model)
            tot += loss.item(); tt += task.item(); ta += aux.item(); n += 1
        return {'loss': tot / n, 'task': tt / n, 'aux': ta / n}
    for x, _ in dl:
        x = x.float().to(device)
        task = crit(model(x), x)
        if w > 0:
            aux = model.aux_past_loss()
            loss = task * (1. - w) + aux * w
            ta += aux.item()
        else:
            loss = task
        opt.zero_grad(); loss.backward(); opt.step()
        functional.reset_net(model)
        tot += loss.item(); tt += task.item(); n += 1
    out = {'loss': tot / n}
    if w > 0:
        out.update(task=tt / n, aux=ta / n)
    return out


@torch.no_grad()
def evaluate(model, dl, device):
    """validation MSE over all elements."""
    model.eval(); model.train_mode = 'testing'
    se = 0.; cnt = 0
    functional.reset_net(model)
    for x, _ in dl:
        x = x.float().to(device)
        d = (model(x) - x).double()
        functional.reset_net(model)
        se += float((d ** 2).sum()); cnt += d.numel()
    return {'loss': se / cnt}


@torch.no_grad()
def scores(model, dl, device, recorder=None):
    """per-step scores (channel mean of the squared error) and labels over the concatenated windows, in loader order."""
    model.eval(); model.train_mode = 'testing'
    out_s, out_y = [], []
    functional.reset_net(model)
    for x, y in dl:
        x = x.float().to(device)
        rec = model(x)
        if recorder is not None:
            recorder.add_samples(x.shape[0])
        functional.reset_net(model)
        out_s.append(((x - rec) ** 2).mean(-1).reshape(-1).float().cpu().numpy())
        out_y.append(y.reshape(-1).numpy().astype(np.int8))
    return np.concatenate(out_s), np.concatenate(out_y)


def final_test(args, fc, model, train_score_dl, test_dl, out_dir, weights='best', reliance=None):
    # MODI 2026-12-21 (qa21): weights = the label of the csv row ('best' / 'last'); reliance None = fc.reliance (unchanged)
    use_rel = fc.reliance if reliance is None else reliance
    os.makedirs(out_dir, exist_ok=True)
    rec = FiringRateRecorder(model.inner)
    test_s, test_y = scores(model, test_dl, args.device, recorder=rec)
    rec.detach()
    train_s, _ = scores(model, train_score_dl, args.device)
    met = ad_metrics(train_s, test_s, test_y, fc.anomaly_ratio)
    rel = {}
    if use_rel:                                                  # report only: the same weights, test-time Neocortex variants
        body = model.inner
        if getattr(body, 'neo_memoryless', False) or getattr(body, 'neo_shuffle', None) is not None:
            raise RuntimeError('reliance: the model already has neo_memoryless / neo_shuffle')
        body.neo_memoryless = True
        try:
            s_m, y_m = scores(model, test_dl, args.device)
        finally:
            body.neo_memoryless = False
        gen = torch.Generator().manual_seed(1000)
        body.neo_shuffle = RandPerms(model.num_patches, gen)
        try:
            s_s, y_s = scores(model, test_dl, args.device)
        finally:
            body.neo_shuffle = None
        orig = body.neo_forward                                        # neozero: the Neocortex readout replaced by zeros (lesion)
        body.neo_forward = lambda *a_, **k_: (lambda r: (r[0], torch.zeros_like(r[1])))(orig(*a_, **k_))
        try:
            s_z, y_z = scores(model, test_dl, args.device)
        finally:
            del body.neo_forward                                       # back to the class method
        if not (np.array_equal(y_m, test_y) and np.array_equal(y_s, test_y) and np.array_equal(y_z, test_y)):
            raise RuntimeError('reliance: test labels differ between passes')
        if body.neo_memoryless or body.neo_shuffle is not None or 'neo_forward' in vars(body):
            raise RuntimeError('reliance: the model was not restored')
        for name, sv in (('memoff', s_m), ('neoshuf', s_s), ('neozero', s_z)):
            for k, v in free_metrics(sv, test_y).items():
                rel[f'{name}_{k}'] = v
            d = np.abs(sv.astype(np.float64) - test_s.astype(np.float64))
            rel[f'{name}_dmax'] = float(d.max())                       # largest change of a step score
            rel[f'{name}_fchg'] = float((d > 0).mean())                 # share of test steps whose score changed at all
    model.train_mode = 'testing'
    functional.reset_net(model)
    x0 = next(iter(test_dl))[0]
    with open(os.path.join(out_dir, 'model+info+per+layer.txt'), 'w', encoding='utf-8') as fo:
        ops, params, fr = get_model_complexity_info(model=model, input_res=(tuple(x0.shape[1:]),), dataloader=test_dl, as_strings=False,
                                                    print_per_layer_stat=True, verbose=False, ost=fo,
                                                    custom_modules_hooks={LIFNeuron: LIF_syops_counter_hook, FLIFNeuron: LIF_syops_counter_hook})
    syn_uJ = get_energy_consumption(O_ac=ops[1], O_mac=ops[2], unit='u')
    en = rec.summary(syn_energy_J=get_energy_consumption(O_ac=ops[1], O_mac=ops[2]) * 1e-12)
    rec.write_layers(os.path.join(out_dir, 'neuron_energy.csv'))
    ok = all(math.isfinite(float(v)) for v in list(met.values()) + list(rel.values()) + [syn_uJ]) and syn_uJ > 0
    head = ['weights', 'val_mse_best', 'best_epoch', 'epochs_run'] + list(met) + list(rel) + \
           ['total_op_M', 'AC_op_M', 'MAC_op_M', 'params_M', 'syops_firing_rate', 'syn_energy_uJ'] + en['columns'] + ['check']
    row = [weights, f'{args.best_val_loss:.6f}', str(args.best_epoch), str(args.epochs_run)] + \
          [f'{v:.6f}' if isinstance(v, float) else str(v) for v in met.values()] + [f'{v:.6f}' for v in rel.values()] + \
          [f'{ops[0] / 1e6:.4f}', f'{ops[1] / 1e6:.4f}', f'{ops[2] / 1e6:.4f}', f'{params / 1e6:.6f}', f'{fr:.6f}', f'{syn_uJ:.6f}'] + \
          en['values'] + ['ok' if ok else 'FAIL']
    with open(os.path.join(out_dir, 'final+result.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(head); w.writerow(row)
    print(f"[test] aucpr={met['aucpr']:.6f} aucroc={met['aucroc']:.6f} raw_f1={met['raw_f1']:.6f} pa_f1={met['pa_f1']:.6f} "
          + ' '.join(f'{k}={v:.6f}' for k, v in rel.items()) + f" syn_uJ={syn_uJ:.4f} (check {'ok' if ok else 'FAIL'})", flush=True)
    if not ok:
        raise SystemExit('final test: non-finite metric or energy')
    return met


def main():
    fc = split_args()
    cfg = parse_arguments()
    args = Config(); args.set_args(cfg)
    for k, v in vars(fc).items():
        setattr(args, k, v)
    args.num_classes, args.num_channels = 1, 1                        # channel-independent rows; the classification head is dropped
    if int(getattr(args, 'val_per_epoch', 1)) != 1 or float(getattr(args, 'lr_warmup', -1.0)) >= 0:
        raise SystemExit('train_ad.py: one validation per epoch and no lr warmup')
    if int(getattr(args, 'neo_dh', 0) or 0):
        raise SystemExit('train_ad.py: DH-SNN layers are not supported here')
    set_random_seed(args.seed)
    t0 = time.time()
    da = data_args(args, fc)
    train_set, train_dl = data_provider(da, 'train')
    _, val_dl = data_provider(da, 'val')
    _, test_dl = data_provider(da, 'test')
    train_score_dl = DataLoader(train_set, batch_size=args.batch_size, shuffle=False, num_workers=fc.num_workers, drop_last=False)
    C = int(train_set.train.shape[1])
    args.print_info()
    model = Forecaster(LOAD_MODEL[args.model](args, True), args.embed_dim, args.seq_len, bias=args.bias,
                       seq_len=args.seq_len, head_dropout=fc.head_dropout).to(args.device)   # MODI 2026-12-08 head_dropout
    if model.kind not in ('dual', 'ssa'):                             # MODI 2026-12-03: + 'ssa' (Spikformer(DE))
        raise SystemExit(f'train_ad.py: dual-path models or Spikformer(DE) only (got {model.kind})')
    if model.kind != 'dual' and (fc.reliance or fc.past_aux_w != 0 or getattr(args, 'aux_past', 'none') != 'none' or fc.nsmt_aux_w != 0):
        raise SystemExit(f'train_ad.py: --reliance 1 and the accumulation aux need the Neocortex (dual-path models; got {model.kind})')
    functional.reset_net(model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'creating model >> number of parameters : {n_params}  tokens {model.num_patches}  T {model.T}'
          f'  T_h {getattr(model.inner, "T_h", model.T)}  channels {C}', flush=True)
    args.model_params, args.num_data_channels = n_params, C
    if fc.past_aux_w != 0 or getattr(args, 'aux_past', 'none') != 'none':
        if getattr(args, 'aux_past', 'none') != 'rand' or not (0. < fc.past_aux_w < 1.):
            raise SystemExit(f'--past_aux_w / --aux_past rand: together, 0 < w < 1 (got aux_past {getattr(args, "aux_past", "none")}, '
                             f'w {fc.past_aux_w})')
        model.aux_past = True
        print(f'accumulation aux on: w = {fc.past_aux_w}', flush=True)
    if fc.nsmt_aux_w != 0:                                             # MODI 2026-12-09: NSMT's own AD aux (see the docstring)
        if not (0. < fc.nsmt_aux_w < 1.) or fc.past_aux_w != 0 or getattr(args, 'aux_past', 'none') != 'none':
            raise SystemExit(f'--nsmt_aux_w: 0 < a < 1 and not with the accumulation aux (got a {fc.nsmt_aux_w}, past_aux_w {fc.past_aux_w}, '
                             f'aux_past {getattr(args, "aux_past", "none")})')
        if getattr(model.inner, 'weak_decoder', None) is None:
            raise SystemExit('--nsmt_aux_w: the model has no weak_decoder (built in training mode only)')
        model.aux = True
        print(f'NSMT aux on: a = {fc.nsmt_aux_w}, keep_ratio {args.keep_ratio}', flush=True)
    opt = make_adamw(model, args.lr, args.weight_decay, bool(int(getattr(args, 'wd_exclude_1d', 0))),
                     tau_lr=float(getattr(args, 'tau_lr', 0.) or 0.),
                     head_wd=getattr(args, 'head_wd', None))                     # MODI 2026-12-08 (head wd, as train_forecast.py)
    sched = get_scheduler(args.scheduler, opt, max_lr=args.lr, min_lr=min(1e-6, args.lr * 1e-2), max_epochs=args.epoch)
    if args.scheduler == 'cosine':
        sched.step(0)
    set_random_seed(args.seed)
    logger = EpochLog(args.save_log_path, kids=0)
    best, best_epoch, wait, epochs_run = float('inf'), -1, 0, 0
    ckpt = os.path.join(args.save_model_state_path, 'best+model.pt')
    for epoch in range(args.epoch):
        tr = train_epoch(model, train_dl, opt, args.device, w=fc.past_aux_w, ns=fc.nsmt_aux_w)
        va = evaluate(model, val_dl, args.device)
        if args.scheduler == 'reduce':
            sched.step(va['loss'])
        elif args.scheduler == 'cosine':
            sched.step(epoch + 1)
        else:
            sched.step()
        logger.write(epoch=epoch, lr=opt.param_groups[0]['lr'], train_result=tr, val_result={'loss': va['loss']})
        epochs_run = epoch + 1
        if va['loss'] < best:                                          # NSMT EarlyStopping with delta 0
            best, best_epoch, wait = va['loss'], epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
        print(f"epoch {epoch} (lr={opt.param_groups[0]['lr']:.3e}) train {tr['loss']:.6f}"
              + (f" (task {tr['task']:.6f} aux {tr['aux']:.6f})" if 'aux' in tr else '')
              + f" val MSE {va['loss']:.6f} (best {best:.6f} @ {best_epoch}) {time.time() - t0:.0f}s", flush=True)
        if not math.isfinite(va['loss']):
            raise SystemExit('non-finite validation loss')
        if wait >= fc.patience:
            print('Early stopping', flush=True)
            break
    args.best_epoch, args.best_val_loss, args.epochs_run = best_epoch, best, epochs_run
    args.save_arg(); logger.close()
    with open(os.path.join(args.save_log_path, 'best_epoch.txt'), 'w') as f:
        f.write(f'{best_epoch} {best:.6f} {epochs_run}\n')
    if fc.test_last:                                                   # MODI 2026-12-21 (qa21): rule (b), the weights at the stop
        torch.save(model.state_dict(), os.path.join(args.save_model_state_path, 'last+model.pt'))
        final_test(args, fc, model, train_score_dl, test_dl, os.path.join(args.save_log_path, 'last'), weights='last', reliance=0)
    model.load_state_dict(torch.load(ckpt, map_location=args.device))
    final_test(args, fc, model, train_score_dl, test_dl, args.save_log_path)
    print(f'done in {time.time() - t0:.0f}s')
    if torch.cuda.is_available():
        print(f'peak_mem_GB {torch.cuda.max_memory_allocated() / 2 ** 30:.2f}')


if __name__ == '__main__':
    main()
