import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter, summary
from torchvision import transforms
from torcheval.metrics import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision

# snn
from spikingjelly.clock_driven import functional

# timm
from timm.optim import create_optimizer_v2
from timm.models import create_model, load_checkpoint
from timm.utils import *
from timm.loss import LabelSmoothingCrossEntropy

import os

from utils import *
from config import *
from dataloader import create_loader

import model as model
from load_model import LOAD_MODEL

from test import test, evaluation
from layers import dh_layers                                           # MODI 2026-12-02 (DH-SNN masks after every optimizer step)

torch.jit.fuser("fuser0")
# nsmt_flif_v1: debugging switches off (they only synchronise kernels / check backward for NaN; the computation is
# the same -- check_cls.py c2 compares parameters after training steps with and without them). Opt back in with
# NSMT_DEBUG=1.
if os.environ.get('NSMT_DEBUG', '0') == '1':
    os.environ["CUDA_LAUNCH_BLOCKING"] = '1'
    torch.autograd.set_detect_anomaly(True)

def pre_training_one_epoch(model, data_loader:DataLoader, optimizer, train:bool, device:torch.device):
    
    if train:
        model.train()
        model.train_mode = 'pre_training'
    else:
        model.eval()

    epoch_mse = 0
    epoch_consol = 0
    for batch in data_loader:

        data = batch[0].float().to(device)
        label = batch[1].to(device)

        mse = model(data)

        loss = mse if hasattr(model, 'time_block') else mse
        
        if train:
            if isinstance(optimizer, tuple):
                optimizer[0].zero_grad()
                optimizer[1].zero_grad()
                loss.backward(retain_graph=True)
                optimizer[0].step()
                optimizer[1].step()
                
            else:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
        epoch_mse += mse.item()
        functional.reset_net(model)
        
    return {
            'mse' : epoch_mse/len(data_loader),
            }

def train_one_epoch(model, data_loader:DataLoader, criterion, optimizer, ratio:float, device:torch.device):
    
    model.train()
    model.train_mode = 'training'
    _dhl = dh_layers(model)                                            # MODI 2026-12-02: DH-SNN masks after every step (empty otherwise)

    epoch_totloss = 0
    epoch_mse = 0
    epoch_ce = 0
    _kdw = float(getattr(model, 'neo_kd_w', 0.) or 0.)                 # MODI 2026-12-11 (idea B); 0 (default): unchanged
    epoch_kd = 0.

    for batch in data_loader:
        data = batch[0].float().to(device)
        label = batch[1].long().squeeze(-1).to(device)

        output = model(data)
         
        if isinstance(output, tuple):
            out, x_data, x_time, org_x, rec_x = output
            mse = ((org_x - rec_x)**2).mean()
        else:
            out = output
            mse = torch.tensor([0]).to(device)
            
        ce = criterion(out, label)
        
        loss = ce * (1 - ratio) + mse * ratio  if hasattr(model, 'time_block') else ce
        if _kdw > 0:                                                   # MODI 2026-12-11 (idea B): + w * MSE(neo_kd_dec(Neocortex spikes),
            kd = model._kd_loss                                        # hippocampus output, detached); trains the decoder and the Neocortex
            model._kd_loss = None
            if kd is None or ratio != 0 or isinstance(optimizer, tuple):
                raise RuntimeError('neo_kd_w: needs the kd loss of this forward, --alpha 0 and one optimizer')
            loss = loss + _kdw * kd
            if epoch_kd == 0.:                                         # first batch of the epoch (epoch 0: the initial weights; the kd_w rule)
                print(f'kd first batch: task {ce.item():.6f} kd {kd.item():.6f} ratio {ce.item() / max(kd.item(), 1e-12):.6f}', flush=True)
            epoch_kd += kd.item()
        
        
        if isinstance(optimizer, tuple):
            optimizer[0].zero_grad()
            optimizer[1].zero_grad()
            ce.backward(retain_graph=True)
            mse.backward(retain_graph=True)
            optimizer[0].step()
            optimizer[1].step()
            for _m in _dhl:
                _m.apply_mask()
            
            epoch_mse += mse.item()
            epoch_ce += ce.item()
            
        else:
            optimizer.zero_grad()
            loss.backward()
            _gc = getattr(model, 'grad_clip', 0.0)
            if _gc and _gc > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=_gc)
            optimizer.step()
            for _m in _dhl:
                _m.apply_mask()
            epoch_ce += ce.item()
            if isinstance(output, tuple): 
                epoch_mse += mse.item()
            epoch_totloss += loss.item()

        functional.reset_net(model)

    if _kdw > 0:                                                       # MODI 2026-12-11 (idea B): + the mean kd loss (log column train_kd)
        return {'loss' : epoch_totloss/len(data_loader),
                'ce' : epoch_ce/len(data_loader),
                'mse' : (epoch_mse/len(data_loader)) if epoch_mse > 0 else 1.,
                'kd' : epoch_kd/len(data_loader),
                }
    if epoch_mse > 0:
        return {'loss' : epoch_totloss/len(data_loader),
                'ce' : epoch_ce/len(data_loader),
                'mse' : epoch_mse/len(data_loader),
                }

    else:
        return {'loss' : epoch_totloss/len(data_loader),
                'ce' : epoch_ce/len(data_loader),
                'mse' : 1.,}


def val_one_epoch(model, data_loader:DataLoader, criterion, num_classes:int, ratio:float, device:torch.device):
    
    model.eval()
    # model.train_mode = 'testing'
    epoch_ce = 0
    epoch_mse = 0
    epoch_totloss= 0

    tot_acc = MulticlassAccuracy().to(device)
    acc = MulticlassAccuracy(num_classes=num_classes, average=None).to(device)
    f1 = MulticlassF1Score(num_classes=num_classes, average="macro").to(device)
    pre = MulticlassPrecision(num_classes=num_classes, average='macro').to(device)
    _all_pred = []; _all_label = []                                   # R5: per-class F1 + confusion
    with torch.no_grad():
        for batch in data_loader:
            data = batch[0].float().to(device)
            label = batch[1].long().squeeze(-1).to(device)
            
            output = model(data)
         
            if isinstance(output, tuple):
                out, x_data, x_time, org_x, rec_x = output
                mse = ((org_x - rec_x)**2).mean()
                    
            else:
                out = output
                
            ce = criterion(out, label)

            epoch_ce += ce.item()
            if isinstance(output, tuple): epoch_mse += mse.item()
            
            loss = ce * (1 - ratio) + mse * ratio if isinstance(output, tuple) else ce
            epoch_totloss += loss.item()

            functional.reset_net(model)

            pred = get_pred(out)
            
            tot_acc.update(pred, label)
            acc.update(pred, label)
            f1.update(pred, label)
            pre.update(pred, label)
            _all_pred.append(pred.detach().cpu()); _all_label.append(label.detach().cpu())

    import numpy as _np
    from sklearn.metrics import f1_score as _f1, confusion_matrix as _cm
    _p = torch.cat(_all_pred).numpy(); _l = torch.cat(_all_label).numpy()
    _f1pc = _f1(_l, _p, average=None, labels=list(range(num_classes)), zero_division=0)
    print("[PERCLASS_F1] " + " ".join(f"{v:.4f}" for v in _f1pc))
    print("[CONFUSION] " + " | ".join(" ".join(map(str, row)) for row in _cm(_l, _p, labels=list(range(num_classes)))))
    return {
        'loss' : epoch_totloss/len(data_loader),
        'ce' : epoch_ce/len(data_loader), 
        'mse' : epoch_mse/len(data_loader) if epoch_mse > 0 else 0., 
        'tot_acc' : tot_acc.compute().item(),
        'acc' : acc.compute(), 
        'f1' : f1.compute().item(), 
        'pre' : pre.compute().item(),
            }
        

def _qa36_mark(args, stage, **kw):
    """MODI 2026-12-27 (qa36 / E38): log/qa36_run.json = the run's start and end records (mode, argv, times); --val_only 1 only."""
    import json, sys, time as _time
    p = os.path.join(args.save_log_path, 'qa36_run.json')
    d = json.load(open(p)) if os.path.exists(p) else {}
    if (stage == 'start') == bool(d):
        raise RuntimeError(f'qa36_run.json: {stage} record out of order ({p})')
    d[stage] = dict(mode='val_only', time=_time.strftime('%Y-%m-%dT%H:%M:%S%z'), **kw)
    with open(p + '.tmp', 'w') as f:
        json.dump(d, f, indent=1)
    os.replace(p + '.tmp', p)


def train(args:Config):

    # MODI 2026-12-27 (qa36 / E38): --val_only 1 = validation only (fold 0 of the training file); no test-file loader can be built,
    # evaluation() refuses, --test is refused, and the run folder must be new (one attempt per folder: the per-epoch csv and the
    # TensorBoard events are never appended to an earlier attempt's). 0 (default): unchanged.
    if int(getattr(args, 'val_only', 0) or 0):
        import sys as _sys
        import dataloader as _dlmod, test as _tmod
        if not getattr(args, 'mitbih_val', False) or getattr(args, 'test', False):
            raise ValueError('--val_only 1: needs --mitbih_val and refuses --test')
        _left = [p for p in (args.save_log_path, getattr(args, 'save_model_state_path', '')) if p and os.listdir(p)]
        if _left:
            raise RuntimeError(f'--val_only 1: the run folder is not new ({_left}); every attempt needs its own --log_dir')
        _dlmod.VAL_ONLY = True
        _tmod.VAL_ONLY = True
        _qa36_mark(args, 'start', argv=list(_sys.argv), epochs=int(args.epoch), seed=int(args.seed))
    # MODI 2026-12-27 (qa36) end
    # MODI 2026-12-28 (qa38 / E40): --test_last 1 = the full-training-file protocol without the per-epoch evaluation of the test file:
    # create_loader and evaluation() refuse the test file until the weights of the last epoch are saved. 0 (default): unchanged.
    _tl = int(getattr(args, 'test_last', 0) or 0)
    if _tl:
        import dataloader as _dlmod, test as _tmod
        if getattr(args, 'mitbih_val', False) or int(getattr(args, 'val_only', 0) or 0) or not getattr(args, 'test', False) or args.scheduler != 'cosine':
            raise ValueError('--test_last 1: the full training file (no --mitbih_val / --val_only), --test and the cosine schedule only')
        _dlmod.VAL_ONLY = True
        _tmod.VAL_ONLY = True
    # MODI 2026-12-28 (qa38) end

    logger = EpochLog(args.save_log_path, kids=0)
    early_stopping_pre = EarlyStopping(verbose=True)
    early_stopping_fine = EarlyStopping(verbose=True)
    
    # MODI 2026-11-01 --mitbih_val: fold 0 of create_loader's stratified 5-fold split (random_state 42) of the training file is the
    # validation set (80 / 20); the per-epoch "val" columns then refer to it, and evaluation() still tests the test file at the end
    loader, class_num_samples = create_loader(train=True, batch_size=args.batch_size, num_classes=args.num_classes, data_root=args.root_path+'/5class_mitbih_train_7_187.csv', train_val_ratio=[4, 1] if getattr(args, 'mitbih_val', False) else None, data_window_size=187, sampling='None', num_workers=args.num_workers)

    if isinstance(loader, tuple):
        train_loader = loader[0]
        val_loader = loader[1]
        
    elif _tl:                                                          # MODI 2026-12-28 (qa38): the test file stays closed during training
        train_loader, val_loader = loader, None
    else:
        train_loader = loader
        val_loader, _ = create_loader(train=False, batch_size=args.batch_size, num_classes=args.num_classes, data_root=args.root_path+'/5class_mitbih_test_3_187.csv', data_window_size=187, num_workers=args.num_workers)


    model = LOAD_MODEL[args.model](args, True)
    model.grad_clip = getattr(args, 'grad_clip', 0.0)   # P2: gradient clipping for recurrent BPTT stability
    
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"creating model >> number of parameters : {n_params}")
    setattr(args, "model_params", n_params)
    
    model = model.to(args.device)
    functional.reset_net(model)
    # # time_block = time_block.to(args.device)
    
    cal_weights = get_class_weights(class_num_samples=class_num_samples)

    criterion = nn.CrossEntropyLoss(weight=cal_weights).to(args.device)
    test_criterion = nn.CrossEntropyLoss().to(args.device)
    if int(getattr(args, 'val_per_epoch', 1)) != 1:                    # MODI 2026-11-20: ETT (train_forecast.py) only
        raise NotImplementedError('--val_per_epoch: train_forecast.py only')
    # MODI 2026-12-23 (qa27 M_cal): --neo_mcal 1 sets the fixed Neocortex input gains from training batches only (mcal.calibrate: the
    # model state, RNG states and modes are put back apart from the gains; log/mcal_calib.json) before the optimizer exists, and logs
    # per-epoch statistics of the training forwards (log/mcal_train.csv, hooks only); after the weights are saved, log/mcal_run.json
    # (hashes). 0 (default): nothing runs.
    _mcal_probe = None
    if int(getattr(args, 'neo_mcal', 0) or 0):
        import mcal as _mcal
        _mcal.calibrate(model, train_loader.dataset, criterion, args.alpha, args.save_log_path, args=args)
        _mcal_probe = _mcal.TrainProbe(model)
    # MODI 2026-12-23 (qa27 M_cal) end
    optimizer1 = make_adamw(model, args.lr, args.weight_decay, bool(int(getattr(args, 'wd_exclude_1d', 0))),   # MODI 2026-11-20
                            tau_lr=float(getattr(args, 'tau_lr', 0.) or 0.),
                            dh_lr=float(getattr(args, 'dh_lr', 0.) or 0.),                                   # MODI 2026-12-02
                            head_wd=getattr(args, 'head_wd', None),   # MODI 2026-12-10: classification head (head.weight); None = unchanged
                            kd_wd=(float(args.neo_kd_wd) if float(getattr(args, 'neo_kd_w', 0.) or 0.) > 0 else None))   # MODI 2026-12-11 (idea B)

    _wu = float(getattr(args, 'lr_warmup', -1.0))                      # MODI 2026-11-23 (hyperparameter range 2): < 0 = unchanged
    if _wu >= 0 and (args.scheduler != 'cosine' or _wu != int(_wu) or _wu >= args.epoch):
        raise ValueError('--lr_warmup: the cosine schedule only, a whole number of epochs below --epoch')
    scheduler1 = get_scheduler(args.scheduler, optimizer1, max_lr=args.max_lr, min_lr=min(1e-6, args.lr * 1e-2), max_epochs=args.epoch,
                               warmup_epochs=None if _wu < 0 else int(_wu))
    if args.scheduler == 'cosine' : scheduler1.step(0)
    
    for epoch in range(args.epoch):
        
        set_random_seed(args.seed)
        
        train_result = train_one_epoch(model, train_loader, criterion, optimizer1, args.alpha, args.device) 
        if _mcal_probe is not None:                                    # MODI 2026-12-23 (qa27 M_cal): this epoch's training forwards
            _mcal_probe.end_epoch(epoch, args.save_log_path)
        val_result = {} if _tl else val_one_epoch(model, val_loader, test_criterion, args.num_classes, args.alpha, args.device)   # MODI 2026-12-28 (qa38): {} = no val columns
        
        if args.scheduler == 'reduce':
            scheduler1.step(val_result['loss'])
        elif args.scheduler == 'cosine':
            scheduler1.step(epoch+1)
        else:
            scheduler1.step()
        
        logger.write(epoch=epoch, lr=optimizer1.param_groups[0]['lr'], train_result=train_result, val_result=val_result)
        print(f"Current log saved to `{args.save_log_path}`")
        
        if args.scheduler == 'reduce':
            early_stopping_fine(val_result['ce'], model, None)
            
            if early_stopping_fine.early_stop:
                print("Early stopping")
                break
        
    if _mcal_probe is not None:                                        # MODI 2026-12-23 (qa27 M_cal): hooks off before saving / testing
        _mcal_probe.close()
    best_model = model.state_dict() # inference mode
    
    torch.save(best_model, args.save_model_state_path + f"/best+model.pt")
    print(f"Model saved to `{args.save_model_state_path}`")
    if _mcal_probe is not None:                                        # MODI 2026-12-23 (qa27 M_cal): hashes of this run (mcal_run.json)
        _mcal.finish(model, args.save_log_path, args.save_model_state_path + "/best+model.pt")

                
    # final arguments save
    args.save_arg()
    logger.close()
    if int(getattr(args, 'val_only', 0) or 0):                        # MODI 2026-12-27 (qa36): the end record (after the weights)
        _qa36_mark(args, 'end', epochs_run=int(epoch) + 1, weights=os.path.join(args.save_model_state_path, 'best+model.pt'))
    
    if _tl:                                                            # MODI 2026-12-28 (qa38): the weights are saved; the final evaluation may read the test file
        _dlmod.VAL_ONLY = False
        _tmod.VAL_ONLY = False
        print('test_last: weights of the last epoch saved, final evaluation on the test file')
    if args.test:
        
        last_epoch = args.epoch - 1
        last_saved_epoch = args.saved_epoch[-1]
        
        if last_saved_epoch == last_epoch:
            evaluation(args=args, model=model)
            
        else:
            evaluation(args=args, model=model)
    
if __name__ == '__main__' : 
    
    
    config = parse_arguments()
    args = Config()
    
    args.set_args(config)
    set_random_seed(args.seed) # 42
    args.print_info()

    train(args)