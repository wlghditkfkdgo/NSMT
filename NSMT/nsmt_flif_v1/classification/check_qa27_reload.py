"""MODI 2026-12-23 (qa27 M_cal; Codex plan audit BE P2-7): checkpoint reconstruction in a separate process, nothing trained.
  r1  a finished M_cal run folder (here the 1-epoch scratch smoke; a registered run is read the same way): config.pt read as the test
      code reads it (config.Config.load_args), the model rebuilt by load_model.load_mymodel(args, train=False) (timm create_model with
      the checkpoint path = strict load_checkpoint); the rebuilt state = best+model.pt, every tensor; its gains = mcal_calib.json gains
      = mcal_run.json gains; the weight file sha256 and the state hash (mcal.state_sha256) = mcal_run.json
  r2  the rebuilt model on the full test file reproduces the run's log/confusion_matrix.csv exactly (the scratch smoke only: its numbers
      are not used for anything); logits finite and not all zero
  r3  a training-mode forward of the rebuilt model stops (no mcal.calibrate in this process: layers.NeoNeuron guard)
  r4  strict loading through the same path: the M_cal checkpoint into an M model fails (unexpected gain keys); the stored M0 seed 42
      checkpoint (read only) into an M_cal model fails (missing gain keys); the M_cal checkpoint with one gain removed fails; the stored
      M0 checkpoint loads strictly into the new code's M model (from its own stored config.pt), eval logits on the first 64 test samples
      finite and non-zero (tiny subset, no metric computed); a checkpoint with one gain changed loads, and its gains then differ from
      mcal_calib.json (the judge compares them)
usage (classification folder, one free GPU): CUDA_VISIBLE_DEVICES=<k> python -B check_qa27_reload.py --run <M_cal run folder>
       --stored-m0 <stored M0 run folder> --data <MIT-BIH csv dir> --tmp <existing scratch parent>
  (a new folder qa27reload.XXXXXX is made under --tmp and printed; nothing existing is deleted or written)
"""
import argparse
import copy
import json
import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FAIL = []


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--stored-m0', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    import config as CF
    import load_model as LM
    import mcal
    from dataloader import create_loader
    from utils import get_pred
    if not os.path.isdir(a.tmp):
        raise SystemExit(f'--tmp {a.tmp}: an existing scratch parent')
    T = tempfile.mkdtemp(prefix='qa27reload.', dir=os.path.realpath(a.tmp))
    print(f'scratch: {T}', flush=True)
    cli = types.SimpleNamespace(test=True, only_path_test=False, saved_epoch=[0], num_device=0)

    def args_of(folder, data=a.data):
        c = CF.Config()
        c.load_args(folder, cli)
        c.root_path = data
        return c

    def build(args, folder):
        """load_mymodel(train=False) with the checkpoint read from <folder>/model_state/best+model.pt"""
        args = copy.copy(args)
        args.save_result_path = folder
        return LM.load_mymodel(args, train=False)

    def fails(args, folder):
        try:
            build(args, folder)
            return False, ''
        except RuntimeError as e:
            return True, str(e).splitlines()[0][:160]

    def tmp_ckpt(name, sd):
        d = os.path.join(T, name)
        os.makedirs(os.path.join(d, 'model_state'))
        torch.save(sd, os.path.join(d, 'model_state', 'best+model.pt'))
        return d

    run = os.path.realpath(a.run)
    A = args_of(run)
    ok('r1 config.pt: neo_mcal 1, neo_memoryless', int(getattr(A, 'neo_mcal', 0)) == 1 and getattr(A, 'neo_memoryless', False) is True)
    model = build(A, run)
    sd_file = torch.load(os.path.join(run, 'model_state', 'best+model.pt'), map_location='cpu')
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ok('r1 rebuilt state = best+model.pt (every tensor, same keys and order)', list(sd) == list(sd_file)
       and all(v.dtype == sd_file[k].dtype and torch.equal(v, sd_file[k]) for k, v in sd.items()), f'{len(sd)} tensors')
    jc = json.load(open(os.path.join(run, 'log', 'mcal_calib.json')))
    jr = json.load(open(os.path.join(run, 'log', 'mcal_run.json')))
    gains = {n: float(site._buffers['cal_gain']) for n, site in model.mcal_sites()}
    ok('r1 rebuilt gains = mcal_calib.json gains = mcal_run.json gains (float32 0-dim buffers)', gains == jc['gains'] == jr['gains']
       and all(site._buffers['cal_gain'].dtype == torch.float32 and site._buffers['cal_gain'].dim() == 0 for _, site in model.mcal_sites()),
       str(gains))
    ok('r1 weight file sha256 and state hash = mcal_run.json', mcal.file_sha256(os.path.join(run, 'model_state', 'best+model.pt'))
       == jr['weights_file_sha256'] and mcal.state_sha256(sd_file) == jr['final_state_sha256'] == mcal.state_sha256(sd))
    # r2
    loader, _ = create_loader(train=False, num_classes=A.num_classes, batch_size=A.batch_size,
                              data_root=a.data + '/5class_mitbih_test_3_187.csv', data_window_size=187, num_workers=0)
    model.eval()
    model.train_mode = 'testing'
    conf = torch.zeros(A.num_classes, A.num_classes, dtype=torch.long)
    fin, nz = True, False
    with torch.no_grad():
        functional.reset_net(model)
        for b in loader:
            x = b[0].float().to(A.device)
            y = b[1].long().squeeze(-1).to(A.device)
            out = model(x)
            out = out[0] if isinstance(out, tuple) else out
            fin = fin and bool(torch.isfinite(out).all())
            nz = nz or bool((out != 0).any())
            functional.reset_net(model)
            p = get_pred(out)
            conf += torch.bincount((y * A.num_classes + p).cpu(), minlength=A.num_classes ** 2).reshape(A.num_classes, A.num_classes)
    rows = [l.strip().split(',') for l in open(os.path.join(run, 'log', 'confusion_matrix.csv')) if l.strip()]
    saved = np.array([[int(v) for v in r[1:]] for r in rows[1:]])
    ok('r2 rebuilt model, full test file: confusion matrix = log/confusion_matrix.csv exactly; logits finite, not all zero',
       np.array_equal(saved, conf.numpy()) and fin and nz, f'n {int(conf.sum())}')
    # r3
    model.train()
    try:
        with torch.no_grad():
            functional.reset_net(model)
            model(x[:8])
        r3 = ''
    except RuntimeError as e:
        r3 = str(e)
    ok('r3 rebuilt model: a training-mode forward stops (no calibrate in this process)', r3.startswith('neo_mcal: training-mode forward before'), r3[:120])
    # r4
    sm = os.path.realpath(a.stored_m0)
    AM = args_of(sm)
    ok('r4 stored M0 config: neo_memoryless, no neo_mcal', getattr(AM, 'neo_memoryless', False) is True and int(getattr(AM, 'neo_mcal', 0) or 0) == 0)
    sdm = torch.load(os.path.join(sm, 'model_state', 'best+model.pt'), map_location='cpu')
    f1, m1 = fails(AM, tmp_ckpt('mcal_into_m', sd_file))
    ok('r4 the M_cal checkpoint into an M model: strict load fails', f1, m1)
    f2, m2 = fails(A, tmp_ckpt('m_into_mcal', sdm))
    ok('r4 the stored M0 checkpoint into an M_cal model: strict load fails', f2, m2)
    miss = {k: v for k, v in sd_file.items() if k != 'time_block.Mem.1.lif.cal_gain'}
    f3, m3 = fails(A, tmp_ckpt('mcal_minus_gain', miss))
    ok('r4 the M_cal checkpoint without one gain: strict load fails', f3, m3)
    mm = build(AM, sm)
    smm = mm.state_dict()
    mm.eval()
    mm.train_mode = 'testing'
    xb = next(iter(loader))[0][:64].float().to(AM.device)
    with torch.no_grad():
        functional.reset_net(mm)
        lo = mm(xb)
        lo = lo[0] if isinstance(lo, tuple) else lo
    ok('r4 the stored M0 checkpoint loads strictly into the new M model (every tensor equal); eval logits on 64 test samples finite, '
       'non-zero', list(smm) == list(sdm) and all(torch.equal(smm[k].cpu(), sdm[k]) for k in sdm) and bool(torch.isfinite(lo).all())
       and bool((lo != 0).any()) and not any(k.endswith('cal_gain') for k in smm), f'{len(sdm)} tensors')
    bad = dict(sd_file)
    bad['encoding_neo.emb_lif.cal_gain'] = bad['encoding_neo.emb_lif.cal_gain'] * 1.5
    mb = build(A, tmp_ckpt('mcal_gain_changed', bad))
    gb = {n: float(site._buffers['cal_gain']) for n, site in mb.mcal_sites()}
    ok('r4 a checkpoint with one gain changed loads, and its gains differ from mcal_calib.json', gb != jc['gains'] and gb['L0'] == jc['gains']['L0'],
       str(gb))
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
