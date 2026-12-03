"""MODI 2026-12-02 (S3 low-rank head): build checks, no training.
  b1  default path unchanged: for pop LIF (나) (rd_pop_lif_memd flags) and Spikformer(DE) (spkall_lif flags) at patch 8 on ETTh2 H96 / H720,
      the Forecaster built with this folder's forecast_wrap / config equals the one built with the reference copies (--ref folder: the
      committed forecast_wrap.py / config.py): same state_dict keys, tensors and RNG state after the build, same output on a fixed batch
  b2  lowrank: head_in [r, N*D] and head [H, r], no bias; output = f @ (W_head W_in)^T (a rank-r linear map of the flat-head input);
      parameter count = flat - N*D*H + N*D*r + r*H; rank of W_head W_in <= r
  b3  config: --fc_head lowrank --fc_head_dim r parses; the run folder name gains _fhlowrankd<r>; flat / mean names unchanged
  b4  refusals: lowrank with head_dim 0; head_dropout with lowrank
  b5  optimizer (make_adamw, wd_exclude_1d 1): both lowrank weights in the weight-decay group
usage (classification folder): python check_lowrank_build.py --ref <folder with the reference forecast_wrap.py and config.py>
"""
import argparse
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
N_OK = [0]
BASE = ['-s', '-nd', '0', '--gating', 'attn', '--no-bias', '--scheduler', 'reduce', '-e', '1', '--warm_up_epoch', '0', '--layers', '1',
        '--tau', '2.0', '--weight_decay', '0.06', '--seq_len', '96', '--patch_size', '8', '-emb', '64', '-nh', '8', '--mlp_ratios', '0.5',
        '--time_layers', '1', '-lr', '0.0005', '-bs', '64', '--ssa_pe', '0', '--wd_exclude_1d', '1', '--val_per_epoch', '4', '--data', 'ETTh2']
MODELS = {'pop': ['--model', 'myModel', '--neo_neuron', 'pop_lif', '--neo_where', 'both', '--pop_soma_init', '0.5', '--hippo_T', '4',
                  '--hippo_xattn', '--hippo_xattn_mode', 'query', '--neo_grad', '1.0', '--neo_res', 'ms', '--neuron_all', 'lif', '--neo_readout', 'memd'],
          'sf': ['--model', 'myModel', '--hippo_ssa', '--hippo_T', '4', '--neuron_all', 'lif']}


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def args_for(cfgmod, extra, logdir):
    sys.argv = ['x', '--log_dir', logdir, '--seed', '42'] + BASE + extra + ['--tag', 'chk', 'seed42']
    a = cfgmod.Config(); a.set_args(cfgmod.parse_arguments())
    a.num_classes, a.num_channels = 1, 1
    return a


def build(fwmod, a, H, **kw):
    from load_model import LOAD_MODEL
    torch.manual_seed(0)
    m = fwmod.Forecaster(LOAD_MODEL[a.model](a, True), a.embed_dim, H, bias=a.bias, seq_len=a.seq_len, **kw)
    return m.cuda(), torch.get_rng_state()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', required=True)
    ap.add_argument('--logdir', default=os.path.join(os.environ.get('TMPDIR', '/tmp'), 'chk_lowrank'))
    a0 = ap.parse_args()
    os.chdir(HERE)
    import config as CN
    import forecast_wrap as FN
    CR = load(os.path.join(a0.ref, 'config.py'), 'config_ref')
    FR = load(os.path.join(a0.ref, 'forecast_wrap.py'), 'forecast_wrap_ref')
    from spikingjelly.clock_driven import functional
    x = torch.randn(4, 96, 7, generator=torch.Generator().manual_seed(1)).cuda()
    for mk, mf in MODELS.items():
        for H in (96, 720):
            an = args_for(CN, mf, a0.logdir); ar = args_for(CR, mf, a0.logdir)
            mn, rn = build(FN, an, H); mr, rr = build(FR, ar, H)
            sn, sr = mn.state_dict(), mr.state_dict()
            ok(f'b1 {mk} H{H}: same keys ({len(sn)}), tensors, RNG state', list(sn) == list(sr) and all(torch.equal(sn[k], sr[k]) for k in sn)
               and torch.equal(rn, rr))
            mn.eval(); mr.eval(); mn.train_mode = mr.train_mode = 'testing'
            with torch.no_grad():
                yn = mn(x); functional.reset_net(mn); yr = mr(x); functional.reset_net(mr)
            ok(f'b1 {mk} H{H}: same output on a fixed batch', torch.equal(yn, yr))
            ok(f'b3 {mk}: flat folder name unchanged', os.path.basename(an.save_result_path) == os.path.basename(ar.save_result_path))
            flat = sum(p.numel() for p in mn.parameters())
            ND = mn.num_patches * an.embed_dim
            for r in (16, 64):
                al = args_for(CN, mf + ['--fc_head', 'lowrank', '--fc_head_dim', str(r)], a0.logdir)
                ok(f'b3 {mk} r{r}: folder gains _fhlowrankd{r}', f'_fhlowrankd{r}' in os.path.basename(al.save_result_path)
                   and os.path.basename(al.save_result_path).replace(f'_fhlowrankd{r}', '') == os.path.basename(an.save_result_path))
                ml, _ = build(FN, al, H, head_kind=al.fc_head, head_dim=al.fc_head_dim)
                ok(f'b2 {mk} H{H} r{r}: head_in {tuple(ml.head_in.weight.shape)} head {tuple(ml.head.weight.shape)}, no bias',
                   tuple(ml.head_in.weight.shape) == (r, ND) and tuple(ml.head.weight.shape) == (H, r) and ml.head_in.bias is None and ml.head.bias is None)
                npar = sum(p.numel() for p in ml.parameters())
                ok(f'b2 {mk} H{H} r{r}: parameters {npar} = flat {flat} - {ND * H} + {ND * r + r * H}', npar == flat - ND * H + ND * r + r * H)
                ml.eval(); ml.train_mode = 'testing'
                with torch.no_grad():
                    y = ml(x); functional.reset_net(ml)
                    B, L, C = x.shape
                    mu = x.mean(1, keepdim=True); xc = x - mu
                    sd = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5)
                    z = (xc / sd).permute(0, 2, 1).reshape(B * C, 1, L)
                    f = ml.features(z).reshape(B * C, -1); functional.reset_net(ml)
                    Wp = ml.head.weight @ ml.head_in.weight
                    y2 = (f @ Wp.T).reshape(B, C, H).permute(0, 2, 1) * sd + mu
                ok(f'b2 {mk} H{H} r{r}: output = rank-r linear map of the flat-head input (max diff {float((y - y2).abs().max()):.2e})',
                   torch.allclose(y, y2, atol=1e-5) and int(torch.linalg.matrix_rank(ml.head.weight.double() @ ml.head_in.weight.double())) <= r)
                from utils import make_adamw
                opt = make_adamw(ml, 5e-4, 0.06, True)
                dec = {id(p) for g in opt.param_groups if g['weight_decay'] > 0 for p in g['params']}
                ok(f'b5 {mk} r{r}: head_in and head weights in the weight-decay group', id(ml.head_in.weight) in dec and id(ml.head.weight) in dec)
    from load_model import LOAD_MODEL
    an = args_for(CN, MODELS['pop'], a0.logdir)
    for kw, name in ((dict(head_kind='lowrank', head_dim=0), 'head_dim 0'), (dict(head_kind='lowrank', head_dim=16, head_dropout=0.1), 'head_dropout')):
        try:
            FN.Forecaster(LOAD_MODEL[an.model](an, True), an.embed_dim, 96, bias=an.bias, seq_len=96, **kw)
            refused = False
        except (ValueError, NotImplementedError):
            refused = True
        ok(f'b4 lowrank refuses {name}', refused)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
