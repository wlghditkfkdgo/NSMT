"""MODI 2026-11-30: functional test of --neo_bidir_merge / --neo_learn_tau on the MIT-BIH rd_*_memd model (one GPU, no training; a real
test batch of 8). Checks: folder tags; full-width bidirectional = every unidirectional tensor identical at init and the same global RNG
after construction (half: differs by design); only time_block_bd / encoding_neo_bdlif / merge modules added; finite outputs; gradients reach
the reverse direction and the gate; gate at init = mean exactly; the D-wide embedding neuron is channel-independent (half); learnable tau:
Neocortex neurons only, initial tau = the fixed values, output equal to the fixed model at init, no weight decay, wdx 0 refused, every tau
gets a gradient; refused combinations. usage (classification folder, snn_recall env): python check_bdlt_model.py"""
import os, sys, copy
C = os.path.dirname(os.path.abspath(__file__))
R = os.path.dirname(os.path.dirname(C))
os.chdir(C); sys.path.insert(0, C)
import torch
from config import Config, parse_arguments, set_random_seed
from load_model import LOAD_MODEL
from dataloader import create_loader
from spikingjelly.clock_driven import functional

import tempfile
SCR = tempfile.mkdtemp(prefix='bdlt_model_')            # run folders of the test models (not in the repository)
FAILS = []
def ok(name, cond, info=''):
    print(('PASS' if cond else 'FAIL'), name, info, flush=True)
    if not cond: FAILS.append(name)

def build(neuron, extra, seed=42):
    nf = {'lif': ['--neo_neuron', 'lif', '--neo_where', 'both'],
          'pop_lif': ['--neo_neuron', 'pop_lif', '--neo_where', 'both', '--pop_soma_init', '0.5']}[neuron]
    argv = ['train.py', '--model', 'myModel', '--seed', str(seed), '--log_dir', os.path.join(SCR, 'bdlt_unit_log'), '--gating', 'attn', '--attn', 'SSA',
            '-s', '--test', '--print_epoch', '1', '-nd', '0', '-e', '1', '--warm_up_epoch', '0', '--num_channels', '1', '-bs', '8', '-lr', '0.01',
            '--max_lr', '0.005', '-emb', '384', '-nh', '8', '--mlp_ratios', '1', '--layers', '1', '--keep_ratio', '0.15', '--time_layers', '2',
            '--alpha', '0', '--patch_size', '32', '--no-bias', '--scheduler', 'cosine', '--data', 'UEA', '--data_path', 'ECG', '--seq_len', '187',
            '--root_path', os.path.join(R, 'nsmt_base/classification/ECG/data'), '--model', 'myModel'] + nf + \
           ['--hippo_T', '4', '--hippo_xattn', '--hippo_xattn_mode', 'query', '--neo_grad', '1.0', '--neo_res', 'ms', '--neuron_all', 'lif',
            '--neo_readout', 'memd', '--ssa_pe', '0', '--wd_exclude_1d', '1', '--tag', 'unit'] + extra
    sys.argv = argv
    cfg = parse_arguments(); args = Config(); args.set_args(cfg); set_random_seed(args.seed)
    m = LOAD_MODEL[args.model](args, True)
    rng = torch.get_rng_state().clone()
    return args, m.cuda(), rng

loader, _ = create_loader(train=False, batch_size=8, num_classes=5, data_root=os.path.join(R, 'nsmt_base/classification/ECG/data/5class_mitbih_test_3_187.csv'),
                          data_window_size=187, num_workers=0)
x = next(iter(loader))[0].float().cuda()

def run(m):
    functional.reset_net(m); m.train()                   # training mode: BN batch statistics (eval at init has silent keys)
    with torch.no_grad():
        o = m(x)
    q = m.data_block[0].ssa                               # also the query input of the first hippocampus block
    return o

for neuron in ('pop_lif', 'lif'):
    a0, m0, r0 = build(neuron, [])
    sd0 = {k: v.clone() for k, v in m0.state_dict().items()}   # before any forward (training mode updates BN running stats)
    o0 = run(m0)
    z0 = o0[0] if isinstance(o0, tuple) else o0
    n0 = sum(p.numel() for p in m0.parameters())
    outs = {}
    for mode in ('mean', 'sum', 'bnsum', 'half', 'gate'):
        a, m, r = build(neuron, ['--neo_bidir_merge', mode])
        ok(f'{neuron} {mode}: folder tag _bd{mode}', f'_bd{mode}' in a.save_log_path, a.save_log_path[-80:])
        ok(f'{neuron} {mode}: global RNG after construction = unidirectional (half: differs by design)', torch.equal(r, r0) != (mode == 'half'))
        sd = m.state_dict()
        if mode != 'half':
            same = all(torch.equal(sd[k], v) for k, v in sd0.items())
            ok(f'{neuron} {mode}: every unidirectional tensor identical at init', same and set(sd0) <= set(sd))
            extra_keys = sorted(k.split('.')[0] for k in set(sd) - set(sd0))
            ok(f'{neuron} {mode}: new modules only time_block_bd / encoding_neo_bdlif / merge', set(extra_keys) <= {'time_block_bd', 'encoding_neo_bdlif', 'neo_bd_bn_f', 'neo_bd_bn_b', 'neo_bd_gate'}, str(sorted(set(extra_keys))))
        o = run(m)
        z = o[0] if isinstance(o, tuple) else o
        outs[mode] = z
        xn = o[2] if isinstance(o, tuple) else None              # x_neo (the query input) from _training
        xn0 = o0[2] if isinstance(o0, tuple) else None
        if xn is not None:
            print(f'   query input max |bidir - uni| {float((xn - xn0).abs().max()):.3e}, logits max |diff| {float((z - z0).abs().max()):.3e}')
        ok(f'{neuron} {mode}: output finite, shape {tuple(z.shape)}', torch.isfinite(z).all().item() and z.shape == z0.shape)
        n = sum(p.numel() for p in m.parameters())
        print(f'   params {n} vs uni {n0} ({n / n0:.3f}x)')
        # training-mode forward + backward reaches the reverse direction
        functional.reset_net(m); m.train()
        out = m(x)
        loss = (out[0] if isinstance(out, tuple) else out).sum()
        loss.backward()
        g = [p.grad for nm, p in m.named_parameters() if nm.startswith('time_block_bd.') and p.grad is not None]
        ok(f'{neuron} {mode}: gradient reaches time_block_bd', len(g) > 0 and any(float(t.abs().sum()) > 0 for t in g))
        if mode == 'gate':
            ok(f'{neuron} gate: gate parameters get a gradient', m.neo_bd_gate.grad is not None and float(m.neo_bd_gate.grad.abs().sum()) > 0)
    ok(f'{neuron}: gate at init = mean exactly', torch.equal(outs['gate'], outs['mean']))
    ok(f'{neuron}: mean differs from unidirectional', not torch.equal(outs['mean'], z0))
    # half: one D-wide neuron on mixed channels = two D/2 neurons
    a, m, r = build(neuron, ['--neo_bidir_merge', 'half'])
    nrn = m.encoding_neo.emb_lif
    cur = torch.randn(11, 4, 384, 1, device='cuda')
    with torch.no_grad():
        full = nrn(cur)
        lo = nrn.neuron.__class__  # same class, size check via slicing: run the D-wide neuron on a permuted channel order
        perm = torch.randperm(384, device='cuda')
        full_p = nrn(cur[:, :, perm])
    ok(f'{neuron} half: embedding neuron channel-independent (permuted channels give permuted spikes)', torch.equal(full[:, :, perm], full_p))
    # learnable tau
    a, m, r = build(neuron, ['--neo_learn_tau', '1'])
    ok(f'{neuron} ltau: folder tag _ltau', '_ltau' in a.save_log_path)
    ok(f'{neuron} ltau: global RNG after construction = fixed-tau model', torch.equal(r, r0))
    rho = {k: v for k, v in m.named_parameters() if k.endswith(('tau_rho', 'tau_s_rho'))}
    print('   tau params:', {k: tuple(v.shape) for k, v in rho.items()})
    hippo = [k for k in rho if not k.startswith(('encoding_neo', 'time_block'))]
    ok(f'{neuron} ltau: only Neocortex neurons learn tau', len(rho) > 0 and not hippo, str(hippo[:3]))
    nl = 2 if neuron == 'lif' else 4
    ok(f'{neuron} ltau: {1 + 2} neurons x ({"tau" if neuron == "lif" else "tau + tau_s"})', len(rho) == 3 * (1 if neuron == 'lif' else 2), str(len(rho)))
    for k, v in rho.items():
        t = 1 + torch.exp(v.detach())
        want = torch.tensor([2.] if neuron == 'lif' or 'tau_s' in k else [4., 8., 16., 32.], device=t.device)
        ok(f'{neuron} ltau: {k} initial tau = fixed values', torch.allclose(t, want.expand_as(t) if t.ndim == 1 else want.reshape(1, -1).expand_as(t), rtol=1e-6))
    o = run(m); z = o[0] if isinstance(o, tuple) else o
    print(f'   ltau vs fixed max |diff| at init (train-mode forward): logits {float((z - z0).abs().max()):.3e}, query input {float((o[2] - o0[2]).abs().max()):.3e}')
    ok(f'{neuron} ltau: output close to fixed at init', torch.allclose(z, z0, atol=1e-3))
    from utils import make_adamw
    opt = make_adamw(m, 0.01, 1e-4, True)
    nd = {id(p) for g in opt.param_groups if g['weight_decay'] == 0 for p in g['params']}
    ok(f'{neuron} ltau: tau parameters without weight decay', all(id(p) in nd for p in rho.values()))
    try:
        make_adamw(m, 0.01, 1e-4, False); ok(f'{neuron} ltau: wdx 0 refused', False)
    except ValueError:
        ok(f'{neuron} ltau: wdx 0 refused', True)
    functional.reset_net(m); m.train(); out = m(x); (out[0] if isinstance(out, tuple) else out).sum().backward()
    ok(f'{neuron} ltau: every tau parameter gets a gradient', all(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in rho.values()))
# refused combinations
for extra in (['--neo_bidir_merge', 'mean', '--neo_memoryless'], ['--neo_bidir_merge', 'mean', '--neo_shuffle']):
    try:
        build('pop_lif', extra); ok(f'refused {extra}', False)
    except (NotImplementedError, ValueError) as e:
        ok(f'refused {extra}', True, str(e)[:60])
print('ALL PASS' if not FAILS else f'FAILED {FAILS}')
