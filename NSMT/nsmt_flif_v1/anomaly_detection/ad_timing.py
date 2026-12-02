"""MODI 2026-12-02 (AD batch, cost check; no result files): time of 10 training steps and 5 evaluation batches of pop LIF (나) in the
channel-independent AD layout (random data), per dataset setting of scripts/run_ad_dual.sh; per-epoch estimates from the TSLib window
counts (SMD estimate of the test pass assumed step 1 by mistake: the SMD loader uses step 100, so its test pass is ~100x shorter).
usage (anomaly_detection folder): python ad_timing.py <SMD | MSL | SMAP | PSM> [acc]
"""
import sys, time, os
C_DIR = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification'
sys.path.insert(0, C_DIR); os.chdir(C_DIR)
import torch
SET = {'SMD': ('8', '32', '4', '2', '0.0005', '128', 38), 'MSL': ('12', '64', '4', '4', '0.0005', '128', 55),
       'SMAP': ('8', '128', '2', '2', '0.0005', '64', 25), 'PSM': ('16', '64', '4', '4', '0.0001', '256', 25)}
ds = sys.argv[1]; acc = len(sys.argv) > 2 and sys.argv[2] == 'acc'
P, E, M, TL, LR, BS, C = SET[ds]
sys.argv = ['x', '--log_dir', os.path.join(os.environ.get('TMPDIR', '/tmp'), 'ad_timing_log'),
            '--seed', '42', '-s', '-nd', '0', '--gating', 'attn', '--no-bias', '--scheduler', 'reduce', '-e', '1', '--warm_up_epoch', '0',
            '--layers', '1', '--tau', '2.0', '--weight_decay', '0.06', '--seq_len', '100', '--patch_size', P, '-emb', E, '-nh', '8',
            '--mlp_ratios', M, '--time_layers', TL, '-lr', LR, '-bs', BS,
            '--model', 'myModel', '--neo_neuron', 'pop_lif', '--neo_where', 'both', '--pop_soma_init', '0.5', '--hippo_T', '4', '--hippo_xattn',
            '--hippo_xattn_mode', 'query', '--neo_grad', '1.0', '--neo_res', 'ms', '--neuron_all', 'lif', '--neo_readout', 'memd',
            '--ssa_pe', '0', '--wd_exclude_1d', '1'] + (['--aux_past', 'rand'] if acc else [])
from config import Config, parse_arguments, set_random_seed
from load_model import LOAD_MODEL
from forecast_wrap import Forecaster
from spikingjelly.clock_driven import functional
args = Config(); args.set_args(parse_arguments()); args.num_classes, args.num_channels = 1, 1
model = Forecaster(LOAD_MODEL[args.model](args, True), args.embed_dim, 100, bias=args.bias, seq_len=100).to(args.device)
if acc:
    model.aux_past = True
opt = torch.optim.AdamW(model.parameters(), lr=float(LR))
B = int(BS); x = torch.randn(B, 100, C, device=args.device)
print(ds, 'tokens', model.num_patches, 'params', sum(p.numel() for p in model.parameters()), flush=True)
torch.cuda.reset_peak_memory_stats()
for i in range(13):
    if i == 3:
        torch.cuda.synchronize(); t0 = time.time()
    model.train(); model.train_mode = 'training'
    out = model(x); loss = ((out - x) ** 2).mean()
    if acc:
        loss = 0.9 * loss + 0.1 * model.aux_past_loss()
    opt.zero_grad(); loss.backward(); opt.step(); functional.reset_net(model)
torch.cuda.synchronize(); dt = (time.time() - t0) / 10
with torch.no_grad():
    model.eval(); model.train_mode = 'testing'; torch.cuda.synchronize(); t1 = time.time()
    for i in range(5):
        model(x); functional.reset_net(model)
    torch.cuda.synchronize(); de = (time.time() - t1) / 5
NTR = {'SMD': 708405 // 100, 'MSL': 58317 - 99, 'SMAP': 135183 - 99, 'PSM': 132481 - 99}[ds]
NTE = {'SMD': 708420 - 99, 'MSL': 73729 - 99, 'SMAP': 427617 - 99, 'PSM': 87841 - 99}[ds]
NV = {'SMD': 708405 // 5 // 100, 'MSL': 58317 // 5 - 99, 'SMAP': 135183 // 5 - 99, 'PSM': 132481 // 5 - 99}[ds]
steps = NTR / B
print(f'{ds}{" acc" if acc else ""}: train step {dt:.3f}s, eval batch {de:.3f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; '
      f'epoch train ~{steps * dt / 60:.1f} min, val x1 ~{NV / B * de / 60:.1f} min, test pass ~{NTE / B * de / 60:.1f} min', flush=True)
