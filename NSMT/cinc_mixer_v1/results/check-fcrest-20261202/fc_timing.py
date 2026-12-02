"""(copied 12-02 from the scratchpad into check-fcrest-20261202) Timing pilot (no results kept): seconds per training step of the LIF SpkMixer forecaster on Weather / Electricity / Traffic with
given settings; prints steps per epoch, estimated epoch time and peak GPU memory.
usage: python fc_timing.py <DS> <PL> <BS> <EMB> <NH> <PATCH> <MLPR> <L0> [steps]"""
import os
import sys
import time

DS, PL, BS, EMB, NH, PATCH, MLPR, L0 = sys.argv[1:9]
STEPS = int(sys.argv[9]) if len(sys.argv) > 9 else 20
C = '/home/yschoi/CLS_spiking_transformer/wt-flif-pop-v3/NSMT/cinc_mixer_v1'
sys.path.insert(0, C)
os.chdir(C)
ROOT = {'Weather': ('weather', 'weather.csv'), 'Electricity': ('electricity', 'electricity.csv'), 'Traffic': ('traffic', 'traffic.csv'),
        'Exchange': ('exchange', 'exchange.csv')}[DS]
LOGD = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fc_timing_log')
sys.argv = ['train_forecast.py', '--log_dir', LOGD, '--seed', '42', '-s', '-nd', '0', '--gating', 'attn', '--no-bias', '--scheduler', 'reduce',
            '-e', '1', '--warm_up_epoch', '0', '--layers', '1', '--tau', '2.0', '--weight_decay', '0.06', '--patience', '2',
            '--data', 'custom', '--data_path', ROOT[1], '--root_path', os.path.join(C, '..', 'forecasting', 'dataset', ROOT[0]),
            '--seq_len', '96', '--pred_len', PL, '--features', 'M', '--target', 'OT', '--patch_size', PATCH, '-emb', EMB, '-nh', NH,
            '--mlp_ratios', MLPR, '--time_layers', L0, '-lr', '0.0005', '-bs', BS, '--model', 'spkMixer', '--mixer', 'lif',
            '--mixer_comb', 'muxlin', '--connect_f', 'IAND', '--hippo_T', '4', '--tag', 'timing', 'seed42']
import torch                                                            # noqa: E402
import torch.nn as nn                                                   # noqa: E402
from spikingjelly.clock_driven import functional                       # noqa: E402
import train_forecast as tf                                            # noqa: E402
fc = tf.split_args()
cfg = tf.parse_arguments()
args = tf.Config(); args.set_args(cfg)
for k, v in vars(fc).items():
    setattr(args, k, v)
args.num_classes, args.num_channels = 1, 1
tf.set_random_seed(42)
ds_, dl = tf.data_provider(tf.data_args(args, fc), 'train')
model = tf.Forecaster(tf.LOAD_MODEL[args.model](args, True), args.embed_dim, fc.pred_len, bias=args.bias).to(args.device)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
crit = nn.L1Loss(); H = fc.pred_len
model.train(); model.train_mode = 'training'
torch.cuda.reset_peak_memory_stats()
it = iter(dl); times = []
for i in range(STEPS + 3):
    x, y, _, _ = next(it)
    torch.cuda.synchronize(); t = time.time()
    x = x.float().to(args.device); y = y.float().to(args.device)[:, -H:, :]
    loss = crit(model(x), y); opt.zero_grad(); loss.backward(); opt.step(); functional.reset_net(model)
    torch.cuda.synchronize()
    if i >= 3:
        times.append(time.time() - t)
s = sum(times) / len(times)
n = len(dl)
print(f'{DS} H{PL} bs {BS} emb {EMB} nh {NH} patch {PATCH} mlp {MLPR} L {L0}: channels {x.shape[2]}, windows {len(ds_)}, steps/epoch {n}, '
      f'{s:.3f} s/step -> train epoch ~{s * n / 60:.1f} min; params {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M; '
      f'tokens {model.num_patches}; peak mem {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB', flush=True)
