# MIT-BIH learnable-tau runs: |drho| vs the AdamW reach. Schedule: 1 warm-up epoch (linear) + cosine to 0 over 30 epochs, per step
# (timm-style per-epoch? -> approximate reach as sum of per-epoch lr * steps). Read-only.
import math, os, sys, torch
ROOT = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-bdlt/raw.txt'
def kv(l): return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
for l in open(ROOT):
    if not l.startswith('RESULT') or '_ltau' not in l: continue
    r = kv(l)
    sd = torch.load(os.path.join(r['dir'], 'model_state', 'best+model.pt'), map_location='cpu')
    if not isinstance(sd, dict): sd = sd.state_dict()
    if 'model' in sd and isinstance(sd['model'], dict): sd = sd['model']
    br, so = [], []
    for k, t in sd.items():
        if not torch.is_tensor(t): continue
        if k.endswith('tau_s_rho'):
            so.append((t.double() - math.log(1.)).abs().flatten())
        elif k.endswith('tau_rho'):
            init = torch.log(torch.tensor([4., 8., 16., 32.], dtype=torch.float64) - 1.)
            if t.ndim == 2 and t.shape[-1] == 4: br.append((t.double() - init.reshape(1, -1)).abs().flatten())
            else: so.append((t.double() - math.log(2. - 1.)).abs().flatten())   # plain LIF tau, init 2
    steps_per_epoch = math.ceil(76612 / 512); E = 30; lr = float(r['lr'])
    reach = sum(lr * (e + 1) / 1 if e < 1 else lr * 0.5 * (1 + math.cos(math.pi * (e - 1) / (E - 1))) for e in range(E)) * steps_per_epoch
    N = E * steps_per_epoch
    b = torch.cat(br) if br else torch.zeros(1); s = torch.cat(so) if so else torch.zeros(1)
    print(f"{r['cond']:28s} seed {r['seed']:>4s} f1 {float(r['f1']):.4f} | steps {N} reach {reach:.1f} | branch median {b.median():.3f} p90 {b.quantile(.9):.3f} max {b.max():.3f} "
          f"| soma/LIF median {s.median():.3f} max {s.max():.3f} | median/reach {b.median()/reach if br else s.median()/reach:.4f}")
