# How far did the learnable-tau parameters rho (tau = 1 + exp(rho)) move, against how far AdamW could have moved them
# (about lr per step if the gradient kept one sign; rho has no weight decay)?  Read-only: RESULT rows + checkpoints.
import math, os, re, sys, torch
ROOT = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/results'
def kv(l): return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
def la(d):
    o = {}
    for ln in open(os.path.join(d, 'logargs.txt')):
        m = re.match(r'^(\w+)-+(.*)$', ln.rstrip('\n'))
        if m: o[m.group(1)] = m.group(2)
    return o
print('suite ds pl seed patch/stride | steps_to_best lr bound | median|drho| p90 max  (branch) ; soma median max | share of bound (median)')
for su in ('flif-v1-ett-bdlt', 'flif-v1-ett-ltaup'):
    p = os.path.join(ROOT, su, 'raw.txt')
    if not os.path.isfile(p): continue
    for l in open(p):
        if not l.startswith('RESULT'): continue
        r = kv(l)
        if not r['cond'].endswith('_ltau'): continue
        be, val, ep, st = r['best_epoch_val_epochs'].split(':'); s, spe = st.split('/')
        steps = int(be) * int(spe) + int(s)
        a = la(r['dir']); lr = float(a['lr'])
        sd = torch.load(os.path.join(r['dir'], 'model_state', 'checkpoint.pth'), map_location='cpu')
        br, so = [], []
        for k, t in sd.items():
            if k.endswith('tau_s_rho'):
                so.append((t.double() - math.log(2. - 1.)).abs().flatten())
            elif k.endswith('tau_rho'):
                init = torch.tensor([4., 8., 16., 32.], dtype=torch.float64)
                rho0 = torch.log(init - 1.).reshape(1, -1) if t.ndim == 2 else torch.log(init - 1.)
                br.append((t.double() - rho0).abs().flatten())
        br = torch.cat(br); so = torch.cat(so) if so else torch.zeros(1)
        bound = steps * lr
        print(f"{su[11:]:6s} {r['ds']} {r['pl']:>3s} {r['seed']:>4s} {r.get('patch','8')}/{r.get('stride','-')} | {steps:5d} {lr:g} {bound:.3f} | "
              f"{br.median():.4f} {br.quantile(.9):.4f} {br.max():.4f} ; {so.median():.4f} {so.max():.4f} | {br.median()/bound:.3f}")
