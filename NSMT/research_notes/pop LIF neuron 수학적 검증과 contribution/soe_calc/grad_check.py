"""Report-side autograd check of the gradient-path statement (2026-11-28): with the detached subtractive
reset of layers.Soma, dU_t/dI_s equals the subthreshold kernel G[t-s] = (soma * member mixture)[t-s] even when the soma spikes."""
import sys, torch, numpy as np
sys.path.insert(0, '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/classification')
from neurons import Soma
torch.manual_seed(0)
T, D, K = 24, 1, 4
tau = torch.tensor([4., 8., 16., 32.], dtype=torch.float64)
soma = Soma(D, K, tau_s=2.).double()
with torch.no_grad(): soma.weight.fill_(0.5)
I = (torch.rand(T, dtype=torch.float64) * 3.0).requires_grad_(True)   # strong drive so the soma spikes
u = torch.zeros(1, D, K, dtype=torch.float64); v = torch.zeros(1, D, dtype=torch.float64)
U = []; S = []
for t in range(T):
    u = u + (I[t] - u) / tau                     # members updated first (D-D: soma reads u(n+1))
    a = (soma.weight * u).sum(-1)
    charge = v + (a - v) / soma.tau_s            # pre-reset membrane U_t
    U.append(charge)
    v, s, _ = soma(u, v)
    S.append(s)
print('spike count', int(sum(x.item() for x in S)))
t = T - 1
g = torch.autograd.grad(U[t].sum(), I)[0].numpy()
d = np.arange(200); hm = (np.array([0.5]*4) * (1/tau.numpy()) * (1 - 1/tau.numpy()) ** d[:, None]).sum(1)
G = np.convolve(hm, 0.5 * 0.5 ** d)[:200]
pred = np.array([G[t - s] for s in range(T)])
print('max |autograd - G| =', np.abs(g - pred).max())
