"""MODI 2026-12-21 (qa22 / E24): CPU unit checks of the --neo_mtq neuron pieces (neurons.py / layers.py): analog=members = the
branch states, the members_blk block slices, the MQ-s block mask (one branch per row, kept weight = row sum = 2.0, soma drive, masked
gradient exactly 0, blk_mask in the state_dict). usage: python check_qa22_unit.py <classification dir>"""
import sys, torch
sys.path.insert(0, sys.argv[1])
from layers import build_neo_neuron
torch.manual_seed(0)
T, B, D = 7, 3, 16
fails = []
def ok(n, c, m=''):
    print(('PASS ' if c else 'FAIL ') + n, m); (None if c else fails.append(n))
x = torch.randn(T, B, 1, D)
nn_ = build_neo_neuron('pop_lif', D, T, 'ND', tau=2., pop_soma_init=0.5)
n = nn_.neuron
s0, aux = n(x.reshape(T, B, D), analog='pre', return_aux=True)
st = aux['state']                                   # [T, B, D, K] = nxt per step
s1, a1 = n(x.reshape(T, B, D), analog='members')
ok('members == state log', torch.equal(a1['analog'], st))
ok('spikes same with members readout', torch.equal(s0, s1))
nn_._want_mem = True; nn_._want_mem_mode = 'members_blk'
s2 = nn_(x)
K = st.shape[-1]; blk = torch.div(torch.arange(D), D // K, rounding_mode='floor')
ref = torch.stack([st[..., d, blk[d]] for d in range(D)], -1).reshape(T, B, 1, D)
ok('members_blk gather', torch.equal(nn_._mem_out, ref))
ok('mode reset to pre', nn_._want_mem_mode == 'pre')
# soma mask
w0 = n.soma.weight.detach().clone()
n.soma.enable_block_mask()
ok('mask one per row', torch.equal(n.soma.blk_mask.sum(-1), torch.ones(D)))
ok('mask blocks', all(n.soma.blk_mask[d, blk[d]] == 1 for d in range(D)))
ok('kept weight = row sum', torch.allclose(n.soma.weight, n.soma.blk_mask * w0.sum(-1, keepdim=True)))
ok('kept weight value 2.0', torch.allclose(n.soma.weight.sum(-1), torch.full((D,), 2.0)))
u = torch.randn(B, D, K); v = torch.randn(B, D)
_, _, a = n.soma(u, v)
ok('soma drive = w_k u_k', torch.allclose(a, 2.0 * u[:, torch.arange(D), blk]))
n.soma.weight.grad = None
xx = x.reshape(T, B, D).clone().requires_grad_(True)
o, au = n(xx, analog='pre'); au['analog'].sum().backward()
g = n.soma.weight.grad
ok('off-block grad zero', bool((g * (1 - n.soma.blk_mask)).abs().max() == 0))
ok('on-block grad nonzero', bool((g * n.soma.blk_mask).abs().max() > 0))
ok('blk_mask in state_dict', 'soma.blk_mask' in n.state_dict())
print('FAILS', fails)
