import numpy as np, importlib.util, sys
spec = importlib.util.spec_from_file_location("sf", "soe_fit.py")
src = open("soe_fit.py").read().split("TAUS = [4.")[0]          # reuse the kernel helpers only
ns = {}; exec(src, ns)
for a in (0.3, 0.5, 0.7):
    g = ns['flif_impulse'](a, 2., 3000); b = ns['b_pred'](a, 3000)
    d = np.arange(3000)
    r_pop = (1 - 1/32.)**d
    cg = d[(np.abs(g) / g[0] > r_pop) & (d > 30)]
    cb = d[(b / b[0] > r_pop) & (d > 0)]
    print(f"alpha={a}: first lag where |g(d)|/g(0) > (31/32)^d : {cg[0] if len(cg) else None}; "
          f"first lag where b(d)/b(0) > (31/32)^d : {cb[0] if len(cb) else None}; sign changes of g in 0..40: "
          f"{int(np.sum(np.diff(np.sign(g[:41])) != 0))}, first negative lags: {list(d[:41][g[:41] < 0])}")
