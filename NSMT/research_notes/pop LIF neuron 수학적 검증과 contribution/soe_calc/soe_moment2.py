"""Same check in the rate variable p (q = e^-p): b_d = (sin(pi a)/pi) int_0^inf e^{-pd} p^{-a-1} (1 - e^{-p}) dp.
Integrals split at the band edges and evaluated with mpmath for accuracy."""
import mpmath as mp
mp.mp.dps = 30
def b_pred(a, d): return ((d + 1)**a - d**a) / mp.gamma(a + 1)
P4, P32 = -mp.log(mp.mpf(3)/4), -mp.log(mp.mpf(31)/32)        # rates of tau=4 and tau=32 Euler members
for a in (0.3, 0.5, 0.7):
    a = mp.mpf(a); s = mp.sin(mp.pi*a)/mp.pi
    f = lambda p, d: s*mp.e**(-p*d)*p**(-a-1)*(1-mp.e**(-p))
    worst = 0
    for d in range(0, 25):
        tot = mp.quad(lambda p: f(p, d), [0, P32, P4, 1, 10, mp.inf])
        worst = max(worst, abs(tot - b_pred(a, d)))
    print(f"alpha={float(a)}: max |moment - b_d| over d=0..24 = {float(worst):.2e}")
    for d in (0, 1, 4, 10, 23):
        tot = b_pred(a, d)
        slow = mp.quad(lambda p: f(p, d), [0, P32])
        mid = mp.quad(lambda p: f(p, d), [P32, P4])
        print(f"   lag d={d:2d}: share tau<4 (p>{float(P4):.3f}) = {float(1-(slow+mid)/tot):.3f}, tau 4..32 = {float(mid/tot):.3f}, tau>32 = {float(slow/tot):.3f}")
