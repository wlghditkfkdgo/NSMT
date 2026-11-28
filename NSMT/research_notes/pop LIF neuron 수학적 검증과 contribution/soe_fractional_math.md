# Sums of exponentials vs power-law / fractional memory: theorems, error bounds and what a K = 4 pop LIF kernel can represent

Scope note (2026-11-28). Every theorem or equation number below was checked in the full text opened in this session: arXiv PDFs or author PDFs, turned into text with `pdftotext`. Items I could not open are marked **[unverified]**. Numbers marked **(own computation)** come from the scripts saved next to this file, in `soe_calc/` (`soe_fit.py`, `soe_moment2.py`, `crossover.py`, with their `*_out.txt` outputs). They were run with `/home/yschoi/.conda/envs/snn_recall/bin/python` and use numpy, scipy and mpmath only, no training.

Project context, read from the code:
- **pop LIF:** K = 4 non-resetting Euler members with τ_k ∈ {4, 8, 16, 32}. Their mixture weights `Soma.weight` are learnable per channel, start at 1/K and are **not sign-constrained**. The soma is a LIF with τ_s = 2 and subtractive reset ([neurons.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/neurons.py), `Soma` and `PopulationFLIF` docstrings, line 104).
- **f-LIF:** the spikeDE `pred` scheme, v_{k+1} = Σ_{j≤k} b_{k−j} F_j with b_d = h^α/Γ(α+1)·[(d+1)^α − d^α] and F_j = (I_j − v_j)/τ − θ s_j/τ. Defaults are α = 0.5, τ = 2, h = 1 and full history ([neurons.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/neurons.py) module docstring and `pred_coefficients`; [config.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/config.py) `--neo_alpha 0.5`, `--neo_tau 2.0`, `--fde_step 1.0`, `--fde_memory 0`).

Notation:
- β is the power-law exponent of the kernel. For the Riemann–Liouville kernel t^{α−1}/Γ(α), β = 1 − α.
- q_k = 1 − 1/τ_k is the per-step decay factor of member k, and p_k = −ln q_k is its continuous rate. For τ = 4, 8, 16, 32 the rates are p = 0.2877, 0.1335, 0.0645, 0.0317. Consecutive rate ratios are 2.15, 2.07 and 2.03, so the grid is almost geometric with ratio 2.

## Q1. Bernstein's theorem, complete monotonicity of power-law and Mittag-Leffler kernels, and what it implies for positive sums of exponentials

### Takeaway
A kernel is a positive mixture of decaying exponentials exactly when it is completely monotone (CM); this is Bernstein's theorem. Power laws t^{−β}, the Riemann–Liouville kernel t^{α−1}/Γ(α) and the Mittag-Leffler relaxation E_α(−t^α) with 0 < α < 1 all have explicit non-negative spectral densities. A positive sum of exponentials (SOE) is therefore just a finite discretization of that density. A pop LIF member mixture with w_k ≥ 0 is a 4-atom version of the same thing. The density, however, spreads over all time scales with power-law tails at both ends. Any finite SOE therefore leaves out spectral mass at short times (the t^{α−1} onset) and at long times (the power-law tail). This loss is unavoidable, and it is what "cannot represent" means formally.

### Cited Findings
- **Bernstein's theorem.** A function f on [0, ∞) is CM when it is continuous, infinitely differentiable on (0, ∞) and satisfies (−1)^n f^{(n)}(t) ≥ 0 for all n and t > 0. f is CM if and only if f(t) = ∫_0^∞ e^{−tx} dg(x) for a finite non-negative Borel measure dg; that is, f is a mixture of exponentials. References: Bernstein, Acta Math. 52 (1928/1929); Widder, *The Laplace Transform* (1941); Schilling–Song–Vondraček, *Bernstein Functions* (De Gruyter 2010) — [Wikipedia: Bernstein's theorem on monotone functions](https://en.wikipedia.org/wiki/Bernstein%27s_theorem_on_monotone_functions)
- **Power law as a Laplace transform.** t^{−β} = (1/Γ(β)) ∫_0^∞ e^{−pt} p^{β} dp/p for t > 0 and β > 0. This is McLean's eq. (4) and Jiang et al.'s Lemma 2.1, eq. (2.5). With p = e^x it becomes t^{−β} = (1/Γ(β)) ∫_{−∞}^{∞} exp(−t e^x + βx) dx, McLean eq. (5) — [McLean, "Exponential sum approximations for t^{−β}", arXiv:1606.00123v3](https://arxiv.org/abs/1606.00123); [Jiang, Zhang, Zhang, Zhang, arXiv:1511.03453](https://arxiv.org/abs/1511.03453)
- **Riemann–Liouville kernel.** t^{α−1}/Γ(α) = (sin πα/π) ∫_0^∞ e^{−pt} p^{−α} dp for 0 < α < 1 (McLean eq. (13), using Γ(α)Γ(1−α) = π/sin πα). This is the kernel of the fractional integral, which f-LIF-type schemes discretize — [McLean arXiv:1606.00123](https://arxiv.org/abs/1606.00123)
- **Mittag-Leffler relaxation.** For 0 < α < 1, e_α(t) := E_α(−t^α) = ∫_0^∞ e^{−rt} K_α(r) dr (eq. 2.12). The spectral density is K_α(r) = (1/π) r^{α−1} sin(απ) / (r^{2α} + 2 r^α cos(απ) + 1) ≥ 0 (eq. 2.13), so e_α is CM by Bernstein's theorem. Two further facts from the same paper:
  - The relaxation-time spectrum H_α(τ) = τ^{−2} K_α(1/τ) has the same functional form (eqs. 2.14–2.15).
  - e_α(t) ≈ exp(−t^α/Γ(1+α)) as t → 0 (eq. 3.1) and e_α(t) ~ t^{−α}/Γ(1−α) as t → ∞ (eq. 3.3). For α = 1 the spectrum collapses to δ(r − 1).

  CM is also Pollard's classical result (Bull. AMS 54 (1948) 1115–1116) — [Mainardi, DCDS-B 19(7) (2014) 2267–2278, arXiv:1305.0161](https://arxiv.org/abs/1305.0161)
- **Best approximation of a CM function.** On a fixed [a, b] with 0 < a < b, the best Chebyshev approximation of 1/x by a k-term exponential sum is unique. It has ω_j > 0 and α_j > 0, interpolates 1/x at exactly 2k interior points, and its error equioscillates at 2k + 1 points (eq. 2.1); this is cited to Braess, *Nonlinear Approximation Theory*, Springer 1986, p. 194. The authors note that their finite-interval bound (2.9) "applies to arbitrary completely monotone functions with the factor being adapted to the given function" (§3.2) — [Braess & Hackbusch, IMA J. Numer. Anal. 25 (2005) 685–697, MPI MiS preprint 75/2004](https://files-www.mis.mpg.de/mpi-typo3/preprints/2004/preprint2004_75.pdf)
- **A positive truncated SOE stays below the target.** Lemma 4: S_F(r) < S_∞(r) < (1 + ε) r^{−β} for all r > 0. The authors describe the approximation as "effectively bounded by the true function on the whole positive axis" — [Beylkin & Monzón, ACHA 28 (2010) 131–149](https://amath.colorado.edu/faculty/beylkin/papers/BEY-MON-2010.pdf)
- **Prony compression can break positivity.** Prony reduction can produce roots that are not real and positive, and weights that are not all positive. McLean lists both among his pitfalls 1–5 — [McLean arXiv:1606.00123, §3](https://arxiv.org/abs/1606.00123)

### Inferences
- **The continuous f-LIF kernel is CM.** The subthreshold Caputo f-LIF solves D^α v = (I − v)/τ. Its impulse response is G(t) = λ t^{α−1} E_{α,α}(−λ t^α) with λ = 1/τ, which equals −d/dt E_α(−λ t^α). The solution formula and this derivative identity are standard results (Podlubny 1999; Kilbas–Srivastava–Trujillo 2006); **[unverified]** equation numbers. Since E_α(−λt^α) = e_α(λ^{1/α} t) is CM, so is its negative derivative. Mainardi's density then gives G(t) = ∫_0^∞ (r λ^{1/α}) e^{−r λ^{1/α} t} K_α(r) dr, a positive exponential mixture whose density has power-law tails at both ends of the rate axis. The long-time tail is therefore G ~ t^{−α−1}. The discrete scheme reproduces it: own computation of the tail slope of log g against log d on lags 1000–4000 gives −1.227, −1.496 and −1.709 for α = 0.3, 0.5, 0.7, against the theoretical −1.3, −1.5 and −1.7.
- **What pop LIF can represent (formal statement).** Write the member kernel as h(d) = Σ_k (w_k/τ_k) q_k^d. Its continuous analogue is Σ c_k e^{−p_k t}.
  - With w_k ≥ 0 the kernel is CM, and its spectral measure is the 4-atom measure Σ (w_k/τ_k) δ_{p_k}. The pop LIF kernels with w ≥ 0 form the convex cone spanned by four fixed exponentials. A CM target can be approximated well only if its spectral mass sits near the rates {0.032, 0.065, 0.13, 0.29}.
  - With signed w_k, which is how the code is set up, the kernels form a 4-dimensional linear space. Any nonzero element has at most K − 1 = 3 real zeros, hence at most 3 sign changes. Proof sketch, by induction on K using Rolle's theorem: multiply Σ c_k e^{−p_k t} by e^{p_1 t} and differentiate. This removes one term and loses at most one zero. This is the generalized Descartes rule of signs; the textbook citation (Pólya–Szegő, Problems and Theorems II, Part V) is **[unverified]**.
- **What any finite SOE cannot represent (formal statement).** Let h be any finite SOE with slowest rate p_min > 0. Then h(t)/t^{−β} ≤ (Σ|c_k|) t^{β} e^{−p_min t} → 0, so the relative error on [δ, ∞) tends to 1. A power-law tail can therefore be matched only on a bounded window [δ, T]. This is why every theorem in Q2 is stated on [δ, T] or [δ, 1] in relative error, or on [δ, ∞) only in absolute error.
- **Short-time limit.** At the other end, the singular onset t^{α−1} as t → 0 needs arbitrarily fast rates. For pop LIF the fastest rate is fixed at 1/4 per step.
- **Bernstein arguments do not carry over to the implemented f-LIF (own computation).** The discrete f-LIF closed loop that is actually implemented (pred scheme, h = 1, τ = 2, no spikes) is **not** CM:
  - α = 0.5: g = [0.564, −0.085, 0.095, 0.016, …], negative at lag 1.
  - α = 0.3: negative at lags 1 and 3.
  - α = 0.7: g = [0.550, 0.041, 0.082, 0.044, …], positive but not monotone.

  Bernstein- or Hausdorff-based statements therefore hold for the continuous-time f-LIF and for the open-loop weights b_d (see Q4), not for the implemented closed loop. A paper should say this explicitly.

### Gaps
- I did not open Widder (1941), Schilling–Song–Vondraček, Pollard (1948) or Braess (1986). Their theorem numbers are **[unverified]**. Bernstein's theorem is cited through Wikipedia and through Mainardi's restatement ("necessary and sufficient condition for a CM function as a real Laplace transform of a non-negative measure").
- I found no paper that formally characterizes the reachable set of a fixed-rate, K-term exponential mixture against Mittag-Leffler kernels. The cone and span statements above are my own elementary derivations.

## Q2. Explicit SOE approximations of t^{−β}, the Caputo / Riemann–Liouville kernel and Mittag-Leffler functions: theorem statements and error bounds

### Takeaway
To reach uniform accuracy ε on [δ, T], the number of exponentials grows only logarithmically: roughly log(1/ε) · log(T/δ), with lower-order terms that differ between constructions. The constructions are trapezoidal or Poisson summation in log-rate (geometric nodes), Gauss–Jacobi or Gauss–Legendre on dyadic intervals, and best (Remez) approximation. Optimized sums need fewer terms; for 1/x the best k-term error on [1, R] is at most 16·exp(−π²k / log(8R)). A geometric grid is exactly the trapezoidal rule in log-rate, and its discretization error falls very fast as the ratio shrinks. For ratio 2 it is already about 10^{−6} relative (β = 0.5). With few terms, the error is dominated by truncation of the rate range, not by the spacing.

### Cited Findings
- **McLean, Theorem 1 (geometric trapezoidal rule, infinite sum).** Nodes a_n = e^{nh} (geometric, ratio e^h) and weights w_n = h e^{βnh} (eq. 7). Then the relative error ρ(t) = 1 − (t^β/Γ(β)) Σ_n w_n e^{−a_n t} has the representation ρ(t) = −2 Σ_{n≥1} R(n/h) cos(2π(n/h) log t − Φ(n/h)) (eq. 15). Here Γ(β + i2πξ)/Γ(β) = R(ξ) e^{iΦ(ξ)}, and R(ξ) ≤ e^{−2πθ|ξ|}/(cos θ)^β for any 0 ≤ θ < π/2. For β = 1/2, R(ξ) = (cosh 2π²ξ)^{−1/2} ≤ 2e^{−π²ξ}, and h = 1/3 gives R(1/h) = 1.95692 × 10^{−13}. The error is a log-periodic ripple — [McLean arXiv:1606.00123](https://arxiv.org/abs/1606.00123)
- **McLean, Theorem 2 (truncation tails, via the incomplete gamma function).**
  - Upper tail: t^β Σ_{n>N} w_n e^{−a_n t} ≤ Γ(β, t e^{Nh}) if t e^{Nh} ≥ β.
  - Lower tail: t^β Σ_{n<−M} w_n e^{−a_n t} ≤ Γ(β) − Γ(β, t e^{−Mh}) if t e^{−Mh} ≤ β.
  - Combined: |ρ_M^N(t)| ≤ ε_RD + 2ε_RT on [δ, T] (eq. 19).
  - Sizes: h^{−1} ≥ C log ε_RD^{−1}, N ≥ C h^{−1} log(δ^{−1} log ε_RT^{−1}) and M ≥ C h^{−1} log(T ε_RT^{−1}).

  — [McLean arXiv:1606.00123](https://arxiv.org/abs/1606.00123)
- **McLean, Example 1 and Table 1.** β = 3/4, δ = 10^{−6}, T = 10, ε = 10^{−8} gives h = 0.47962, M = 65 and N = 36, i.e. 102 terms with relative error ≤ 0.92 × 10^{−8}. Prony aggregation of the L = 65 smallest exponents into K = 6 terms cuts the sum to 43 terms with error 1.07 × 10^{−8}. Table 1 shows that even K = 1–4 aggregated terms can replace dozens of slow terms, for example L = 58 slow terms → K = 4 with an added error of 4.5 × 10^{−16}. McLean's alternative substitution p = exp(x − e^{−x}) (eqs. 10–12) gives better sums before Prony and similar ones after — [McLean arXiv:1606.00123](https://arxiv.org/abs/1606.00123)
- **Beylkin–Monzón 2010.**
  - Theorem 3: for β > 0 and step h ≤ 2π / (log 3 + β log(cos 1)^{−1} + log ε^{−1}) (eq. 15), the infinite trapezoidal sum S_∞ approximates r^{−β} with relative error ≤ ε for **all** r > 0 (eq. 16).
  - Theorem 5: for r ∈ [δ, 1] the truncated sum S_F(r; M, N, h) = (h/Γ(β)) Σ_{n=M+1}^{N} e^{βhn} e^{−e^{hn} r} (eq. 21) has relative error ≤ ε. For fixed β, h = O(1/log ε^{−1}) and N − M = O(log δ^{−1}) for fixed ε. Eq. (22) is an explicit bound of the form O(log ε^{−1} · (log δ^{−1} + β^{−1} log ε^{−1} + log log ε^{−1})); the leading constant was garbled in extraction.
  - Section 3 gives a reduction scheme for the many terms with small exponents. In Table 1 (Gaussian version), the number of terms after reduction grows "almost linear in log ε^{−1} rather than O((log ε^{−1})²)".

  — [Beylkin & Monzón, ACHA 28 (2010) 131–149](https://amath.colorado.edu/faculty/beylkin/papers/BEY-MON-2010.pdf)
- **Jiang–Zhang–Zhang–Zhang, Theorem 2.5** (CiCP 21(3) (2017) 650–678). Setting: 0 < δ ≤ t ≤ T with δ ≤ 1 ≤ T, and β ∈ (1, 2); the kernel t^{−1−α} of the Caputo derivative after integration by parts.
  - Construction: an n_o-point Gauss–Jacobi rule on [0, 2^M], with n_o = O(log 1/ε) and M = O(log T); Gauss–Legendre with n_s = O(log 1/ε) points on the small dyadic intervals [2^j, 2^{j+1}], j = M..−1; and n_l = O(log 1/ε + log 1/δ) points on the large ones, j = 0..N, with N = O(log log 1/ε + log 1/δ).
  - Result: absolute error ≤ ε (eq. 2.21) with positive nodes and weights (eq. 2.4). The count is N_exp = O(log(1/ε)·(log log(1/ε) + log(T/Δt)) + log(1/Δt)·(log log(1/ε) + log(1/Δt))) (eq. 1.2).
  - Cost: storage drops from O(N_T) to O(N_exp) and work from O(N_T²) to O(N_T N_exp).
  - Table 2.1, after Prony / model reduction, α = 0.5, Δt = 10^{−3}: at T/Δt = 10³, N_exp = 28 / 42 / 49 for ε = 10^{−3} / 10^{−6} / 10^{−9}; at T/Δt = 10⁶, N_exp = 38 / 51 / 72.
  - Remark 3: Li's earlier result on [δ, ∞) needs O((log 1/ε + log 1/δ)²) terms.

  — [Jiang et al., arXiv:1511.03453](https://arxiv.org/abs/1511.03453)
- **Braess–Hackbusch (best approximation of 1/x).**
  - On [1, R]: |1/x − s_k(x)| ≤ 16 exp(−kπ²/log(8R)) (eq. 2.9).
  - On [1, ∞): E_k* ≤ 16 e^{−π√k} (eq. 3.7). Numerically E_k* ≈ 6.7 log(2+k) e^{−π√(2k)}, and the authors conjecture c₂ = π√2.
  - Computed best errors E_k*: k = 1: 8.556 × 10^{−2} (R_1 = 8.667); k = 2: 1.785 × 10^{−2} (R_2 = 41.54); k = 5: 6.428 × 10^{−4} (R_5 = 1153); k = 10: 1.312 × 10^{−5}.
  - Figure 2.1, k = 4: E_4(R = 100) = 1.066 × 10^{−3}, and E_4 on [1, ∞) = 1.700 × 10^{−3}, reached at R_4 = 436.06.

  — [Braess & Hackbusch, MiS preprint 75/2004 = IMA J. Numer. Anal. 25 (2005) 685–697](https://files-www.mis.mpg.de/mpi-typo3/preprints/2004/preprint2004_75.pdf); bibliographic page [MiS](https://www.mis.mpg.de/publications/preprint-repository/article/2004/issue-75)
- **Fast and oblivious convolution quadrature.** Schädle, López-Fernández and Lubich compute N steps of a convolution quadrature with O(N log N) multiplications, O(log N) active memory and O(log N) evaluations of the kernel's Laplace transform, which must be sectorial. The memory consists of "logarithmically few linear combinations" obtained by solving y′ = λy + g with complex λ. This is an SOE in which the poles are quadrature nodes on a contour. It builds on Lubich & Schädle, "Fast convolution for nonreflecting boundary conditions", SIAM J. Sci. Comput. 24 (2002) 161–182 — [Schädle, López-Fernández, Lubich, arXiv:math/0504461](https://arxiv.org/abs/math/0504461) (journal version SIAM J. Sci. Comput. 28 (2006) 421–438 **[unverified]**)
- **Diffusive ("infinite state") representation, Diethelm Theorem 1.** For f ∈ C[a, b], α > 0 not an integer, and any admissible transformation ψ: Ω → (0, ∞), the Riemann–Liouville integral is J^α f(t) = ∫_Ω φ(t, ω) dω (eq. 4a), where φ(t, ω) = c_α ψ′(ω) ψ(ω)^{n−α−1} ∫_a^t (t−τ)^{n−1} exp(−(t−τ)ψ(ω)) f(τ) dτ (eq. 4b) and c_α = sin(πα)/π for α ∈ (0, 1). For each ω, φ solves a first-order ODE. A quadrature in ω therefore gives a bank of leaky integrators, and such methods need O(N) operations and O(1) memory asymptotically. The paper unifies earlier variants, including ψ(ω) = e^ω — [Diethelm, arXiv:2301.11931](https://arxiv.org/abs/2301.11931)
- **Trigeassou–Maamri infinite state approach** (secondary sources only). It models the fractional integrator as an infinite-dimensional distributed state and has been used for Lyapunov stability of fractional systems (Trigeassou, Maamri, Sabatier, Oustaloup, Signal Processing 2011) — [MDPI Fractal Fract. 9(4):252](https://mdpi.com/2504-3110/9/4/252); [Springer SIViP 2012](https://link.springer.com/article/10.1007/s11760-012-0332-2). **[unverified]**: theorem statements not read.
- **Prescribed number of exponentials.** Chaudhary, Diethelm, Farhadi and Fuchs (2025) fix the number of exponentials in advance and minimize the error for t^{α−1} on [δ, T] (trapezoidal rule plus two-stage Prony). Table 1 reports the maximum error on [10^{−2}, 1] for α = 0.5: L = 32 nodes give 8.40 × 10^{−2} (L_f = 6 after Prony); L = 64 give 3.58 × 10^{−4} (L_f = 11); L = 128 give 3.80 × 10^{−9} (L_f = 22). For α = 0.9, L = 128 gives 4.03 × 10^{−3} with L_f = 6 — [Chaudhary et al., arXiv:2508.20311](https://arxiv.org/abs/2508.20311)
- **History splitting with SOE.** Zeng, Turner and Burrage split the fractional operator into a local part (direct convolution) and a history part, approximated by an SOE of t^{α−1}/Γ(α) through a truncated Laguerre–Gauss rule. The scheme covers both trapezoidal-rule fractional integrals and L1 fractional derivatives — [Zeng, Turner, Burrage, arXiv:1703.05480](https://arxiv.org/abs/1703.05480) (from the abstract/search summary; full text not read)
- **Oustaloup's recursive approximation** of s^ν (control engineering) places alternating real zeros and poles geometrically across a chosen frequency band. Gain and phase ripple shrink as the order N grows — [Scitepress 2009 analog realizations paper](https://www.scitepress.org/PublishedPapers/2009/21739/21739.pdf) (secondary, not opened). **[unverified]**: the primary source (Oustaloup et al., IEEE TCAS-I 47(1) 2000) and its ripple-vs-ratio formulas.

### Inferences
- **The ratio-2 spacing is not the bottleneck (own computation).** A geometric τ grid is McLean's / Beylkin–Monzón's trapezoidal rule with h = ln(ratio). Evaluating McLean's ripple amplitude 2R(1/h) = 2|Γ(β + 2πi/h)|/Γ(β):

  | ratio | β = 0.3 | β = 0.5 | β = 0.7 | β = 1.5 |
  |---|---|---|---|---|
  | √2 | 4.0e-13 | 1.2e-12 | 3.0e-12 | 4.4e-11 |
  | 2 | 7.1e-7 | 1.85e-6 | 3.9e-6 | 3.4e-5 |
  | 4 | 1.0e-3 | 2.3e-3 | 4.2e-3 | 2.1e-2 |

  So the spacing of pop LIF's τ grid (ratio 2) would give about 10^{−6} relative accuracy if the grid were infinite. All of pop LIF's approximation error is truncation: four nodes cover only a factor of 8 in rate.
- **Truncation shares (own computation, continuous t^{−β}, via McLean's Theorem 2 quantities).** Rates slower than τ = 32 carry a share P(β, t·p_min) of t^{−β}; rates faster than τ = 4 carry Q(β, t·p_max).

  | t | β = 0.5, slow share | β = 0.5, fast share | β = 1.5, slow share | β = 1.5, fast share |
  |---|---|---|---|---|
  | 1 | 0.20 | 0.45 | 0.004 | 0.90 |
  | 4 | 0.39 | 0.13 | 0.03 | 0.51 |
  | 11 | 0.60 | 0.01 | 0.13 | 0.10 |
  | 24 | 0.78 | 0.00 | 0.32 | 0.00 |

  A positive trapezoidal 4-term sum therefore misses most of t^{−1/2} at both ends of an 11–24-step window. Free (least-squares) weights can partly fold the missing slow mass into the τ = 32 term; this is the K = 1 Prony aggregation in McLean §3. They cannot recover the fast mass.
- **Trapezoidal weight prescription.** The trapezoidal rule fixes the weights c_k ∝ h p_k^β/Γ(β). For pop LIF members (1/τ_k) e^{−p_k t} with p_k ≈ 1/τ_k this means w_k ∝ τ_k^{1−β}. For β = 1/2 that is w ∝ √τ ≈ (2, 2.8, 4, 5.7). It gives a principled initialization if one wants the member mixture to imitate t^{−1/2} on the middle of the window. This is my derivation, not tested in training.
- **Cost comparison** (direct f-LIF from the project's [energy.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/energy.py) docstring):
  - The direct f-LIF costs t multiply-accumulates (MACs) at step t, T(T−1)/2 = 276 per neuron at T = 24, and must store the history.
  - A K-member SOE costs K state updates per step, about 96 MACs at T = 24 for K = 4, with O(K) memory. This is the same O(N_T N_exp) vs O(N_T²) and O(N_exp) vs O(N_T) trade-off as in Jiang et al.
  - At T ≤ 24 the saving is a constant factor of about 3, not an asymptotic one.

### Gaps
- Beylkin & Monzón 2005 (ACHA 19:17–48, con-eigenvalue / near-optimal construction) was not opened. Only its existence and relation to the 2010 paper are confirmed, via the [2010 paper](https://amath.colorado.edu/faculty/beylkin/papers/BEY-MON-2010.pdf).
- Hackbusch's Remez computation of best exponential sums (Comput. Vis. Sci. 2019) is behind a Springer login, so its tables for small R were not read.
- I found no explicit theorem for a multi-exponential approximation of E_{α,α} or of the Caputo relaxation kernel G(t) with an error bound in K. The route that is available is to apply the trapezoidal / Gauss theorems above to Mainardi's spectral integral. No source states such a theorem directly.
- McLean's paper is in the Ian Sloan 80th-birthday volume (Springer, 2018); the volume and page numbers are **[unverified]**.

## Q3. With K = 4 geometric τ ∈ {4, 8, 16, 32} over N ≈ 11–24 steps, what accuracy is plausible? How few terms suffice over short horizons?

### Takeaway
Over a short window, four well-placed exponentials are enough for a power-law kernel. Optimal 4-term sums reach about 10^{−3} uniform error for 1/x on [1, 100] (Braess–Hackbusch). In my fits, four positive exponentials with **free** rates reproduce the f-LIF fractional-integral weights b_d to a relative L2 error of 10^{−5}–10^{−4} for N = 11–24. pop LIF's **fixed** grid τ ∈ {4..32} reaches only 12–19 % error (signed weights) or about 28–29 % (non-negative weights), because it has no member faster than τ = 4. The lag-0/lag-1 part of the kernel holds 70 % of the spectral mass at lag 0 for α = 0.5. Against the **implemented** closed-loop f-LIF response (τ = 2), which is not CM, pop LIF's whole subthreshold kernel (members convolved with the τ_s = 2 soma) is a poor match: 71–82 % error. The two neurons are therefore not approximations of each other at the neuron level.

### Cited Findings
- **Braess–Hackbusch.** Best k = 4 exponential sum for 1/x: E_4(100) = 1.066 × 10^{−3} on [1, 100], and E_4 = 1.700 × 10^{−3} on all of [1, ∞), reached at R_4 = 436.06. k = 1 and k = 2 give 8.6 × 10^{−2} and 1.8 × 10^{−2} on [1, ∞). The error decays like exp(−kπ²/log(8R)) on [1, R] (eq. 2.9) — [Braess & Hackbusch 2005](https://files-www.mis.mpg.de/mpi-typo3/preprints/2004/preprint2004_75.pdf)
- **Chaudhary et al.** After Prony compression the number of aggregated terms K "is always small (ranging from 1 to 5)". At low accuracy, 6 final terms give about 8 × 10^{−2} (α = 0.5) or 4 × 10^{−3} (α = 0.9) on [10^{−2}, 1] — [Chaudhary et al., arXiv:2508.20311, Table 1](https://arxiv.org/abs/2508.20311)
- **McLean.** Prony aggregation with K = 1 sets ã_1 = g_1/g_0 and w̃_1 = g_0, i.e. it matches the zeroth and first moments of the slow terms. It "can be quite effective, even when K = 1" — [McLean arXiv:1606.00123, §3](https://arxiv.org/abs/1606.00123)
- **Project implementation.** The pop LIF weights are learnable per channel and unconstrained in sign ([neurons.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/neurons.py) `Soma.weight`, init 1/K). The f-LIF defaults are α = 0.5, τ = 2, h = 1 ([config.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/config.py))

### Inferences
All numbers in this subsection are **own computation** (`soe_calc/soe_fit.py`, output in `soe_fit_out.txt`). "relL2" is the relative L2 error over lags 0..N−1. "LS" means least squares with signed weights, as in the code; "NNLS" means non-negative least squares.

- **Target A: the f-LIF fractional-integral weights b_d** (spikeDE pred, h = 1). This is the memory part of f-LIF. pop LIF member basis (1/τ_k) q_k^d, τ = 4, 8, 16, 32:

  | α | N | LS | NNLS |
  |---|---|---|---|
  | 0.5 | 11 | 0.122 | 0.281 |
  | 0.5 | 16 | 0.159 | 0.291 |
  | 0.5 | 24 | 0.189 | 0.294 |
  | 0.7 | 11–24 | 0.05–0.07 | 0.13–0.14 |
  | 0.3 | 11–24 | 0.21–0.33 | ≈ 0.49 |

  Two further observations:
  - The LS weights reach magnitudes of several hundred to about a thousand, with alternating signs, for example (37, −257, 742, −714) at α = 0.5, N = 11. The Gram matrix of the fixed basis is badly conditioned. A paper should not claim that learned w_k converge to a meaningful "fractional" mixture.
  - Convolving with the τ_s = 2 soma before fitting raises LS relL2 to 0.31–0.42 at α = 0.5.
- **Best possible with K free rates** (positive weights, multi-start nonlinear least squares, target b_d, α = 0.5):

  | N | K | relL2 | fitted τ |
  |---|---|---|---|
  | 11 | 2 | 1.8e-2 | — |
  | 11 | 4 | 1.1e-5 | 1.02, 1.54, 3.77, 32.1 |
  | 24 | 2 | 4.4e-2 | — |
  | 24 | 4 | 2.3e-4 | 1.03, 1.91, 5.73, 54.1 |

  The optimal 4-term sum places **three of four rates faster than τ = 4**. The fixed grid is the binding constraint, not K.
- **Other fixed grids** (target b_d, α = 0.5, relL2 LS / NNLS):

  | grid | N = 11 | N = 24 |
  |---|---|---|
  | τ = 4, 8, 16, 32 (pop LIF) | 0.122 / 0.281 | 0.189 / 0.294 |
  | τ = 1, 2, 4, …, 32 (K = 6) | 0.0012 / 0.0027 | 0.0027 / 0.0075 |
  | τ = 1, 4, 16, 64 (ratio 4) | 0.016 / 0.025 | 0.025 / 0.025 |
  | τ = 1, 2, 4, 8 | 0.0125 / 0.058 | 0.115 / 0.195 |
  | τ = 4, …, 128 (K = 6, slower only) | 0.038 / 0.279 | 0.113 / 0.279 |

  Note that τ = 1 in the Euler form is a pure pass-through, (1/τ)(1 − 1/τ)^d = δ_{d,0}. Adding one instantaneous channel and one τ = 2 channel removes most of the error. Adding slower members helps far less.
- **Spectral coverage of b_d** (mpmath, verified identity, see Q4). Share of b_d's spectral mass in each rate band, α = 0.5:

  | lag d | τ < 4 | τ = 4..32 | τ > 32 |
  |---|---|---|---|
  | 0 | 0.71 | 0.19 | 0.10 |
  | 1 | 0.36 | 0.40 | 0.24 |
  | 4 | 0.11 | 0.49 | 0.41 |
  | 10 | 0.01 | 0.40 | 0.59 |
  | 23 | 0.00 | 0.22 | 0.78 |

  For α = 0.3 the lag-0 share from τ < 4 is 0.87; for α = 0.7 it is 0.48. pop LIF's band carries a minority of the kernel at every lag. On these windows the slow excess acts almost like a constant offset, and the LS weights partly absorb it.
- **Target B: the implemented closed-loop subthreshold f-LIF response g** (τ = 2, includes the leak).
  - Member basis only: LS relL2 0.49 / 0.56 / 0.61 for N = 11 / 16 / 24 (α = 0.5).
  - Members convolved with the τ_s = 2 soma, i.e. the whole pop LIF subthreshold kernel: LS 0.71–0.82; NNLS ≈ 0.90.
  - Even the best positive 4-term SOE with free rates leaves relL2 ≈ 0.22 (N = 11 and N = 24), because g has a negative lag-1 value.
  - Convolving two exponentials gives a rise-then-decay kernel, which is not CM. So pop LIF's soma output kernel has a rise-then-decay shape, while the f-LIF kernel has a sharp onset followed by a dip.
- **Wording for a paper.** "pop LIF's member bank is a 4-node, ratio-2 sum-of-exponentials (diffusive) discretization of a power-law memory restricted to rates in [1/32, 1/4]; over 11–24 steps such a bank represents the Riemann–Liouville kernel only to ~12–19 % (relative L2) because the fast part of the spectrum is absent." It cannot honestly be stated that pop LIF emulates the implemented f-LIF neuron.

### Gaps
- No published result gives approximation errors specifically for **fixed, non-optimized** rate grids with K ≤ 6 over windows of 10–30 samples. All of the numbers above for that setting are my own computations and should be presented as such. An independent recomputation is advisable before publishing.
- The fits compare linear subthreshold kernels only. Threshold, reset and the surrogate gradient are not modelled.

## Q4. Discrete-time versions: z-transform, mixtures of geometric sequences, Grünwald–Letnikov and convolution-quadrature weights

### Takeaway
The discrete analogue of Bernstein's theorem is Hausdorff's theorem: a sequence is completely monotone exactly when it is the moment sequence of a non-negative measure on [0, 1], i.e. a mixture of geometric sequences q^d. Both f-LIF weight families have exact such representations, which I derived and verified to about 10^{−11}:
- the spikeDE pred weights, b_d = (sin πα/π) ∫_0^∞ e^{−pd} p^{−α−1}(1 − e^{−p}) dp;
- the Grünwald–Letnikov weights for j ≥ 1, −c_j = (sin πα/π) ∫_0^1 q^{j−1} q^{−α}(1−q)^α dq.

pop LIF's member mixture is the 4-atom case of the same object: atoms at q_k = 1 − 1/τ_k ∈ {0.75, 0.875, 0.9375, 0.96875}, with mass w_k/τ_k. In the z-domain, a 4-pole rational filter stands in for a Stieltjes-type function with a branch cut on [0, 1].

### Cited Findings
- **Hausdorff's theorem.** (m_n) is the moment sequence of a Borel measure on [0, 1] if and only if it is completely monotonic: Δ^k m_n ≥ 0 for all n, k, where Δm_n = m_n − m_{n+1} and Δ^k m_n = Σ_i C(k, i)(−1)^i m_{n+i}. Reference: Hausdorff, "Summationsmethoden und Momentfolgen", Math. Z. 9 (1921) 74–109, 280–299; also Feller vol. II, Shohat–Tamarkin — [Wikipedia: Hausdorff moment problem](https://en.wikipedia.org/wiki/Hausdorff_moment_problem)
- **The two weight families in the code.** spikeDE pred weights b_d = h^α/Γ(α+1)·[(d+1)^α − d^α]; Grünwald–Letnikov weights c_0 = 1, c_j = (1 − (1+α)/j) c_{j−1}, with the GL update v_{k+1} = h^α F_k − Σ_{m=1..k} c_{k+1−m} v_m — [neurons.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/neurons.py) `pred_coefficients`, `gl_coefficients`, module docstring
- **Discrete schemes covered by SOE methods.** SOE-based fast methods apply to the discrete convolutions of the trapezoidal-rule fractional integral and of the L1 fractional derivative — [Zeng, Turner, Burrage, arXiv:1703.05480](https://arxiv.org/abs/1703.05480). Jiang et al. combine an L1 local step with an SOE history; their L1 coefficients are a_k = (k+1)^{1−α} − k^{1−α} — [Jiang et al., arXiv:1511.03453](https://arxiv.org/abs/1511.03453)
- **Convolution quadrature (CQ) weights.** Oblivious CQ realizes the CQ weights through O(log N) recursions y′ = λy + g with complex λ, which amounts to a discrete SOE with complex rates — [Schädle, López-Fernández, Lubich, arXiv:math/0504461](https://arxiv.org/abs/math/0504461)
- **A diagonal linear recurrence has an exponential-sum kernel.** S4D writes the convolution kernel as K = (Bᵀ ∘ C) · V_L(A), with V_L(A)_{n,ℓ} = A_n^ℓ a Vandermonde matrix (eq. 7) — [Gu, Gupta, Goel, Ré, arXiv:2206.11893](https://arxiv.org/abs/2206.11893). The LRU unrolls x_k = Σ_j A^j B u_{k−j} (eq. 4) and analyzes it through the eigenvalues of A — [Orvieto et al., arXiv:2303.06349](https://arxiv.org/abs/2303.06349)

### Inferences
- **Exact moment representation of the pred weights (derivation).** b_d = (1/Γ(α)) ∫_d^{d+1} s^{α−1} ds. Insert McLean's eq. (13), then use Γ(α)Γ(1−α) = π/sin πα. This gives b_d = (sin πα/π) ∫_0^∞ e^{−pd} p^{−α−1}(1 − e^{−p}) dp. With q = e^{−p}, b_d = ∫_0^1 q^d ν_α(dq) for a positive density ν_α. Hence (b_d) is a Hausdorff moment sequence and completely monotone. Checked with mpmath: max error over d = 0..24 is 4.6 × 10^{−18} for α = 0.5, and 4.4 × 10^{−11} and 1.6 × 10^{−11} for α = 0.3 and 0.7 (`soe_moment2_out.txt`, own computation).
- **Exact moment representation of the Grünwald–Letnikov weights (derivation).** −c_j = α Γ(j−α)/(Γ(1−α) Γ(j+1)) = (sin πα/π) B(j−α, 1+α), so −c_j = (sin πα/π) ∫_0^1 q^{j−1} q^{−α}(1−q)^α dq for j ≥ 1. Check at j = 1: (sin πα/π) Γ(1−α)Γ(1+α) = α. Verified numerically to about 5 × 10^{−12} for j = 1..24 (own computation). This is a discrete diffusive representation of the GL memory: a continuum of geometric "leaky integrators" with density ∝ q^{−α}(1−q)^α.
- **pop LIF as a quadrature of the measure.** The member kernel Σ_k (w_k/τ_k) q_k^d is a 4-node quadrature of such a measure, with nodes q_k and weights w_k/τ_k. In the z-domain each member is (1/τ_k)/(1 − q_k z^{−1}). The mixture is a rational function with four real poles in (0, 1), whereas the fractional kernels have generating functions ∫ ν(dq)/(1 − q z^{−1}) with a continuous cut. Standard approximation theory says Padé approximants of Stieltjes / Markov functions coincide with Gauss quadrature of the measure (Baker & Graves-Morris); **[unverified]**, I did not open a source in this session. That gives the principled "optimal node" alternative to a fixed geometric grid: the K-point Gauss rule of ν_α, which is what my free-rate fits in Q3 approximate.
- **Positive mixtures keep the discrete CM property.** Any non-negative mixture of q^d with q ∈ (0, 1) satisfies (−1)^k Δ^k ≥ 0, in Hausdorff's sign convention. So a pop LIF member kernel with w ≥ 0 is non-increasing, convex, and so on, to every order. The implemented closed-loop f-LIF g violates this already at k = 1 (Q1), so no non-negative pop LIF mixture can reproduce it.

### Gaps
- I found no paper that states the Hausdorff-moment representations of b_d or c_j in this form. They are easy to derive and verified here, but they may exist in fractional-numerics papers I did not locate (e.g. Lubich, "Discretized fractional calculus", SIAM J. Math. Anal. 1986, **[unverified]**).
- I did not find a published error bound for SOE approximation of the GL weights specifically. The search returned SOE methods for the L1 and trapezoidal schemes, not for GL.

## Q5. Stability and boundedness of positive mixtures, the soma with subtractive reset, and gradient-through-time decay

### Takeaway
pop LIF's linear member part is BIBO stable with gain exactly Σ_k |w_k|, because each member's impulse response sums to 1. The soma with subtractive reset keeps its potential in [−A, max(A, θ)] whenever the input |a_t| ≤ A, and A ≤ Σ|w_k| · sup|I|. The per-member Jacobian ∂v_{t,k}/∂I_{t−d} = (1/τ_k)(1 − 1/τ_k)^d, so the slowest member keeps 0.70 of a past input's weight after 11 steps and 0.47 after 24. The f-LIF's closed-loop response with τ = 2 falls much faster over the same window: 0.019 and 0.007 relative to lag 0. Its power-law tail overtakes the slowest pop LIF member only after about 265 steps (α = 0.5). The open-loop fractional weights b_d overtake it after 48–149 steps. At the project's token counts (11–24) "f-LIF has longer memory" therefore holds only asymptotically.

### Cited Findings
- **The LRU on vanishing/exploding gradients.** Powers of the recurrent matrix A are "the source of the well-known vanishing/exploding gradient issue in RNNs". The authors analyze this through the eigenvalues of a diagonalized A and use a stable exponential parameterization, exp(−ν + iθ) (§3.3) — [Orvieto et al., "Resurrecting Recurrent Neural Networks for Long Sequences", arXiv:2303.06349](https://arxiv.org/abs/2303.06349)
- **Soma update with subtractive reset.** a_t = Σ_k w_k v_{t+1,k}; V_t = V_{t−1} + (a_t − V_{t−1})/τ_s; s_t = H(V_t − θ); V_t ← V_t − θ s_t — [neurons.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/neurons.py) `PopulationFLIF` docstring
- **Lyapunov approach for fractional systems.** Lyapunov stability of fractional systems through the infinite-state (diffusive) representation: Trigeassou et al. 2011 — [MDPI Fractal Fract. 9(4):252](https://mdpi.com/2504-3110/9/4/252) (secondary; theorem not read)

### Inferences
These are my own derivations; the numbers are from `soe_fit_out.txt` §G and `crossover_out.txt`.
- **BIBO bound for the member part.** Σ_{d≥0} (1/τ)(1 − 1/τ)^d = 1 for every τ > 1. By the triangle inequality, ‖h_member‖_1 ≤ Σ_k |w_k|, with equality when all w_k ≥ 0. The DC gain is Σ_k w_k. Hence |a_t| ≤ (Σ|w_k|) sup_s |I_s|. Convolving with the soma kernel (ℓ1 norm 1) does not increase this bound.
- **Soma boundedness (proof sketch, induction).** Take V_0 = 0, |a_t| ≤ A, λ = 1/τ_s ∈ (0, 1] and M = max(A, θ). Suppose V_{t−1} ∈ [−A, M]. The pre-reset value U_t = (1−λ)V_{t−1} + λ a_t lies in [−A, M]. If U_t ≥ θ, then V_t = U_t − θ ∈ [0, M − θ]; otherwise V_t = U_t. Either way V_t ∈ [−A, M]. The firing rate is also bounded: a soma driven by a constant a > θ fires at long-run rate ≈ a/θ per step or less, by the standard integrate-and-fire balance. This rate statement is heuristic and not checked against a source.
- **The f-LIF kernels.** The open-loop pred weights are not summable: Σ_{d<N} b_d = N^α/Γ(α+1) by telescoping. The fractional integral alone is not BIBO stable. The closed loop with τ = 2 is stable; numerically Σ_{d<2000} g_d = 0.975, 0.860 and 0.997 for α = 0.5, 0.3 and 0.7, approaching the continuous DC gain 1 slowly because of the t^{−α−1} tail.
- **Gradient through time.** For a non-resetting member, ∂v_{t,k}/∂I_{t−d} = (1/τ_k)(1 − 1/τ_k)^d exactly, and the slowest member sets the decay rate. Decay of a past input's weight at lag N−1, relative to lag 0:

  | N | slowest pop LIF member (31/32)^N | fastest member (3/4)^N | f-LIF open-loop b_{N−1}/b_0 | f-LIF closed-loop g_{N−1}/g_0 |
  |---|---|---|---|---|
  | 11 | 0.705 | 0.042 | 0.154 | 0.0185 |
  | 16 | 0.602 | 0.010 | 0.127 | 0.0116 |
  | 24 | 0.467 | 0.0010 | 0.103 | 0.0068 |

  f-LIF columns are for α = 0.5. The soma's surrogate gradient and the reset add further factors that are not modelled here.
- **Crossover lags.** b_d/b_0 first exceeds (31/32)^d at d = 94 (α = 0.5), 48 (α = 0.7) and 149 (α = 0.3). |g_d|/g_0 first exceeds it at d = 265, 311 and 246. Power-law memory beats pop LIF's slowest exponential only beyond about 50–300 steps, far beyond N = 11–24.

### Gaps
- I did not find a published boundedness theorem for subtractive-reset LIF neurons stated in this form; the induction above is elementary.
- Gradient bounds that include surrogate derivatives through a spiking soma were not researched.

## Q6. Machine-learning papers that already use SOE / multi-exponential states to emulate fractional or long memory

### Takeaway
The idea "mixture of exponential time scales ⇒ approximate power-law memory" is established in machine learning and neuroscience:
- Mahto et al. (ICLR 2021) derive that an LSTM needs an Inverse-Gamma distribution of unit time scales to produce power-law decay.
- Diagonal state-space models (S4D, LRU) are exactly learnable sums of complex exponentials.
- DH-SNN uses learnable heterogeneous dendritic time constants, and pop LIF is built in the same style.
- Drew & Abbott (2006) build power-law adaptation from cascades of processes over a wide range of time scales.

I found no SNN paper that uses an SOE bank to emulate a **Caputo / f-LIF** neuron with approximation guarantees. The fractional-order SNN line (Ge et al., ICLR 2026, spikeDE) keeps the full history instead.

### Cited Findings
- **Mahto, Vo, Turek, Huth, ICLR 2021.** Language dependencies decay as a power law. Section 2.2 asks for a timescale density P(T) with ∫ P(T) e^{−t/T} dT ∝ power law (eq. 4) and finds that P(T) is Inverse Gamma with shape α = d and scale β = 1 (derivation in their §A.1). LSTM unit timescales are set by the forget-gate bias, T = −1/log f_0 = 1/log(1 + e^{−b_f}) (eq. 2). Trained LSTMs approximate this distribution, and imposing it improves perplexity, especially for rare words — [arXiv:2009.12727](https://arxiv.org/abs/2009.12727)
- **S4D** (Gu, Gupta, Goel, Ré, NeurIPS 2022). The kernel is a Vandermonde product K = (Bᵀ ∘ C) · V_L(A) (eq. 7), i.e. a sum of N (complex) exponentials. It is computable in O(N + L) operations and space in principle. The diagonal restriction recovers S4's kernel in the infinite-state limit — [arXiv:2206.11893](https://arxiv.org/abs/2206.11893)
- **LRU** (Orvieto et al. 2023). A linear diagonal recurrence with eigenvalues exp(−ν + iθ), i.e. an exponential sum with learnable complex rates and a stability-preserving parameterization — [arXiv:2303.06349](https://arxiv.org/abs/2303.06349)
- **DH-SNN** (Zheng et al., Nat. Commun. 15:277, 2024). A LIF neuron with temporal dendritic heterogeneity: branches with learnable heterogeneous timing factors capture multi-timescale dynamics. Gains are reported on speech, EEG, visual and robot place-recognition benchmarks — [Nature Communications](https://www.nature.com/articles/s41467-023-44614-z). The project's pop LIF arrangement is described in code as "the v3 arrangement, DH-SNN style" ([neurons.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/neurons.py) `PopulationFLIF` docstring)
- **Drew & Abbott**, J. Neurophysiol. 96(2) (2006) 826–833. Scale-invariant power-law adaptation models, including a spiking model built "from a nested cascade of processes that can be tuned to a wide range of time delays" — [Penn State Pure record](https://pure.psu.edu/en/publications/models-and-properties-of-power-law-adaptation-in-neural-systems/) (abstract only)
- **Ge et al., "Fractional-order Spiking Neural Network"** (arXiv:2507.16937, v3 March 2026, ICLR 2026). A fractional-order SNN framework and the spikeDE toolbox. Fractional neurons capture long-term dependencies, which first-order LIF ODEs do not — [arXiv:2507.16937](https://arxiv.org/abs/2507.16937). This is the project's f-LIF reference implementation ([neurons.py](/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_flif_v1/forecasting/neurons.py) header)

### Inferences
- **Closed form behind Mahto et al.'s result (derivation).** If the rate 1/T ~ Gamma(shape d, rate b), then E[e^{−t/T}] = (1 + t/b)^{−d}. This is the Laplace transform of a Gamma variable: an exact power-law-type (Lomax) kernel built from a continuous exponential mixture. In the language of Q1, the spectral density is the Gamma density in rate. pop LIF's four fixed τ are a 4-point discretization of some such density, and the trapezoidal weighting of Q2 (w_k ∝ τ_k^{1−β}) is one principled choice.
- **Position for the contribution.**
  - The SOE ↔ power-law link is classical. Its numerical-analysis version (Q2) and its machine-learning version (Mahto; S4D/LRU as exponential sums; DH-SNN) are both well established.
  - A defensible pop LIF claim is narrower. pop LIF replaces the O(T) history of an f-LIF with an O(K) diffusive-representation state. With K = 4 and the present grid it spans only rates in [1/32, 1/4] per step, which Q3 quantifies, so on 11–24-token windows it is a multi-timescale exponential memory, not a fractional one.
  - Claims that pop LIF "is" or "approximates" a fractional neuron would need either fast members (τ ≈ 1–2) or a demonstration on the continuous-time kernel, and should cite the theorems in Q2 together with the measured errors.

### Gaps
- I did not find an ML or SNN paper that explicitly trains an SOE bank to match Caputo / Mittag-Leffler kernels in a spiking neuron with stated error bounds. Absence is not proof; the search was limited to the queries listed in the session.
- I did not open the full text of Drew & Abbott or DH-SNN, so their exact kernel equations are not quoted.
- Recent SSM papers that explicitly target power-law kernels (2024–2026) were not searched beyond S4D/LRU.
