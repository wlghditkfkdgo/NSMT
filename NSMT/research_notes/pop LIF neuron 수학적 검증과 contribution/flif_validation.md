# How the f-LIF paper (Ge et al., ICLR 2026) and related fractional / power-law-memory spiking neuron papers validate their neuron, mathematically and empirically

Scope note (2026-11-28). These sources were opened directly in this session:
- the f-LIF paper's full text, arXiv:2507.16937 **v3** (1 Mar 2026, "Accepted to ICLR 2026"), PDF converted to text and checked against the arXiv HTML for the formulas;
- the OpenReview forum NJhBSLJ0nL (all reviews, author responses, meta-review), retrieved as JSON through the OpenReview search API;
- the PhysAGI/spikeDE GitHub repo (README, solver tutorial, `spikeDE/solver.py`, ICLR release scripts);
- the OpenReview forum SDhAA8uvvX (DF-SNN, NeurIPS 2026: reviews, rebuttal, decision);
- full PDFs of arXiv:2609.36314 (FRAC), arXiv:2609.10882 (topical review on fractional-order hardware) and arXiv:2606.12895 (LongSpike);
- OpenAlex abstracts for the remaining papers.

Anything not opened is marked **[unverified]**. Section, equation, table and theorem numbers follow arXiv v3. Equation numbers 55–67 (energy) are confirmed to sit in Appendix D.3. "pop LIF" refers to the user's neuron as defined in the task. Every statement about pop LIF is my own inference.

## Q1. Which definitions, theorems, propositions and lemmas does the f-LIF paper state, and what is proved versus only argued (including the energy and complexity formulas)?

### Takeaway
The paper (v3) states **2 definitions, 1 proposition, 2 theorems (plus a restated "Theorem 3"), 1 corollary, 7 remarks, and no lemmas**. It also has a complexity paragraph (App. C.5) and an energy-accounting model (App. D.3, eqs. 55–73).

Everything it proves is a single-neuron, subthreshold (no reset), linear result:
- relaxation under a constant input (Prop. 1);
- growth of the response to a constant perturbation (Thm. 1);
- irrationality of the f-IF transfer function, i.e. no finite LIF ensemble reproduces it (Thm. 2);
- a spike-train corollary built on a constructed input (Cor. 1).

There is no theorem on well-posedness with reset, network-level stability, gradients, or finite-horizon approximation. The robustness and irreducibility theorems and the corollary were **added during the ICLR rebuttal**. The original "Theorem 1" (long memory) was downgraded to Proposition 1 at a reviewer's request.

### Cited Findings
**Definitions and set-up (Sec. 2–3)**
- **Definition 1 (Caputo fractional derivative)**, for α ∈ (0,1]: D^α y(t) = (1/Γ(1−α)) ∫₀ᵗ (t−τ)^{−α} y′(τ) dτ (eq. 1). Remark 1 argues the α → 1 limit through the Laplace transform, L{D^α f} = s^α F(s) − s^{α−1} f(0), citing Diethelm 2010, Thm. 7.1 — [arXiv:2507.16937v3](https://arxiv.org/abs/2507.16937)
- f-IF is τ D^α U = R I_in (eq. 10); f-LIF is τ D^α U = −U + R I_in (eq. 11). Spikes and reset follow the integer-order rules S = H(U − θ), soft or hard reset (eq. 6) — [arXiv v3, Sec. 3.1](https://arxiv.org/abs/2507.16937)
- The discretization is the fractional Adams–Bashforth–Moulton (ABM) predictor (eq. 12): y_k = y₀ + (1/Γ(α)) Σ_{j<k} μ_{j,k} f(t_j, y_j), with μ_{j,k} = (h^α/α)[(k−j)^α − (k−1−j)^α]. The paper claims that at α = 1, eq. 12 "reduces exactly to the Euler method (7)" — [arXiv v3](https://arxiv.org/abs/2507.16937)
- The discrete charge step (eq. 13) is U_k = U₀ + Σ_{m=0}^{k−1} c_m^{(α)} (−U_{k−1−m} + X_{k−m}), with c_m^{(α)} = [(m+1)^α − m^α]/(τ^α α Γ(α)) (formula checked in the arXiv HTML alttext).

**Remark 2 and the short-memory claims**
- Remark 2 says c_m is causal and power-law. At α → 1, c_m = 1/τ, and first differences of eq. 13 give back the Euler recursion (9).
- Sums can be truncated to a window M (the "short-memory principle", citing Deng 2007 and Podlubny 1999).
- The paper claims "full-memory case can be computed in O(N log N)" with FFT convolution (citing Mathieu et al. 2013), and O(NM) with the window — [arXiv v3, Sec. 3.1](https://arxiv.org/abs/2507.16937)
- App. B.3 derives the tail c_m ∝ (m+1)^α − m^α ≈ α m^{α−1} for large m, and Fig. 8 plots c_m — [arXiv v3, App. B.3](https://arxiv.org/abs/2507.16937)

**Proposition 1 (Long-memory behavior), proof in App. C.1**
- Assumptions: constant input I_c, subthreshold, no spiking.
- Statement: U^LIF(t) = RI_c + (U₀ − RI_c) e^{−t/τ}, and U^{f-LIF}(t) = RI_c + (U₀ − RI_c) E_α(−t^α/τ) (Mittag-Leffler function).
- For 0 < α < 1: an initial stretched-exponential decay, then a power-law tail "E_α(−t^α/τ^α) ∼ τ^α/(Γ(1−α) t^α)".
- Proof method: an integrating factor (LIF), and the Laplace transform plus the inverse L⁻¹{s^{α−1}/(s^α + a)} = E_α(−a t^α) (f-LIF). The tail is taken from Diethelm 2010, Thm. 4.3 — [arXiv v3, Sec. 3.2 & App. C.1](https://arxiv.org/abs/2507.16937)
- Remark 3 adds an argument, not a proof: LIF is "Markovian", while the t^{−α} tail "enabl[es] the f-LIF to naturally capture long-term temporal correlations" — [arXiv v3](https://arxiv.org/abs/2507.16937)

**Theorem 1 (Robustness of f-SNN), proof in App. C.2**
- Set-up: f-IF only (τ D^α U = R I_in), 0 < α < 1, U₀ = 0, constant I_c plus a constant perturbation ε with |ε| ≪ I_c.
- Membrane result: ΔU^{f-IF}(t) = Rε t^α / (τ Γ(α+1)) ("sub-linear growth"), against ΔU^IF = Rε t/τ.
- Spike-time result: |Δt_s^{f-IF}| ∝ ε · I_c^{−(1+1/α)}, against ∝ ε · I_c^{−2}. So the fractional model has "enhanced spike timing robustness for high input currents".
- Proof: the Volterra form (Diethelm Lemma 6.2), the closed-form integral, then a first-order Taylor expansion of the first-spike time t_s = (θτΓ(α+1)/(R I_c))^{1/α}.
- The appendix itself concludes: "a nuanced robustness profile, with distinct advantages in specific operational regimes rather than universal superiority" — [arXiv v3, Sec. 3.2 & App. C.2](https://arxiv.org/abs/2507.16937)

**Theorem 2 (Irreducibility of f-IF dynamics to finite classic LIF ensembles), restated as "Theorem 3 (Playback)", proof in App. C.3**
- Statement: no finite W, weights {φ_i} and leak factors {β_i} give Σ_i φ_i U_k^{LIF(β_i)} ≡ U_k^{f-IF} for all k "for general input X_k". "The impulse response error of the approximation is O(k^{α−1})". Equivalence holds "if and only if W → ∞, specifically as an integral over a continuum of leak factors."
- The analysis switches to the **Grünwald–Letnikov** form. Definition 2, eqs. 37–39: Σ_{j=0}^k c_j^{(α)} U_{k−j} = X_k with c_j = (−1)^j binom(α, j). The paper says "the analysis here does not restrict the implementation."
- Step 1: the Z-transform gives H(z) = (1 − z⁻¹)^{−α}, which is non-rational (a branch point at z = 1). A finite bank Σ φ_i/(1 − β_i z⁻¹) is rational of degree ≤ W. "A discrete-time LTI system has a finite-dimensional state-space realization if and only if its transfer function is rational."
- Step 2: the impulse responses compare as h_k^{f-IF} = Γ(k+α)/(Γ(α)Γ(k+1)) ∼ k^{α−1}/Γ(α), against |ĥ_k| ≤ (Σ|φ_i|) β_max^k. This gives the tail lower bound |ĥ_k − h_k| > ½|h_k| ∼ k^{α−1}/(2Γ(α)).
- Step 3, the continuous-mixture result: by a Beta-function identity, h_m = ∫₀¹ β^m dν_α(β) with dν_α(β) = β^{α−1}(1−β)^{−α}/B(α, 1−α) dβ. By Fubini, U_k^{f-IF} = ∫₀¹ U_k^{LIF(β)} dν_α(β). In the paper's words, "the fractional neuron state is a continuous mixture of integer-order LIF neurons" — [arXiv v3, Sec. 3.2 & App. C.3](https://arxiv.org/abs/2507.16937)
- Remark 5 claims a single f-IF neuron "represents a continuum of timescales that would require infinitely many integer-order SNN units". Remark 6: "A finite sum of exponentials can never exactly match a power law tail" — [arXiv v3](https://arxiv.org/abs/2507.16937)

**Corollary 1 (Spike train irreducibility), proof in App. C.4**
- Statement: for 0 < α < 1, any finite LIF bank with β_i ∈ (0,1), and any Boolean f: {0,1}^W → {0,1}, there exist an input sequence and a threshold θ with S_k^{f-IF} ≠ f(S_k^{LIF(β_1)}, …, S_k^{LIF(β_W)}) for some k.
- Proof by construction: an "impulse-silent-trigger" input with X₀ = A = 1, zeros up to T−1, and X_T = δ = ½ h_T, then θ = (5/4) h_T, with T large. A case split on f(0,…,0) finishes it — [arXiv v3, App. C.4](https://arxiv.org/abs/2507.16937)

**Complexity (App. C.5)**
- Direct form: Σ_k (C + O(k)) = O(NC + N²). With FFT: O(NC + N log N).
- Memory: O(P + Nd), reducible to O(Md) with the short-memory window.
- These are stated as operation counts; no proof and no error bound for truncation — [arXiv v3, App. C.5](https://arxiv.org/abs/2507.16937)

**Energy (App. D.3, eqs. 55–73), added during the rebuttal**
- Convention: 45 nm, 32-bit floating point, E_MAC = 4.6 pJ, E_AC = 0.9 pJ, κ := E_MAC/E_AC.
- LIF per neuron over T steps (eqs. 55–60): E_update,in = Tκ, E_leak = Tκ, E_update,sum = T, E_cmp = T, E_spike = Tρ(2κ+1) (hard reset, "arithmetic gating"). Total: T[(2+2ρ)κ + (2+ρ)] E_AC.
- f-LIF (eqs. 61–64): E_update+leak = T·log₂T·(κ+1) (FFT-style "merged" update), E_cmp = T, E_spike = Tρ(2κ+1). Total: T[(κ+1) log₂T + 1 + ρ(2κ+1)] E_AC.
- Network energy:
  - eq. 65: E_Spikformer = E_MAC·FLOPs(first conv) + E_AC·(Σ SOPs over conv, FC and SSA);
  - eq. 66: SOPs(l) = ρ × T × FLOPs(l);
  - eq. 67: E_total = E_Spikformer + E_neuron × N_neurons — [arXiv v3, App. D.3](https://arxiv.org/abs/2507.16937)
- Reported Spikformer numbers (Tables 16–17):

  | Neuron | Synaptic (nJ) | Neuron (nJ) | Total (mJ) | Split (synaptic / neuron) |
  |---|---|---|---|---|
  | LIF | 2,698,236.13 | 235,486.99 | 2.933723 | 92.0 % / 8.0 % |
  | f-LIF | 2,490,467.47 | 421,324.24 | 2.911792 | 85.5 % / 14.5 % |

  The authors attribute the near-parity to f-LIF's lower firing rates (Fig. 12, per-layer rates) — [arXiv v3, App. D.3](https://arxiv.org/abs/2507.16937)
- Before the rebuttal, energy covered synaptic operations only. Reviewer xtnY: "The energy consumption analysis of SNNs only includes synaptic analysis, while the energy consumption of the neurons themselves should also be compared." The authors replied that "there is no widely adopted methodology for the intrinsic energy of neurons" and added D.3 — [OpenReview NJhBSLJ0nL](https://openreview.net/forum?id=NJhBSLJ0nL)

**Rebuttal history of the theory**
- The submitted version had only the long-memory result, then called "Theorem 1". Reviewer 3jw6 found it "somewhat modest to be presented as a theorem, as it addresses only the constant input current case and relies on known solutions". The authors "renamed Theorem 1 as Proposition 1" and "added two new theorems" (robustness, irreducibility) — [OpenReview NJhBSLJ0nL, author comment "Weakness 3 & Question 1"](https://openreview.net/forum?id=NJhBSLJ0nL)
- Corollary 1 came in a second-round reply to 3jw6, who asked how membrane-level irreducibility "relates to the output of the neurons and hence the model expressivity" — [OpenReview NJhBSLJ0nL](https://openreview.net/forum?id=NJhBSLJ0nL)

### Inferences
**Things the paper does not prove**
- There is no existence/uniqueness or boundedness result for the model with threshold and reset. Every proof drops reset (Prop. 1 assumes subthreshold; Thms. 1–2 are linear and resetless; Cor. 1 never applies a reset).
- There is no gradient or vanishing-gradient analysis, and no network-level stability result. Reviewer XVNF asked for these; the meta-review lists them as outstanding (see Q5).
- The robustness theorem covers f-IF, not the f-LIF used in experiments. The irreducibility theorem also covers f-IF only. For f-LIF the impulse-response tail is t^{−α−1}, as FRAC's eq. 8 states for g_{α,λ} (Q4). The paper never states the f-LIF version.

**Internal inconsistencies and errors (my own reading of v3; not raised by reviewers)**
- (a) **τ versus τ^α.** Eq. 15 uses E_α(−t^α/τ), consistent with τD^α. The stated tail and c_m use τ^α, consistent with a τ^α D^α convention. ABM applied to eq. 11 gives a factor 1/(τ α Γ(α)), not 1/(τ^α α Γ(α)).
- (b) **Index shift.** Eq. 13 pairs −U_{k−1−m} with X_{k−m}, whereas eq. 12 evaluates both at index j = k−1−m.
- (c) **O versus Ω.** Thm. 2 says the error is "O(k^{α−1})", but the proof shows a lower bound, i.e. Ω(k^{α−1}). The statement also allows β_i ∈ (0,1], while the proof uses |β_i| < 1.
- (d) **An error in Corollary 1's proof (eq. 51).** The proof asserts U_k^{f-IF} = A·h_k ≤ A·h₀ = 1 < θ for 0 < k < T. But h₀ = 1 and h_T → 0, so θ = (5/4) h_T < 1. The f-IF neuron (and the LIF members) therefore cross θ at k = 0, and resets are ignored. Case 2 can be repaired by testing at k = T−1 only. Even so, the corollary is really about non-resetting threshold readouts.
- (e) **Theorem 1's "robustness" is not a relative advantage.** From eq. 35, U_clean = R I_c t^α/(τΓ(α+1)), so ΔU/U_clean = ε/I_c, identical for IF and f-IF. The signal grows sub-linearly by exactly the same factor as the perturbation.

**What this means for pop LIF**
- pop LIF's mixed member signal a_t = Σ_k w_k v_{t+1,k} is exactly the object Û_k of Thm. 2: a finite bank of resetless LIF members with readout weights. Member k has leak β_k = 1 − 1/τ_k ∈ {0.75, 0.875, 0.9375, 0.96875} and input gain 1/τ_k. So Thm. 2 applies verbatim: a_t cannot equal an f-IF membrane for all k. Thm. 2's own proof also gives the "ideal" target: a Beta(α, 1−α)-shaped density over β.
- Equivalent statements one could prove for pop LIF:
  - a Prop.-1 analogue, the closed-form step response a(t) = I Σ_k w_k (1 − β_k^t);
  - a kernel or transfer-function statement (rational, degree 4);
  - a finite-horizon approximation bound, à la FRAC Thm. 2 / Jiang et al. (Q2, Q4), which is the claim that matters (Q5).

### Gaps
- I did not compare the ICLR camera-ready PDF (proceedings.iclr.cc) with arXiv v3. Numbering could differ; arXiv v3 postdates acceptance, so it is probably the camera-ready.
- Which network and dataset produced the Tables 16–17 energy numbers (Spikformer, T × FLOPs as listed) is not stated in the text I read.
- The paper never states the ABM predictor's error order. It cites Diethelm, Ford & Freed 2004 (Numer. Algorithms 36:31–52) for the error analysis; I did not open that paper.

## Q2. Which numerical schemes are analysed or implemented, and with what error or complexity statements?

### Takeaway
The paper describes the **ABM predictor** (eq. 12), proves its theory with the **Grünwald–Letnikov** form, and advertises a short-memory window M and FFT acceleration. None of these come with an error bound in the paper.

The released toolbox has four single-order solvers (GL, product trapezoidal, L1, Adams–Bashforth predictor) plus multi-term GL, a `memory` truncation argument and a fractional adjoint. Their accuracy orders are stated only in the docs. The README and ICLR release scripts default to `gl`, and the solver file contains no FFT code, so the O(N log N) and "T log₂T" energy claims describe an implementation the repo does not ship.

The numerical-analysis and hardware literature supplies the missing quantitative statements: truncation length ∝ ε^{−1/α}, and sum-of-exponentials (SOE) size O(log N_T).

### Cited Findings
**In the paper**
- Main text: "We instead use the fractional Adams–Bashforth–Moulton (ABM) predictor discretization (Diethelm et al., 2004)". The Theorem 2 analysis instead uses the GL sum (eqs. 37–39): "our f-SNN toolbox spikeDE supports multiple fractional definitions, including Caputo, GL, and others" — [arXiv v3, Sec. 3.1 & App. C.3](https://arxiv.org/abs/2507.16937)
- Short-memory window M: O(NM) time and O(Md) storage. Full memory via FFT: O(N log N) (Sec. 3.1, App. C.5). Fig. 7 shows "dense connections" across time steps within a layer — [arXiv v3](https://arxiv.org/abs/2507.16937)

**In the toolbox documentation**
- The solver tutorial lists the methods as follows, and recommends `gl` "for most applications" — [spikeDE docs/tutorials/basics/solver.md](https://github.com/PhysAGI/spikeDE/blob/main/docs/tutorials/basics/solver.md):

  | Method | Type | Formulation | Multi-term | Accuracy |
  |---|---|---|---|---|
  | `gl` | Explicit | Riemann-Liouville | Yes | O(h) |
  | `trap` | "Implicit-like" | Riemann-Liouville | Falls back to `gl` | O(h²) |
  | `l1` | Explicit | Caputo | Falls back to `gl` | O(h^{2−α}) |
  | `pred` | Explicit | Caputo | Falls back to `gl` | O(h) |

- The tutorial's GL justification: "first-order accuracy O(h), which is sufficient for most deep learning applications where stochastic gradient noise dominates numerical error". On memory length: "A memory length of 50–200 steps often provides an excellent trade-off between speed and accuracy for inference" — [solver.md](https://github.com/PhysAGI/spikeDE/blob/main/docs/tutorials/basics/solver.md)

**In the code**
- `solver.py`: GL coefficients come from the recursion c₀ = 1, c_j = (1 − (1+α)/j) c_{j−1}. The AB predictor weights are b_{j,k+1} = h^α/(αΓ(α))[(k+1−j)^α − (k−j)^α]. `get_memory_bounds` reduces "O(N²) to O(N·M)". The convolution is a Python loop over the history. The file also has `GrunwaldLetnikovMultitermSNN` (distributed or multi-term orders) and `fdeint_adjoint` — [spikeDE/solver.py](https://github.com/PhysAGI/spikeDE/blob/main/spikeDE/solver.py)
- A case-insensitive search of `spikeDE/solver.py` (main branch, last push 2026-02-28) found **zero occurrences of "fft"** (my check) — [solver.py](https://github.com/PhysAGI/spikeDE/blob/main/spikeDE/solver.py)
- The README quick-start uses `integrator='fdeint', alpha=0.7, method='gl'`. Per-layer α and `learn_alpha=True` are supported — [spikeDE README](https://github.com/PhysAGI/spikeDE/blob/main/README.md)
- The ICLR release graph script `run_sgcn_cora.sh` runs `--integrator fdeint --tau 2.0 --alpha 0.9 --method gl --tau_learnable` — [run_sgcn_cora.sh](https://github.com/PhysAGI/spikeDE/blob/main/examples/ICLR_Release/Graph/scripts/run_sgcn_cora.sh)
- The neuromorphic release scripts run N-Caltech101 Spikformer with `--alpha 0.1 -b 32` and HarDVS CNN with `--alpha 0.8 -b 32` — [Neuromorphic README](https://github.com/PhysAGI/spikeDE/blob/main/examples/ICLR_Release/Neuromorphic/README.md)
- The paper's own `LIFNeuron` listing (App. E) computes dv_dt = (−v + I)/τ − spike.detach()·θ/τ, i.e. a soft reset folded into the derivative. Under fractional integration, reset events therefore enter the power-law history — [arXiv v3, App. E](https://arxiv.org/abs/2507.16937)

**Measured cost (rebuttal)**
- Table A3: HarDVS, CNN, T = 8:

  | Model | Train FPS | Test FPS | Peak memory | Accuracy |
  |---|---|---|---|---|
  | LIF, snnTorch | 125.85 | 258.26 | 12.89 GB | 0.4610 |
  | LIF, SpikingJelly | 143.58 | 276.20 | 12.36 GB | 0.4626 |
  | f-LIF, full memory | 126.77 | 260.24 | 13.84 GB | 0.4766 |
  | f-LIF, M = 1 | 167.83 | 344.79 | 13.84 GB | 0.4518 |
  | f-LIF, M = 2 | 147.67 | 308.72 | 13.84 GB | 0.4656 |
  | f-LIF, M = 4 | 138.70 | 268.23 | 13.84 GB | 0.4712 |
  | f-LIF, adjoint | 98.74 | 238.23 | 9.35 GB | 0.4752 |

  — [OpenReview NJhBSLJ0nL](https://openreview.net/forum?id=NJhBSLJ0nL)

**Quantitative error and cost statements from other sources**
- The hardware review derives that "the retained history needed to hold the truncation error below a tolerance ε … scales as ε^{−1/α}". It adds a second limit: in fixed point "the weights themselves underflow, so word length caps the usable history". Its table gives N(α, 10⁻²) = 5.2 × 10¹⁹ for α = 0.1 but only 150, 47 and 14 for α = 0.7, 0.8 and 0.9. It concludes that no practical word length serves α below about 0.27 in direct form — [arXiv:2609.10882](https://arxiv.org/abs/2609.10882)
- The same review names a "fourth route" that "no hardware in this review takes":
  - fast and oblivious convolution quadrature (O(N log N) operations, O(log N) active memory);
  - Ford & Simpson's logarithmically nested mesh;
  - MacDonald et al.'s adaptive memory for GL;
  - Jiang et al.'s sum of exponentials, which "bound[s] how many terms a stated tolerance over a stated window requires".

  "In every case the state is a few accumulators rather than a buffer of samples" — [arXiv:2609.10882, Sec. 2.5](https://arxiv.org/abs/2609.10882)
- Jiang, Zhang, Zhang & Zhang (Commun. Comput. Phys.) build an SOE approximation of the kernel t^{−1−α} on [Δt, T] with uniform absolute error ε. "The number of exponentials N_exp needed is of order O(log N_T) for T ≫ 1 or O(log² N_T) for T ≈ 1 for fixed accuracy ε." Storage is O(N_S N_exp) and work O(N_S N_T N_exp), with a stability and error analysis — [Jiang et al., doi:10.4208/cicp.oa-2016-0136](https://doi.org/10.4208/cicp.oa-2016-0136). OpenAlex dates it 2018; the review cites 21(3):650–678, 2017.

### Inferences
- The scheme used in each reported experiment is ambiguous:
  - the text says ABM;
  - the release scripts and README use `gl`;
  - the DF-SNN authors later said "the initial submission retained the original f-SNN paper's ABM results" (Q4).

  A matched-solver baseline is therefore a recognised confound (Q5).
- The paper's energy formula eq. 61 charges T·log₂T·(κ+1) per neuron, which assumes FFT convolution. The released GL/AB solvers are direct-form, i.e. O(k) multiply-accumulates at step k and O(T²) in total. The f-LIF neuron energy in Table 17 is therefore a lower bound for the shipped code.
- For pop LIF the matching statement is simple: constant per-step cost, O(TK) with K = 4 member updates. Each member needs one leak multiply, one input multiply and one add. Mixing adds K multiply-accumulates, and the soma is one LIF update. There is no history buffer. pop LIF is itself a 4-term SOE with a fixed geometric grid (q = 2, τ₀ = 4), i.e. an instance of the "fourth route" the hardware review describes.

### Gaps
- I found no published error bound for the ABM predictor or the short-memory truncation applied to resetting spiking neurons (thresholds and resets break the smoothness the classical bounds assume).
- I did not open Deng 2007 (short-memory principle) or Diethelm–Ford–Freed 2004.

## Q3. Which experiments support the theory, and how are the results reported (seeds, std, choice of α, memory length, energy)?

### Takeaway
The empirical validation is broad but shallow:
- **Neuromorphic and static vision:** single-run numbers with no std, and α picked by tuning without a stated validation split.
- **Graphs:** 20 runs with mean ± std.
- **Ablations:** α sweeps, a learnable-α run, width, f-IF versus IF, and the short-memory window M, all on one or two datasets.
- **Robustness:** five synthetic corruptions with single-run scores.

There is **no synthetic task that isolates long memory**, no measurement of the memory kernel inside trained networks, and no time-series forecasting.

Several "f-SNN" gains appear at **α = 1.0**, where f-LIF is supposed to reduce to LIF. That points to implementation differences rather than fractional memory.

### Cited Findings
**Neuromorphic results (Table 1), accuracy as a fraction, single numbers with no std**

| Dataset (backbone) | LIF, SpikingJelly | LIF, snnTorch | f-LIF |
|---|---|---|---|
| N-MNIST | 0.9927 | 0.9908 | 0.9948 |
| DVS-Lip | 0.4241 | 0.3271 | 0.4342 |
| DVS128Gesture (CNN) | 0.9340 | 0.8899 | 0.9480 |
| DVS128Gesture (Transformer) | 0.9514 | 0.8715 | 0.9583 |
| N-Caltech101 (CNN) | 0.6682 | 0.6521 | 0.7026 |
| N-Caltech101 (Transformer) | 0.7263 | 0.6567 | 0.7627 |
| HarDVS (CNN, T = 8) | 0.4610 | 0.4626 | 0.4766 |
| HarDVS (Transformer, T = 8) | 0.4520 | 0.4614 | 0.4723 |

- "During experiments, the optimal α is obtained via hyperparameter tuning". N-Caltech101 "is split into training and test sets with an 8:2 ratio" — [arXiv v3, Sec. 4.1, Table 1](https://arxiv.org/abs/2507.16937)
- Training set-up: N-MNIST uses batch 512, T = 16, 100 epochs, Adam. The other datasets use the SpikingJelly frame pipeline, T = 16 (HarDVS T = 8), batch 16, 128 × 128 input, 200 epochs for CNN and 500 for Transformer (DVSNet-style CNN, Spikformer backbone) — [arXiv v3, Sec. 4.1 & App. D.1.2](https://arxiv.org/abs/2507.16937)

**Graphs**
- SGCN and DRSGNN on Cora, Citeseer, Pubmed, Photo, Computers and ogbn-arxiv. Poisson encoding, N = 100 time steps, batch 32, split 0.7/0.2/0.1. "All experiments are run independently 20 times; we report the mean and standard deviation."
- Example: SGCN-Cora gives 81.81 ± 0.69 (SpikingJelly), 83.12 ± 1.41 (snnTorch) and 88.08 ± 0.58 (f-SNN) — [arXiv v3, Sec. 4.2, Table 2](https://arxiv.org/abs/2507.16937)
- Best α per dataset (Table 4):

  | Model | Cora | Citeseer | Pubmed | Photo | Computers | ogbn-arxiv |
  |---|---|---|---|---|---|---|
  | SGNN | 0.3 | 0.3 | 0.9 | 1.0 | 0.8 | 1.0 |
  | DRSGNN | 0.3 | 0.3 | 0.8 | 1.0 | 0.8 | 1.0 |

  Yet at α = 1.0, Table 2 still shows f-SNN well above the SpikingJelly baseline:
  - SGCN-Photo: 92.49 against 87.72;
  - DRSGNN-Photo: 91.93 against 88.31;
  - DRSGNN-ogbn-arxiv: 53.13 against 50.13

  — [arXiv v3, Tables 2 & 4](https://arxiv.org/abs/2507.16937)
- The graph energy figure (Fig. 6a) is described as "higher accuracy and significantly lower energy consumption across datasets"; details are deferred to D.3 — [arXiv v3, Sec. 4.2](https://arxiv.org/abs/2507.16937)
- Link prediction (Table 5, MSG backbone, ± std): Computers 94.65 ± 0.73 → 94.91 ± 0.12, Physics 93.43 ± 0.16 → 96.57 ± 0.08 — [arXiv v3, App. D.2.1](https://arxiv.org/abs/2507.16937)

**α ablations**
- DVS128Gesture, CNN (Table 6):

  | α | 0.2 | 0.4 | 0.5 | 0.6 | 0.8 | 1.0 | learnable |
  |---|---|---|---|---|---|---|---|
  | Accuracy | 0.9336 | 0.9236 | 0.9480 | 0.9193 | 0.9143 | 0.9340 | 0.9362 (final α 0.5083) |

  The paper reads this as "the network does not achieve optimal performance when α = 1, which further validates the superior performance of f-SNN" — [arXiv v3, App. D.2.2](https://arxiv.org/abs/2507.16937)
- Rebuttal Table A1, N-Caltech101 Spikformer:

  | α | 0.2 | 0.4 | 0.6 | 0.8 | 0.9 | 1.0 | learnable | LIF (SpikingJelly) |
  |---|---|---|---|---|---|---|---|---|
  | Accuracy | 0.7426 | 0.7325 | 0.7548 | 0.7595 | 0.7626 | 0.7421 | 0.7543 (final α 0.9106) | 0.7263 |

  — [OpenReview NJhBSLJ0nL](https://openreview.net/forum?id=NJhBSLJ0nL)
- Rebuttal Table C1, HarDVS Spikformer:

  | α | 0.1 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | LIF (SpikingJelly) |
  |---|---|---|---|---|---|---|---|
  | Accuracy | 0.4723 | 0.4695 | 0.4677 | 0.4683 | 0.4626 | 0.4621 | 0.4614 |

- Rebuttal Table A2, best α per dataset: DVS-Gesture 0.5, N-Caltech101 0.9, HarDVS 0.1, DVS-Lips 0.1.
- The authors' explanation: "On sparser neuromorphic datasets, the learned α tends to be smaller", and learnable α near 0 "risks gradient explosion due to the digamma function's behavior near the pole", so "manual tuning was chosen" — [OpenReview NJhBSLJ0nL](https://openreview.net/forum?id=NJhBSLJ0nL)

**Memory window M**
- Table 10, DVS128Gesture, batch 16, T = 16:

  | M | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
  |---|---|---|---|---|---|---|---|---|
  | Memory (GB) | 14.8 | 16.9 | 17.1 | 17.5 | 17.5 | 17.8 | 18.3 | 19.8 |
  | Test speed (imgs/s) | 190 | 183 | 175 | 163 | 156 | 153 | 151 | 151 |
  | Accuracy | 0.9175 | 0.9164 | 0.9158 | 0.9130 | 0.9158 | 0.9137 | 0.9270 | 0.9362 |

  — [arXiv v3, App. D.2.2, Table 10](https://arxiv.org/abs/2507.16937)
- HarDVS (Table A3): accuracy rises with the window, M = 1 → 2 → 4 → full gives 0.4518 → 0.4656 → 0.4712 → 0.4766 — [OpenReview NJhBSLJ0nL](https://openreview.net/forum?id=NJhBSLJ0nL)

**Other ablations and added experiments**
- Width (Table 7, N-Caltech101 at 128, 256 and 512 channels): f-LIF 0.7026 / 0.7416 / 0.7684, against SpikingJelly 0.6682 / 0.7053 / 0.7108 — [arXiv v3](https://arxiv.org/abs/2507.16937)
- Static datasets (Table 8, added in the rebuttal, T = 4):

  | Dataset (backbone) | LIF, SpikingJelly | f-LIF |
  |---|---|---|
  | CIFAR-10 (Spiking-ResNet-18) | 0.9134 | 0.9215 |
  | CIFAR-100 (Spiking-ResNet-18) | 0.6813 | 0.6874 |
  | ImageNet (Spikformer, 160 × 160) | 0.6637 | 0.6791 |

  — [arXiv v3, App. D.2.3](https://arxiv.org/abs/2507.16937)
- f-IF against IF (Table 9): DVS128Gesture 0.9383 against 0.9270, N-Caltech101 0.6923 against 0.6659 — [arXiv v3](https://arxiv.org/abs/2507.16937)
- Recurrent models (rebuttal Table C2, 18-language classification, 8:2 split): spiking GRU 0.827 → 0.829 and spiking LSTM 0.808 → 0.813 with f-IF — [OpenReview NJhBSLJ0nL](https://openreview.net/forum?id=NJhBSLJ0nL)

**Robustness**
- Five corruption types: Gaussian noise, a centre occlusion block, temporal truncation, temporal jitter and frame discarding (App. D.1.3).
- Score_j = Σ_i w_i · Perf_{i,j}/OriginalPerf_j × 100 with equal weights w_i = 1/N, i.e. each model is normalised by its own clean accuracy. Single numbers with no std.
- Scores (Tables 11–15; f-SNN / SpikingJelly / snnTorch):

  | Corruption | f-SNN | SpikingJelly | snnTorch |
  |---|---|---|---|
  | Noise | 95.96 | 78.81 | 79.12 |
  | Frame discard | 94.93 | 94.50 | 94.25 |
  | Jitter | 95.35 | 93.31 | 91.47 |
  | Truncation | 95.98 | 95.97 | 95.24 |
  | Occlusion | 90.02 | 82.08 | 88.10 |

  — [arXiv v3, App. D.2.4](https://arxiv.org/abs/2507.16937)
- Graph robustness: feature masking (Cora, Citeseer) and edge dropping (Photo, Computers), shown as curves (Figs. 9–10) — [arXiv v3](https://arxiv.org/abs/2507.16937)

**Baselines and fairness**
- The baselines are only SpikingJelly `LIFNode` and snnTorch `Leaky` — no ALIF, PLIF, PSN or multi-compartment neurons. The meta-review lists this as outstanding: "Broader baseline comparison with advanced integer-order neurons (ALIF/GLIF/PSN) mentioned but not exhaustively evaluated" — [OpenReview meta-review](https://openreview.net/forum?id=NJhBSLJ0nL)
- The SpikingJelly/snnTorch gap was probed after a reviewer suggestion. DVS-Lips: SpikingJelly with input decay 0.4241, without input decay 0.3645, snnTorch 0.3271, f-LIF 0.4342. The authors also note that "snnTorch's reset detaches hidden states", unlike SpikingJelly — [OpenReview NJhBSLJ0nL](https://openreview.net/forum?id=NJhBSLJ0nL)
- The paper says the graph swap "ensures our fractional adaptations have the same trainable parameters as the baselines". The released Cora script, however, passes `--tau_learnable` — [arXiv v3, Sec. 4.2](https://arxiv.org/abs/2507.16937); [run_sgcn_cora.sh](https://github.com/PhysAGI/spikeDE/blob/main/examples/ICLR_Release/Graph/scripts/run_sgcn_cora.sh)

### Inferences
- **No experiment tests the theory directly.** Nothing checks that the trained networks use power-law memory: no delayed-recall or heavy-tail synthetic task, no fitted kernel, no probe at long lags. The memory-window ablation (Tables 10 and A3) is the closest evidence. In Table 10, every window M ≤ 14 scores below the plain LIF baseline (0.9340), and only full memory (0.9362) beats it. These are single runs; the differences are ≤ 0.03.
- **Implementation confound.** Gains at α = 1.0 (Photo, ogbn-arxiv, and N-Caltech101 Table A1 with 0.7421 against 0.7263) show part of the "f-SNN" advantage comes from solver or wrapper differences:
  - ODE-wrapper semantics;
  - a reset inside the derivative scaled by θ/τ;
  - learnable τ.

  A matched α = 1 run through the same solver should be the baseline.
- **Inconsistent numbers.** The Table 10 full-memory accuracy (0.9362) equals the learnable-α result, not the Table 1 f-LIF value (0.9480). The Cora release script uses α = 0.9 while Table 4 says 0.3.
- **What pop LIF's validation would need,** to avoid the same objections:
  - multi-seed results;
  - a separate validation split for the hyperparameters (K, the τ grid, w initialisation, sign constraints);
  - a matched-implementation LIF baseline (one member, or every τ_k set equal);
  - a kernel-level probe;
  - a synthetic heavy-tail or Corollary-1-style impulse-delay task (FRAC E.1, Q4).

### Gaps
- Whether α was chosen on a validation set or the test set is not stated for the neuromorphic and static tasks.
- The energy figures for graphs (Fig. 6a) have no numbers in the text I read.
- I could not check the released training logs.

## Q4. Which other papers (2019–2026) propose fractional-order or long/power-law-memory spiking neurons, and how do they validate them?

### Takeaway
Three groups of related work exist:
1. **Biophysical fractional LIF models (2014–2022):** validated by simulation against experimental adaptation phenomena, and by circuits.
2. **Network-level fractional SNNs (2025–2026):** mostly from the same USTC group (Kang et al.): f-SNN, its distributed-order successor DF-SNN (NeurIPS 2026), and LongSpike. They are validated like f-SNN: a Mittag-Leffler proposition plus benchmarks, and multi-seed controls only when reviewers demanded them.
3. **Sum-of-exponentials approximations of fractional kernels:** the most pop-LIF-relevant theory, e.g. FRAC (NeurIPS 2026 Oral, non-spiking). FRAC proves that a geometric bank of first-order modes approximates the fractional ODE uniformly on a bounded horizon, and validates it with a heavy-tail synthetic task and ablations.

Separately, biology and the hardware literature argue that a few exponentials are enough over bounded ranges (Drew & Abbott 2006).

### Cited Findings
**Biophysical and dynamical fractional neuron models**
- **Teka, Marinov & Santamaria 2014 (PLoS Comput. Biol.).** A fractional LIF with α from 0 to 1. "By varying only the fractional exponent, our model can reproduce upward and downward spike adaptations found experimentally in neocortical pyramidal cells and tectal neurons in vitro." It "produces spikes with longer first-spike latency and high inter-spike variability with power-law distribution", and the authors analyse responses to noisy and oscillatory input. "The fractional model generates reliable spike patterns in response to noisy input" — [Teka et al. 2014, doi:10.1371/journal.pcbi.1003526](https://doi.org/10.1371/journal.pcbi.1003526)
- **Teka, Upadhyay & Mondal 2017 (Neural Networks 93:110–125),** "Fractional-order LIF model with long-term memory and power law dynamics" **[abstract not retrieved]**. A review table summarises both Teka models: α studied 0.1–1.0, fits at 0.15 and 0.19, upward spike-frequency adaptation "with no added adaptation current", an exponential-to-power-law transition, and a threshold current that "rises from 0.51 to 5.0 nA as the order falls" — [arXiv:2609.10882, Table on neuron models](https://arxiv.org/abs/2609.10882); [doi:10.1016/j.neunet.2017.05.007](https://doi.org/10.1016/j.neunet.2017.05.007)
- **Deng et al. 2022 (IEEE TBioCAS 16(6)).** A dendritic fractal model, realised with analog fractional-order circuits matched to branch and length features and inserted into fractional LIF circuits. They reproduce "spiking adaptation, inter-spike variability with power-law distribution, first-spike latency, and intrinsic memory" — [Deng et al. 2022, doi:10.1109/tbcas.2022.3218294](https://doi.org/10.1109/tbcas.2022.3218294)
- **Zhang et al., "Multistability and global attractivity for fractional-order spiking neural networks"** (Applied Math. & Comput. 508:129617; OpenAlex lists 2025, Ge et al. cite 2026). Ge et al. describe it as a shallow fractional Hopfield-type network "proving the coexistence of multiple equilibrium points, solution boundedness, and global attractivity" **[abstract not opened]** — [arXiv v3, App. A.2](https://arxiv.org/abs/2507.16937); [doi:10.1016/j.amc.2025.129617](https://doi.org/10.1016/j.amc.2025.129617)
- **Rombouts & Bohte 2010 (NeurIPS),** "Fractionally predictive spiking neurons": the spike train is read as a fractional derivative of the input, with encoding/decoding efficiency and a link to predictive coding (as described by Ge et al.) **[not opened]** — [arXiv v3, App. A.2](https://arxiv.org/abs/2507.16937)
- **Fractional-gradient training papers** (Gyöngyössy et al. 2022, Electronics; Yang et al. 2023 CFASTA; Yang et al. 2025 Neurocomputing) use fractional calculus in the optimiser, not the neuron (Ge et al.'s classification) — [arXiv v3, App. A.2](https://arxiv.org/abs/2507.16937)
- **Lee & Monahan, "Exploring fractional leaky integrate-and-fire neurons in spiking neural networks."** Ge et al. cite it with an odd venue string ("Artem Arefev, pp. 138"). I found no OpenAlex record **[unverified]** — [arXiv v3, references](https://arxiv.org/abs/2507.16937)

**Network-level fractional and long-memory models, 2026**
- **DF-SNN, "Distributed-Order Fractional Spiking Neural Network"** (Ge, Peng, Kang, Fu, Zha; NeurIPS 2026 poster, "Accept (poster)"). Neurons sum several fractional orders with learnable weights, Σ_k m_k D^{α_k} U, discretized by GL.
  - Theory: Proposition 1 gives a non-negative-measure (distributed-order) interpretation. Proposition 2 is irreducibility to a single order.
  - The rebuttal concedes that "Proposition 1's non-negative-measure interpretation applies only to non-negative variants", while "Proposition 2's irreducibility requires only nonzero weights on at least two distinct orders".
  - Original experiments: neuromorphic classification, static images and graphs, single-run vision results.
  - Rebuttal additions:
    - 5-seed HarDVS: fixed-weight DF-LIF 47.28 ± 0.61 %, matched-GL f-LIF 46.47 ± 0.30 %, LIF 45.37 ± 0.14 %;
    - against matched GL f-LIF at three Spikformer scales (5 seeds), the best non-negative DF-LIF gains +4.42, +4.31 and +4.55 points;
    - Softplus/Softmax non-negative weights "match or outperform unconstrained DF-LIF";
    - Prophesee Gen1 detection with EMS-YOLO: Res34 mAP@0.5 0.590 (LIF) → 0.624 (f-LIF) → 0.652 (DF-LIF);
    - staged 5-seed comparisons on N-Caltech101 starting from TC-LIF (native 23.66 ± 1.01, Euler 25.17 ± 0.93, single-order GL 57.23 ± 0.65, distributed-order GL with Softplus 66.99 ± 0.38) and from TS-LIF (62.33 ± 0.77 → 63.54 ± 0.82 → 67.38 ± 1.63 → 71.25 ± 0.61);
    - test throughput costs of 0.7–4.3 %.

  — [OpenReview SDhAA8uvvX](https://openreview.net/forum?id=SDhAA8uvvX)
- **LongSpike** (arXiv 2606.12895, Jun 2026; first-page authors include Xinrui He (Wuhan Univ.) and Qiyu Kang (USTC), with Kang as corresponding author; the full author list was not checked): a fractional-order state-space model inside SNNs.
  - Theory: Proposition 1 (Long-Memory Dynamics) is the f-SNN Prop. 1 template for a scalar SSM. Under constant input the state is x_c/λ − (x_c/λ) E_α(−λt^α), against exponential relaxation at α = 1.
  - Benchmarks: Long Range Arena, WikiText-103 and Speech Commands.
  - Checklist: "We follow common practice … by reporting results with a fixed random seed" (no error bars) — [arXiv:2606.12895](https://arxiv.org/abs/2606.12895)
- **Mastin et al. 2026 (npj Unconventional Computing 3:24),** fractional-order reservoirs. "Memory capacity, active information storage, and information transfer each peaking at distinct values of α." Benchmarks: spoken digits, cart-pole and diabetes prediction — [doi:10.1038/s44335-026-00070-8](https://doi.org/10.1038/s44335-026-00070-8). The review summarises their optima as α ≈ 0.3–0.5 (spoken digits), 0.5–0.7 (cart-pole) and ≈ 0.1 (the physiological task, "whose performance falls monotonically with α") — [arXiv:2609.10882](https://arxiv.org/abs/2609.10882)

**FRAC: the closest theoretical template for pop LIF (non-spiking)**
- **FRAC, "Fractional State Space Transition for Long Sequence Modeling"** (Kobyzev et al., Huawei; arXiv 2609.36314, "NeurIPS 2026 (Oral)"). It "approximates the heavy-tailed target kernel with a finite-state, log-spaced sum of exponential modes."
- **Theory:**
  - Thm. 1: non-negative diffusive representations, E_α(−λt^α) = ∫ e^{−t/τ} R_{α,λ}(τ) dτ and g_{α,λ}(t) = ∫ e^{−t/τ} H_{α,λ}(τ) dτ.
  - Thm. 2: for every ε there is a geometric bank τ_m = τ₀ q^{m−1} with positive coefficients such that sup_{t∈[0,T]} |E_α(−λt^α) − Σ c_m e^{−t/τ_m}| ≤ ε, and an L¹ bound for g. Also d_m/c_m = 1/(λτ_m), and for large τ_m, c_m = ((log q) sin(πα)/(πλ)) τ_m^{−α} (1 + O(τ_m^{−α})).
  - Prop. 3: the M first-order ODEs ṡ_m = −s_m/τ_m + a_m u, read out as Σ c_m s_m, approximate the fractional ODE solution with sup error ≤ ε(|h(0)| + ‖u‖_∞).
  - Remark 5: only an L¹ (not uniform) bound is possible for g, because of the singularity at 0⁺.
  - Remark 6: the number of modes grows poly-logarithmically with accuracy and horizon.
- **Tail asymptotics (Remark 1):** E_α(−λt^α) = t^{−α}/(λΓ(1−α)) + O(t^{−2α}), and g_{α,λ}(t) ∼ α t^{−α−1}/(λ²Γ(1−α)).
- **Approximation-quality check:** coefficients on the simplex (c_m ≥ 0, Σ = 1), τ ∈ [1, 2¹⁷]. The mean maximum error is 1.34 × 10⁻³, 6.82 × 10⁻⁴ and 6.45 × 10⁻⁴ for M = 8, 16 and 32.
- **Heavy-tail synthetic task (App. E.1):** sparse ±1 events with Zipf gaps; the label is the sign of Σ v_k/(L−k)^{0.1}. Models are trained at length 512 and tested up to 128K, 10 runs, about 0.2M parameters each. FRAC reaches 63.8 ± 1.9 at 128K, against 58.4 ± 3.8 (GDN) and 55.6 ± 3.8 (Mamba-3).
- **Ablations (390M parameters, perplexity on ProofPile / PG19 / GovReport):**

  | Variant | ProofPile | PG19 | GovReport |
  |---|---|---|---|
  | FRAC | 47.2 | 28.4 | 11.3 |
  | α = 1 | 61.3 | 36.2 | 19.7 |
  | pure multiscale bank (α = 1, free timescales, no fractional read/write priors) | 76.3 | 47.1 | 17.2 |
  | learned timescales instead of the geometric grid | 54.1 | 34.3 | 13.5 |
  | M = 8 | 51.4 | 33.9 | 14.5 |
  | M = 32 | 47.9 | 29.1 | 10.6 |

  — [arXiv:2609.36314](https://arxiv.org/abs/2609.36314)

**Multi-timescale (non-fractional) analogues and biological evidence**
- **DH-SNN (Zheng et al. 2024, Nature Communications).** The closest non-fractional analogue of pop LIF: "a multi-compartment spiking neural model with temporal dendritic heterogeneity … automatically learning heterogeneous timing factors on different dendritic branches". Validation: "an elaborated temporal spiking XOR problem to analyze the temporal feature integration at different levels", plus speech, visual, EEG and robot place-recognition benchmarks and neuromorphic-hardware efficiency — [doi:10.1038/s41467-023-44614-z](https://doi.org/10.1038/s41467-023-44614-z)
- **Biological sufficiency of few exponentials** (cited from the review; primaries not opened):
  - Drew & Abbott 2006 (J. Neurophysiol. 96:826–833): "power-law adaptation over a bounded range of timescales is well approximated by a small number of parallel exponential processes";
  - Lavrova & Postnikov 2025 (Eur. Phys. J. Spec. Top.) reached the same conclusion on Lundstrom's preparation;
  - cascade synapse models (Fusi, Drew & Abbott 2005; Benna & Fusi 2016) reproduce power-law forgetting.

  — [arXiv:2609.10882, Sec. 3.6](https://arxiv.org/abs/2609.10882)

**Papers citing f-SNN, titles only [not opened]**
- OpenAlex lists six works citing f-SNN:
  - "Fractional-order spiking neural networks for robust control" (Neurocomputing 2026);
  - "EventGait" (arXiv 2605.22139);
  - "Stabilizing neuromorphic ECG processors via adaptive fractional fatigue" (Biomed. Phys. Eng. Express 2026);
  - LongSpike;
  - the hardware review;
  - FRAC.

  — [OpenAlex cites:W4414877305](https://api.openalex.org/works?filter=cites:W4414877305)

### Inferences
**FRAC gives pop LIF a ready-made proof route.** pop LIF is structurally FRAC's Prop. 3 bank: K = 4 resetless first-order members on a geometric grid (q = 2, τ₀ = 4), plus a readout Σ w_k v_k feeding a LIF soma. The structural claims available to pop LIF are therefore:
- existence of an ε-approximation on a bounded window for a large enough geometric bank (FRAC Thm. 2 / Prop. 3);
- an explicit bound for the actual 4-mode bank;
- a predicted weight profile w_k ∝ τ_k^{−α} if pop LIF were imitating a Mittag-Leffler relaxation (FRAC eq. 12).

Regressing log w_k on log τ_k after training would show whether the learned mixture follows a power law and what order it implies. This is a cheap diagnostic analogous to f-SNN's learnable-α report.

**My own NNLS fits of pop LIF's fixed bank** (scipy NNLS; 1/τ_k-gain members, τ ∈ {4, 8, 16, 32}; no soma, no reset; h = 1). These are a sanity check, not a published result.
- Target: the f-IF impulse response of Thm. 2, h_m = Γ(m+α)/(Γ(α)Γ(m+1)), h₀ = 1.

  | α | Window L | Sup error | Relative L2 error |
  |---|---|---|---|
  | 0.5 | 64 | 0.26 | 0.26 |
  | 0.5 | 336 | 0.27 | 0.45 |

  At L = 336 the bank is essentially zero at the window end, because the slowest member has τ = 32. A geometric bank τ ∈ {1, …, 256} (9 modes) brings the sup error to ≈ 0.005–0.007 for L ≤ 64.
- Target: the GL-discretised f-LIF impulse response (f-LIF τ_f = 8):

  | α | Relative sup error | Relative L2 error |
  |---|---|---|
  | 0.5 | 0.30 | 0.35 |
  | 0.7 | 0.15 | 0.15 |
  | 0.9 | 0.035 | 0.03 |

  The error is dominated by the fast initial decay, which needs modes faster than τ = 4. With τ_f = 2 the fit is poor (relative sup error 0.34–0.58).

  So pop LIF, as defined, is a coarse power-law imitator with **no timescale beyond ~32 steps**. Any "long-memory" claim must be stated over a window of roughly 100 steps or less, or the grid widened.

**DF-SNN's reviews preview what a pop LIF paper would face** (detailed in Q5):
- the sign of the learned weights against a measure-based theory (pop LIF's w_k are learnable, initialised at 0.5);
- stronger temporal-neuron baselines (TC-LIF, TS-LIF, PLIF, DH-LIF);
- matched implementations;
- multi-seed statistics;
- the gap from expressivity theory to task gains.

**Positioning.** DF-SNN is the fractional-order counterpart of pop LIF's idea (a learnable mixture over memory scales). pop LIF is its exponential-mode (integer-order) counterpart. Because the hardware review argues that a designed bank of narrow relaxations is the practical form of a power-law kernel, pop LIF's contribution case is best made on cost: constant state, no history buffer, compatibility with syops-only energy accounting. Fractional exactness is not the right ground.

### Gaps
- The DF-SNN PDF (openreview.net/pdf?id=SDhAA8uvvX) returned HTTP 403 from this server. The exact Proposition 1/2 statements and numbering come only from reviews and rebuttal text **[partly unverified]**.
- The abstracts or full texts of the robust-control (Neurocomputing 2026), ECG-fatigue and EventGait papers were not retrieved, so their validation devices are unknown.
- I did not search exhaustively for 2019–2024 fractional SNN papers outside OpenAlex keyword search, such as FPGA or memristor fractional neurons. The hardware review's tables list several hardware fLIF and fIzhikevich implementations that I did not open.

## Q5. What reviewer-visible criticisms and follow-up critiques exist of the f-LIF validation?

### Takeaway
The ICLR reviewers (initial scores 4/6/4, raised to 6/≥7/6 after the rebuttal) faulted:
- novelty against Teka 2014 ("more like an engineering problem");
- a qualitative theory (constant input only);
- missing stability, gradient and expressivity analysis;
- no α ablation;
- no speed or memory benchmark;
- synaptic-only energy;
- the SpikingJelly/snnTorch gap;
- the irreducibility result being membrane-level rather than spike-level.

The AC's remaining caveats: theory limited to single-neuron, constant-input robustness; no deep-network stability; unstable training as α → 0; no ALIF/GLIF/PSN baselines.

A September 2026 topical review explicitly calls Theorem 2 "close to immediate" and of "no engineering consequence the moment approximation is admitted". It argues the right question is how many exponentials a given tolerance costs over a given window — the framing most useful for validating pop LIF.

### Cited Findings
**ICLR reviews and rebuttal**
- **Reviewer XVNF** (rating 4, later 6; soundness 3; contribution 2):
  - "The theory mainly discusses long-term dependence qualitatively via the Mittag–Leffler function; deeper analyses such as stability, gradient dynamics, or expressive power would strengthen the theoretical contribution."
  - "no clear empirical benchmark on training/inference speed or memory consumption compared to standard SNNs."
  - "Lack of ablation on fractional order α."
  - "Why do SpikingJelly and snnTorch produce such different results under the same dataset and network architecture?"

  — [OpenReview NJhBSLJ0nL, review 1Jrwk4hUM2](https://openreview.net/forum?id=NJhBSLJ0nL)
- **Reviewer xtnY** (rating 6, later "≥ 8" per the authors and "> 7" per the meta-review):
  - "The concept of fractional-order has already been proposed by others; the authors seem to have only put forward a framework and tested it on different datasets, which is more like an engineering problem."
  - It also asked for CIFAR/ImageNet results and neuron-level energy.

  — [OpenReview NJhBSLJ0nL, review ST0ZcmXObk](https://openreview.net/forum?id=NJhBSLJ0nL)
- **Reviewer 3jw6** (rating 4, later 6; confidence 2):
  - The original Theorem 1 "seems somewhat modest to be presented as a theorem, as it addresses only the constant input current case and relies on known solutions of the corresponding ODE and fractional differential equation."
  - Asked about linear-region expressivity, citing "Time to Spike?" (ICML 2025).
  - After the rebuttal: Theorem 2's membrane-level irreducibility leaves "not clear how this relates to the output of the neurons and hence the model expressivity", and "is it possible to extend the analysis for dynamic inputs?"
  - Final view: "the theoretical analysis is not strong enough to be considered a strong novel contribution."

  — [OpenReview NJhBSLJ0nL, review T7rhIOCx7V and comment ao7yaLWbEa](https://openreview.net/forum?id=NJhBSLJ0nL)
- **Meta-review (AC wwXg).** Addressed: "Two new theorems + corollary give formal robustness and irreducibility guarantees; dynamic inputs are covered." Outstanding:
  - "Theory still restricted to single-neuron perturbation and constant-input robustness; large-scale recurrent or deep-network stability unanswered";
  - "Practical training near α → 0 remains unstable";
  - "Broader baseline comparison with advanced integer-order neurons (ALIF/GLIF/PSN) mentioned but not exhaustively evaluated."

  Decision venue: ICLR 2026 Poster — [OpenReview NJhBSLJ0nL, meta-review pyuO048kSN](https://openreview.net/forum?id=NJhBSLJ0nL)

**Topical review on fractional-order hardware (arXiv 2609.10882, Sep 2026)**
- On Theorem 2: "Ge and colleagues prove that fractional spiking dynamics cannot be realized exactly by any finite-dimensional linear system of integer-order modes. That is true, and close to immediate once one notices that a power law is not a finite sum of exponentials, and it carries no engineering consequence the moment approximation is admitted. The question with consequences is how many exponentials a stated tolerance costs over a stated window."
- The same review: "any claim of the form 'only a fractional operator can do this' deserves suspicion."

  — [arXiv:2609.10882, Sec. 3.6](https://arxiv.org/abs/2609.10882)
- The review's limits on the biological evidence:
  - "the order near 0.15 comes from one laboratory and a small number of cell types, over about two decades of timescale";
  - "nobody has varied the order and measured a consequence for coding or behavior, so the functional importance of the specific value, as opposed to the mere presence of multi-timescale adaptation, is assumed rather than shown."

  — [arXiv:2609.10882, Sec. 3.7](https://arxiv.org/abs/2609.10882)

**Criticisms of DF-SNN that also apply to f-LIF-style validation**
- Reviewer Hpdx:
  - "an alignment gap between the theoretical framing and the learned model … The theory treats the coefficients as non-negative weights … while the learned-weight experiments use unconstrained coefficients and report negative values";
  - "a possible solver/implementation confound … A matched single-order GL f-LIF baseline would be important";
  - "The checklist states that these experiments are single-run."
- Reviewer S4nR: "Strict comparison to f-LIF and LIF is not fair" — it asked for TS-LIF, TC-LIF and P-LIF. It also wrote that the theory "does not directly connect this increased kernel expressivity to improved classification accuracy."
- The AC demanded "comparisons with stronger temporal neuron models, a matched GL baseline, clarification or constrained experiments for the learned weights, multi-seed results, and evaluation on more challenging temporal tasks" before accepting.

  — [OpenReview SDhAA8uvvX](https://openreview.net/forum?id=SDhAA8uvvX)

### Inferences
**The meta-review's "dynamic inputs are covered" is generous.** The only non-constant-input result is Corollary 1's constructed impulse–silence–trigger sequence. In my reading its proof also has the threshold error in eq. 51 and ignores reset (Q1 Inferences (d)). Neither reviewers nor follow-ups have flagged that error, as far as I found.

**Checklist for pop LIF, derived from these critiques.** Each item maps to a criticism a reviewer would otherwise raise.
1. **Theory.** State pop LIF's exact kernel and transfer function (rational, degree K). Prove or cite (FRAC Thm. 2 / Prop. 3; Jiang et al.) a finite-window approximation statement. Report the actual approximation error of the fixed {4, 8, 16, 32} bank against Mittag-Leffler / power-law targets. Do not claim "beyond finite exponentials", which reviewers now dismiss.
2. **Spike-level and reset semantics.** Include reset explicitly. A spike-level statement must not ignore threshold crossings, to avoid repeating Corollary 1's gap.
3. **Weights.** Constrain or report the sign of w_k (Softplus/Softmax variants, as in DF-SNN). Relate learned w_k to a quadrature of a mixture density (Thm. 2's Beta(α, 1−α) density over β, or FRAC's τ^{−α} profile).
4. **Ablations.** Vary K, the τ range (e.g. adding τ = 2 or 64–256), and fixed versus learned τ (FRAC found learned timescales worse). Include a single-member LIF with matched implementation as the α = 1-type control.
5. **Baselines.** f-LIF with a matched GL solver and memory window (spikeDE), plus at least one multi-compartment neuron (TC-LIF / TS-LIF / DH-LIF) and PLIF, all through the same code path.
6. **Statistics.** Multiple seeds with std on every main table; hyperparameters chosen on a validation split.
7. **Cost.** Per-step operation count; constant state against an O(T) buffer. Under the user's syops-only energy rule, note that the f-LIF paper itself added neuron-intrinsic energy because a reviewer asked for it.
8. **A task that needs memory.** A synthetic heavy-tail or delayed-impulse task (FRAC E.1; the Corollary 1 construction), so the memory claim is tested directly, not inferred from benchmark gains.

### Gaps
- I found no public post-acceptance discussion or comment thread on the f-SNN forum beyond the official reviews and rebuttal. The rebuttal-period comments on SpikingJelly versus snnTorch reference a review reply (pQOZ4a169S) that my search did not return in full.
- I found no follow-up paper that re-runs f-SNN's experiments with error bars or matched solvers. DF-SNN's matched-GL rerun is the closest.
- Semantic Scholar's citation API was rate-limited (HTTP 429), so the list of citing papers relies on OpenAlex (6 records) and may be incomplete.
