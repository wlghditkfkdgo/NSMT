# Prior art for pop LIF: multi-timescale, dendritic-branch and multi-compartment spiking neurons (state as of 2026-11-28)

Scope note. "pop LIF" here means: per unit, K = 4 non-resetting leaky branches with fixed tau_k in {4, 8, 16, 32}, all driven by the same input current, mixed by learnable weights w_k into one LIF soma (tau_s = 2, threshold 1, subtractive reset). It is used only on the Neocortex path, where the token axis is the time axis (T = N).

Local code check. In `NSMT/nsmt_flif_v1/forecasting/neurons.py` the branch update is `drift = (I - v_k) / tau_k`, which means v_k[t+1] = (1 - 1/tau_k) v_k[t] + (1/tau_k) I[t]. The soma is `a = sum_k w_k v_k`, `V <- V + (a - V)/tau_s`, with a subtractive, detached reset. The `Soma.weight` parameter is initialized to **1/K (= 0.25 for K = 4)**, not 0.5 as the brief says (line 104). That should be checked against the variant actually used in the paper. The same file already has a homogeneous control: `heterogeneous=False` replaces the four tau_k by their harmonic mean, 8.53.

Source-access caveats. The DH-SNN, Perez-Nieves and Pedersen et al. papers were read as full text (PMC / Europe PMC). TC-LIF, ELM, TS-LIF, PMSN, LT-Gate, SpikeLite and TV-MCN were read as arXiv full text through a summarizing fetch tool. Exact numbers that appear only in their figures were not extracted. D-RF and HetSyn were read at abstract level only. Venues marked "per TV-MCN reference list" come from the reference list of arXiv 2610.23981 and were not checked on the publisher page.

---

## Q1. DH-SNN (Zheng et al., Nat Commun 2024): equations, theory, experiments, and how pop LIF differs

### Takeaway
DH-LIF has D non-resetting dendritic branch currents with **learnable** timing factors and a **learnable** soma factor. Each branch receives a **disjoint, randomly assigned subset of presynaptic inputs** through its own sparse weights. Pop LIF uses the DH-LIF branch update almost exactly, but changes three things: (i) all branches share one input current; (ii) the branch and soma time constants are fixed on a geometric grid; (iii) learnable per-branch mixing weights w_k take the place of the per-branch synaptic weights. Change (i) removes DH-SNN's core mechanism, which is binding different inputs to different timescales inside one neuron. As a result, pop LIF is not "dendritic heterogeneity" in DH-SNN's sense.

### Cited Findings
- **Bibliographic record.** Hanle Zheng, Zhong Zheng, Rui Hu, Bo Xiao, Yujie Wu, Fangwen Yu, Xue Liu, Guoqi Li, Lei Deng. "Temporal dendritic heterogeneity incorporated with spiking neural networks for learning multi-timescale dynamics." *Nature Communications* 15:277 (published 4 Jan 2024), doi:10.1038/s41467-023-44614-z — [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **Branch equation.** i_d^{t+1} = α_d i_d^t + (1 − α_d) I_d^{t+1}. **Soma equation.** u^{t+1} = β u^t + (1 − β) Σ_d R i_d^{t+1} − o^t u_th, with spike o^{t+1} = H(u^{t+1} − u_th). The soma is reset by subtracting u_th; "the dendritic current on each dendritic branch will never be reset" — [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **Parameterization.** α_d = sigmoid(α̂_d) and β = sigmoid(β̂). "α̂ and β̂ are the truly optimized parameters during training," so both the branch and soma timing factors are learned by BPTT. The paper says the sigmoid bound is "not the result of considering biological constraints." The numeric small, medium and large initialization ranges are in Supplementary Table S3, which I did not read — [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **Branch input.** I_d^{t+1} = ⟨W_d, X^{t+1}⟩ + ⟨U_d, o^t⟩, with sparse feedforward and recurrent weights. Inputs are "randomly distributed on the dendritic branches" in non-overlapping sets (|P_d| ≈ M/D) under a fixed random-permutation mask. Accuracy peaks when the per-branch sparsity ratio is about 1/D, and excessive overlap "would cause overfitting and performance degradation." Random connectivity without the partition also works (Supp. Fig. S4) — [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **No formal theorem.** The theory is heuristic and works at three levels: inter-branch, inter-neuron and inter-layer. A branch with large α holds slow, low-frequency signals and a branch with small α tracks fast ones. Gradients through the soma membrane vanish faster than gradients through the non-reset dendritic currents (Fig. 3c). Small-α branches damp noise. The paper also compares hard, soft and no reset, and concludes that removing reset, or using DH-LIF, improves long-term memory — [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **Synthetic tasks.** On the "multi-timescale spiking XOR" task, "the vanilla SFNN fails … with an accuracy much lower than 75%," while a 2-layer DH-SFNN and a 1-layer DH-SRNN reach about 99%. A delayed spiking XOR task is also used. The beneficial initialization for XOR is large α on branch 1 and small α on branch 2 (Fig. 4b) — [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **Benchmarks.**
  - SHD: DH-SRNN (1 layer, 2 branches) 91.34 % with 0.05 M params; DH-SFNN (2 layers, 8 branches) 92.1 %.
  - SSC: DH-SRNN (3 layers, 4 branches) 82.46 %.
  - S-MNIST 98.9 %; PS-MNIST 94.52 %; GSC 93.86 % / 94.05 %; TIMIT 67.42 %.
  - DEAP EEG and NeuroVPR robot place recognition are reported in supplementary figures and tables.
  - At dt = 1 ms, a **one-branch** DH-SFNN with large initialization already gains +4.65 %p (SHD) and +5.16 %p (SSC) over a vanilla SFNN.
  - [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **Ablations.**
  - Accuracy rises with the number of branches but "tends to be saturated with redundant dendritic branches."
  - Learnable timing factors give longer memory (Fig. 3b) and much better SHD/SSC accuracy than fixed ones (Fig. 3f). The numbers are only in figures.
  - Widening a vanilla SFNN does not match adding branches (Supp. Fig. S7).
  - A one-branch DH model "is similar to an existing model" (a synaptic-current LIF) that "cannot learn specific features combining Signal 1 and Signal 2."
  - [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **Framing.** The contribution is presented as "dendritic heterogeneity," the piece earlier work missed. The paper says: "Perez-Nieves et al. have touched the neural heterogeneity by learning membrane and synaptic time constants, they ignored the dendritic heterogeneity." It also claims that DH-SNNs "do not obviously increase storage and computational costs," and it reports a TianjicX deployment (4 of 160 cores for SHD) with "negligible accuracy degradation within 0.3%" — [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **State-space reading.** A 2026 unified framework writes DH-LIF as a state-space model with state h = [i_1..i_D, u]. A is diagonal with entries α_d, the soma row is (1−β)α_d, B is diagonal over **separate** branch inputs, and C selects the soma. In this view each α_d is "the real decay mode of one dendritic branch… Different α_d therefore provide different memory time scales." The framework's own DH-LIF baseline uses 4 branches, with membrane parameters from U(0, 4) and branch parameters from U(2, 6). That is the TV-MCN authors' setup, not DH-SNN's — [Yang et al., arXiv 2610.23981](https://arxiv.org/pdf/2610.23981)

### Inferences
- **Algebraic relation.** The pop LIF branch update v_k ← (1 − 1/τ_k) v_k + (1/τ_k) I is the DH-LIF branch update with α_k = 1 − 1/τ_k and I_d ≡ I for every branch. The pop LIF soma, V ← V + (a − V)/τ_s, is the DH-LIF soma with β = 1 − 1/τ_s = 0.5 held fixed.
  - Because all branches see the same current, DH-LIF's equal-R branch sum would collapse to one fixed kernel. Pop LIF's learnable w_k is what keeps the kernel learnable; in DH-LIF the per-branch W_d play that role.
- **Separable receptive field.** With a shared input I = W x and linear, non-resetting branches, the current entering the pop LIF soma is a single linear time-invariant filter applied to W x:

  a[t] = Σ_k w_k (h_k ∗ I)[t], with h_k[n] = (1/τ_k)(1 − 1/τ_k)^n

  The unit's spatio-temporal receptive field is therefore separable (rank 1 in input × time). In DH-LIF it is a sum of D different temporal kernels, each on a different input subset (rank up to D).
  - Consequence: pop LIF cannot, inside one unit, apply a slow kernel to "Signal 1" and a fast kernel to "Signal 2." That is exactly what DH-SNN's multi-timescale XOR tests, so a single pop LIF unit should not reproduce DH-SNN's single-neuron result there. Heterogeneity across units (different learned w per unit) is still possible.
- **Correct label.** Mathematically, pop LIF is "a LIF soma with a learnable synaptic kernel in a fixed 4-exponential basis." This is closer to multi-timescale synaptic filtering or a population of time constants than to dendritic heterogeneity. The project's own docstring calls the arrangement "the DH-SNN arrangement" (`neurons.py` Soma docstring). That is accurate only for the non-resetting branch + resetting soma part.
- **Expected source of gains.** DH-SNN's dt = 1 ms result shows that one branch with a long initialization already gives most of the gain. So for pop LIF, part of any gain may come simply from having long timescales (τ = 16, 32 against the soma's τ_s = 2), not from heterogeneity. A homogeneous long-τ control is needed to separate the two.

### Gaps
- DH-SNN's numeric initialization ranges (Supp. Table S3), the exact learnable-vs-fixed numbers (Fig. 3f) and the DEAP numbers (Supp. Table S6) were not read.
- Whether DH-SNN's code also allows fixed timing factors as a supported mode was not checked.

---

## Q2. Other closest prior art (heterogeneity, PLIF/ALIF, multi-compartment, ELM, same-input multi-decay neurons): novelty map

### Takeaway
Every ingredient of pop LIF has prior art:
- multiple time constants inside one neuron (DH-SNN, PMSN, D-RF, TS-LIF, TC-LIF, ELM);
- fixed time constants with a learned mix on the **same input** (LT-Gate 2025, with K = 2);
- the **same input** fed to K LIF branches with different decays, for **time-series forecasting on ETT** (SpikeLite 2026, learnable decays);
- **geometric (log-spaced) time-constant banks** (Shankar & Howard 2012; Pedersen et al., Nat Commun 2025; ELM's log-spaced initialization).

What remains specific to pop LIF is the combination: fixed geometric τ grid, non-resetting shared-input branches, linear learned mixing into one resetting LIF soma, used as the token-axis neuron of a spiking-transformer memory path.

### Cited Findings
**Neuron-level heterogeneity: Perez-Nieves et al. 2021**
- Perez-Nieves, Leung, Dragotti, Goodman. "Neural heterogeneity promotes robust learning." *Nat Commun* 12:5791 (2021). They train recurrent SNNs with homogeneous initialization (single τ) or heterogeneous initialization (τ_m, τ_s ~ Γ(3, τ̄/3)), using either standard training (weights only, τ fixed) or heterogeneous training (τ learned) — [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8490404/fullTextXML)
- Table 1, test accuracy (%) by initialization / training:

  | Initialization / training | N-MNIST | F-MNIST | DVS128 | SHD | SSC |
  |---|---|---|---|---|---|
  | Hom / Std (fixed, all τ equal) | 97.4 | 80.1 ± 7.4 | 76.9 | 71.7 | 49.7 |
  | Het / Std (fixed random heterogeneous τ) | 97.5 | 87.9 ± 0.1 | 79.5 | 73.7 | 53.7 |
  | Hom / Het (τ learned) | 96.6 | 79.7 | 81.2 | 82.7 | 56.6 |
  | Het / Het | 97.3 | 87.5 | 82.1 | 81.7 | 60.1 |

  "On the most temporally complex auditory tasks, accuracy improved by a factor of around 15–20%, while for the least temporally complex task N-MNIST, we saw no improvement at all." — [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8490404/fullTextXML)
- **Controls.** They grid-searched all homogeneous time constants on SHD and used the best one, so that heterogeneity is not confused with tuning. The learned τ distributions approximately fit log-normal or gamma, and they are consistent across runs and initial distributions — [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8490404/fullTextXML)
- **Cost framing.** Heterogeneous τ adds O(n) memory and compute, while adding neurons adds O(n²). They reach 82.7 % on SHD with 128 neurons, against Cramer et al.'s 83.2 % with 1024 neurons plus augmentation. A spectrogram-reproduction task compares "Homog," "Double" (each neuron randomly assigned a **fixed** 20 ms or 100 ms τ) and "Gamma" heterogeneity for robustness to hyperparameter mistuning — [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8490404/fullTextXML)

**Learnable membrane time constant: PLIF**
- Fang et al., "Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks" (arXiv 2007.05785v5). The update is H_t = V_{t−1} + k(a)(−(V_{t−1} − V_reset) + X_t), with 1/τ = k(a) = sigmoid(a). "The membrane time constant τ is shared within the neurons in the same layer." Initial values are τ0 = 2 or 16. The claim is that learnable τ makes the network "less sensitive to initial values and can speed up learning" — [arXiv 2007.05785](https://arxiv.org/pdf/2007.05785)

**Adaptive neurons**
- Yin, Corradi, Bohte, "Accurate and efficient time-domain classification with adaptive spiking recurrent neural networks." The abstract reports "tunable and adaptive" spiking neurons reaching SOTA SNN accuracy on time-domain tasks — [arXiv 2103.12593](https://arxiv.org/abs/2103.12593)
- Baronig, Ferrand, Sabathiel, Legenstein, "Advancing spatio-temporal processing through adaptation in spiking neural networks," *Nat Commun* 16:5776 (2025) (ad-LIF) — per the reference list of [arXiv 2610.23981](https://arxiv.org/pdf/2610.23981)

**Two-compartment neurons: TC-LIF and TS-LIF**
- **TC-LIF** (Zhang, Yang, Ma, Wu, Li, Tan; AAAI 2024, vol. 38 no. 15 pp. 16838–16847) — [AAAI OJS](https://ojs.aaai.org/index.php/AAAI/article/view/29625)
  - Equations: U^D[t] = U^D[t−1] + β1 U^S[t−1] + I[t] − γ S[t−1]; U^S[t] = U^S[t−1] + β2 U^D[t] − V_th S[t−1].
  - The decay factors are dropped (set to 1), with β1 = −σ(c1) and β2 = σ(c2) learnable.
  - Motivation: the Pinsky–Rinzel CA3 pyramidal neuron.
  - [ar5iv 2308.13250](https://ar5iv.labs.arxiv.org/html/2308.13250)
- **TS-LIF** (Feng, Feng, Gao, Zhao, Shen; ICLR 2025) is a dual-compartment neuron for **time-series forecasting** — [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/45bd303ea32a8193d3c19de5d5eaf138-Abstract-Conference.html); [arXiv html](https://arxiv.org/html/2503.05108v1)
  - Equations: v_d[t] = α1 v_d[t−1] + β1 v_s[t−1] + (1−α1)c[t] − γ1 s_d[t−1] and v_s[t] = α2 v_s[t−1] + β2 v_d[t] + (1−α2)c[t] − γ2 s_s[t−1].
  - The output is s_mix = κ s_d + (1−κ) s_s. "All the coefficients (α,β,γ,κ) … are learnable."
  - The input c[t] goes to **both** compartments (direct somatic injection).

**Multi-compartment and multi-branch neurons: PMSN, D-RF, HetSyn**
- **PMSN** (Chen, Wu, Ma, Yan, Wu, Tan; arXiv 2408.14917; *IEEE TNNLS* 2026 per the reference list of [arXiv 2610.23981](https://arxiv.org/pdf/2610.23981)). It has n coupled linear hidden compartments with per-compartment τ_i, plus one spiking output compartment. Eigenvalues λ_i = e^{α+βi} have a decay part and an oscillation part. The design is parallelized by diagonalization and FFT plus a parallel scan — [arXiv html](https://arxiv.org/html/2408.14917v1)
- **D-RF** (Dendritic Resonate-and-Fire; Zhang, Zhang, Wang, … Li; arXiv 2509.17186; NeurIPS 2025 per the reference list of [arXiv 2610.23981](https://arxiv.org/pdf/2610.23981)). "Each dendritic branch encodes specific frequency bands by utilizing the intrinsic oscillatory dynamics of RF neurons." The soma uses an adaptive threshold — [arXiv abs](https://arxiv.org/abs/2509.17186). In state-space form, its branches are independent complex modes λ_i = −1/τ_i + jω_i with a weighted readout c^T — [arXiv 2610.23981](https://arxiv.org/pdf/2610.23981)
- **HetSyn** (Deng, Liu, Wang, Chen, Wei, Yu; arXiv 2508.11644; NeurIPS 2025 per the same reference list) moves heterogeneity to **per-synapse** time constants. HetSynLIF reduces to vanilla LIF, an adaptive neuron or a neuron-level heterogeneous model as special cases — [arXiv abs](https://arxiv.org/abs/2508.11644)

**ELM neuron**
- Spieler, Rahaman, Martius, Schölkopf, Levina, "The Expressive Leaky Memory Neuron…," ICLR 2024 — [arXiv html v3](https://arxiv.org/html/2306.16922v3); [ICLR](https://iclr.cc/virtual/2024/poster/17545)
  - Equations: s_t = κ_s ⊙ s_{t−1} + w_s ⊙ x_t; Δm_t = tanh(MLP([s_t, κ_m ⊙ m_{t−1}])); m_t = κ_m ⊙ m_{t−1} + λ(1−κ_m) ⊙ Δm_t; y_t = w_y·m_t; κ_m = exp(−Δt/τ_m).
  - τ_m is learnable and initialized "evenly spaced on log scale" (1–100 ms NeuronIO, 1–150 ms SHD, up to the data length for LRA). Appendix A says "if reasonably initialized, learnability doesn't seem to be necessary."
  - It is not a spiking neuron. Integration is a nonlinear MLP over all memory states.
  - Headline numbers differ between v1 and v3, so cite the version explicitly — [arXiv v1](https://arxiv.org/abs/2306.16922v1)

**Same-input, fixed-τ or multi-decay designs (closest structural matches to pop LIF)**
- **LT-Gate** (Tiwari & Chauhan, arXiv 2510.12843, Oct 2025). Two parallel LIF compartments get **the same input current I(t)**: U_f(t+1) = ρ_f U_f(t) + I(t), U_s(t+1) = ρ_s U_s(t) + I(t), mixed as U = γ U_s + (1−γ) U_f.
  - γ is learned, initialized near 0.5. τ_f and τ_s are **fixed**; the paper is internally inconsistent here (5/100 ms vs 5/50 ms) and on whether reset uses either compartment or the mix.
  - The evidence is a single frequency-shift continual-learning benchmark. Ablation: without the gate, accuracy drops by about 5 %. Learnable per-neuron τ is left as future work.
  - Treat this as a weak preprint — [arXiv html](https://arxiv.org/html/2510.12843v1)
- **SpikeLite** (Hu, Lv, Li, Zheng, Cao, Zhang; Fudan; arXiv 2609.35097, 28 Sep 2026). Each input variable feeds **K parallel LIF branches driven by the same observation**. Each branch has its own learnable decay τ = σ(ρ), initialized with "descending decay factors" but "freely optimized without any explicit constraint on their relative ordering."
  - Each branch **fires and resets** individually. Gated responses G = U·S are combined through telescoping differences B(j) = G(j+1) − G(j), with B(K) = X − G(K).
  - It is evaluated under the SpikF protocol on **ETTh1/ETTh2/ETTm1/ETTm2**, ECL, Weather, Traffic and Exchange (average MSE/MAE 0.343/0.345 vs SpikF 0.346/0.346). It is also evaluated on METR-LA, PEMS-BAY, Solar and Electricity.
  - There is no ablation on K, fixed vs learnable decays, or initialization — [arXiv html](https://arxiv.org/html/2609.35097)
- **Geometric τ banks.**
  - Pedersen, Conradt, Lindeberg, "Covariant spatio-temporal receptive fields for spiking neural networks," *Nat Commun* 16 (2025). "We choose time constants according to a geometric series, which effectively models logarithmically distributed memories of the past": τ_k = c^{2(k−K)} τ_max with c = 2, in parallel scale channels (4 channels). LIF time constants are "logarithmically distributed … in the interval [1, 4]" at initialization and then trained. The paper reports effect sizes for the theory-based initialization against uniform initialization — [Europe PMC full text](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12413456/fullTextXML)
  - Shankar & Howard (*Neural Computation* 24:134–193, 2012): a bank of leaky integrators "taking input in parallel" computes a Laplace transform of the input history, and log-compressed (geometric) time constants give scale invariance — via the citing works [SITH, arXiv 1712.07165](https://arxiv.org/pdf/1712.07165) and [Liu et al., PMC3704764](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3704764/) (the 2012 paper itself was not opened).

**Unified critique: TV-MCN**
- Yang, Liu, Pan, Yan, "A Time-Variant Spiking Neuron from a Unified State-Dynamics Perspective," arXiv 2610.23981 (14 Oct 2026). Existing neurons (LIF, ad-LIF, TC-LIF, DH-LIF, HetSyn, DGN, D-RF, PMSN) are cast as (h, A, B, C) parameterizations. The paper argues: "the dynamical rules … generally remain unchanged throughout temporal processing. Such time-invariant rules limit the ability of neurons to adjust information processing as information relevance changes over time" — [arXiv 2610.23981](https://arxiv.org/pdf/2610.23981)

### Inferences
- **Novelty map** for pop LIF's ingredients:

  | Ingredient | Prior art |
  |---|---|
  | (a) Multiple timescales inside one neuron | DH-SNN 2024, PMSN, D-RF, TS-LIF, ELM |
  | (b) Non-resetting branches + resetting soma | DH-SNN |
  | (c) Same input to all timescale branches | LT-Gate 2025 (K = 2, fixed), SpikeLite 2026 (K branches, learnable, spiking branches, ETT) |
  | (d) Fixed (not learned) τ | LT-Gate; Perez-Nieves "Het/Std" and "Double" conditions |
  | (e) Geometric / log-spaced τ grid | Shankar & Howard 2012; Pedersen et al. 2025; ELM initialization |
  | (f) Learned linear mixing of states | LT-Gate γ; D-RF / PMSN weighted readout C; TS-LIF κ |

  The combination (b) + (c) + (d) + (e) + (f), placed on the token axis of a spiking transformer memory path, was not found in the sources read. That is not proof that it is absent.
- **In TV-MCN's (h, A, B, C) framework**, pop LIF is h = [v_1..v_4, V]. A is fixed: diag(1 − 1/τ_k) for the branches, a soma row (1/τ_s)·w_k(1 − 1/τ_k), and soma decay 1 − 1/τ_s. B is a rank-1 shared column, and C selects the soma. Learnable parameters enter only in the branch-to-soma row (w_k). So pop LIF is time-invariant, and TV-MCN's critique applies to it fully.
- **SpikeLite is the single most important comparison for a forecasting paper.** It shares the same-input multi-decay LIF idea and the same ETT/SpikF protocol. The differences that can be stated are: non-resetting analog branches vs firing branches; fixed geometric τ vs learnable descending-initialized decays; linear mixing into a spiking soma vs telescoping differences of gated spikes; Neocortex token-axis placement vs an input encoder.
- **Fixed heterogeneity is the weaker case in Perez-Nieves.** Het/Std beats Hom/Std by only +2.0 %p on SHD and +4.0 %p on SSC, against +11.0 %p and +6.9 %p for learned τ. ELM, by contrast, says learnability is not needed with good log-spaced initialization. So the evidence on fixed vs learnable τ conflicts. Pop LIF needs its own fixed-vs-learnable ablation.

### Gaps
- Not opened in this session, so venues and equations are unverified:
  - Bellec et al. 2018 (LSNN / ALIF, NeurIPS);
  - Yin et al. 2021 journal version (believed to be *Nature Machine Intelligence*; only the arXiv abstract was read);
  - Gu et al. 2022 S4D (arXiv 2206.11893) and Orvieto et al. 2023 LRU (arXiv 2303.06349), on initialization of diagonal linear recurrences with log-spaced decays;
  - Tallec & Ollivier 2018 chrono initialization (arXiv 1804.11188);
  - SpikingSSMs (Shen et al., AAAI 2025, listed in the TV-MCN references);
  - Fang et al. 2020 synapse-filter dynamics (IJCAI);
  - the SNN temporal-processing survey arXiv 2502.09449.
- PLIF's venue (commonly cited as ICCV 2021) was not confirmed on the page read.
- I did not run an exhaustive search for "multi-timescale neuron inside spiking transformers for time series (token axis)." Other researchers' notes should cover spiking-transformer prior art.
- D-RF and HetSyn full texts (equations, ablations) were not read.

---

## Q3. How prior work motivates multiple time constants mathematically

### Takeaway
Five motivations recur:
1. a gradient or memory-decay argument (non-reset states decay as α^{T−t} instead of being wiped by reset);
2. a linearized transfer-function or filter-bank argument (low-pass compartments at different cutoffs; TS-LIF, SpikeLite);
3. stability via eigenvalues (TS-LIF);
4. a Laplace-transform / scale-invariance argument for geometric spacing (Shankar & Howard; Pedersen et al.);
5. a power-law-from-sum-of-exponentials argument (Drew & Abbott; Mahto et al.).

None of the spiking-neuron papers proves a task-level advantage. All of their analyses linearize, dropping spikes and reset.

### Cited Findings
- **TC-LIF** contrasts the LIF gradient ∂U[T]/∂U[t] = β^{T−t} ("the membrane potential decay causes an exponential decay of early information") with a 2×2 Jacobian whose infinity norm, β1β2² + β1β2 + 2β2 + 1, is "larger than 1." It admits that this "inevitably faces the gradient exploding problem" and relies on a norm bound rather than an eigenvalue theorem. Figure 3 visualizes larger gradients at early steps — [ar5iv 2308.13250](https://ar5iv.labs.arxiv.org/html/2308.13250)
- **TS-LIF, Theorem 1.** Stability requires |λ| < 1 for both eigenvalues of the input-free linear system, which "occurs only if the sum α1+α2+β1β2 is less than 2." Its transfer functions H_d(z) and H_s(z) are derived "ignoring spikes and resets." Example: the dendrite is low-pass with H_d(e^{j0}) = 1, while the soma is high-pass with H_s ≈ 0.053 at ω = 0 and ≈ 0.883 at ω = π — [arXiv 2503.05108](https://arxiv.org/html/2503.05108v1)
- **SpikeLite.** Without threshold and reset, a LIF branch has H_τ(e^{iω}) = 1/(1 − τe^{−iω}), so "leaky integration behaves as a first-order low-pass filter," and larger decay favors low frequencies. The branches are "frequency-sensitive but are not forced into disjoint bands" — [arXiv 2609.35097](https://arxiv.org/html/2609.35097)
- **DH-SNN.** Large-α branches hold slow, low-frequency signals, small-α branches track fast ones, and non-reset dendritic currents carry gradients longer than the soma (Fig. 3c). There is no formal theorem — [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **PMSN.** Per-compartment eigenvalues λ_i = e^{α+βi}: the real part sets decay and the imaginary part sets oscillation. The gradient's temporal term is a kernel-weighted sum (Φ_s T̄^{i−t} Φ_c) and is unaffected by reset. There is no formal eigenvalue theorem — [arXiv 2408.14917](https://arxiv.org/html/2408.14917v1)
- **TV-MCN.** In state-space form, DH-LIF "expands the temporal basis by introducing multiple heterogeneous decay modes," while TC-LIF and ad-LIF enrich dynamics mainly "through coupling between a small number of states" — [arXiv 2610.23981](https://arxiv.org/pdf/2610.23981)
- **Pedersen et al.** Geometric τ "effectively models logarithmically distributed memories of the past" and "guarantees time-causal self-similar treatment over temporal image scaling operations" (temporal scale covariance) — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12413456/fullTextXML)
- **Shankar & Howard.** Parallel leaky integrators compute the Laplace transform of the input history. An approximate inverse (Post formula) gives scale-invariant "time cells," and log-compressed spacing of characteristic times gives scale invariance; "a single time scale does not produce a scale-invariant representation" — summarized via [SITH arXiv 1712.07165](https://arxiv.org/pdf/1712.07165) and [PMC3704764](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3704764/) (search-level evidence)
- **Power-law argument.** Drew & Abbott (*J Neurophysiol* 96:826–833, 2006) model power-law adaptation, and power-law dynamics can be approximated by many exponential processes with a range of time constants — [Columbia record](https://columbia.demo.elsevierpure.com/fr/publications/models-and-properties-of-power-law-adaptation-in-neural-systems-3) (search-level; full text not opened)
- **Mahto et al.** (ICLR 2021) derive that LSTM unit timescales should follow an inverse-gamma distribution to produce power-law decay. They find that trained LMs approximate it, and that forcing this distribution improves language modeling — [arXiv 2009.12727](https://arxiv.org/pdf/2009.12727); [ICLR](https://iclr.cc/virtual/2021/poster/3095) (abstract-level)
- **Perez-Nieves et al.** give a functional and efficiency argument rather than a theorem: heterogeneity adds O(n) cost against O(n²) for more neurons, and it gives robustness when the task's time scale changes — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8490404/fullTextXML)

### Inferences (my own derivations for pop LIF; not from any paper)
- **Kernel and transfer function.** Below threshold, the soma current of a pop LIF unit is a[t] = Σ_k w_k (h_k ∗ I)[t], with h_k[n] = (1/τ_k) α_k^n and α_k = 1 − 1/τ_k. This is a 4-pole IIR filter in partial-fraction form:

  H(z) = Σ_k w_k (1/τ_k) / (1 − α_k z^{−1})

  The poles are fixed and only the residues w_k are learnable. DC gain is Σ_k w_k: 1.0 with the code's 1/K initialization, 2.0 with the brief's 0.5.
  - Mixed-sign w_k give non-monotone, band-pass or "difference-of-exponentials" kernels, which can respond to change. All-positive w_k give a smoothed low-pass.
- **Stability.** Pop LIF is stable by construction. All poles α_k are in (0, 1) and fixed, the branches are uncoupled, and the soma never feeds back into the branches. So TS-LIF's or TC-LIF's stability and gradient-explosion analysis is not needed. This is a defensible but modest property.
- **Memory horizon** (retention after 32 tokens, α_k^32):

  | Branch τ | α | Retention after 32 tokens | Half-power cutoff (period) |
  |---|---|---|---|
  | 4 | 0.75 | 1.0e-4 | ≈ 22 tokens |
  | 8 | 0.875 | 0.014 | ≈ 47 tokens |
  | 16 | 0.9375 | 0.127 | ≈ 97 tokens |
  | 32 | 0.96875 | 0.362 | ≈ 198 tokens |
  | soma τ_s = 2 | 0.5 | 2.3e-10 | — |

  The gradient path ∂v_k[T]/∂v_k[t] = α_k^{T−t} is exact, so the slow branches give the long gradient path that DH-SNN and TC-LIF argue for. Memory is capped at about 3·τ_max ≈ 96 tokens (e^{−3} ≈ 5 %).
- **The fixed exponential basis is ill-conditioned on short token sequences.**

  | Sequence length N (tokens) | Normalized singular values of the 4 kernels | Condition number |
  |---|---|---|
  | 16 | [1, 0.28, 0.040, 0.002] | ≈ 480 |
  | 21 | [1, 0.31, 0.056, 0.004] | ≈ 240 |
  | 64 | [1, 0.36, 0.11, 0.023] | ≈ 43 |

  The cosine similarity between the τ = 16 and τ = 32 kernels is 0.98–0.99 for N ≤ 21. So with N in the 16–32 token range, the four branches give effectively about 2 well-separated temporal directions, not 4. This may help explain why pop LIF often differs little from plain LIF, and it argues for testing K = 2 vs 4 or a wider grid (e.g., τ = 2..64).
- **Information bottleneck.** The 4-dimensional "Laplace-like" memory (Shankar–Howard view, with s_k = 1/τ_k) is projected to one scalar (w·v) before the soma nonlinearity. ELM instead integrates its memory states with an MLP, and DH-LIF ties each state to a different input subset. Per unit, pop LIF can read only one linear functional of its multi-timescale memory. Across units, different w give different functionals, which is the only route to diversity.

### Gaps
- No spiking-neuron paper found gives a formal memory-capacity or approximation theorem for K fixed exponentials feeding a spiking soma with reset. A theoretical contribution here would have to be derived, for example:
  - a Prony / Müntz-type approximation bound for kernels representable by a 4-exponential mixture;
  - a linear memory-capacity calculation in the style of reservoir computing.
- I did not find whether S4D/LRU-style results on fixed vs learned diagonal eigenvalues transfer to spiking somas; the S4D/LRU papers were not opened.

---

## Q4. What experiments and ablations prior work uses to show multi-timescale benefit

### Takeaway
The standard evidence package has four parts:
1. A **synthetic task with known timescales**: delayed spiking XOR, multi-timescale spiking XOR, Adding, STORE-RECALL, selective copying.
2. **Speech and event benchmarks**: SHD, SSC, GSC, S-MNIST/PS-MNIST, and for forecasting METR-LA/PEMS/Solar/Electricity/ETT.
3. **Ablations** on number of branches, initialization, learnable vs fixed τ, and homogeneous vs heterogeneous τ.
4. **Robustness** tests: time-scale shift, noise, missing inputs.

Gains show up on tasks with rich temporal structure and vanish on static-like ones (Perez-Nieves), so task choice decides whether a multi-timescale neuron "works."

### Cited Findings
- **Perez-Nieves et al.**
  - Five datasets graded by temporal complexity: no gain on N-MNIST; intermediate on DVS128, explained by clockwise vs anticlockwise gesture pairs; large on SHD and SSC.
  - Controls: a homogeneous-τ grid search, a time-scale shift test (train at one input speed, test at another), and a hyperparameter-mistuning robustness test with Homog / Double / Gamma.
  - The learned τ distribution is compared with Allen Institute and Manis experimental data.
  - [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8490404/fullTextXML)
- **DH-SNN.**
  - Delayed spiking XOR and multi-timescale spiking XOR, analysed at the inter-branch, inter-neuron and inter-layer levels.
  - Benchmarks: SHD, SSC, GSC, TIMIT, S-MNIST/PS-MNIST, DEAP EEG, NeuroVPR.
  - Ablations: number of branches (saturates), learnable vs fixed timing factors, initialization (large/small per branch), reset type, connection sparsity, and SFNN width vs branches.
  - Robustness to Poisson spike noise (Fig. 6c) and a hardware deployment.
  - [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/)
- **TC-LIF.**
  - S-MNIST, PS-MNIST, GSC, SHD and SSC, in feedforward and recurrent versions. Examples: SHD FF 83.08 vs a baseline FF SNN at 48.60; S-MNIST Rec 98.79/99.20.
  - A 4-quadrant grid over β initialization in which only the second quadrant trains.
  - Gradient-norm plots, convergence speed (about 25 vs 75–100 epochs), loss landscape, and energy (28.2 nJ vs 23.8 nJ LIF vs 2,834.7 nJ LSTM).
  - No ablation removing the dendrite.
  - [ar5iv 2308.13250](https://ar5iv.labs.arxiv.org/html/2308.13250)
- **PMSN.** Compartment-number ablation on sCIFAR10 for n = 2, 3, 4, 5, 9, 17: 88.79 → 90.49 → 90.75 → 90.97 → 91.05 → 91.43 %, with "the improvement plateaus" after about 5. No timescale-diversity ablation. Benchmarks include S-MNIST/PS-MNIST, SHD (94.25 %), sCIFAR and ImageNet — [arXiv 2408.14917](https://arxiv.org/html/2408.14917v1)
- **ELM.**
  - Number of memory units: Pathfinder 57.83 % with d_m = 10 vs 71.54 % with d_m = 150; NeuronIO needs "between 10 and 20" units.
  - Timescale range: a constant τ around 25 ms suffices on NeuronIO, but long τ_m is "crucial" for SHD-Adding.
  - Removing the MLP hidden layer "significantly reduces performance."
  - [arXiv 2306.16922v3](https://arxiv.org/html/2306.16922v3)
- **TS-LIF** (forecasting).
  - Four datasets × horizons 6/24/48/96 × TCN/GRU/Transformer backbones, with R²/RSE.
  - Missing-input robustness: at 80 % missing, Spike-GRU R² 0.745 vs TS-GRU 0.939.
  - Delayed spiking XOR at delay 30: LIF 0.504 vs TS-LIF 0.791.
  - Comparison against TC-LIF, LM-H and CLIF on a GRU backbone.
  - The text read contains no component ablation.
  - [arXiv 2503.05108](https://arxiv.org/html/2503.05108v1)
- **TV-MCN shared-architecture benchmark** (2026). With the same network for every neuron:
  - SHD: LIF 74.73 vs DH-LIF 82.60 vs PMSN 84.89 vs D-RF 86.13.
  - STORE-RECALL: LIF 20.05 vs DH-LIF 99.27 vs PMSN 90.13.
  - MAD ICR, selective copying and Adding: DH-LIF is close to LIF (30.83 vs 42.21; 7.09 vs 7.17; Adding MSE 0.1668 for both).
  - "existing neurons tend to perform well on individual tasks but do not maintain consistently strong performance."
  - [arXiv 2610.23981](https://arxiv.org/pdf/2610.23981)
- **SpikeLite.** The only ablation removes the whole multi-branch encoder (FSSE): Traffic MSE 0.479 → 0.489. There is nothing on K, fixed vs learnable decays, or initialization — [arXiv 2609.35097](https://arxiv.org/html/2609.35097)
- **LT-Gate.** The only ablation is gate vs no gate (about −5 %). Time-constant separation is described only qualitatively — [arXiv 2510.12843](https://arxiv.org/html/2510.12843v1)
- **Pedersen et al.** Theory-based (geometric) τ initialization is compared with uniform initialization through effect sizes (Cohen's d), and τ drift during training is tracked — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12413456/fullTextXML)

### Inferences
- **A validation package for pop LIF built from this literature:**
  1. **Linear-system figures**: kernel, |H(e^{iω})| per branch and mixed, and learned w_k per unit (sign pattern and effective time constant). These are cheap, need no training, and match the TS-LIF and SpikeLite style.
  2. **Synthetic tasks with known timescales on the token axis**:
     - delayed XOR or STORE-RECALL at delays of 4, 8, 16, 32 and 64 tokens;
     - a sum-of-sinusoids or multi-rate AR process where the generating timescales are known;
     - DH-SNN's multi-timescale XOR, as an explicit **negative control**: by the separability argument in Q1, a single pop LIF unit should not bind inputs to different timescales.
  3. **Ablations**:
     - K ∈ {1, 2, 4, 8};
     - spacing: geometric vs linear vs **homogeneous harmonic-mean τ = 8.53** (already in code as `heterogeneous=False`) vs a single long τ = 32;
     - fixed vs learnable τ (Perez-Nieves and DH-SNN favour learnable; ELM says it is unneeded);
     - w initialization (1/K vs 0.5) and sign-constrained vs unconstrained w;
     - shared input vs DH-style partitioned input;
     - non-resetting vs resetting branches;
     - τ_s.
  4. **Matched-cost controls**: a wider plain-LIF Neocortex at equal syops energy, analogous to DH-SNN Supp. Fig. S7 and Perez-Nieves' neuron-count argument.
  5. **Robustness**: time-scale shift (resample or stride the input, as in Perez-Nieves), missing inputs (TS-LIF), and spike noise (DH-SNN).
- **Expected outcomes.** Prior benchmarks show gains concentrated on retention tasks (STORE-RECALL, SHD) and near-zero on selective or static tasks. If ETT or MIT-BIH do not need multi-token retention through the Neocortex, "no clear difference" is the expected result, not a failure of the neuron. This matches earlier project findings that the Neocortex path is barely used on ETT (MEMORY.md, 11-17 / 11-20 entries; project-internal, not literature).

### Gaps
- No prior paper ablates "same input vs partitioned input" for multi-timescale branches. That would be a new, informative ablation for pop LIF.
- No prior paper found tests multi-timescale neurons on the **token axis** of a transformer (T = N). Typical uses are raw time steps (SHD bins, ms) or encoder-level per-variable signals (SpikeLite, TS-LIF).

---

## Q5. Defensible contribution claims for pop LIF vs overclaims

### Takeaway
Defensible claims:
- a **specific, parameter-light, stable-by-construction design point** (fixed geometric τ grid, shared input, non-resetting branches, learned linear mixing into one resetting LIF soma);
- its **use as the Neocortex token-axis neuron** in a dual-path spiking transformer;
- an **honest characterization**: a linear-system analysis plus ablations showing when it helps and when it does not.

Overclaims: "first multi-timescale / dendritic / multi-compartment neuron," "first fixed log-spaced time constants," "first same-input multi-decay neuron for forecasting," "models dendritic heterogeneity," and any claim of a general accuracy gain over plain LIF given the current mixed evidence.

### Cited Findings
- **Multi-timescale branches inside one neuron**: DH-SNN (*Nat Commun* 2024) — [PMC10766638](https://pmc.ncbi.nlm.nih.gov/articles/PMC10766638/); PMSN — [arXiv 2408.14917](https://arxiv.org/html/2408.14917v1); D-RF — [arXiv 2509.17186](https://arxiv.org/abs/2509.17186)
- **Two-compartment neuron for time-series forecasting with a frequency-specialization theory**: TS-LIF, ICLR 2025 — [arXiv 2503.05108](https://arxiv.org/html/2503.05108v1)
- **Same input, fixed fast/slow τ, learned mix**: LT-Gate 2025 — [arXiv 2510.12843](https://arxiv.org/html/2510.12843v1)
- **Same input, K LIF branches with descending decays, on ETT under the SpikF protocol**: SpikeLite, Sep 2026 — [arXiv 2609.35097](https://arxiv.org/html/2609.35097)
- **Geometric τ series as a principled memory basis in SNNs**: Pedersen et al., *Nat Commun* 2025 — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12413456/fullTextXML); and in neuroscience, Shankar & Howard 2012 — via [arXiv 1712.07165](https://arxiv.org/pdf/1712.07165)
- **The time-invariant-rule critique** applies to fixed-decay multi-branch neurons, including DH-LIF-style designs — [arXiv 2610.23981](https://arxiv.org/pdf/2610.23981)
- **Fixed heterogeneous τ gives much smaller gains than learned τ** in Perez-Nieves: SHD 73.7 vs 82.7; SSC 53.7 vs 56.6 and 60.1 — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8490404/fullTextXML)
- **Learnable τ is "not necessary" if log-spaced initialization is reasonable**: ELM — [arXiv 2306.16922v3](https://arxiv.org/html/2306.16922v3)

### Inferences (claim boundaries; my judgment)

**Defensible, with evidence still to be produced:**
1. *Design claim.* Pop LIF is a DH-LIF-style neuron in which all branches share one input current. It has fixed, geometrically spaced branch time constants (a fixed Laplace-like basis, s_k = 1/τ_k) and only K learnable mixing weights per unit. It adds no synaptic weights and no learnable timescales, and it is stable for any w. This is supported by the equations alone (Q3 inferences).
2. *Analysis claim.* Below threshold, pop LIF equals a LIF soma driven by a learnable 4-pole synaptic filter, and this gives a closed-form kernel, transfer function, memory horizon (about 3·τ_max) and gradient path. This mirrors the linearized analyses of TS-LIF and SpikeLite, and it is honest if the ignored spikes and reset are stated.
3. *Placement claim.* It is the first use, to our knowledge, of a fixed multi-timescale neuron on the token axis of a spiking-transformer memory (Neocortex) path for time-series classification and forecasting. Two conditions apply:
   - a dedicated search of spiking-transformer and memory-module prior art, which was not done in these notes;
   - "to our knowledge" wording.
4. *Empirical claim, scoped.* Report effects per task with the project's adoption bar: no clear difference on most cells, small gains on some, with energy. Pair this with the homogeneous-τ control (`heterogeneous=False`), a K sweep and a synthetic retention task, so that any gain can be attributed to timescale diversity rather than to long τ or extra state. That is the DH-SNN one-branch-large-init lesson.
5. *Interpretability claim, if measured.* The learned w_k show which timescales each Neocortex unit uses, for example sign patterns that implement change detection. This is supported only if the w_k are analysed.

**Overclaims to avoid:**
- "Novel multi-timescale / multi-compartment / dendritic neuron" with no qualifier. DH-SNN, TC-LIF, TS-LIF, PMSN, D-RF and HetSyn all precede it.
- "Captures dendritic heterogeneity." Shared input removes per-dendrite input specificity. The receptive field is separable (rank 1), so pop LIF cannot do DH-SNN's within-neuron multi-timescale binding.
- "First to use fixed log-spaced / geometric time constants." See Shankar & Howard 2012, Pedersen et al. 2025, ELM initialization, and LT-Gate's fixed pair.
- "First same-input multi-decay spiking neuron for forecasting." SpikeLite (2026, ETT) and LT-Gate (2025) precede it.
- "Theoretically guaranteed better long-range memory." The analysis is linear. The basis is ill-conditioned on short token sequences (condition number about 240 at N = 21, effectively about 2 usable directions), and memory is capped near 3·τ_max. TV-MCN shows that fixed-decay neurons fail selective tasks.
- "Biologically realistic population." In neuroscience "population" means many neurons. A reviewer may read "pop LIF" as population coding. Clearer names would be "multi-timescale branch LIF" or "fixed-basis multi-exponential LIF."
- "Improves over LIF" in the abstract, while the project's data show mostly "no clear difference."

### Gaps
- No check was made for priority conflicts with spiking-transformer papers that use per-token LIF variants with multiple decays (e.g., in Spikformer/SpikF follow-ups). This is outside the sources read here.
- Whether SpikeLite (Sep 2026) has a peer-reviewed version, or code that confirms the branch-reset details, was not checked.
- The weight-initialization discrepancy (code 1/K vs brief 0.5) should be resolved before writing the method section.
