# Prior art that limits or supports the novelty of C-a / C-b / C-c, and prior controls on real continuous signals in SNN papers (scoping review, searched 2026-12-16)

Reading conventions

- This is a **scoping review**, not an exhaustive or comprehensive survey. The search log (last section) lists what was and was not searched.
- "Verified" = I read the cited section / equation / table in this session from arXiv HTML, a PDF converted with `pdftotext`, PMC or Nature HTML. "Abstract only" = only the abstract was available (OpenReview search API or arXiv API). "Not verified" = title or metadata only.
- Dates: arXiv IDs encode the month of first submission (YYMM). OpenReview dates are the note creation date returned by the API.
- NSMT terms used below. **Recurrent pathway** = the Neocortex pathway that advances one neuronal step per chronological patch. **Attention pathway** = the Hippocampus pathway that runs repeated spike-based attention over the observation window. **Pre-reset query** = BN(v_t^-), the batch-normalized soma membrane before reset, used directly as Q without a query projection or query neuron.
- No project name, author name or personal detail was placed in any query.

---

## Q1. C-c threats: does prior work use a neuron membrane potential (pre- or post-reset), or a recurrent state from a separate pathway, as the attention query?

### Takeaway
Among the works I could verify, no spiking Transformer uses the **pre-reset soma membrane of a separate, patch-recurrent spiking pathway directly as the query** against spike keys and values from another pathway. Each adjacent idea has a clear precedent, though. (i) History-dependent spiking queries: TIM mixes the previous step's query, TDFormer feeds earlier-step information into the keys, and a 2023 sEMG transformer forms Q from token-indexed LIF spikes. (ii) Graded, leak-integrated Q/K/V: SEDformer's "membrane-based linear attention". (iii) Graded membrane values passed between spiking blocks: the membrane shortcut. (iv) A recurrent state of one pathway querying another pathway's representations: Bahdanau attention (2014), DA-RNN, Block-Recurrent Transformer and Temporal Latent Bottleneck. Three items could not be read in full and are the main residual risk: **SpikeWeave** (ICLR 2027 submission, abstract only), and two 2026 papers with "membrane" + attention in the title (LNCS ECG; Sci. Sin. Inf.), which were not accessible.

### Cited Findings

**Table 1a. Spiking attention: where Q (and K, V) come from**

| Work (first arXiv / venue) | What forms Q (K, V) | Pathway | Graded or spike | Delta to C-c | Source and location (status) |
|---|---|---|---|---|---|
| Spikformer (2209.15425) | Q = SN_Q(BN(XW_Q)); K, V likewise | Same token stream | Binary spikes | Projection + query neuron; no history | [HTML](https://arxiv.org/html/2209.15425) §3.3 Eq. 14 (verified) |
| Spikformer V2 (2401.02020) | Same as Spikformer | Same | Spikes | Same as above | [HTML](https://arxiv.org/html/2401.02020) Eq. 11 (verified) |
| Spike-driven Transformer v1 (2307.01694) | Q_S = SN(linear(S)); SDSA-V1 = SN(SUM_c(Q_S ⊗ K_S)) ⊗ V_S; **membrane shortcut** carries membrane values between blocks | Same | Spike Q/K/V; graded residual stream | Membrane is used as a residual path, not as Q | [HTML](https://arxiv.org/html/2307.01694) §3, Eqs. 7, 9, 11, 13; App. (verified) |
| Meta-SpikeFormer / v2 (2404.03663) | Spike Q_S, K_S, V_S from RepConv + SN; SDSA-1…4 | Same | Spikes | As v1 | [HTML](https://arxiv.org/html/2404.03663) §3, Fig. 3, App. A.2 (verified) |
| E-SpikeFormer / v3 (2411.16061) | E-SDSA: Q_S = SN(Linear(U)), K_S = SN(Linear(U)), V_S = SN(Linear_γ(U)); integer-valued activations in training, binary spikes over D virtual steps at inference | Same | Integer (train) / spike (inference) | Query passes through a projection and a neuron | [HTML](https://arxiv.org/html/2411.16061) §III-B Eq. 5, §III-C (verified) |
| QKFormer (2403.16552) | Q = SN_Q(BN(XW_Q)), K = SN_K(BN(XW_K)); token or channel Q-K attention | Same | Binary | — | [HTML](https://arxiv.org/html/2403.16552) Eq. 5 (verified) |
| SpikingResformer (2403.14302) | DSSA: AttnMap = SN(DST_T(X, X; f)·c₁), f = BN(Conv_p(X)) on spike X | Same | Spike input | No separate Q | [HTML](https://arxiv.org/html/2403.14302) §4.2 Eqs. 7–10 (verified) |
| Spikingformer (2304.11954) | Q = SN_Q(ConvBN_Q(X′)) | Same | Spikes | — | [HTML](https://arxiv.org/html/2304.11954) Eq. 13 (verified) |
| Masked Spiking Transformer (2210.01208) | Q_spk[t] = IF(X[t]W_q) (ANN-to-SNN conversion) | Same | Spikes | — | [HTML](https://arxiv.org/html/2210.01208) Eq. 6 (verified) |
| TIM (2401.11687) | Attention[t] = α f(Q^TIM[t−1]) K[t]ᵀV[t] + (1−α) Q[t]K[t]ᵀV[t]; Q from LIF; f = 1-D conv | Same | Spikes | **History enters the query**, but over *simulation steps* of one input and through spike queries | [HTML](https://arxiv.org/html/2401.11687) Eqs. 5, 7 (verified) |
| A²OS²A (2503.00226) | Binary-spike Q, **ReLU (real-valued) K**, ternary V | Same | Mixed; graded K | Graded component is K, not a membrane query | [HTML](https://arxiv.org/html/2503.00226) §1, §3, Fig. 1(c), Eqs. 6–8 (verified) |
| TDFormer (2505.15840) | K = SN(BN(TokenMix(S_bu, S_td))); Q = SN(BN(Linear(S_bu))); S_td = top-down information from earlier time steps | Top-down feedback across time steps | Spikes | **History goes to the keys, not the query** | [HTML](https://arxiv.org/html/2505.15840) Eqs. 15–17 (verified) |
| SEDformer (2602.02230 v2) | q = BN_q(W_q X[u]); φ^(q) = EA-LIF^(w/ softplus)(q; Δt′_u); same for k; v via EA-LIF without softplus; linear attention Eq. 20 | **Same token pathway**: per-token projection, then leak-integrated along the pooled event index u | Graded (softplus "non-negativity squash" implies a real-valued output; §4.3.1 does not say whether the mapping returns m, post-reset v, or spikes) | Closest "membrane-based Q". Q, K and V all go through a projection and the same mapping; no separate recurrent pathway; irregular telemetry | [HTML](https://arxiv.org/html/2602.02230v2) §4.1.2 Eqs. 10–13, §4.3.1 Eqs. 17–21 (verified; output type of the mapping **not verified**) |
| SpikeLite (2609.35097) | SSCA: Q = SN(XW_Q), K, V likewise (binary); FSSE encoder transmits **G = U·S** (membrane value gated by the spike) | Encoder (observation axis) → attention across channels | Spike Q; graded G only in the encoder | Graded membrane is used in the encoder, not as Q | [HTML](https://arxiv.org/html/2609.35097) §3 Eqs. 1–2, §4.2 Eqs. 5–6 (verified) |
| Online spiking transformer for sEMG (2303.11860) | Q, K, V projections replaced by LIF layers indexed by **token** t (U_t = α(1−S_{t−1})U_{t−1} + (1−α)I_{t−1}); "the outputs of the Q, K, and V projections are the spike responses S_t"; FFN 2nd layer outputs membrane U_t; causal sliding-window attention over M past tokens | **Same pathway** | Spike Q; graded membrane only as FFN output | Closest C-a-on-real-signal precedent; Q is spikes from the same pathway, not a separate pre-reset membrane | [HTML](https://arxiv.org/html/2303.11860) §3 Eqs. 3, 6a–c; NinaPro DB8, 12 subjects, Table 1 (verified) |
| **SpikeWeave** (OpenReview NzTRW1A1Js, ICLR 2027 submission, 2026-09-18) | "multiscale dendritic exponential moving average (DEMA) module with a separate spike-generating soma. Dendritic traces persist across somatic resets, and their readout drives **events for query/key generation** and gated updates"; "chunkwise causal spiking self-attention" | Appears single-pathway (abstract) | "events" = spikes (abstract wording) | Closest overall threat (see Q2, Q3). From the abstract, Q/K are spike events and both come from the DEMA readout; no separate repeated-attention pathway is mentioned | [OpenReview](https://openreview.net/forum?id=NzTRW1A1Js) (**abstract only**; PDF and note endpoints returned HTTP 403) |
| Bipolar Self-attention (NeurIPS 2025 spotlight per OpenReview) | Ternary Q/K "modeling multi-polar membrane potential interactions" | Same | Ternary spikes | — | [OpenReview](https://openreview.net/forum?id=nG45z7lJ7D) (abstract only) |
| BARS-Former (ICLR 2027, desk-rejected per OpenReview) | "ternary-spike queries and real-valued keys" | Same | Mixed | — | [OpenReview](https://openreview.net/forum?id=0Z0DvXMUDJ) (abstract only) |
| LRF-Dyn (2603.19290) | Q = SN{BN(Conv_Q(X))}; membrane dynamics used to accumulate scores locally | Same | Spikes | — | [HTML](https://arxiv.org/html/2603.19290v1) §3 (verified) |
| Attention SNN (2209.13929) | Attention modules "directly refine the membrane potential" | — | — | Opposite direction: attention modulates membrane | [HTML](https://arxiv.org/html/2209.13929) §IV (verified) |
| Active Spiking Perception (2608.19232) | A policy "scores unvisited … chunks from the membrane state" to choose where to look next (3-D point clouds) | Membrane state of the backbone | Graded membrane read by a scorer | **Conceptual neighbour** of "membrane decides what to read"; not attention Q/K | [HTML](https://arxiv.org/html/2608.19232) abstract, §1 (verified) |
| Membrane-Augmented Self-attention SNNs for ECG Classification (LNCS, Neural Information Processing, 2026-11-26) | Unknown | Unknown | Unknown | **Must be read before submission** | [DOI 10.1007/978-981-92-8122-0_16](https://doi.org/10.1007/978-981-92-8122-0_16) (**not verified**: Springer returned a bot challenge; Crossref has no abstract) |
| Spiking transformer with membrane spatio-temporal attention (Sci. Sin. Inf., 2026) | Unknown | Unknown | Unknown | **Must be read before submission** | [DOI 10.1360/ssi-2025-0376](https://doi.org/10.1360/ssi-2025-0376) (**not verified**: JS-rendered page, no Crossref abstract) |

**Table 1b. Non-spiking: recurrent state forming a query against another pathway**

| Work | What forms the query | Keys / values from | Delta to C-c | Source (status) |
|---|---|---|---|---|
| Bahdanau et al. (1409.0473) | Decoder RNN state s_{i−1}: e_ij = a(s_{i−1}, h_j) | Encoder annotations h_j (another pathway) | **The general principle is from 2014.** Non-spiking, additive scorer, one query per output step | [HTML](https://arxiv.org/html/1409.0473) §3.1 Eq. 6 (verified) |
| Neural Turing Machine (1410.5401) | Controller emits key k_t for content addressing | Memory matrix M_t | Memory read, not attention over an observation window | [HTML](https://arxiv.org/html/1410.5401) §3.3.1, Fig. 2 (verified) |
| DA-RNN (1704.02971) | Temporal attention "based on the previous decoder hidden state d_{t−1}" | Encoder hidden states across all steps | Time-series precedent of a recurrent (decoder) state querying another pathway | [HTML](https://arxiv.org/html/1704.02971) §2.2.2 (verified) |
| TFT (1912.09363) | Self-attention on LSTM-processed, static-enriched features: B(t) = InterpretableMultiHead(Θ(t), Θ(t), Θ(t)) | Same stream | Recurrence precedes attention in a stacked (same) pathway | [HTML](https://arxiv.org/html/1912.09363) §4.5.3 Eq. 19 (verified) |
| Perceiver (2103.03206) | Latent array (learned) cross-attends to the byte array, iterated | Input byte array | Latent is not driven by the input sequence order | [HTML](https://arxiv.org/html/2103.03206) §3.1 (verified) |
| Block-Recurrent Transformer (2203.07852) | Horizontal direction: recurrent **state vectors self-attend and cross-attend to the input tokens**; vertical: tokens cross-attend to the states | Token block | Strong non-spiking analogue of "recurrent state queries the window" | [HTML](https://arxiv.org/html/2203.07852) §3.1 (verified) |
| Temporal Latent Bottleneck (2205.14794) | Slow recurrent bottleneck I = C(I, X_c, X_c) queries each chunk; fast stream X_c = C(X_c, I, I) | Chunk tokens | Two-stream fast/slow design; non-spiking | [HTML](https://arxiv.org/html/2205.14794) §2, Algorithm 1 (verified) |
| Mega (2209.10655) | X′ = EMA(X); Z = SiLU(X′W_z + b_z); Q, K derived from Z | V from X | Multi-decay history in Q and K; non-spiking; no reset | [HTML](https://arxiv.org/html/2209.10655) §3.1–3.2 Eqs. 5–7 (verified; Q/K-from-Z equation as cited by audit AA, Eq. 8, not re-read) |
| Temporal Query Network, TQNet (2505.12917) | Periodically shifted **learnable vectors** as queries | Raw input | Query is learned, not history-driven | [HTML](https://arxiv.org/html/2505.12917) abstract, §1 (verified) |

### Inferences
- The *principle* "a recurrent state forms the query against another pathway's keys and values" cannot be claimed (Bahdanau 2014; DA-RNN; Block-Recurrent Transformer; TLB). The *spiking instance* "history-dependent queries" cannot be claimed either (TIM; 2303.11860; SEDformer; probably SpikeWeave).
- What remains distinctive is the conjunction of five features: (1) the query is the **graded, pre-reset soma membrane**; (2) it is used with **only BN**, with no query projection and no query neuron; (3) it comes from a **separate, patch-recurrent** spiking pathway; (4) the keys and values are **spikes from a different pathway** running repeated simulation steps over the window; (5) the domain is continuous-valued time series. In the verified set no work has more than two of these five.
- SEDformer is the strongest verified threat to "membrane-based query". Its q is a per-token linear projection leak-integrated along the token axis. That makes q_u history-dependent within the same pathway, but it is not the soma potential of a separate recurrent encoder. Whether its mapping output is the pre- or post-reset membrane is not stated in §4.3.1. Before the paper claims "pre-reset", someone should check the SEDformer code, if it is released.
- The NSMT project's own results (commit f8edac271 message) show direct-vs-late fusion F − L = +0.044 / −0.107 %p, "no clear difference". C-c must therefore be framed as a **design feature with a mechanism**, not as a superior coupling.

**Safe to write (C-c):**
> "We use the batch-normalized pre-reset soma potential of the patch-recurrent pathway directly as the attention query, without a query projection or query neuron, against spike-based keys and values produced by a separate attention pathway. Related designs place history in spiking queries across simulation steps (TIM), in keys (TDFormer), in leak-integrated projections of the same tokens (SEDformer), or in non-spiking recurrent states that query another pathway (Bahdanau et al.; Block-Recurrent Transformer)."

**Not safe to write:**
> "We introduce the first membrane-potential-based spiking attention" (SEDformer §4.3.1 is titled "membrane-based linear attention"); "the first history-conditioned query" (Bahdanau, DA-RNN, TIM, TLB); "the first to use a recurrent state as an attention query"; "membrane queries outperform late fusion" (not supported by NSMT's own qa16 result).

### Gaps
- SpikeWeave full text (HTTP 403 on PDF and note endpoints): whether Q/K are spikes or graded readouts, whether decays are fixed, and whether a separate window pathway exists are **not verified**.
- The two 2026 "membrane + attention" papers (LNCS ECG; Sci. Sin. Inf.) were not accessible. Their titles alone make them potential direct threats to C-c.
- SEDformer: the EA-LIF mapping output (m, v or s) inside attention was not verified in code.
- Recurrent Memory Transformer (2207.06881) was fetched but not analysed.

---

## Q2. C-a threats: one neuronal step per token, per-token states feeding attention, and a split of neuronal time between pathways

### Takeaway
Aligning one neuronal step with one data element or token is established: SpikeGPT, SeqSNN / TS-LIF (with sub-steps), spiking SSMs, the 2023 sEMG online spiking transformer (token-indexed LIF on a real signal), and SpikeWeave (abstract). Dedicating neuronal time to the data axis in one module and to repeated simulation steps in another is also done in SpikeLite. A 2026 survey names the distinction "intra-token vs inter-token" processing. What remains for C-a is narrow: **a dual-path design that keeps a separate recurrent state for every chronological patch and uses each of those states as a query into a different pathway that spends repeated simulation steps on the whole window.** In the verified set this exact allocation does not appear.

### Cited Findings
- SpikeGPT: "the spiking input of Spiking RWKV is unrolled as X[t] ∈ ℝ^{1×d}, where t represents the time step index, rather than the entire sequence"; R = X[t]M_R, K = X[t]M_K, V = X[t]M_V — [SpikeGPT HTML](https://arxiv.org/html/2302.13939) §3.4 (verified).
- SeqSNN: "a spike encoder will be used to generate spike trains with T_s spiking time steps from the original data every Δt time step" (§3.2), with T_s = 4 for all SNNs (App. A.3). In Spike-TCN "the membrane potentials … are set to 0 at the beginning of every time-series time step", whereas in Spike-RNN "the membrane potential … will persist across time steps" (§3.3). The Transformer variant iSpikformer treats variates as tokens (§3.3) — [SeqSNN HTML](https://arxiv.org/html/2402.01533) (verified).
- TS-LIF Appendix A.12: "we divide a time step ΔT of the time series into T_s segments … ΔT = T_s Δt" — [TS-LIF HTML](https://arxiv.org/html/2503.05108v1) App. A.12 (verified).
- SpikeLite: FSSE runs K parallel LIF branches "along the original observation axis" and compresses them into Z ∈ ℝ^{C×D}. FSSE "then repeats Z over T_s simulation steps" for spike-driven channel attention (SSCA) — [SpikeLite HTML](https://arxiv.org/html/2609.35097) §4.1–4.2 (verified). Per-position states are **not** kept; attention is across channels, not time tokens.
- Online spiking transformer for sEMG (2303.11860): "t is the index of the tokens". LIF layers replace the Q/K/V projections. At each step "a single query Q_t is … computed" against K, V of the last M tokens. NinaPro DB8 finger-angle regression, 12 subjects — [HTML](https://arxiv.org/html/2303.11860) §3 Eqs. 3, 6a–c, Table 1 (verified).
- SpikeWeave: "a temporal spiking self-attention architecture that aligns each sequence position with a single neuronal time step … existing spiking self-attention architectures rely on direct encoding, which repeatedly presents a static input over multiple timesteps … Neuronal dynamics are thus spent on re-encoding a static input" — [OpenReview, ICLR 2027 submission, 2026-09-18](https://openreview.net/forum?id=NzTRW1A1Js) (abstract only). Its motivation sentence is nearly the C-a motivation.
- Survey "Modern Neuromorphic AI: From Intra-Token to Inter-Token Processing" (2601.00245): it organises the field by "intra-token processing … transformations involving multiple channels … of the same vector input" vs "inter-token processing", and notes that running "for a shorter (virtual) time" trades accuracy for energy — [HTML](https://arxiv.org/html/2601.00245) abstract, §1 (verified).
- Spiking SSMs advance their state per sequence element and replace attention: SpikySpace "reduces the quadratic cost in the attention block to linear time via spiking selective scanning" — [HTML](https://arxiv.org/html/2601.02411) abstract (verified); SpikingSSMs — [HTML](https://arxiv.org/html/2408.14909) (fetched; abstract-level reading).
- LMUFormer: "a fully-sequential recurrent model" with a spiking variant and patch embedding; no attention — [HTML](https://arxiv.org/html/2402.04882) abstract (verified).

### Inferences
- "One neuronal step per token" and "neuronal time should model sequence structure rather than re-encode static input" are **not novel** (SpikeGPT 2023; 2303.11860; SpikeWeave 2026-09; survey 2601.00245).
- A split of neuronal time inside one model (data-axis dynamics plus repeated simulation steps) appears in SpikeLite. C-a's remaining difference is **topological**: per-patch states are kept at every position and each one queries a separate window pathway, instead of being compressed (SpikeLite) or fed to a single causal pathway (2303.11860; SpikeWeave per its abstract).
- The NSMT mechanism evidence (earlier patches linearly recoverable, intervention effects through later queries) is evidence about C-a's function. It is not novelty of the alignment itself.

**Safe to write (C-a):**
> "We assign distinct roles to neuronal time in a dual-path spiking Transformer: a recurrent pathway advances once per chronological patch and retains a state at every patch position, and each of these states queries a separate pathway that spends repeated simulation steps on spike-based attention over the whole observation window. Token-aligned neuronal steps themselves follow prior work (SpikeGPT; SeqSNN; an online spiking transformer for sEMG; SpikeWeave)."

**Not safe to write:**
> "We are the first to align neuronal time steps with tokens/patches"; "existing spiking Transformers only re-encode static inputs" (SpikeGPT, 2303.11860, SpikeWeave, SEDformer contradict it); "we introduce the distinction between sequence time and simulation time" (survey 2601.00245; SpikeLite; SeqSNN T_s).

### Gaps
- Whether SpikeWeave keeps a separate window pathway or per-position queries into another pathway: not verified (abstract only).
- I did not search spiking speech / keyword-spotting Transformers (e.g., Conformer-style SNNs) in depth. Some may align frames with neuronal steps.

---

## Q3. C-b threats: multi-compartment, dendritic, heterogeneous-τ neurons; which already use fixed multi-decay non-resetting branches feeding one resetting soma?

### Takeaway
The structure "several leaky non-resetting compartments → one resetting spiking soma" is already in DH-SNN (Nature Communications 2024) and PMSN, and, per its abstract, in SpikeWeave's multiscale dendritic EMA with a separate spike-generating soma. Mega's multi-dimensional damped EMA is a non-spiking learned mixture of exponential traces of the same input. Multiple decays applied to the **same** input exist in SpikeLite FSSE (learnable decays, each branch spiking and resetting), PMSN (each compartment receives γ_i I(t)) and LT-Gate (fast and slow traces with a learned gate). In the verified set I found no neuron that combines all of: **fixed** decays (τ = 4/8/16/32), the **same** current into all branches, **parallel** (uncoupled) branches, and a **learned linear mixture** into one resetting soma. Each element exists separately, though, so the honest framing is "a restricted, fixed-basis member of the dendritic / multi-compartment family, placed per patch to form queries".

### Cited Findings
- DH-SNN: "each dendritic branch has a temporal memory unit with a dendritic current variable i_d, which evolves like the membrane potential … and also decays by a timing factor α_d". Layer dynamics: u^{t+1} = β⊙u^t + (1−β)⊙R Σ_d i_d^{t+1} − o^t u_th; i_d^{t+1} = α_d⊙i_d^t + (1−α_d)⊙I_d^{t+1}. Under the sparse-connection restriction, P_d (the inputs on branch d) are **non-overlapping** across branches. Timing factors are learnable. Fixed-vs-learnable timing factors are compared only on the synthetic multi-timescale XOR (Fig. 4b) — [Nature Communications 2024](https://www.nature.com/articles/s41467-023-44614-z) Results "DH-LIF", Methods Eqs. 8–10, Fig. 4 (verified).
- PMSN: n compartments, dv^{(i)}/dt = −v^{(i)}/τ_i + β couplings + γ_i I(t). **Every compartment receives the same I(t)** (scaled by γ_i). Compartments are chain-coupled; "once the membrane potential of the final compartment v^{(n)} exceeds the threshold θ, it triggers an output spike and simultaneously resets v^{(n)}". Parameters (Λdt, φ_c, γ_n, Φ_s) are learnable — [HTML](https://arxiv.org/html/2408.14917v2) §III Eq. 4 and following (verified).
- TS-LIF: dendrite and soma both receive c[t] (the soma through a shortcut), both spike and reset: v_d[t] = α₁v_d[t−1] + β₁v_s[t−1] + (1−α₁)c[t] − γ₁s_d[t−1]; v_s[t] = α₂v_s[t−1] + β₂v_d[t] + (1−α₂)c[t] − γ₂s_s[t−1] — [HTML](https://arxiv.org/html/2503.05108v1) §4.1 Eq. 5 (verified).
- SpikeLite FSSE: "K parallel branches for each input variable, with branch-specific learnable decay factors" on the same input X_{l,c}; each branch fires with a "delayed subtractive reset"; outputs G = U·S. "We initialize the branches with descending decay factors … the decay factors are freely optimized" — [HTML](https://arxiv.org/html/2609.35097) §4.2 Eqs. 4–6 (verified).
- SpikeWeave: "multiscale dendritic exponential moving average (DEMA) module with a separate spike-generating soma. Dendritic traces persist across somatic resets" — [OpenReview](https://openreview.net/forum?id=NzTRW1A1Js) (abstract only). Whether decays are fixed, inputs shared, or mixing learned is unknown.
- ConDenFormer: "persistent, source-specific dendritic memory … Dendritic states persist across somatic spikes"; vision benchmarks — [OpenReview, ICLR 2027 submission](https://openreview.net/forum?id=CeDf2rRaTX) (abstract only).
- MMDEND: "Multi-Branch Multi-Compartment Parallel Spiking Dendritic Neuron … proportion-adjustable multi-branch, multi-compartment structure enables long-term temporal dependencies" — [OpenReview, ACL ARR Feb 2025 submission](https://openreview.net/forum?id=KzzWiLodeR) (abstract only).
- LT-Gate: "each spiking neuron tracks information on a fast and slow time scale in parallel, and a learned gate locally adjusts their influence" — [HTML](https://arxiv.org/html/2510.12843v2) abstract (verified; reset handling of the two traces not checked).
- Dendritic Resonate-and-Fire: "multi-dendritic and soma architecture. Each dendritic branch encodes specific frequency bands" — [arXiv 2509.17186](https://arxiv.org/html/2509.17186) abstract (verified at abstract level).
- Mega: multi-dimensional damped EMA expands each channel to h dimensions with decays α and damping δ, then projects back with η; Y = EMA(X) is used for the gated attention — [HTML](https://arxiv.org/html/2209.10655) §3.1 Eq. 5, §3.2 Eqs. 6–7 (verified).
- Other heterogeneous-timescale neurons (structurally less close): HetSyn, "synapse-specific time constants" — [HTML](https://arxiv.org/html/2508.11644) abstract (verified); PSN removes reset and uses a learnable temporal weight matrix — [HTML](https://arxiv.org/html/2304.12760) §1 (verified); GLIF gates fuse different neuronal behaviours — [HTML](https://arxiv.org/html/2210.13768) abstract (verified); TC-LIF two compartments — [HTML](https://arxiv.org/html/2308.13250) (verified); MCLeaky adds "two additional memory components … with self-looping connections" feeding the main compartment — [HTML](https://arxiv.org/html/2410.04992) §I–II (verified).

### Inferences
- Exact deltas of C-b to the closest works:
  - DH-SNN: disjoint input subsets per branch and learnable α_d (C-b: same current, fixed τ, explicit mixture weights).
  - PMSN: chain coupling and learnable τ (C-b: uncoupled parallel branches, fixed geometric τ grid, learned mixture).
  - SpikeLite: branches spike and reset and are used as encoder features (C-b: non-resetting branches feeding a single soma).
  - Mega: non-spiking and learnable decays (C-b: fixed decays and a resetting soma).
  - SpikeWeave: unknown at full-text level. It is the most likely to match C-b closely.
- Fixing the decays is a defensible design choice (a fixed basis, interpretable horizons). It is not a novelty by itself, and AA's math shows the initial mixed kernel is close to one exponential over 11 tokens (relative error 3.29 %).
- The reviewer attack "a four-pole linear filter followed by a LIF neuron" is accurate. C-b should be presented as the memory *substrate* of the query (linking to C-c), not as a new neuron family.

**Safe to write (C-b):**
> "At a fixed patch resolution, each patch current drives four non-resetting leaky traces with fixed decays (τ = 4, 8, 16, 32 patches), and a learned mixture of the traces drives a single resetting soma. This is a restricted, fixed-basis instance of multi-compartment and dendritic spiking neurons (DH-SNN; PMSN) and is mathematically a diagonal linear filter bank followed by a LIF soma."

**Not safe to write:**
> "We propose a novel multi-timescale spiking neuron"; "unlike prior work, our dendritic traces persist across somatic resets" (DH-SNN Eq. 8; SpikeWeave and ConDenFormer abstracts); "multiple decays on the same input are new" (SpikeLite FSSE; PMSN γ_i I(t); Mega); "heterogeneous timescales improve accuracy" (no matched homogeneous control yet in NSMT).

### Gaps
- SpikeWeave, ConDenFormer and MMDEND full texts: not verified (403 or abstract only).
- "Spike-DE-style multi-decay" from the brief: no paper under that name was found by the queries run. Fractional-order IF (Ge et al., 2507.16937) was fetched but not analysed in this session (AA §3.2 already cites its Theorem 2).

---

## Q4. Control evidence on real continuous-valued signals in SNN papers (2019–2026): (a) memoryless / state-reset, (b) sample-wise order-shuffle retraining, (c) τ sweeps or homogeneous-vs-heterogeneous timescales, (d) position-aware controls

### Takeaway
All four control types exist **individually** on real signals in the SNN literature:
- (a) NSA "NoTD" retraining on WISDM HAR, OpenBMI EEG-MI, sound localisation, denoising and ASR; Ma et al. NoTD on GSC and TIMIT; HG-RSNN state-reset ablations on MIT-BIH with a patient-level split.
- (c) SeqSNN β sweep on METR-LA / Solar; an unnamed 360 Hz ECG τ sweep; Adv. Sci. 2026 homogeneous vs heterogeneous adaptation timescales on EPHNOGRAM; DH-SNN branch-number comparison on DEAP EEG.
- (d) CPG-PE and RPE tables on METR-LA / PEMS-BAY / Solar / Electricity, including the recurrent SpikeRNN.

(b) is the weakest: the only SNN item is SpikF's "uniformly shuffled" input comparison (dataset unnamed, retraining not stated). **In this scoping review I did not find any SNN paper that reports, on the same real continuous-signal task and protocol, a retrained memoryless control together with a sample-wise order-shuffle retrain, a timescale control and a position-aware control.** I did not even find (a)+(d) or (a)+(b) together in one paper on the same task.

### Cited Findings

**Table 4. Control-evidence map (real continuous-valued signals unless marked)**

| Control | Paper | Dataset, split | What was varied | Result | Source (status) |
|---|---|---|---|---|---|
| (a) memoryless, retrained | NSA (IJCAI 2025) | WISDM gyroscope HAR; OpenBMI EEG-MI; SLoClas SSL; N-DNS denoising (AD); AISHELL ASR. WISDM windows mix subjects (audit AB item 16, NSA appendix p. 12) | STBP vs SDBP vs **NoTD** (u^l[t] = W^l s^{l−1}[t]: "removes temporal propagation in both forward and backward passes") | HAR 81.27 → 67.75 (−13.52); EEG-MI 65.20 → 52.48 (−12.72); SSL 8.88 → 3.45; AD SI-SNR 11.47 → 9.47 dB; ASR CER 20.70 → 27.10 % | [HTML](https://arxiv.org/html/2505.22035) §3.2 Eq. 6, Table 2 (verified) |
| (a) memoryless, retrained | Ma et al. (2502.09449) | GSC (T = 101), TIMIT (T = 100) (real audio); also SHD / SSC (event) | Same STBP / SDBP / NoTD probe | GSC 92.91 → 77.53 (−15.38); TIMIT 57.07 → 49.01 (−8.06) | [HTML](https://arxiv.org/html/2502.09449) §II, Table I (verified) |
| (a) architectural, not a matched ablation | SeqSNN (ICML 2024) | METR-LA, PEMS-BAY, Solar, Electricity | Spike-TCN (membrane reset to 0 every data step) vs Spike-RNN (membrane persists) | Spike-TCN underperforms; authors attribute it to not tracking temporal state | [HTML](https://arxiv.org/html/2402.01533) §3.3, §4.2 (verified) |
| (a)-adjacent: state-reset gating ablation | HG-RSNN (2612.17247, 2026-12) | **MIT-BIH**, binary arrhythmia, **patient-level split**, train/val 75:25 | Full model vs without gated state resetting (−F) vs without bottom-up gating (−S) vs standard RSNN | AUC 0.914, +0.036 over standard RSNN (abstract); the authors say "a combination of bottom-up gating and state resetting both contributed" | [HTML](https://arxiv.org/html/2612.17247) §3.1–3.2, Table 1 (verified; per-ablation values not extracted) |
| (a) non-stateful variants (real video, not a 1-D signal) | STSep (2512.05472) | Something-Something V2, UCF101, HMDB51 | Progressive stage-wise removal of membrane propagation | "moderate removal in shallow or deep layers improve[s]" performance | [HTML](https://arxiv.org/html/2512.05472) abstract, §3 (verified) |
| (b) order shuffle | SpikF (ICML 2025) | Not named in the text | "we uniformly shuffled the input sequence and compared the prediction accuracy with that of the ordered input sequence"; retraining **not stated** | SpikF 0.8 % MAE gain with order; iTransformer none | [PMLR PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf) App. A.1, Fig. 7 (verified) |
| (c) τ sweep | SeqSNN | METR-LA, Solar, horizon 24 | β ∈ {0.99, 0.95, 0.90, 0.85, 0.80} (H(t) = … βU(t); larger β = slower decay) | "when the value of β increases, there is a noticeable decrease in R²". The next sentence says higher β "is beneficial for retaining long-term information": **internally inconsistent**; values only in Fig. 4(c,d) | [HTML](https://arxiv.org/html/2402.01533) §4.3.2, Fig. 4 (verified text; figure not read) |
| (c) τ sweep | Task-aware LTC (2508.20121) | Unnamed ECG, 360 Hz, 4 classes; 4-layer FC SNN with **1 input neuron** (sample-by-sample input); split **not stated** | Leaky time constant, including train-vs-inference mismatch | Accuracy peaks in a band; for ECG "larger LTCs (τ > 72 or ~0.2 seconds) offering improved accuracy and robustness" | [arXiv PDF](https://arxiv.org/pdf/2508.20121) "Experimental details", Results, Fig. 4, Suppl. Fig. S2 (verified via pdftotext; the earlier decode failure is resolved) |
| (c) homogeneous vs heterogeneous | Adv. Sci. 2026 (PMC13502350) | EPHNOGRAM ECG + PCG, 1-s segments at 2 kHz, 2,000 per class, **random split 7,936 / 2,064**, delta-encoded to spikes; SHD | LIF-only vs homogeneous ALIF vs heterogeneous vs dynamic LSNN, n = 6 seeds | "up to 8.0% and 13.7% improvements in accuracy … compared with homogeneous LSNNs" (abstract); gain larger on EPHNOGRAM than SHD | [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13502350/) abstract, §2 (Fig. 5b–d), §4.4 (verified) |
| (c) branch count / heterogeneity | DH-SNN | DEAP EEG (32 participants, 32 channels, 128 Hz); GSC, TIMIT | DH-SFNN with different numbers of dendritic branches vs vanilla SFNN | DH-SFNNs "show much better performance than vanilla" (accuracy curves) | [Nature Communications 2024](https://www.nature.com/articles/s41467-023-44614-z) Fig. 7b–c, Methods (verified; DEAP split not extracted) |
| (c) τ training on/off | Yin et al. (2103.12593) | ECG QTDB and others (dataset of the ablation not named in the caption) | Training τ_m and/or τ_adp | "not training either τ_m or τ_adp, or neither, reduces performance" | [HTML](https://arxiv.org/html/2103.12593) Results, Fig. 3e (verified; values only in figure) |
| (c) neuron type | MCLeaky (2410.04992) | WESAD EDA, 80 / 20 split | MCLeaky vs LIF vs current-based LIF | 98.8 %, +8 and +3 points | [HTML](https://arxiv.org/html/2410.04992) §IV (verified) |
| (c) heterogeneity | SH²RFSSM (OpenReview, 2026-01) | "17 diverse datasets, spanning sensors, time series" | Heterogeneity in harmonic RF layers | "improved performance with heterogeneity" | [OpenReview](https://openreview.net/forum?id=dDGxzaRkxO) (abstract only) |
| (d) position-aware | CPG-PE (NeurIPS 2024) | METR-LA, PEMS-BAY, Solar, Electricity; 4 horizons; 3 seeds | Without PE vs with CPG-PE (and RPE for Spikformer) | Avg R²: SpikeTCN .750 → .760; **SpikeRNN .768 → .773**; Spikformer w/o PE .719, w/ RPE .733, w/ CPG-PE .744 | [HTML](https://arxiv.org/html/2405.14362) Table 1 (verified) |
| (d) position-aware | Gray-PE / Log-PE (2501.16745 v3) | Same four datasets; 3 seeds | Conv-PE, ALiBi, RoPE, CPG-PE, Gray-PE, Log-PE | Avg R²: Spikformer Conv-PE .733, ALiBi .413, RoPE .720, CPG-PE .744; Spikformer-XNOR Gray-PE .748, Log-PE .750; Spikingformer w/o PE .693 | [HTML](https://arxiv.org/html/2501.16745v3) Table 1 (verified; row labels reconstructed from scrambled HTML, so re-check the PDF before quoting) |

**Which combinations on one task / protocol were found**
- SeqSNN datasets (METR-LA, PEMS-BAY, Solar, Electricity): (c) from SeqSNN and (d) from CPG-PE / RPE, but in **different papers, models and seeds**. No (a) matched ablation; no (b).
- NSA tasks: (a) only.
- EPHNOGRAM: (c) plus a LIF-only neuron-type control; no (a), (b) or (d); random segment split.
- MIT-BIH (HG-RSNN): a state-reset gating ablation (a-adjacent) with a patient-level split; no (b), (c) or (d).
- DEAP (DH-SNN): (c) branch count only.

### Inferences
- The earlier claim "no SNN paper reports neuron-timescale or state controls on real continuous signals" is false, as audit AB item 10 found. The rows above add NSA's ASR / denoising columns, Ma et al.'s GSC / TIMIT, DH-SNN DEAP, HG-RSNN MIT-BIH and MCLeaky WESAD.
- The gap that survives this scoping review is a **conjunction gap**, plus the near-absence of (b): no paper combines, on one real task and protocol, a retrained memoryless control, a sample-wise order-shuffle retrain, a matched homogeneous-vs-heterogeneous timescale control and a position-aware control.
- HG-RSNN (MIT-BIH, patient-level split, Dec 2026) uses the same dataset family as NSMT's MIT-BIH experiments and should be cited as a concurrent recurrent-SNN baseline with state-reset ablations.

**Safe to write (control gap):**
> "Prior SNN studies on real continuous signals report memoryless retraining (NoTD), neuron time-constant sweeps, homogeneous-versus-heterogeneous timescale comparisons, or positional-encoding ablations. In the literature we screened (scoping review, 2026-12-16), we did not find a study that combines, on the same task and evaluation protocol, a retrained memoryless control, a sample-wise order-shuffle retraining control, a timescale control and a position-aware control."

**Not safe to write:**
> "No SNN work has examined memory or timescales on real signals"; "we are the first to use memoryless or shuffle controls for SNNs"; "existing evaluations rely only on synthetic tasks"; any statement with "exhaustive", "comprehensive" or "first" about controls.

### Gaps
- Figure-only values (SeqSNN Fig. 4; 2508.20121 Fig. 4; Adv. Sci. Fig. 5d per dataset; Yin Fig. 3e; DH-SNN Fig. 7) were not digitised.
- Splits not extracted for DEAP (DH-SNN) and 2508.20121.
- Whether SpikF retrained under shuffling is not stated. I treat it as not a verified retrain control.
- SH²RFSSM and "Adaptive neuronal dynamics" (DEAP, [OpenReview](https://openreview.net/forum?id=p68iN93ZgC)) were read at abstract level only.

---

## Q5. Narrowest defensible, still attractive, novelty statements (per contribution and for the combination)

### Takeaway
Each component has a close precedent: C-a has SpikeGPT, 2303.11860 and SpikeWeave; C-b has DH-SNN, PMSN, SpikeLite, Mega and SpikeWeave; C-c has SEDformer, TIM, TDFormer and the non-spiking recurrent-query line. The defensible novelty is therefore the **specific computational interface**: a graded pre-reset soma potential from a separate patch-recurrent, fixed-multi-decay pathway, used without projection as the query for spike keys and values of a repeated-attention pathway, for continuous-valued time series. It should be backed by mechanism evidence rather than accuracy superiority. SpikeWeave is the one unread item that could narrow this further.

### Cited Findings
- No verified spiking work uses a pre-reset soma potential of a separate recurrent pathway as Q. The nearest are SEDformer (leak-integrated projections of the same tokens; [§4.3.1](https://arxiv.org/html/2602.02230v2)), TIM ([Eq. 7](https://arxiv.org/html/2401.11687)), TDFormer ([Eqs. 15–17](https://arxiv.org/html/2505.15840)) and the sEMG online spiking transformer ([Eq. 6](https://arxiv.org/html/2303.11860)).
- The "same input, different history, different query" property also holds in non-spiking recurrent-query models: Bahdanau ([Eq. 6](https://arxiv.org/html/1409.0473)), DA-RNN ([§2.2.2](https://arxiv.org/html/1704.02971)), Block-Recurrent Transformer ([§3.1](https://arxiv.org/html/2203.07852)), TLB ([Alg. 1](https://arxiv.org/html/2205.14794)).
- SpikeWeave's abstract claims token-aligned neuronal steps, multiscale dendritic EMA with a separate resetting soma, and readout-driven Q/K events ([OpenReview](https://openreview.net/forum?id=NzTRW1A1Js), abstract only).

### Inferences

**Novelty map (closest prior → exact difference)**

| Claim | Closest prior | Exact remaining difference | Strength |
|---|---|---|---|
| C-a token-wise state update | SpikeGPT §3.4; 2303.11860 Eq. 6; SpikeWeave (abstract); SpikeLite §4.1 | Per-position states kept and used as queries into a **separate** pathway that runs repeated simulation steps over the whole window | Weak alone |
| C-b multi-timescale population LIF | DH-SNN Eq. 8; PMSN Eq. 4; SpikeLite Eqs. 5–6; Mega Eq. 5; SpikeWeave (abstract) | Fixed geometric τ grid, same current, uncoupled branches, learned linear mixture, one resetting soma, per patch | Weak alone |
| C-c membrane-guided attention | SEDformer §4.3.1; TIM Eq. 7; TDFormer Eqs. 15–17; Bahdanau Eq. 6; Block-Recurrent §3.1 | Graded **pre-reset soma** of a **separate** recurrent spiking pathway as Q with **BN only** (no projection, no query neuron), against **spike** K/V of another pathway | Strongest component; residual risk from SpikeWeave and the two unread 2026 papers |
| Combination | SpikeWeave (abstract) is the only work found that touches C-a + C-b + "Q/K from neuronal readout" | Dual-path topology; graded pre-reset query vs spike "events"; continuous time-series tasks; mechanism tests (history interventions through queries) | Moderate, pending SpikeWeave full text |

**Safe to write (combination):**
> "In our design, the same patch at the same position can form a different attention query when preceding patches differ, because the query is the pre-reset soma potential of a recurrent spiking pathway that integrates those patches over several fixed decay timescales. Keys and values remain spikes from a separate attention pathway. History-dependent queries are well established in recurrent attention models; our contribution is this specific spiking interface and the interventions that trace how earlier patches act through it."

**Not safe to write:**
> "Our model is the first in which a query depends on history"; "the first spiking Transformer with dendritic or multi-timescale memory" (DH-SNN, SpikeWeave, ConDenFormer, TS-LIF); "membrane-guided attention improves accuracy over late fusion or position encoding" (NSMT qa16: F − L not clear; F − P −0.252 / −0.270 %p); "SNN time-series evaluations lack memory controls" (Table 4 contradicts it).

**Recommended pre-submission actions** (inference, not results)
1. Obtain SpikeWeave's PDF once the OpenReview restriction clears, or its arXiv version if posted. Check: Q/K graded or spike; fixed or learned decays; shared input; single or dual pathway; tasks.
2. Read the LNCS 2026 "Membrane-Augmented Self-attention SNNs for ECG Classification" and the Sci. Sin. Inf. 2026 "membrane spatio-temporal attention" papers through library access.
3. Check SEDformer's code for the EA-LIF mapping output inside SED-Attention.
4. Cite HG-RSNN (MIT-BIH, patient-level split) and the 2601.00245 survey framing.

### Gaps
- Without the three unread items, the strength of "C-c is new" cannot be stated beyond "in the verified set".

---

## Q6. Search protocol and log (scoping review)

### Takeaway
On 2026-12-16 I queried three scholarly APIs (arXiv, Crossref, OpenReview v2) with paginated requests: 20 core queries, 7,316 records retrieved, 5,435 unique after removing 1,881 duplicates, 1,567 flagged by keyword filters. Eight targeted follow-up queries were added. About 60 full texts were opened. OpenAlex, DBLP and Semantic Scholar were **not usable**: OpenAlex required an email-bound API key, which I did not supply; DBLP served a bot challenge; Semantic Scholar returned HTTP 429. No general web-search engine was used. Paywalled databases (Scopus, Web of Science, IEEE Xplore, ACM DL, Google Scholar, PubMed) were not searched.

### Cited Findings

**Database queries (2026-12-16).** Totals are as reported by each API. arXiv: relevance sort, 200 per page. Crossref: cursor pagination, 200 per page, filter `from-pub-date:2019-01-01`. OpenReview: `/notes/search?type=terms&content=all&source=forum`, offset pagination, 200 per page.

| ID | Database | Exact query | Total reported | Retrieved | Pages |
|---|---|---|---|---|---|
| A1 | arXiv | `all:spiking AND all:attention AND all:"membrane potential"` | 45 | 45 | 1 |
| A2 | arXiv | `abs:spiking AND abs:transformer AND abs:query` | 23 | 23 | 1 |
| A3 | arXiv | `abs:spiking AND (abs:"self-attention" OR abs:transformer)` | 771 | 600 | 3 |
| A4 | arXiv | `abs:spiking AND abs:"time series"` | 292 | 292 | 2 |
| A5 | arXiv | `abs:spiking AND (abs:"state space" OR abs:RWKV OR abs:"language model")` | 358 | 358 | 2 |
| A6 | arXiv | `abs:spiking AND (abs:"multi-timescale" OR abs:"multiple timescales" OR abs:"heterogeneous time constants" OR abs:"heterogeneous")` | 340 | 340 | 2 |
| A7 | arXiv | `abs:spiking AND (abs:dendritic OR abs:"multi-compartment" OR abs:"two-compartment")` | 161 | 161 | 1 |
| A8 | arXiv | `abs:spiking AND abs:"time constant" AND (abs:ECG OR abs:EEG OR abs:EMG OR abs:biosignal)` | 2 | 2 | 1 |
| A9 | arXiv | `abs:spiking AND abs:"positional encoding"` | 12 | 12 | 1 |
| A10 | arXiv | `abs:"recurrent" AND abs:"query" AND abs:"cross-attention" AND abs:"state"` | 5 | 5 | 1 |
| A11 | arXiv | `abs:spiking AND abs:"temporal dependency"` | 78 | 78 | 1 |
| C1 | Crossref | `spiking transformer membrane potential attention query` | 968,156 | 600 | 3 |
| C2 | Crossref | `spiking neural network time series forecasting transformer` | 2,875,843 | 600 | 3 |
| C3 | Crossref | `spiking neuron multiple time constants dendritic heterogeneous` | 1,302,076 | 600 | 3 |
| C4 | Crossref | `spiking neural network time constant ECG EEG ablation` | 2,030,540 | 600 | 3 |
| O1 | OpenReview | `spiking attention membrane potential` | 10,000 (cap) | 600 | 3 |
| O2 | OpenReview | `spiking time series` | 10,000 (cap) | 600 | 3 |
| O3 | OpenReview | `spiking neuron timescale` | 9,320 | 600 | 3 |
| O4 | OpenReview | `spiking positional encoding` | 10,000 (cap) | 600 | 3 |
| O5 | OpenReview | `recurrent state query attention` | 10,000 (cap) | 600 | 3 |
| T1 | arXiv | `abs:"membrane potential" AND abs:query` | 0 | 0 | 1 |
| T2 | arXiv | `abs:spiking AND abs:"cross-attention"` | 9 | 9 | 1 |
| T3 | arXiv | `abs:spiking AND abs:recurrent AND abs:attention AND abs:transformer` | 17 | 17 | 1 |
| T4 | arXiv | `abs:spiking AND (abs:"pre-reset" OR abs:"pre-spike" OR abs:"subthreshold") AND abs:attention` | 4 | 4 | 1 |
| T5 | arXiv | `abs:recurrent AND abs:"latent" AND abs:"cross-attention" AND abs:"time series"` | 0 | 0 | 1 |
| T6 | arXiv | `abs:spiking AND abs:"memory" AND abs:transformer AND abs:"time series"` | 2 | 2 | 1 |
| T7–T10 | arXiv | `all:SpikeWeave`; `abs:dendritic AND abs:"exponential moving average" AND abs:spiking`; `abs:"dendritic memory" AND abs:spiking AND abs:transformer`; `ti:MMDEND` | 0 each | 0 | 1 |
| X1 | Crossref | `membrane-augmented self-attention spiking ECG` | 2,153,649 | 20 screened | 1 |
| X2 | Crossref | `spiking transformer membrane potential query attention time series` | 5,732,795 | 20 screened | 1 |

**Screening**
- Core set: 7,316 records retrieved (arXiv 1,916; Crossref 2,400; OpenReview 3,000). De-duplication by normalised title gave 5,435 unique (1,881 duplicates removed).
- Regex keyword tags flagged 1,567 records (tags overlap): time series / sequence 787; timescale / dendrite 601; biosignal 126; membrane + attention 117; non-spiking recurrent query 96; positional 51; graded attention 42; spiking query 33.
- Titles screened by hand:
  - all membrane + attention and spiking-query records (about 150 unique titles);
  - dendrite / compartment / timescale titles from 2019–2026 (about 120);
  - biosignal records mentioning timescale / memory / ablation (57);
  - non-spiking recurrent-query titles (45 shown).
- Abstract sentences were read for about 45 records, including TDFormer, SpikeWeave, ConDenFormer, MMDEND, BARS-Former, Bipolar SA, STCA-MPM, Active Spiking Perception, STSep, Lapis, SPARROW, NeuronSpark, Memba, Neural-CAT-SNN, MCLeaky, D-RF, ELM, HG-RSNN, SH²RFSSM, SHaRe-SSM, Adaptive Neuronal Dynamics (two versions), SpikeEEG-3D, TSFFormer and HetSyn.

**Full texts opened** (arXiv HTML unless noted):
- Spiking Transformers: Spike-driven Transformer v1 / v2 / v3, QKFormer, SpikingResformer, Spikformer, Spikformer V2, MST, TIM, SEDformer, SpikeLite, Spikingformer, SpikeGPT, A²OS²A, STAtten, Attention SNN, TDFormer, TEFormer, LRF-Dyn, Active Spiking Perception, the sEMG online spiking transformer.
- Time-series SNNs: SeqSNN, TS-LIF, SpikySpace, P-SpikeSSM, SpikingSSMs, CPG-PE, RPE (Gray / Log-PE), SpikF (PMLR PDF), SpikeSTAG, LMUFormer, SHaRe-SSM, HG-RSNN.
- Neuron models: PMSN, TC-LIF, HetSyn, PSN, LT-Gate, GLIF, Yin et al. 2021, SE-adLIF, Ge et al. (fractional IF), MCLeaky, D-RF, ELM.
- Controls and surveys: NSA, Ma et al., 2508.20121 (PDF), STSep, survey 2601.00245, DH-SNN (Nature), Perez-Nieves et al. 2021 (Nature), Adv. Sci. 2026 (PMC).
- Non-spiking: Bahdanau, NTM, DA-RNN, TFT, Perceiver, Block-Recurrent Transformer, TLB, RMT, Mega, TQNet.

**Access failures**
- OpenAlex: HTTP 429 with `"reason":"daily_budget"`. A key requires submitting an email address, which I did not do (privacy constraint). **Not searched.**
- DBLP: HTTP 202 Anubis bot challenge on dblp.org, dblp.uni-trier.de and dblp.dagstuhl.de. **Not searched.**
- Semantic Scholar: HTTP 429 on two attempts with a 20-s backoff. **Not searched.**
- OpenReview: `/pdf?id=` and `/notes?id=` returned 403 for SpikeWeave, ConDenFormer, BARS-Former, Bipolar SA and STCA-MPM. Abstracts were obtained through `/notes/search`.
- Springer chapter page (LNCS ECG paper): "Client Challenge". SciEngine (Sci. Sin. Inf.) page: no abstract in static HTML. Crossref records for both have no abstract.
- Not searched: Google Scholar, Scopus, Web of Science, IEEE Xplore, ACM DL, PubMed / Europe PMC; no forward or backward citation chasing.

### Inferences
- Coverage is reasonable for arXiv / OpenReview-centred ML venues, but weak for IEEE / Elsevier / Springer-only SNN application papers (biomedical SNNs especially). Those are the most likely sources of missed control evidence and of further "membrane attention" variants, as the two unread 2026 titles show.
- The OpenReview search is term-based, and its counts are capped at 10,000, so the 600 retrieved per query are a relevance-ranked sample, not a census.

### Gaps
- Rerun OpenAlex (with a key the user chooses to provide) and Semantic Scholar (citation chasing from SeqSNN, SEDformer, TIM, DH-SNN, NSA and CPG-PE). This is the cheapest way to raise recall.
- Rerun the SpikeWeave / ConDenFormer / MMDEND full-text check when OpenReview PDFs are accessible or arXiv versions appear.
