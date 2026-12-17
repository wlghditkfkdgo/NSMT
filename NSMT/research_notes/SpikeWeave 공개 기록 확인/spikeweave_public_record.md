# SpikeWeave — public record check (2026-12-17)

Written for the PAPER_DRAFT §1A prior-work comparison (C-a / C-b / C-c). It records what the public OpenReview record says about SpikeWeave and how it was retrieved, so that the user can verify it.

## 1. Does it exist?

There is a public OpenReview record of an anonymous **ICLR 2027 submission under review** with this name. The user reported on 2026-12-17 that they could not find SpikeWeave; this note lists the record so that it can be checked directly (forum link below). We found no arXiv version: the arXiv API query `all:SpikeWeave` returned 0 records on 2026-12-16 and 2026-12-17 (a search result, not proof that none exists). It is not a published paper, which may be why a Google Scholar / arXiv search does not find it.

| Field | Value (from the public API) |
|---|---|
| Forum id | `NzTRW1A1Js` |
| Venue id | `ICLR.cc/2027/Conference/Submission` (Submission41322) |
| Title | SpikeWeave: Spiking Self-attention across Thousands of Timesteps |
| Created | 2026-09-18 |
| Keywords | Spiking Neural Networks; Long-Sequence Modeling; Spiking Self-attention |
| Primary area | applications to neuroscience & cognitive science |
| Authors | anonymous (double-blind) |
| Forum page | https://openreview.net/forum?id=NzTRW1A1Js |

**How it was retrieved**
- `GET https://api2.openreview.net/notes/search?term=SpikeWeave` with offsets 0 / 5 / 10 returned HTTP 200 and 12 unique notes: the submission plus 11 author comments (rebuttals and follow-ups, 2026-11-14 to 2026-11-19, signed `Submission41322/Authors`).
- `/notes?id=` and `/pdf?id=` returned HTTP 403 `ChallengeRequiredError`, a bot check. I did not try to get around it.
- The forum page and the PDF (`/pdf/71404bb4ca791756426a9a0938961c16383d0c3e.pdf`) may open in an ordinary browser. I have not seen the PDF.
- Local dumps (not committed): session scratchpad `sw/s_0.json`, `s_5.json`, `s_10.json`, `sw_notes.txt`.

| Note id | Date | Title |
|---|---|---|
| xdSjh8cjm0 | 2026-11-14 | Rebuttal for W1 & Q1 |
| 9ek8HFMBWt | 2026-11-14 | Rebuttal for W2 & Q2 |
| CB2i0KmbQB | 2026-11-14 | Rebuttal for Q2 (continued) |
| ZQtfbKhdrT | 2026-11-15 | Rebuttal for W1 & Q1 (Matched runtime, throughput, and peak memory) |
| iCPAxxbvPD | 2026-11-15 | Rebuttal for Q4 (controlled ablation on DEMA using simpler temporal-memory alternatives) |
| w6Bb3MXQ8y | 2026-11-15 | Rebuttal for W2 & W3 & Q2 (Efficiency measurements) |
| 8FjeACxuwA | 2026-11-16 | Rebuttal for W6 & Q3 (Implementation of the DEMA recurrence) |
| oNcxdnAELz | 2026-11-16 | Rebuttal for W5 & Q5 (Disentangled comparison between local attention and long-range memory) |
| 94y9p21DcZ | 2026-11-16 | Rebuttal for W1 & Q1 (Comparison with LIF, TC-LIF, and TS-LIF) |
| SfmvqN6jTd | 2026-11-19 | Follow-up Response |
| Z3nrtKCfxp | 2026-11-19 | Follow-up Response |

## 2. Mechanism, as stated by the authors in public comments

All quotes are short excerpts from the author comments. Equation numbers refer to the authors' manuscript, which I have not seen.

- **Data position = one neuronal step.** "We instead want each sequence position to correspond to one neuronal update while still retaining long-range context" (MEGA-relation comment). The abstract says the same: "aligns each sequence position with a single neuronal time step".
- **Dendritic multiscale EMA (DEMA), learned, MEGA parameterization.** The DEMA recurrence (8FjeACxuwA):
  - p = σ(δ), ρ = 1 − p ⊙ σ(α)
  - m_t = ρ ⊙ m_{t−1} + (p ⊙ β) ⊙ e_t
  - r_t = K^{−1/2} Σ_k γ^(k) ⊙ m_t^(k) + ω ⊙ e_t

  "The learned parameters are δ, α, and β." Here e_t is a ternary input event. In the PS-MNIST setting the comments give K = 16 branches, with time constants initialized on a grid over [2, 1024]; other settings may differ (not seen).
- **The authors say the EMA and the chunk partition are not their contribution.** "The linear recurrence and parameterization of the multiscale EMA follow MEGA and are not a contribution of this work." Also: "Its overall partition into local attention and cross-chunk recurrent memory follows MEGA-chunk and is not a contribution of this work."
- **Their stated contribution.** They place MEGA's EMA in dendritic compartments that the somatic reset does not act on: "the soma converts the dendritic readout into spikes". Dendritic traces persist across somatic resets.
- **Soma.** A LIF with subtractive reset: u_t = λ v_{t−1} + I_t, s_t = H(u_t − θ), v_t = u_t − θ s_t.
- **Q / K / V are events, not graded states.** "In SpikeWeave, the Q,K,V, update gate, and context gate are binary or ternary events, so the projections and attention require only accumulations." The soma spike "is sent to Q, K, and the gates" (94y9p21DcZ); that sentence does not mention V.
- **Within-chunk attention, cross-chunk dendritic state (our reading of the comments).** Chunk-causal spiking self-attention within chunks of n_c = 49. "Cross-chunk information reaches later positions through the recurrent dendritic state, not through attention scores" (oNcxdnAELz). From the comments it appears that the dendritic state, the soma and the attention act on the same sequence positions in one stack; we have not seen the architecture figure, so a second pathway cannot be ruled out.
- **Their own controls (PS-MNIST, 3 seeds; author-reported, not checked by us).**
  - A single-timescale variant, SpikeWeave_st (K = 1, one fixed τ shared by all channels), was below the K = 16 model at τ = 2 and τ = 32.
  - At τ = 1024 the reported difference was Δ −0.12 ± 0.91 %p (3 seeds). This is the authors' report, not an equivalence test.
  - Removing within-chunk attention (diagonal SSA) lowered accuracy.
  - A matched continuous (ANN hybrid) model was higher.

## 3. What this changes for NSMT's contribution claims

| Our item | Overlap with SpikeWeave (public record) | What remains different |
|---|---|---|
| C-a token-wise state update (one neuronal step per patch, no sub-steps) | **Same alignment and the same motivation** (direct encoding wastes neuronal time on re-encoding a static input). C-a cannot be presented as new against SpikeWeave. | Topology. Our state advances in a separate patch-recurrent pathway (Neocortex), and its per-position state queries a different pathway (Hippocampus, a repeated simulation over the window). From the author comments, SpikeWeave appears to use one stack: the dendritic state feeds the same positions' soma, whose spikes are sent to Q, K and the gates (PDF not seen). |
| C-b multi-timescale population LIF | **Partial.** Several non-resetting branches with different timescales converge on one resetting soma (traces persist across reset), as in DH-SNN and PMSN. | Our branch decays and input gains are fixed (geometric τ 4 / 8 / 16 / 32 tokens). SpikeWeave's are learned (MEGA parameterization; K = 16 and an initial range [2, 1024] in the PS-MNIST setting). The structural idea "dendritic traces survive the somatic reset" is not ours to claim. |
| C-c membrane-guided attention (pre-reset membrane as query) | **Low.** SpikeWeave's Q / K are binary or ternary events generated from the dendritic readout through the soma. | Our query is the graded pre-reset soma membrane of the separate Neocortex pathway, used through BatchNorm only. Keys and values come from the Hippocampus spikes. |
| Matched single-timescale control (our open C-b control) | SpikeWeave's reviewers asked for it, and the authors ran one (SpikeWeave_st). With a long single τ (1024) the authors report a small difference to K = 16 (−0.12 ± 0.91 %p, 3 seeds, PS-MNIST); this is not an equivalence test. | This supports pre-registering a matched homogeneous-τ control before claiming that multiple timescales are needed. |

**Sentences we can no longer use:** "first to align one neuronal step with one token / patch in a spiking Transformer"; "dendritic traces that persist across somatic resets" as a new mechanism.

**Sentences that remain defensible (until the PDF is read):** "a separate patch-recurrent spiking pathway whose graded pre-reset membrane is used directly as the attention query against a second, window-repeating pathway".

## 4. Not verified

- The PDF itself (full text not obtained as of 2026-12-17): exact Q / K / V generation, the full architecture figure (one stack or more), the benchmarks, and whether any part uses graded membrane values in attention.
- Reviewer comments: only author comments were returned by the search endpoint.
- Whether the paper will be accepted or posted to arXiv.

## 5. Related access limits (user confirmation 2026-12-17)

MASSANet (ICONIP 2026, LNCS) and Sci. Sin. Inf. 2026 "Spiking transformer with membrane spatio-temporal attention" are behind paywalls; their full texts were not obtained as of 2026-12-17, and the user confirmed on 2026-12-17 that they cannot access them either. Our statements stay at the level we checked: MASSANet bibliographic record checked directly and its abstract only indirectly (audit report); Sci. Sin. Inf. bibliographic record only. They are marked as such. If the paper cites them, the comparison sentence should say only what the abstract says.
