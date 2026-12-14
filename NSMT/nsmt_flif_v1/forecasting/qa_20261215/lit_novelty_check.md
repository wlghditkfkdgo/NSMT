# Prior-work (novelty) check of three candidate claims — 2026-12-15

Provenance: a Claude research agent (web search, about 45 searches / page fetches: arXiv, PMLR, NeurIPS, ACL Anthology), run for the
user request of 2026-12-15 item 6. V = the agent opened the abstract or paper page; NV = search snippet or memory only. The main
session did NOT re-open the sources. "Not found" is not proof of absence. Several 2025-2026 items are preprints.

## Claim A — token-aligned neuron time

| Work | What it does | Remaining difference | |
|---|---|---|---|
| Lv et al., "Efficient and Effective Time-Series Forecasting with SNNs", ICML 2024, arxiv.org/abs/2402.01533 | Splits each data step into T_s SNN steps (dT = T_s * dt); Spike-RNN membrane "will persist across time steps"; iSpikformer tokens are channels | Several SNN steps per data step; recurrence and attention are separate models | V |
| Zhu et al., SpikeGPT, TMLR 2024, arxiv.org/abs/2302.13939 | "aligns the sequence dimension of language with the temporal dimension of SNNs"; RWKV state per token | No query/key/value attention over tokens | V |
| Bal & Sengupta, P-SpikeSSM, ICLR 2025, arxiv.org/abs/2406.02923 (SpikySpace, arxiv.org/abs/2601.02411, is similar) | Sequence index = neuron time index; state recurrence along the sequence | No attention | V |
| Zheng et al., DH-SNN, Nat. Commun. 2024, doi.org/10.1038/s41467-023-44614-z | Dendritic branches with different time constants in recurrent SNNs run along data time | No Transformer | NV |
| Wang et al., SpikeSCR, arXiv 2024, arxiv.org/abs/2412.12858 | Spiking Transformer for speech, input (B, T, N) with frames as SNN steps, spiking attention + RoPE | Plain LIF, no separate recurrent path; paper does not state the attention axis | V, partly |
| Wang et al., R-Transformer, 2019, arxiv.org/abs/1907.05572; Lim et al., Temporal Fusion Transformer, arxiv.org/abs/1912.09363 | Local RNN / LSTM before attention, "without any use of position embeddings" / "serves as a replacement for standard positional encoding" | Non-spiking | V |

Verdict: **anticipated as a principle.** Stepping a spiking neuron once per sequence element is the default in recurrent SNNs,
spiking state-space models and SpikeGPT, and RNN-before-attention as the order carrier is R-Transformer / TFT. Narrowest wording
still open in what was searched: "a multi-timescale recurrent spiking path stepped once per patch token, run beside a
Spikformer-style attention block and supplying its query." A bare "token-aligned neuron time" claim would not survive.
A reviewer would surely cite: Lv ICML 2024, SpikeGPT, DH-SNN, R-Transformer / TFT.

## Claim B — membrane-to-attention coupling

| Work | What it does | Remaining difference | |
|---|---|---|---|
| Yao et al., Spike-driven Transformer, NeurIPS 2023, arxiv.org/abs/2307.01694 | Spike Q/K/V; residual shortcuts between membrane potentials | Membrane on the residual path only | V (shortcut detail from snippet) |
| Shen et al., TIM, IJCAI 2024, arxiv.org/abs/2401.11687 | History-conditioned query: a*f(Q_TIM[t-1]) + (1-a)*Q[t], f = 1-D convolution | Recursion over SNN steps, not tokens; built from spike queries through a convolution | V |
| Zhang et al., "Neural Dynamics Self-Attention for Spiking Transformers", arXiv 2026, arxiv.org/abs/2603.19290 | Rewrites causal spiking attention as a neuron-like recurrence over token index; "only requires storing the membrane potential at each position" | The state accumulates key*value memory; query stays a spike | V |
| Guo et al., "Spiking Transformer: Accurate Addition-Only Spiking Self-Attention", CVPR 2025, arxiv.org/abs/2503.00226 | Mixes binary, ReLU and ternary operands in attention (snippet: binary Q, ReLU K, ternary V) | Analog operand is a projected key, not a membrane-state query | V abstract; mapping NV |
| Wang et al., "Bipolar Self-attention for Spiking Transformers", NeurIPS 2025 | Ternary Q/K to keep positive/negative membrane-potential interactions | Still spikes; no recurrent state | NV (PDF blocked) |
| Bahdanau et al., ICLR 2015, arxiv.org/abs/1409.0473; Qin et al., DA-RNN, IJCAI 2017, arxiv.org/abs/1704.02971 | RNN hidden state as the attention reference (DA-RNN: on time series) | Non-spiking, learned projection | V abstracts; Bahdanau mechanism from memory |

Also: TEFormer (ICML 2026, arxiv.org/abs/2601.18274, V) describes an "ST-SSA" (Zhou et al., ICASSP 2025) with M = SN(MP(Q)), a
membrane-potential module on the query that is re-spiked. The original paper was not found.

Verdict: **partly anticipated.** Anticipated: recurrent state as attention query (Bahdanau, DA-RNN); history-conditioned queries in
spiking attention (TIM, ST-SSA); analog operands mixed with spikes (CVPR 2025 paper, membrane shortcut). Not found: a real-valued
pre-reset membrane potential of a token-stepped recurrent neuron used, unprojected, as the query against spike keys/values. The
exact-phrase search for "membrane potential as (the) query" returned nothing relevant. Narrowest wording: "the query is the
BatchNorm-ed pre-reset membrane potential of a token-stepped recurrent spiking layer, with no query projection and no spiking neuron
on the query path; keys/values are spikes."
A reviewer would surely cite: TIM, Spike-driven Transformer, Bahdanau. Expect the objection that a real-valued query departs from
fully spike-driven attention.

## Claim C — recurrent membrane path makes relative position bias redundant

| Work | What it does | Remaining difference | |
|---|---|---|---|
| Lv et al., CPG-PE, NeurIPS 2024, arxiv.org/abs/2405.14362 | Spike-form absolute PE; improves Spike-TCN, Spikformer and also Spike-RNN (mean R2 .768 -> .773) | No relative bias; shows PE still helped a recurrent SNN | V |
| Lv et al., "Toward Relative Positional Encoding in Spiking Transformers", NeurIPS 2025, arxiv.org/abs/2501.16745 | Gray-PE; Log-PE adds a log relative-distance bias to the attention map (ALiBi-style); "QKFormer exhibits minimal performance gains, or even degradation" | No recurrent model; no redundancy argument | V |
| Zhou et al., "Positional Encoding for Spiking Transformers", ICML 2026, proceedings.mlr.press/v306/zhou26ab.html | Position injected into neuron thresholds, carried by firing / reset dynamics | Still an explicit PE | V abstract |
| SpikeSCR (above) | RoPE ablation: SHD 93.69 -> 95.70 | LIF dynamics alone did not replace PE | V |
| Neishi & Yoshinaga, CoNLL 2019, aclanthology.org/K19-1031 | RNN replaces the Transformer's PE layer | Non-spiking | V |
| Irie et al., Interspeech 2019, arxiv.org/abs/1905.04226; Haviv et al., Findings of EMNLP 2022, arxiv.org/abs/2203.16634; TFT | Causal Transformers need no PE; LSTM replaces PE | Non-spiking | V |

Verdict: **the principle is anticipated in non-spiking work; the specific spiking finding was not found.** No paper found reports
that a relative position bias helps a plain spiking Transformer and a recurrent-path-removed / memoryless control but not the full
model. Narrowest wording: "in our model, on the tested datasets, a learned relative position bias gave no gain once the token-stepped
recurrent path was present, while it helped the controls" — an observation, not a general law. Two results cut against a general
claim: CPG-PE still improved Spike-RNN, and RoPE helped SpikeSCR.
A reviewer would surely cite: both Lv papers, Neishi & Yoshinaga, TFT, Haviv.

## Gaps in what was checked
- SpikeMba: not searched. TS-LIF (ICLR 2025, arxiv.org/abs/2503.05108): snippet only; a dual-compartment neuron plugged into existing backbones.
- Spikformer V2, Spike-driven Transformer V2/V3, QKFormer, SpikingResformer, STAtten, TA-SNN / MA-SNN: seen only in search snippets; none showed a membrane-potential query.
- Related but not checked in full: SpikeSTAG (arxiv.org/abs/2508.02069, V) pairs a non-spiking LSTM path with spiking attention through a gate, coupling unspecified; SpikeDecoder (arxiv.org/abs/2606.12287) abstract only.
