# Where temporal order is processed in long-term forecasters on ETT: position-specific linear maps vs token-mixing bodies

Researched 2026-11-30. Method: arXiv / PMLR PDFs downloaded and converted with `pdftotext`, then the tables and passages quoted below were read in the text (not from abstracts or search snippets). Official PatchTST code was read for the head definition. OpenReview was not used.

Tags used on every finding:
- **[V]** = I read this number or sentence in the paper text (or code) on 2026-11-30.
- **[V-prior]** = verified in the companion note `NSMT/research_notes/ETT patch 길이 관행 조사/token_count_evidence.md` (2026-11-29), not re-read today.
- **[computed]** = my arithmetic from verified numbers. The source does not print it.
- **[snippet]** = seen only in a search-engine summary, not verified. These appear only in Gaps.

Our setting, for reference: look-back L = 96, horizons 96 / 720, ETTh2 / ETTm2, patch 32 / stride 16, so 6 tokens. "4-cell mean" = mean over {ETTh2-96, ETTh2-720, ETTm2-96, ETTm2-720}, computed here.

Terms used below:
- **Position-specific (time-step-dependent) linear map**: a linear layer whose weight for each input position is fixed after training, e.g. DLinear's L→T matrix, PatchTST's flatten head (weights over token index × feature), or iTransformer's MLP embedding R^L→R^D. Order is encoded by which weight multiplies which position.
- **Token-mixing body**: attention, token-mixing MLP, or recurrence that exchanges information across tokens.

---

## Q1. Linear-model sufficiency on ETT (DLinear / NLinear, RLinear, FITS, SparseTSF, TimeBase, closed-form analyses)

### Takeaway
On ETTh2 / ETTm2, a single position-specific linear map with instance normalization (RLinear, NLinear) is as accurate as, or more accurate than, patch Transformers at both L = 96 and L = 336. Ultra-small linear-type models (FITS ~10k, SparseTSF <1k, TimeBase ~0.39k parameters) match PatchTST at L = 720. RLinear's authors go further. With PatchTST's Transformer body frozen at random initialization, ETTh2 / ETTm2 accuracy is unchanged, and the trained projection (head) learns the same input→output transition matrix as a plain linear layer. Their theory: an affine map over the look-back can reproduce any periodic signal exactly when the look-back is at least one period. DLinear's own shuffle experiment shows the flip side. Models whose order lives in position-specific linear weights are the ones hurt when input order is destroyed.

### Cited Findings

**DLinear / NLinear (Zeng, Chen, Zhang, Xu, "Are Transformers Effective for Time Series Forecasting?", AAAI 2023, arXiv 2205.13504)**
- Hypothesis text: long-term forecasting "is only feasible for those time series with a relatively clear trend and periodicity", which linear models can already extract. [V-prior] — [arXiv 2205.13504](https://arxiv.org/abs/2205.13504)
- Table 2 (multivariate; LTSF-Linear at L = 336, Transformers at L = 96 as reported from FEDformer). ETTh2-96: Linear 0.288/0.352, NLinear 0.277/0.338, DLinear 0.289/0.353, best Transformer (FEDformer) 0.346/0.388. ETTh2-720: Linear 0.698/0.595, **NLinear 0.394/0.436**, DLinear 0.605/0.551, FEDformer 0.463/0.474. ETTm2-96: Linear 0.168/0.262, NLinear 0.167/0.255, DLinear 0.167/0.260, FEDformer 0.203/0.287. ETTm2-720: Linear 0.413/0.435, **NLinear 0.368/0.384**, DLinear 0.397/0.421, FEDformer 0.421/0.415. [V] — [arXiv 2205.13504, Table 2](https://arxiv.org/abs/2205.13504)
- Table 4 (ETTh1, L = 96; Informer gradually simplified). Informer → Att.-Linear (each attention layer replaced by a linear layer) → Embed + Linear → single Linear. MSE at H = 96: 0.865 → 0.613 → 0.454 → 0.400. H = 720: 1.181 → 0.902 → 1.051 → 0.515. Authors: "the performance of Informer grows with the gradual simplification, indicating the unnecessary of the self-attention scheme and other complex modules at least for existing LTSF benchmarks." [V] — [arXiv 2205.13504, Table 4](https://arxiv.org/abs/2205.13504)
- Table 5, the order experiment ("Can existing LTSF-Transformers preserve temporal order well?"). The raw input is shuffled ("Shuf.") or its halves are exchanged ("Half-Ex."); MSE is the average of 5 runs. Average MSE increase:
  - Exchange: Linear +27.26 % (Shuf.) / +46.81 % (Half-Ex.); FEDformer −0.09 % / +0.20 %; Autoformer +0.09 % / +1.12 %; Informer −0.12 % / −0.18 %.
  - ETTh1: Linear +81.06 % / +4.78 %; FEDformer +73.28 % / +3.44 %; Autoformer +56.91 % / +0.46 %; Informer +1.98 % / +0.18 %.
  - Authors: "LTSF-Linear can model the order naturally", while Transformers "preserve quite limited temporal relations". On ETTh1, FEDformer and Autoformer lose more because their decomposition / frequency modules add "time series inductive bias". [V] — [arXiv 2205.13504, Table 5 and text](https://arxiv.org/abs/2205.13504)
- Table 6 (Traffic, L = 96). Removing positional embeddings badly hurts Informer, which uses one time step per token (H = 96: 0.719 → 1.035). FEDformer is slightly *better* without them (0.597 → 0.587). [V] — [arXiv 2205.13504, Table 6](https://arxiv.org/abs/2205.13504)
- Interpretability (App. D.3): DLinear's weights can be read directly. For Traffic, the weights peak at the latest step of each period; for Exchange, the trend weights grow toward the end of the window. [V] — [arXiv 2205.13504, App. D.3](https://arxiv.org/abs/2205.13504)

**RLinear (Li, Qi, Li, Xu; arXiv 2305.10721)**
- Title and version: v1 (2023) was titled "Revisiting Long-term Time Series Forecasting: An Investigation on Linear Mapping". The v2 text I read (arXiv, 17 May 2026) is titled "... An Investigation on Affine Mapping" and is published in *Academia AI and Applications*, DOI 10.20935/AcadAI8236. [V] — [arXiv 2305.10721](https://arxiv.org/abs/2305.10721). Whether every number below also appears in v1 was not checked.
- Abstract findings: "affine mapping dominates forecasting performance across commonly utilized benchmarks, with models learning similar transition matrices from input to output"; affine mapping "effectively captures periodic patterns but struggles with non-periodic signals or time series with varying periods across channels"; RevIN turns trends into "periodic-like patterns". [V] — [arXiv 2305.10721](https://arxiv.org/abs/2305.10721)
- **Frozen-random body experiment, Table 1** (L = 336, H = 336; † = temporal feature extractor frozen at random initialization, only the projection trained):
  - ETTh2: RLinear 0.325/0.386; PatchTST 0.331/0.380; †PatchTST 0.328/0.384.
  - ETTm2: RLinear 0.273/0.326; PatchTST 0.276/0.332; †PatchTST 0.280/0.331.
  - Same pattern for MTS-Mixers / TimesNet / SCINet. TimesNet ETTh2 0.358 → † 0.342; SCINet ETTm2 0.329 → † 0.299.
  - Authors: "even using a randomly initialized temporal feature extractor with untrained parameters can induce competitive, even better forecasting results."
  - [V] — [arXiv 2305.10721, Fig. 2 / Table 1](https://arxiv.org/abs/2305.10721)
- **Weight analysis, Fig. 3** (ETTh1, input = output = 96): "when the temporal feature extractor is a MLP, both MLP and projection layer learn chaotic weights, whereas the product of the two remains consistent with the weights learned from a single linear layer". With attention as the extractor, "the weight learned by the projection layer is similar to that of a single linear layer, implying the importance of learning a mapping pattern from input to output". [V] — [arXiv 2305.10721, §2.3 Fig. 3](https://arxiv.org/abs/2305.10721)
- **Theorem 1** (periodic signal x(t) = x(t − p), p ≤ n): a linear map has an exact closed-form solution. Each output copies the input at the same phase one or more periods back: W_ij = 1 if i = n − kp + (j mod p). Corollary 1.1 extends this to x(t) = a·x(t − p) + c. Theorem 2 adds trend; Theorem 3 covers multivariate inputs with different periods. "affine mapping can perfectly predict periodic signals when the length of the input historical sequence is not less than the period". [V] — [arXiv 2305.10721, §2.4](https://arxiv.org/abs/2305.10721)
- Table 2 (L = 336; RLinear = one linear layer + RevIN; RMLP = 2 linear layers + ReLU + RevIN):
  - ETTh2-96: RLinear 0.262/0.331, RMLP 0.288/0.352, PatchTST 0.276/0.337, DLinear 0.289/0.353.
  - ETTh2-720: RLinear 0.372/0.421, RMLP 0.410/0.440, PatchTST 0.379/0.422, DLinear 0.605/0.551.
  - ETTm2-96: RLinear 0.164/0.253, RMLP 0.174/0.259, PatchTST 0.165/0.256.
  - ETTm2-720: RLinear 0.366/0.385, RMLP 0.371/0.391, PatchTST 0.369/0.391.
  - Authors: PatchTST and TimesNet "do not exhibit a significant improvement over simple linear baselines. It is probable that the effectiveness of these models can be attributed to their ability to learn periodicity through affine mapping and the efficiency of reversible normalization". They also note RLinear loses on many-channel data (Weather, ECL).
  - [V] — [arXiv 2305.10721, Table 2](https://arxiv.org/abs/2305.10721)
- 4-cell means at L = 336 from that table: RLinear 0.2910 / 0.3475; PatchTST 0.2973 / 0.3515; RMLP 0.3108 / 0.3605. [computed]

**At L = 96 (iTransformer's Table 10, all baselines at input 96)**
- ETTh2-96: RLinear 0.288/0.338, PatchTST 0.302/0.348, iTransformer 0.297/0.349.
- ETTh2-720: RLinear 0.420/0.440, PatchTST 0.431/0.446, iTransformer 0.427/0.445.
- ETTm2-96: RLinear 0.182/0.265, PatchTST 0.175/0.259, iTransformer 0.180/0.264.
- ETTm2-720: RLinear 0.407/0.398, PatchTST 0.402/0.400, iTransformer 0.412/0.407.
- 4-horizon averages: ETTh2 RLinear 0.374/0.398 vs PatchTST 0.387/0.407 vs iTransformer 0.383/0.407; ETTm2 0.286/0.327 vs 0.281/0.326 vs 0.288/0.332.
- [V] — [iTransformer, ICLR 2024, Table 10](https://arxiv.org/abs/2310.06625)
- 4-cell means: RLinear 0.3243 / 0.3603; PatchTST 0.3275 / 0.3633; iTransformer 0.3290 / 0.3663. [computed]
- CycleNet/Linear (one linear map + learnable daily cycle, L = 96): ETTh2-96 0.285/0.335, ETTh2-720 0.453/0.458, ETTm2-96 0.166/0.248, ETTm2-720 0.395/0.389; 4-cell 0.3247 / 0.3575. [V-prior] — [CycleNet, NeurIPS 2024, Table 7](https://arxiv.org/abs/2409.18479)

**Ultra-small models at L = 720 (TimeBase, ICML 2025, PMLR 267; all models at input 720, 4-horizon averages)**
- ETTh2: TimeBase 0.347/0.397, SparseTSF 0.344/0.386, FITS 0.334/0.382, PatchTST 0.344/0.391, iTransformer 0.392/0.422, TimeMixer 0.379/0.426, DLinear 0.479/0.471.
- ETTm2: TimeBase 0.250/0.314, SparseTSF 0.252/0.316, FITS 0.252/0.314, PatchTST 0.251/0.319, iTransformer 0.278/0.338, TimeMixer 0.283/0.347.
- [V] — [TimeBase, Table 2](https://proceedings.mlr.press/v267/huang25az.html) ([PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/huang25az/huang25az.pdf))
- Model sizes: SparseTSF < 1k parameters; TimeBase 0.39k parameters ("reducing MACs by 120×" on Electricity H = 720); FITS ~10k parameters. [V-prior] — [SparseTSF, ICML 2024](https://arxiv.org/abs/2405.00946); [TimeBase](https://proceedings.mlr.press/v267/huang25az.html); [FITS, ICLR 2024](https://arxiv.org/abs/2307.03756)
- FITS rationale: "the high-frequency components filtered out by the LPF typically comprise noise, which are inherently irrelevant for effective time series modeling". [V-prior] — [FITS §3](https://arxiv.org/abs/2307.03756)
- SparseTSF ETTh2 (L = 720, MSE): 0.267 / 0.314 / 0.312 / 0.370 for H = 96 / 192 / 336 / 720. No ETTm2 results. [V-prior] — [SparseTSF Table 2](https://arxiv.org/abs/2405.00946)

**Analyses explaining why the linear map is the effective part**
- Toner & Darlow, "An Analysis of Linear Time Series Forecasting Models", ICML 2024 (PMLR 235, pp. 48404–48427), arXiv 2403.14587. "several popular variants of linear models for time series forecasting are equivalent and functionally indistinguishable from standard, unconstrained linear regression". Each can be "reinterpreted as unconstrained linear regression over a suitably augmented feature set" with a closed form. "the simpler closed form solutions are superior forecasters across 72% of test settings". [V] (abstract text) — [arXiv 2403.14587](https://arxiv.org/abs/2403.14587); venue: [PMLR v235](https://proceedings.mlr.press/v235/toner24a.html)
- SAMformer (Ilbert et al., ICML 2024, arXiv 2402.10198). Transformers "remain inferior to simpler linear baselines in multivariate long-term forecasting". On a toy linear forecasting problem (L = 512, H = 96, D = 7), "transformers are incapable of converging to their true solution despite their high expressive power", and the authors blame attention (entropy collapse, sharp loss landscape). [V] — [arXiv 2402.10198](https://arxiv.org/abs/2402.10198)
- Chen, Céspedes, Barnaghi, "A Closer Look at Transformers for Time Series Forecasting: Understanding Why They Work and Where They Struggle", ICML 2025 (PMLR 267). "intra-variate dependencies are the primary contributors to prediction performance on benchmarks, while inter-variate dependencies have a minor impact"; "Z-score normalization and skip connections are also crucial"; results are "largely influenced by the self-dependent and stationary nature of benchmark datasets". Their Table 2 correlates MAE with intra-variate mutual information: ETTh2 −0.935, ETTm2 −0.781. [V] — [PMLR v267 chen25f](https://proceedings.mlr.press/v267/chen25f.html)

### Inferences
- Taken together, DLinear Table 5, RLinear Table 1 / Fig. 3 and Toner & Darlow support a citable statement. On ETT the forecast is mostly a learned input-position → output-position transition matrix (periodic copy plus trend). Any position-specific linear layer can hold that matrix, including the final projection of a Transformer. A body that does no useful work, even a frozen random one, leaves ETTh2 / ETTm2 accuracy unchanged. This matches our result: the flatten head carries order, and the body adds ≤ ~1 %.
- DLinear's shuffle test is the mirror image of ours. Their position-specific linear model lost 27–81 % when the input was shuffled; attention-only Transformers lost ~0 %. In both cases the order sensitivity sits where the position-specific weights are.
- On ETTh2 / ETTm2 specifically, at L = 96, RLinear's 4-cell mean (0.3243 / 0.3603) is within 0.003 MSE of PatchTST and iTransformer. At L = 336 it is *better* than PatchTST. "Linear head is enough" is therefore not an artefact of a weak patch Transformer.

### Gaps
- DLinear's Table 5 shuffle covers Exchange and ETTh1 only (no ETTh2 / ETTm2). The passage I read does not say whether shuffling was applied at test time only or also during training. The look-back used for Table 5 is not stated in its caption.
- RLinear's frozen-random-body result (Table 1) is reported only at L = 336, H = 336, not at L = 96 or H = 96 / 720.
- I did not re-read FITS and SparseTSF today. Their numbers come from the companion note or from TimeBase's table, which reran all models at L = 720. No ETTm2 numbers exist for SparseTSF in its own paper.

---

## Q2. iTransformer and whole-series-token designs: what they say about temporal order, and ETT results

### Takeaway
iTransformer explicitly moves all temporal-order processing out of attention and into position-specific MLP weights. The whole look-back of a variate becomes one token through an MLP R^L→R^D, and the authors state the order "is implicitly stored in the neuron permutation of the feed-forward network", so no position embedding is used. On ETTh2 / ETTm2 at L = 96 this design is tied with PatchTST and slightly behind RLinear. So putting order only into a position-specific linear map costs nothing on these datasets.

### Cited Findings
- Design: "Embedding : R^T → R^D and Projection : R^D → R^S are both implemented by multi-layer perceptron (MLP)". "as the order of sequence is implicitly stored in the neuron permutation of the feed-forward network, the position embedding in the vanilla Transformer is no longer needed here." [V] — [iTransformer (Liu et al., ICLR 2024), §3](https://arxiv.org/abs/2310.06625)
- Motivation: "while series variations can be greatly influenced by the sequence order, permutation-invariant attention mechanisms are improperly adopted on the temporal dimension (Zeng et al., 2023)". [V] — [iTransformer §1](https://arxiv.org/abs/2310.06625)
- The whole-series token is "the extreme case of Patching". iTransformer argues patching brings "higher computational complexity and the potential interaction noise between time-unaligned patches". [V-prior] — [iTransformer](https://arxiv.org/abs/2310.06625)
- ETT at L = 96 (Table 10): see Q1. ETTh2 average iTransformer 0.383/0.407 vs RLinear 0.374/0.398 vs PatchTST 0.387/0.407. ETTm2 average 0.288/0.332 vs 0.286/0.327 vs 0.281/0.326. [V] — [iTransformer Table 10](https://arxiv.org/abs/2310.06625)
- Ablation (Table 3, averages over horizons; datasets ECL, Traffic, Weather, Solar only, no ETT). Removing the temporal FFN while keeping variate attention gives Weather MSE 0.261 vs 0.258 (full), ECL 0.189 vs 0.178, Traffic 0.456 vs 0.428. Putting attention on the temporal axis instead of the FFN hurts Traffic badly (0.913). [V] — [iTransformer Table 3](https://arxiv.org/abs/2310.06625)
- "Why Attention Fails" (preprint, arXiv 2509.20942): "In the case of iTransformer, zero attention is equivalent to a channel-independent MLP". Replacing iTransformer attention with zero / identity / mean matrices left performance "largely unchanged across most datasets" (appendix tables 11 ff.). [V] — [arXiv 2509.20942, §3.1](https://arxiv.org/abs/2509.20942)
- Chen et al. (ICML 2025): iTransformer and TimeXer show lower inter-variate MI, so "both [inter- and intra-variate attention models] primarily focus on capturing intra-variate patterns". That is, iTransformer's accuracy comes from the per-variate temporal MLP path. [V] — [PMLR v267 chen25f](https://proceedings.mlr.press/v267/chen25f.html)

### Inferences
- iTransformer gives a design-level precedent, in a top venue, for "order is held by position-specific MLP weights, not by attention or position encodings". It is also competitive on ETTh2 / ETTm2 at L = 96. Our flatten head is the same kind of object: a linear map whose weights are indexed by token position.
- For ETT, iTransformer's attention runs over only 7 variate tokens and does no temporal mixing. Its parity with PatchTST (12 temporal tokens at L = 96) is therefore evidence that temporal token mixing adds little on ETT.

### Gaps
- iTransformer's component ablation does not include ETT, so no ETT number isolates the temporal MLP from the variate attention.
- No paper found tests whether shuffling the input order before iTransformer's embedding hurts it on ETTh2 / ETTm2, which would be the order-reliance check for its embedding MLP.

---

## Q3. PatchTST flatten head: parameter share, "the head does the work", attention / PE removal, flatten vs pooled heads

### Takeaway
Several independent studies show that in PatchTST-style models on ETT, the token-mixing body can be removed, frozen at random, or stripped of position encoding with no loss. Each time, the explanation given is that the flatten-linear head's weights are tied to token positions, so the head alone can recover order.
- "Why Attention Fails" (2025 preprint): zero attention (tokens never interact before the head) gives equal or lower MSE on ETTh2 / ETTm2. Zeroing the position encoding in a trained PatchTST leaves MSE unchanged, "because the relative positions of the linear layer weights corresponding to different tokens are fixed".
- RLinear: a frozen-random body matches the trained one.
- CATS (NeurIPS 2024): replacing self-attention with a linear layer gives equal or better accuracy.
- PITS (ICLR 2024): patch-independent MLPs (no token interaction) match Transformers.
- PatchMixer: "Patch + Linear Head" is its best ETTh2 variant.
- The head also holds most of PatchTST's parameters on ETT (≈ 79–97 % for ETTh2, computed).

No paper was found that directly compares an order-blind pooled head with a flatten head on ETTh2 / ETTm2.

### Cited Findings

**Head definition and size**
- PatchTST: "a flatten layer with linear head is used to obtain the prediction result". [V] — [PatchTST (Nie et al., ICLR 2023), §3.1](https://arxiv.org/abs/2211.14730)
- Official code: `self.head_nf = d_model * patch_num`; `Flatten_Head(..., self.head_nf, target_window, ...)`, i.e. one Linear(d_model × N → T) per channel, shared across channels unless `individual`. [V] — [PatchTST_backbone.py](https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/layers/PatchTST_backbone.py)
- ETTh1 / ETTh2 use a reduced body: H = 4 heads, D = 16, F = 128, 3 layers, "to mitigate the possible overfitting". [V] — [PatchTST App. A.1.4](https://arxiv.org/abs/2211.14730)
- Head share for PatchTST/42 on ETTh2 (L = 336, N = 42, D = 16) [computed]:
  - Head = 16·42·T + T = 673·T, i.e. 64,608 parameters at T = 96 and 484,560 at T = 720.
  - Body ≈ 17.1k: 3 layers × (attention 1,088 + FFN 4,240 + BatchNorm ~64) + patch embedding 272 + position encoding 672.
  - So the head is ≈ 79 % of parameters at T = 96 and ≈ 97 % at T = 720.
- Cross-check from TimeBase Table 4 (PatchTST at L = 720 on ETTh2): parameters grow from 0.15 M (H = 96) to 1.05 M (H = 720). Only the head grows with H, so the head is ≈ 99 % of parameters at H = 720 [computed from [V] numbers]. — [TimeBase Table 4](https://proceedings.mlr.press/v267/huang25az.html)
- CATS: "PatchTST ... employs a fully connected layer as the projection layer for the encoder outputs P ∈ R^{D×N_L}, resulting in (D × N_L) × T parameters". [V] — [CATS (Kim, Park, Lee, Kim; NeurIPS 2024), arXiv 2405.16877, §4](https://arxiv.org/abs/2405.16877)

**Body removed or neutralized, head kept**
- "Why Attention Fails: The Degeneration of Transformers into MLPs in Time Series Forecasting" (Zida, Zhu, Sun; Shanghai Jiao Tong; arXiv 2509.20942, Sep 2025, "Preprint. Under review."):
  - Table 1: PatchTST on ETTm2 with multi-head attention MSE 0.277, without it 0.277. [V]
  - Sec. 3.1: attention matrix replaced by zero (ZERO), identity (EYE), uniform 1/T (MEAN), or a fixed trainable matrix. "For PatchTST, different tokens remain in an independent state until the final flatten and linear layers aggregate them." "the model's performance remained unaffected even after the replacement of the context-aware attention mechanism." [V]
  - Appendix Table 7 (PatchTST, H = 96; mean ± sd over seeds), MSE RAW / EYE / ZERO / MEAN: ETTh2 0.306 / 0.290 / 0.291 / 0.295; ETTm2 0.174 / 0.174 / 0.174 / 0.175; ETTh1 0.404 / 0.381 / 0.384 / 0.392; ETTm1 0.304 / 0.294 / 0.294 / 0.300. [V]
  - Appendix Table 8 (H = 192): ETTh2 0.391 / 0.356 / 0.358 / 0.361; ETTm2 0.248 / 0.237 / 0.238 / 0.236. [V]
  - Sec. 3.2: perturbing attention in a *trained* model "did not cause any noticeable disruption", while perturbing the FFN caused "a substantial decrease". [V]
  - Sec. 3.4, Table 2, position encoding zeroed in trained models: ViT accuracy 89.8 % → 32.4 %; PatchTST MSE 0.142 → 0.142. The authors' explanation: "PatchTST adds a flatten layer and a linear layer after the transformer blocks, where the relative positions of the linear layer weights corresponding to different tokens are fixed. As a result, the model is able to recognize the relative positions of the tokens even in the absence of positional encoding." Also: "If this positional information is lost, the model will be unable to handle temporal dependencies, except for the final flatten and linear layers." [V]
  - Source for all items: [arXiv 2509.20942](https://arxiv.org/abs/2509.20942)
- RLinear frozen-random body (see Q1): PatchTST with a frozen random Transformer body vs trained, at L = H = 336: ETTh2 0.328/0.384 vs 0.331/0.380; ETTm2 0.280/0.331 vs 0.276/0.332. The trained projection learns weights "similar to that of a single linear layer". [V] — [arXiv 2305.10721](https://arxiv.org/abs/2305.10721)
- CATS, §3:
  - Three PatchTST variants: original (patch 16 / stride 8), non-overlapping patch 24, and non-overlapping patch 24 with self-attention replaced by a linear embedding layer.
  - On the final linear layer's weights: the version without self-attention "demonstrates the clearest capture of temporal information, suggesting that the self-attention mechanism itself may not be necessary for capturing temporal information."
  - Table 1 (ETTm1 only, MSE) original vs without self-attention: 0.290 vs 0.290 (H = 96), 0.332 vs 0.328, 0.366 vs 0.359, 0.416 vs 0.414 (H = 720). "self-attention may not only be unnecessary ... but could even hinder performance".
  - [V] — [arXiv 2405.16877](https://arxiv.org/abs/2405.16877)
- PITS (Lee, Park, Lee; "Learning to Embed Time Series Patches Independently", ICLR 2024, arXiv 2312.16427):
  - Patch-independent (PI) architectures (Linear, MLP) have no interaction among patches; patch-dependent (PD) ones (MLP-Mixer, Transformer) do. The prediction head is a linear layer over all patch embeddings.
  - Table 7 (L = 512, patch 12, averages over 4 horizons, MSE, PD-task / PI-task pretraining). ETTh2: Linear 0.343 / 0.338; MLP 0.361 / **0.334**; MLP-Mixer 0.365 / 0.341; Transformer 0.353 / 0.342. ETTm2: Linear 0.254 / 0.243; MLP 0.258 / 0.253; MLP-Mixer 0.259 / 0.253; Transformer 0.274 / 0.256.
  - Authors: "PI architectures exhibit competitive performance compared to PD architectures, while PI architectures are more lightweight". [V]
  - Table 3, supervised without pretraining, which "essentially compares PI and PD architectures only" (average MSE): ETTh2 PITS 0.337 vs PatchTST 0.331; ETTm2 0.247 vs 0.258. [V]
  - Interpretability: "While the weight matrix of the linear layer on top of Transformer is mostly uniform, that of MLP reveals seasonal patterns and emphasizes recent information" (ETTm1). [V]
  - Source: [arXiv 2312.16427](https://arxiv.org/abs/2312.16427)
- PatchMixer (Gong, Tang, Liang; HKUST-GZ; arXiv 2310.00655, venue not confirmed):
  - Table 3 ablation (L = 336, T = 720, MSE), ETTh2: full Patch + DWConv + Dual Heads 0.393; without patching 0.415; **Patch + Linear Head 0.383**; Patch + MLP Head 0.403; Patch + Dual Heads 0.400; Patch + Attention + Dual Heads 0.396; the same without position encoding 0.395.
  - Weather: 0.305 / 0.322 / 0.329 / 0.321 / 0.320 / 0.319 / 0.320. Electricity: 0.200 / 0.211 / 0.210 / 0.199 / 0.200 / 0.203 / 0.202.
  - Authors: "The linear head is more effective on small datasets, while the MLP head excels on larger ones"; "Position encoding tends to reduce accuracy in patch-based models for LTSF tasks, with better performance observed without it in two out of three datasets." [V]
  - My reading of the row label "Patch + Linear Head" is patch embedding + flatten linear head with the mixing block removed. The paper does not spell this out row by row.
  - Source: [arXiv 2310.00655, Table 3](https://arxiv.org/abs/2310.00655)
- Yıldırım, "Superposition Is Not Necessary: A Mechanistic Interpretability Analysis of Transformer Representations for Time Series Forecasting" (arXiv 2605.05151, May 2026 preprint):
  - "a single-layer, narrow-dimensional transformer matches the forecasting performance of deeper configurations across commonly used benchmarks" (within ~2 % of PatchTST/42).
  - Zero-ablating the FFN at inference changes ETTh2 MSE by +7.2 / +0.7 / −0.9 / −0.7 % (H = 96 / 192 / 336 / 720) and ETTm2 by +3.5 / +8.3 / +1.8 / +0.2 %.
  - Authors: these "benchmarks do not demand substantial nonlinear feature composition".
  - [V] — [arXiv 2605.05151, App. A–B](https://arxiv.org/abs/2605.05151)

**Contrary or qualifying evidence (body-side position information can help a little)**
- TEM (Zhang, Qiang, Wang, Zhou, Zheng, Xiong; arXiv 2404.10337 v4, Oct 2025, "Preprint submitted to Elsevier"; earlier title "Exploring the Role of Token in Transformer-based Time Series Forecasting"):
  - Claim: Transformer TSF models "progressively degrade the original positional and semantic topology of input tokens as the network deepens". Re-injecting a positional constraint (PTEM) inside the body helps.
  - Table 3 (L = 96, 8 encoder layers): PatchTST ETTm1 average 0.387/0.400 → +PTEM 0.382/0.395 → +TEM 0.380/0.393.
  - Table 1: full TEM on ETTh2 average MSE 0.387 → 0.379 for PatchTST. The ETTh2 gain is not split into positional vs semantic parts.
  - [V] — [arXiv 2404.10337](https://arxiv.org/abs/2404.10337)
- PatchMixer (above) finds position encoding slightly *harmful* on 2 of 3 datasets, and DLinear Table 6 finds FEDformer slightly better without positional embeddings. Evidence that body-side positional information matters on ETT is therefore mixed and small in size (≤ ~2 %).

### Inferences
- "Why Attention Fails" is the closest published match to our experiment and gives the same explanation we would give. Zero attention means tokens interact only in the flatten head, and that is as good as or better than full attention on ETTh2 / ETTm2 (H = 96, 192). Position encoding can be removed from a trained PatchTST without loss because the head's weights are position-indexed. It is a preprint, so it is better cited together with peer-reviewed support: RLinear (journal), CATS (NeurIPS 2024), PITS (ICLR 2024).
- None of these papers runs our exact test (shuffle tokens before the head vs inside the body). They test the equivalent ablations: no mixing, frozen mixing, no position encoding. Our head-shuffle +21 % / body-shuffle ≤ 1 % result is a direct measurement of what they infer.
- For a 6-token model on ETTh2 at T = 720, the same parameter arithmetic implies the head dominates the parameter count, as in PatchTST. The exact share depends on our D and body size; not computed here.

### Gaps
- No paper found that directly compares a flatten head with an order-blind pooled head (mean / max over tokens) on ETTh2 / ETTm2. A search summary claimed PatchMixer has an appendix "Pooling" head row with ETTh2 MSE 0.220 / 0.267 / 0.304 / 0.375 [snippet]. The arXiv text I read (latest version) contains no "pool" string at all, so the claim is unverified and probably wrong.
- Two 2026 arXiv preprints surfaced only in search summaries and were not read: MoHETS (arXiv 2601.21866), which argues flatten heads destroy local temporal structure, and SACQ (arXiv 2610.11170), which reports large gains over a flatten readout on ETTh2 long horizons [snippet].
- "Why Attention Fails": the passages I read do not name the dataset for the position-encoding test (MSE 0.142) or the look-back used in the attention-replacement tables.
- CATS's no-self-attention table is ETTm1 only.
- PITS Table 7 ETTm2 "Gain(%)" values look inconsistent with the printed MSEs (e.g. Linear 0.254 → 0.243 listed as +0.4 %). This may be a typo in the paper; I report the MSEs as printed.

---

## Q4. TSMixer (Chen et al., TMLR 2023): the time-step-dependent theory and its time-mixing vs feature-mixing ablations on ETT

### Takeaway
TSMixer states the theory most directly. Linear models whose weights are fixed per input time step ("time-step-dependent") can predict periodic signals exactly, and periodic-plus-smooth-trend signals with bounded error. The authors argue that data-dependent mixers (attention, gates) find it hard to achieve this and "usually overfit on the data instead of solely considering the positions". Empirically on ETT, the time-mixing-only variant (TMix-Only) equals full TSMixer, so feature mixing adds nothing. TMix-Only is also on par with PatchTST, except on ETTh2-720, where PatchTST is better.

### Cited Findings
- Exact solution for periodic x(t) = x(t − P), P < L: A_ij = 1 if j = L − P + (i mod P), b = 0. For the affine case x(t) = a·x(t − P) + c: A_ij = a, b_i = c. [V] — [TSMixer, arXiv 2303.06053, §3](https://arxiv.org/abs/2303.06053)
- Theorem 3.1: if x(t) = g(t) + f(t) with g periodic (period P) and f Lipschitz with constant K, "there exists a linear model with lookback window size L ≥ P + 1 such that |y_i − ŷ_i| ≤ K(i + min(i, P))". "linear models constitute strong candidates to capture temporal relationships". [V] — [TSMixer §3, App. A](https://arxiv.org/abs/2303.06053)
- Time-step-dependent vs data-dependent: "Linear models possess a unique characteristic wherein the weights of the mapping are fixed for each time step in the input sequence. This 'time-step-dependent' characteristic ... stands in contrast to recurrent or attention-based architectures, where the weights over the input sequence are outputs of a 'data-dependent' function". "even though recurrent or attention architectures have high representational capacity, achieving time-step independence is challenging for them. They usually overfit on the data instead of solely considering the positions." [V] — [TSMixer §3, Fig. 2](https://arxiv.org/abs/2303.06053)
- Stated limitation: the analysis is univariate; for "high volatility" non-periodic, non-smooth data, "relying solely on past-observed temporal patterns might be suboptimal". [V] — [TSMixer §3](https://arxiv.org/abs/2303.06053)
- Table 3 (L = 512, RevIN; PatchTST* numbers from Nie et al.):
  - ETTh2-96: TSMixer 0.274/0.341, TMix-Only 0.275/0.342, Linear 0.297/0.363, PatchTST 0.274/0.337.
  - ETTh2-720: TSMixer 0.445/0.470, TMix-Only 0.437/0.465, Linear 0.795/0.633, PatchTST 0.379/0.422.
  - ETTm2-96: TSMixer 0.163/0.252, TMix-Only 0.162/0.249, Linear 0.170/0.266, PatchTST 0.166/0.256.
  - ETTm2-720: TSMixer 0.420/0.422, TMix-Only 0.358/0.382, Linear 0.435/0.449, PatchTST 0.362/0.385.
  - Caption: "We skip TMix-Only in comparisons as it performs similar to TSMixer."
  - [V] — [TSMixer Table 3](https://arxiv.org/abs/2303.06053)
- Authors on Table 3: "TMix-Only performs at a level comparable to the state-of-the-art PatchTST, suggesting that the simple time-mixing layer is on par with more complex attention mechanisms". "The performance of TSMixer is also similar to that of TMix-Only, which implies that feature-mixing is not beneficial for these benchmarks." "cross-variate information may be less significant in these datasets". [V] — [TSMixer §5.1](https://arxiv.org/abs/2303.06053)
- App. F, Table 10 (ETTm2, L = 512). Mixing time and features in one map breaks the result. Full MLP 0.441 / 1.028 / 1.765 / 2.724 and 1-D CNN + linear 0.232 / 0.323 / 0.616 / 2.009, vs TSMixer 0.163 / 0.216 / 0.268 / 0.420 (H = 96 / 192 / 336 / 720). The CNN is "significantly worse on ETTm2, which is a more non-stationary dataset". The authors attribute the failure to parameter growth with L and overfitting. [V] — [TSMixer App. F](https://arxiv.org/abs/2303.06053)

### Inferences
- TSMixer's theory supplies the "why": ETT-type series (strong daily periodicity plus slow trend) are within reach of a fixed per-position linear map, which needs no input-dependent token interaction. A flatten head over 6 tokens is such a map (over token index × feature). The patches themselves carry within-patch shape through the linear patch embedding.
- TMix-Only is itself a stack of time-step-dependent maps, not attention. Its parity with PatchTST therefore supports "the order-carrying part can be position-specific weights alone". It does not show that a *single* linear layer suffices; RLinear / NLinear show that.
- The PatchTST lead on ETTh2-720 (0.379 vs 0.437) is a caveat. On the longest ETTh2 horizon, the Transformer-plus-flatten-head model at L = 512 did better than a deeper time-mixing MLP. Overfitting differences may explain this; the paper gives no explanation.

### Gaps
- TSMixer evaluates only at L = 512. No L = 96 numbers.
- There is no TSMixer ablation that removes time mixing but keeps feature mixing on ETT (only TMix-Only vs full is reported).

---

## Q5. Patch length and number of tokens on ETT: are very few tokens fine?

### Takeaway
Every study that varies token count on ETT finds accuracy flat or slightly better with fewer, coarser tokens.
- "Why Attention Fails": PatchTST is "almost unaffected" even at one token per series (patch = input), on all four ETT sets.
- TimeBase: plugging basis extraction into PatchTST cuts its patches and MACs by 78–93 % with ETTh2 / ETTm2 MSE within ±2 %.
- PatchTST's own sweep: "MSE scores don't vary significantly with different choices of P", though not on ETT.
- iTransformer: the one-token-per-variate extreme is tied with PatchTST on ETTh2 / ETTm2.

So a 6-token model at L = 96 is within the range the literature finds harmless. These results also mean that on ETT the token axis has little for a body to exploit.

### Cited Findings
- "Why Attention Fails" Sec. 3.3 / Fig. 3b (PatchTST, stride = patch length, ETTh1 / ETTh2 / ETTm1 / ETTm2, Electricity, Traffic, Weather): "When the patch length equals the length of the output sequence, the input reduces to a single token, causing PatchTST backbone to degenerate into a simple MLP." "the performance is almost unaffected by changes in patch length. Even when the patch length is equal to the input length, and the model backbone is effectively equivalent to an MLP, there is no significant decrease in performance". [V] (text; values only plotted, not read) — [arXiv 2509.20942](https://arxiv.org/abs/2509.20942)
- TimeBase Table 4 (L = 720; PatchTST vs PatchTST w/ TimeBase, which "significantly reduces the number of required patches"):
  - ETTh2: H = 96 0.276/0.339 → 0.275/0.339; H = 720 0.395/0.434 → 0.397/0.436.
  - ETTm2: H = 96 0.165/0.260 → 0.165/0.256; H = 720 0.352/0.386 → 0.353/0.385.
  - MACs reduced 88–93 % (ETTh2) and ~78 % (ETTm2). Over 56 metrics on 7 datasets the reduced model is better on 43; the rest are worse by 1.54 % on average.
  - [V] — [TimeBase §4.5, Table 4](https://proceedings.mlr.press/v267/huang25az.html)
- PatchTST patch-length sweep: L = 336, P ∈ {2, …, 40}, Weather / Electricity / Traffic only. "MSE scores don't vary significantly with different choices of P"; "P between {8, 16} seems to be general good numbers". [V-prior] — [PatchTST App. A.4.1](https://arxiv.org/abs/2211.14730)
- PatchTST's ETT bodies are deliberately tiny (D = 16 on ETTh1 / ETTh2, "to mitigate the possible overfitting"). [V] — [PatchTST App. A.1.4](https://arxiv.org/abs/2211.14730)
- CATS used non-overlapping 24-step patches and found the head weights more structured than with overlapping 16 / 8 patches ("both non-overlapping versions ... show more vivid patterns"). [V] — [arXiv 2405.16877 §3](https://arxiv.org/abs/2405.16877)
- PatchMixer Table 3 (ETTh2, L = 336, T = 720): patching helps vs no patching (0.393 vs 0.415 MSE). [V] — [arXiv 2310.00655](https://arxiv.org/abs/2310.00655)
- Other few-token or few-unit evidence collected on 11-29 [V-prior; see companion note for primary links]:
  - SegRNN's best segment length leaves 2–4 segments.
  - MTST selects a P = 96 / S = 48 branch (~6 tokens at L = 336) for ETTh2 / ETTm1 / ETTm2.
  - Pathformer's ETTh2 configuration includes P = 32 (3 tokens at L = 96).
  - SparseTSF / TimeBase reduce the input to period-level units (w = 24 for hourly ETT).
  - Source: `NSMT/research_notes/ETT patch 길이 관행 조사/token_count_evidence.md`, Q2–Q3.

### Inferences
- If one token (patch = input) loses nothing on ETT, then tokens beyond one add no information that a per-position linear map could not use already. This is consistent with our finding that the body's cross-token state is unused at 6 tokens. It also predicts that any token-mixing body, spiking or not, will show little gain on ETTh2 / ETTm2 regardless of its design. That is a property of the benchmark, not of our Neocortex.
- The ETT papers that find a body benefit are small in effect: TEM ~1–2 %, and PatchTST beating TMix-Only at ETTh2-720. Neither isolates temporal-order use in the body.

### Gaps
- No study found that sweeps patch length / token count on ETTh2 or ETTm2 at L = 96 with numbers in a table. "Why Attention Fails" Fig. 3b covers ETT but only as a plot, and its look-back was not identified in the text I read.
- No study found that measures token-order reliance (test-time token shuffle) separately for the head and for the body of a patch model on ETT. Our experiment appears to be new in that form.
